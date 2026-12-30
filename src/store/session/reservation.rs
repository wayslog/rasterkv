//! Single-key hot reservations. The hot session owns CPR, retries, telemetry
//! and durability. The caller only supplies the result of a cold lookup.

use super::pending::{DiskRecord, PendingOp, PendingRmw, PendingRun, Step};
use super::{Entry, Session};
use crate::store::FasterKvCore;
use crate::store::cpr_gate::OpMode;
use crate::store::ops::{Outcome, Promotion};
use crate::types::address::Address;
use crate::types::kv::{Key, KeyContext, ReadContext, RmwContext, Value, delegate_key_context};
use crate::types::options::RmwOptions;
use crate::types::record::AlignedUninitBlock;
use crate::types::status::Status;
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{PoisonError, RwLock};

#[cfg(test)]
mod tests;

type Pool = Rc<Cell<Vec<AlignedUninitBlock>>>;

/// A copy of a complete, immutable cold value, including its inline tail.
pub(crate) struct ColdValueBuf<V> {
    words: Vec<AlignedUninitBlock>,
    pool: Option<Pool>,
    value: PhantomData<V>,
}

impl<V: Value> ColdValueBuf<V> {
    /// # Safety
    /// The caller protects the complete immutable allocation at `value`.
    unsafe fn copy(value: *const V, pool: Option<Pool>) -> Self {
        // SAFETY: The caller supplies a complete, initialized header.
        let bytes = unsafe { V::size_ptr(value) } as usize;
        let mut words = pool.as_ref().map_or_else(Vec::new, |pool| pool.take());
        if words.len() != bytes.div_ceil(size_of::<AlignedUninitBlock>()) {
            words = AlignedUninitBlock::alloc_bytes(bytes);
        }
        // SAFETY: The disjoint aligned buffer spans the entire immutable value.
        unsafe {
            std::ptr::copy_nonoverlapping(value.cast::<u8>(), words.as_mut_ptr().cast(), bytes)
        };
        Self {
            words,
            pool,
            value: PhantomData,
        }
    }

    fn as_ptr(&mut self) -> *const V {
        // Preserve mutable provenance for values containing UnsafeCell.
        self.words.as_mut_ptr().cast()
    }
}

impl<V> Drop for ColdValueBuf<V> {
    fn drop(&mut self) {
        if self.words.capacity() <= size_of::<V>().div_ceil(size_of::<AlignedUninitBlock>())
            && let Some(pool) = &self.pool
        {
            pool.set(std::mem::take(&mut self.words));
        }
    }
}

pub(crate) enum ColdSource<V> {
    None,
    Value(ColdValueBuf<V>),
    Failed(Status),
}

type Bridge<K, V> = Rc<Cell<Option<HotRmwReservation<Parked<K, V>>>>>;
type Abandoned = Rc<RefCell<Vec<u64>>>;

/// A cold read needs a cloneable callback before it knows whether it will
/// suspend. Reuse the empty bridge on synchronous reads. Only a pending
/// continuation takes exclusive ownership of it.
pub(super) struct ReservationReaper<K, V> {
    bridge: Option<Bridge<K, V>>,
    pool: Option<Pool>,
    abandoned: Option<Abandoned>,
    pub(super) closing: bool,
}

impl<K, V> Default for ReservationReaper<K, V> {
    fn default() -> Self {
        Self {
            bridge: None,
            pool: None,
            abandoned: None,
            closing: false,
        }
    }
}

impl<K: Key, V: Value> Session<'_, K, V> {
    pub(super) fn reap_reservations(&mut self) {
        let Some(abandoned) = &self.reservations.abandoned else {
            return;
        };
        if self.reservations.closing {
            // A parked handle may outlive its session. No caller can resume it
            // from inside Session::drop, even if it is still externally owned.
            abandoned.borrow_mut().extend(
                self.pending
                    .keys()
                    .copied()
                    .filter(|&id| self.pending.get(id).is_some_and(|entry| entry.parked)),
            );
        }
        if abandoned.borrow().is_empty() {
            return;
        }
        let abandoned = abandoned.clone();
        loop {
            let Some(id) = abandoned.borrow_mut().pop() else {
                break;
            };
            if let Some(entry) = self.pending.remove(id) {
                self.advance(id, entry, Step::Done);
            }
        }
    }
}

pub(crate) struct ColdValueRead<K, V, C, F> {
    ctx: Option<C>,
    bridge: Bridge<K, V>,
    pool: Pool,
    value: Option<ColdValueBuf<V>>,
    complete: Option<F>,
}

impl<K, V, C: Clone, F: Clone> Clone for ColdValueRead<K, V, C, F> {
    fn clone(&self) -> Self {
        Self {
            ctx: self.ctx.clone(),
            bridge: self.bridge.clone(),
            pool: self.pool.clone(),
            value: None,
            complete: self.complete.clone(),
        }
    }
}

impl<K: Key, V: Value, C, F> ColdValueRead<K, V, C, F> {
    pub(crate) fn new(hot: &mut Session<'_, K, V>, ctx: C, complete: F) -> Self {
        Self {
            ctx: Some(ctx),
            bridge: hot.reservations.bridge.get_or_insert_default().clone(),
            pool: hot.reservations.pool.get_or_insert_default().clone(),
            value: None,
            complete: Some(complete),
        }
    }

    pub(crate) fn park(
        self,
        hot: &mut Session<'_, K, V>,
        reservation: HotRmwReservation<Parked<K, V>>,
    ) {
        hot.reservations.bridge.take();
        self.bridge.set(Some(reservation));
    }

    pub(crate) fn source(&mut self, status: Status) -> ColdSource<V> {
        match status {
            Status::Ok => ColdSource::Value(self.value.take().expect("cold hit has a value")),
            Status::NotFound => ColdSource::None,
            other => ColdSource::Failed(other),
        }
    }
}

delegate_key_context!([K: Key, V, C: KeyContext<K>, F] ColdValueRead<K, V, C, F> => |self| self.ctx.as_ref().expect("live cold read"));

impl<K: Key, V: Value, C: KeyContext<K>, F> ReadContext<K, V> for ColdValueRead<K, V, C, F>
where
    F: FnOnce(HotRmwReservation<Parked<K, V>>, C, Option<ColdSource<V>>),
{
    fn get(&mut self, _: &V) {
        unreachable!("cold reads supply the complete record allocation")
    }

    unsafe fn get_from_log(&mut self, value: *const V, _: bool) {
        // SAFETY: Cold records are immutable and protected during the callback.
        self.value = Some(unsafe { ColdValueBuf::copy(value, Some(self.pool.clone())) });
    }

    fn on_complete(&mut self, status: Status) {
        let reservation = self.bridge.take().expect("parked cold read");
        let ctx = self.ctx.take().expect("live cold read");
        let complete = self.complete.take().expect("cold read completes once");
        complete(reservation, ctx, Some(self.source(status)));
    }
}

mod sealed {
    pub enum Owner<'s> {
        Inline(&'s mut bool),
        Parked(&'s mut Option<u64>),
    }
    pub trait Mode {
        fn owner(&mut self) -> Owner<'_>;
    }
}
use sealed::Owner;

pub(crate) trait ReservationMode<'a, K: Key, V: Value>: sealed::Mode {}

pub(crate) struct Inline<'a, K: Key, V: Value> {
    store: &'a FasterKvCore<K, V>,
    slot: usize,
    hash: u64,
    marked: bool,
}

impl<K: Key, V: Value> sealed::Mode for Inline<'_, K, V> {
    fn owner(&mut self) -> Owner<'_> {
        Owner::Inline(&mut self.marked)
    }
}
impl<'a, K: Key, V: Value> ReservationMode<'a, K, V> for Inline<'a, K, V> {}

impl<K: Key, V: Value> Drop for Inline<'_, K, V> {
    fn drop(&mut self) {
        if self.marked {
            let _epoch = self.store.epoch.ensure_slot_protected(self.slot);
            self.store
                .locks()
                .expect("live old-side lock")
                .unlock_old(self.hash);
        }
    }
}

pub(crate) struct Parked<K, V> {
    id: Option<u64>,
    abandoned: Abandoned,
    types: PhantomData<(K, V)>,
}

impl<K, V> sealed::Mode for Parked<K, V> {
    fn owner(&mut self) -> Owner<'_> {
        Owner::Parked(&mut self.id)
    }
}
impl<'a, K: Key, V: Value> ReservationMode<'a, K, V> for Parked<K, V> {}

impl<K, V> Drop for Parked<K, V> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            self.abandoned.borrow_mut().push(id);
        }
    }
}

struct HotReservationCore {
    hash: u64,
    previous: u64,
    serial: u64,
    options: RmwOptions,
    begin: Address,
    head: Address,
    #[cfg(feature = "stats")]
    started: Option<std::time::Instant>,
    #[cfg(feature = "stats")]
    invalidations: u32,
}

#[must_use]
pub(crate) struct HotRmwReservation<S> {
    state: S,
    core: HotReservationCore,
}

#[must_use]
pub(crate) enum PublishOutcome<S> {
    Done(Status),
    NeedCold(HotRmwReservation<S>),
}

pub(crate) type RoutedRmwProbe<'a, K, V> = PublishOutcome<Inline<'a, K, V>>;

/// A stable entry across the cold lookup and a deferred publication attempt.
struct PendingPromotion {
    hash: u64,
    retry: Option<Box<dyn FnOnce()>>,
}

impl<K: Key, V: Value> PendingOp<K, V> for PendingPromotion {
    fn hash(&self) -> u64 {
        self.hash
    }
    fn resume(
        &mut self,
        _: &FasterKvCore<K, V>,
        _: PendingRun<'_>,
        _: Option<DiskRecord>,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        unreachable!("promotion does not issue hot reads")
    }
    fn retry(
        &mut self,
        _: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        self.retry.take().expect("scheduled promotion")();
        Step::Park {
            marked: run.mode.holds_old,
        }
    }
}

impl<'a, K: Key, V: Value> Session<'a, K, V> {
    pub(crate) fn begin_routed_rmw<C, F>(
        &mut self,
        ctx: &mut C,
        serial: u64,
        options: RmwOptions,
        on_suspend: F,
    ) -> RoutedRmwProbe<'a, K, V>
    where
        C: RmwContext<K, V> + Clone + 'static,
        F: FnOnce(HotRmwReservation<Parked<K, V>>, C, Option<ColdSource<V>>) + 'static,
    {
        ctx.clear_write_status();
        let _epoch = self.epoch_scope();
        if !self.plain {
            self.heavy_enter();
            self.assist_compaction();
        }
        let hash = ctx.key_hash();
        let reservation = HotRmwReservation {
            state: Inline {
                store: self.store,
                slot: self.slot_index(),
                hash,
                marked: false,
            },
            core: HotReservationCore {
                hash,
                previous: std::mem::replace(&mut self.serial, serial),
                serial,
                options,
                begin: self.store.hlog.begin.load(),
                head: Address::INVALID,
                #[cfg(feature = "stats")]
                started: self.store.stats.enabled().then(std::time::Instant::now),
                #[cfg(feature = "stats")]
                invalidations: 0,
            },
        };
        reservation.probe(self, ctx, &mut None, on_suspend)
    }
}

impl<S: sealed::Mode> HotRmwReservation<S> {
    pub(crate) fn serial(&self) -> u64 {
        self.core.serial
    }

    fn mode<K: Key, V: Value>(&mut self, hot: &Session<'_, K, V>) -> OpMode {
        match self.state.owner() {
            Owner::Inline(marked) => OpMode {
                holds_old: *marked,
                ..hot.mode()
            },
            Owner::Parked(id) => {
                hot.entry_mode(hot.pending.get(id.unwrap()).expect("live reservation"))
            }
        }
    }

    fn marked<'s, K: Key, V: Value>(
        &'s mut self,
        pending: &'s mut crate::common::notify::PendingEntries<Entry<K, V>>,
    ) -> &'s mut bool {
        match self.state.owner() {
            Owner::Inline(marked) => marked,
            Owner::Parked(id) => {
                &mut pending
                    .get_mut(id.unwrap())
                    .expect("live reservation")
                    .marked
            }
        }
    }

    #[cfg(feature = "stats")]
    fn transfer_stats<K: Key, V: Value>(&mut self, hot: &mut Session<'_, K, V>) {
        if let Owner::Parked(id) = self.state.owner()
            && let Some(super::EntryStats::Local { invalidations, .. }) = &mut hot
                .pending
                .get_mut(id.unwrap())
                .expect("live reservation")
                .tracked
        {
            *invalidations =
                invalidations.saturating_add(std::mem::take(&mut self.core.invalidations));
        }
    }

    fn finish<K: Key, V: Value>(mut self, hot: &mut Session<'_, K, V>) {
        #[cfg(feature = "stats")]
        self.transfer_stats(hot);
        if let Owner::Parked(id) = self.state.owner() {
            let id = id.take().unwrap();
            let entry = hot.pending.remove(id).expect("live reservation");
            hot.advance(id, entry, Step::Done);
        }
        #[cfg(feature = "stats")]
        if let Some(started) = self.core.started {
            hot.store
                .stats
                .record_sync(crate::stats::StatsOpKind::Rmw, 0, self.core.invalidations);
            hot.store
                .stats
                .latency
                .record_us(started.elapsed().as_micros().min(u64::MAX as u128) as u64);
        }
    }

    /// Transfer the old-side lock and operation accounting exactly once.
    pub(crate) fn into_parked<'a, K: Key, V: Value>(
        mut self,
        hot: &mut Session<'a, K, V>,
    ) -> HotRmwReservation<Parked<K, V>>
    where
        S: ReservationMode<'a, K, V>,
    {
        #[cfg(feature = "stats")]
        self.transfer_stats(hot);
        let id = match self.state.owner() {
            Owner::Parked(id) => id.take().unwrap(),
            Owner::Inline(marked) => {
                let id = hot.reserve_pending_id();
                #[cfg(feature = "stats")]
                let tracked = self.core.started.take().map(|started| {
                    let kind = crate::stats::StatsOpKind::Rmw;
                    hot.store.stats.record_pending_start(kind);
                    super::EntryStats::Local {
                        kind,
                        iops: 0,
                        invalidations: std::mem::take(&mut self.core.invalidations),
                        started,
                    }
                });
                hot.pending.insert(
                    id,
                    Entry {
                        op: Box::new(PendingPromotion {
                            hash: self.core.hash,
                            retry: None,
                        }),
                        version: hot.version,
                        marked: *marked,
                        awaiting_io: false,
                        parked: true,
                        #[cfg(feature = "stats")]
                        tracked,
                    },
                );
                *marked = false;
                id
            }
        };
        HotRmwReservation {
            state: Parked {
                id: Some(id),
                abandoned: hot.reservations.abandoned.get_or_insert_default().clone(),
                types: PhantomData,
            },
            core: self.core,
        }
    }

    fn shift<K: Key, V: Value>(&mut self, hot: &mut Session<'_, K, V>) {
        // A marked request must finish as v. Only unmarked requests can shift.
        debug_assert!(!self.mode(hot).holds_old);
        hot.shift_preserving_newer_serial(self.core.previous, self.core.serial);
        if let Owner::Parked(id) = self.state.owner() {
            hot.pending
                .get_mut(id.unwrap())
                .expect("live reservation")
                .version = hot.version;
        }
    }

    fn probe<'a, K: Key, V: Value, C, F>(
        mut self,
        hot: &mut Session<'a, K, V>,
        ctx: &mut C,
        cold: &mut Option<ColdSource<V>>,
        on_suspend: F,
    ) -> PublishOutcome<S>
    where
        S: ReservationMode<'a, K, V>,
        C: RmwContext<K, V> + Clone + 'static,
        F: FnOnce(HotRmwReservation<Parked<K, V>>, C, Option<ColdSource<V>>) + 'static,
    {
        loop {
            let begin = hot.store.hlog.begin.load();
            if self.core.begin != begin {
                self.core.begin = begin;
                *cold = None;
            }
            let mode = self.mode(hot);
            let outcome = if self.core.options.create_if_not_exists {
                self.attempt::<true, _, _, _>(hot, ctx, mode)
            } else {
                self.attempt::<false, _, _, _>(hot, ctx, mode)
            };
            if !outcome.pin_disk(hot.store, hot.disk_pin, mode, ctx) {
                continue;
            }
            match outcome {
                Outcome::Done(status) => {
                    self.finish(hot);
                    return PublishOutcome::Done(status);
                }
                Outcome::ColdMiss { head, marked } => {
                    *self.marked(&mut hot.pending) |= marked;
                    self.core.head = head;
                    return PublishOutcome::NeedCold(self);
                }
                Outcome::Shift => self.shift(hot),
                Outcome::Disk { marked, .. } | Outcome::RetryLater { marked } => {
                    *self.marked(&mut hot.pending) |= marked;
                    let pending = ctx.clone();
                    let mut reservation = self.into_parked(hot);
                    let id = reservation.state.id.take().unwrap();
                    let observed = outcome.observed_address();
                    let saved = cold.take();
                    let create = reservation.core.options.create_if_not_exists;
                    let on_miss = move |ctx: &mut C, head| {
                        reservation.state.id = Some(id);
                        reservation.core.head = head;
                        on_suspend(reservation, ctx.clone(), saved);
                    };
                    let mut entry = hot.pending.remove(id).expect("live reservation");
                    entry.op = if create {
                        Box::new(PendingRmw::<_, true, true, _> {
                            ctx: pending,
                            observed,
                            on_miss: Some(on_miss),
                        })
                    } else {
                        Box::new(PendingRmw::<_, false, true, _> {
                            ctx: pending,
                            observed,
                            on_miss: Some(on_miss),
                        })
                    };
                    hot.advance(id, entry, Step::from_pending::<K, V>(outcome));
                    return PublishOutcome::Done(Status::Pending);
                }
            }
        }
    }

    fn attempt<const CREATE: bool, K: Key, V: Value, C: RmwContext<K, V>>(
        &mut self,
        hot: &mut Session<'_, K, V>,
        ctx: &mut C,
        mode: OpMode,
    ) -> Outcome {
        if !mode.holds_old {
            return hot.store.internal_rmw::<CREATE, true, C>(
                hot.slot(),
                ctx,
                mode,
                #[cfg(feature = "stats")]
                &mut self.core.invalidations,
            );
        }
        #[cfg(feature = "stats")]
        let mut invalidations = 0;
        let outcome = hot.store.internal_rmw_pending::<CREATE, true, C>(
            hot.slot.as_ref().expect("live session"),
            ctx,
            mode,
            self.marked(&mut hot.pending),
            #[cfg(feature = "stats")]
            &mut invalidations,
        );
        #[cfg(feature = "stats")]
        {
            self.core.invalidations = self.core.invalidations.saturating_add(invalidations);
        }
        outcome
    }

    fn defer<'a, K: Key, V: Value, C, F>(
        self,
        hot: &mut Session<'a, K, V>,
        ctx: &C,
        cold: ColdSource<V>,
        on_suspend: F,
    ) -> PublishOutcome<S>
    where
        S: ReservationMode<'a, K, V>,
        C: RmwContext<K, V> + Clone + 'static,
        F: FnOnce(HotRmwReservation<Parked<K, V>>, C, Option<ColdSource<V>>) + 'static,
    {
        let ctx = ctx.clone();
        let parked = self.into_parked(hot);
        let id = parked.state.id.unwrap();
        let entry = hot.pending.get_mut(id).expect("live reservation");
        entry.op = Box::new(PendingPromotion {
            hash: parked.core.hash,
            retry: Some(Box::new(move || on_suspend(parked, ctx, Some(cold)))),
        });
        entry.parked = false;
        hot.retry.push(id);
        PublishOutcome::Done(Status::Pending)
    }

    /// Re-probe a competing hot writer internally. Only a change to the log
    /// begin address can invalidate a previously read cold value.
    pub(crate) fn publish<'a, K: Key, V: Value, C, F>(
        self,
        hot: &mut Session<'a, K, V>,
        hot_cut: &RwLock<()>,
        ctx: &mut C,
        source: ColdSource<V>,
        on_suspend: F,
    ) -> PublishOutcome<S>
    where
        S: ReservationMode<'a, K, V>,
        C: RmwContext<K, V> + Clone + 'static,
        F: FnOnce(HotRmwReservation<Parked<K, V>>, C, Option<ColdSource<V>>) + Clone + 'static,
    {
        // Retire a dropped parked handle even when a user initializer unwinds
        // before the next refresh. The handle is dropped before this guard.
        struct Reap<'s, 'a, K: Key, V: Value>(&'s mut Session<'a, K, V>);
        impl<K: Key, V: Value> Drop for Reap<'_, '_, K, V> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let _epoch = self
                        .0
                        .store
                        .epoch
                        .ensure_slot_protected(self.0.slot_index());
                    self.0.reap_reservations();
                }
            }
        }
        let guard = Reap(hot);
        let hot = &mut *guard.0;
        let mut reservation = self;
        let mut cold = match source {
            ColdSource::None if !reservation.core.options.create_if_not_exists => {
                let _epoch = hot.store.epoch.ensure_slot_protected(hot.slot_index());
                reservation.finish(hot);
                return PublishOutcome::Done(Status::NotFound);
            }
            ColdSource::Failed(status) => {
                let _epoch = hot.store.epoch.ensure_slot_protected(hot.slot_index());
                reservation.finish(hot);
                return PublishOutcome::Done(status);
            }
            source => Some(source),
        };
        loop {
            if hot.growing() {
                return reservation.defer(hot, ctx, cold.unwrap(), on_suspend);
            }
            let outcome = {
                let _cut = hot_cut.read().unwrap_or_else(PoisonError::into_inner);
                let _epoch = hot.epoch_scope();
                let mode = reservation.mode(hot);
                if hot.store.hlog.begin.load() != reservation.core.begin {
                    Promotion::HeadChanged
                } else {
                    let value = match cold.as_mut().unwrap() {
                        ColdSource::Value(buf) => Some(buf.as_ptr()),
                        ColdSource::None => None,
                        ColdSource::Failed(_) => unreachable!(),
                    };
                    // SAFETY: The aligned, owned copy stays live through publication.
                    unsafe {
                        hot.store.try_promote_rmw(
                            hot.slot(),
                            ctx,
                            mode,
                            reservation.core.head,
                            value,
                            #[cfg(feature = "stats")]
                            &mut reservation.core.invalidations,
                        )
                    }
                }
            };
            match outcome {
                Promotion::HeadChanged | Promotion::Shift => {
                    let _epoch = hot.epoch_scope();
                    if matches!(outcome, Promotion::Shift) {
                        reservation.shift(hot);
                    }
                    match reservation.probe(hot, ctx, &mut cold, on_suspend.clone()) {
                        PublishOutcome::NeedCold(next) if cold.is_some() => reservation = next,
                        result => return result,
                    }
                }
                Promotion::Done(status, lsn) => {
                    {
                        let _epoch = hot.store.epoch.ensure_slot_protected(hot.slot_index());
                        reservation.finish(hot);
                    }
                    return PublishOutcome::Done(
                        hot.store
                            .wait_wal_lsn_parked(lsn)
                            .map_or_else(|err| err, |()| status),
                    );
                }
                Promotion::RetryLater => {
                    return reservation.defer(hot, ctx, cold.unwrap(), on_suspend);
                }
            }
        }
    }
}
