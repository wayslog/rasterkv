//! Session execution context (FASTER `ExecutionContext`, `HandleSpecialPhases`).
//!
//! A session protects the epoch for its whole life and advances it with
//! `refresh`, which also walks the session through any checkpoint phases.
//! In REST, operations touch only session-owned fields. Operations that need
//! a record from the device, or must wait for the checkpoint state machine,
//! copy their context, return `Pending`, and finish in `complete_pending`.

pub(crate) mod admit;
mod batch;
pub(crate) use batch::BatchRoute;
pub(crate) mod pending;
mod reservation;
pub(crate) use reservation::{
    ColdSource, ColdValueRead, HotRmwReservation, Parked, PublishOutcome, ReservationMode,
    RoutedRmwProbe,
};
mod state_machine;
#[cfg(test)]
mod tests;
pub(crate) mod tier_ext;

pub use admit::PausedSession;

use self::pending::{PendingDelete, PendingRead, PendingRmw, PendingUpsert};
use super::FasterKvCore;
use super::compact::{CopyBatch, CopyRequest, PendingCopy};
use super::cpr_gate::OpMode;
use super::ops::Outcome;
use super::state::Phase;
use crate::codec::SessionRecord;
use crate::common::epoch::SlotId;
use crate::common::notify::PendingEntries;
use crate::common::notify::{__sealed::PendingDriver, PendingNotifier};
use crate::common::reclaim::DiskPin;
use crate::store::scan::{LogScanner, ScanPage};
use crate::types::guid::Guid;
use crate::types::kv::{
    DeleteContext, Key, KeyContext, ReadContext, RmwContext, UpsertContext, Value,
};
use crate::types::options::{DeleteOptions, ReadOptions, RmwOptions};
use crate::types::record::AlignedWords;
use crate::types::status::Status;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::Waker;
use std::time::Duration;
#[cfg(feature = "stats")]
use std::time::Instant;

pub(super) type Response = (u64, Option<pending::DiskRecord>);

pub(super) struct PendingIoGuard(pub(super) Arc<AtomicUsize>);

impl Drop for PendingIoGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Releases an acquired old-side checkpoint lock if constructing or inserting
/// a pending entry unwinds (e.g. a panicking `ctx.clone()`).
pub(super) struct MarkedLockGuard<'a, K: Key, V: Value> {
    store: &'a FasterKvCore<K, V>,
    hash: u64,
    pub(super) armed: bool,
}

impl<'a, K: Key, V: Value> MarkedLockGuard<'a, K, V> {
    #[inline]
    pub(super) fn new(store: &'a FasterKvCore<K, V>, hash: u64, outcome: &Outcome) -> Self {
        let armed = matches!(
            outcome,
            Outcome::Disk { marked: true, .. } | Outcome::RetryLater { marked: true }
        );
        Self { store, hash, armed }
    }

    #[inline]
    pub(super) fn disarm(self) {
        std::mem::forget(self);
    }
}

impl<K: Key, V: Value> Drop for MarkedLockGuard<'_, K, V> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        if self.armed
            && let Some(locks) = self.store.locks()
        {
            locks.unlock_old(self.hash);
        }
    }
}

#[cfg(feature = "stats")]
pub(crate) enum EntryStats {
    Local {
        kind: crate::stats::StatsOpKind,
        iops: u32,
        invalidations: u32,
        started: Instant,
    },
    External(std::rc::Rc<crate::stats::ColdOpTracker>),
}

pub(super) struct Entry<K, V> {
    pub(super) op: Box<dyn pending::PendingOp<K, V>>,
    /// Checkpoint version the request was issued in.
    pub(super) version: u32,
    /// Holds the old-side checkpoint lock for its key.
    pub(super) marked: bool,
    /// True while a device `read_async` callback is currently outstanding for this entry.
    pub(super) awaiting_io: bool,
    /// A continuation outside this queue currently owns the hot reservation.
    parked: bool,
    #[cfg(feature = "stats")]
    pub(super) tracked: Option<EntryStats>,
}

pub struct Session<'a, K: Key, V: Value> {
    pub(super) store: &'a FasterKvCore<K, V>,
    pub(super) slot: Option<SlotId>,
    pub(super) guid: Guid,
    pub(super) serial: u64,
    pub(super) phase: Phase,
    /// In REST and the store has no read cache: operations take the fully
    /// specialized fast path.
    pub(super) plain: bool,
    pub(super) version: u32,
    /// Serial at the switch to version v+1; persisted by the checkpoint.
    pub(super) checkpoint_serial: u64,
    pub(super) next_id: u64,
    read_pattern: super::cold_blocks::ReadPattern,
    pub(super) pending: PendingEntries<Entry<K, V>>,
    reservations: reservation::ReservationReaper<K, V>,
    batches: Vec<batch::PendingBatch<'a, K, V>>,
    pub(super) responses: Arc<Mutex<Vec<Response>>>,
    pub(super) ready_response: Option<Response>,
    /// Pending operations to re-run after the next refresh.
    pub(super) retry: Vec<u64>,
    /// Requests with smaller ids were issued before the current GC started.
    pub(super) gc_barrier: u64,
    /// Generation of the state-machine run this session is following.
    pub(super) generation: u16,
    /// Optional slow-path pin protecting log segments during pending disk reads.
    pub(super) disk_pin: Option<DiskPin<'a>>,
    /// `(generation, version)` for which `persistence_callback` has already been
    /// invoked by this session, preventing duplicate delivery on re-entry/unwind.
    pub(super) persistence_callback_done_for: Option<(u16, u32)>,
    /// `(generation, version)` for which this session registered in `Phase::Prepare`.
    pub(super) registered_checkpoint: Option<(u16, u32)>,
    /// Generation for which this session already persisted its `SessionRecord`.
    pub(super) session_persisted_generation: Option<u16>,
    /// Cold-path notifier woken by async device I/O callbacks.
    pub(super) notifier: Arc<PendingNotifier>,
}

impl<'a, K: Key, V: Value> Session<'a, K, V> {
    pub fn guid(&self) -> Guid {
        self.guid
    }

    /// Serial number of the last operation issued by this session.
    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// Number of operations still waiting in `complete_pending`.
    pub fn pending_count(&self) -> usize {
        self.pending.len() + self.batches.len()
            - self
                .batches
                .iter()
                .map(batch::PendingBatch::hot_reads)
                .sum::<usize>()
    }

    #[inline(always)]
    pub(crate) fn mode(&self) -> OpMode {
        OpMode {
            phase: self.phase,
            plain: self.plain,
            version: self.version,
            holds_old: false,
        }
    }

    #[inline]
    pub fn read<C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: ReadContext<K, V> + Clone + 'static,
    {
        self.read_configured::<false, false, false, C, _>(ctx, serial, None, C::on_complete)
    }

    pub fn read_with_options<C>(&mut self, ctx: &mut C, serial: u64, options: ReadOptions) -> Status
    where
        C: ReadContext<K, V> + Clone + 'static,
    {
        if options.abort_if_tombstone {
            self.read_configured::<true, false, false, C, _>(ctx, serial, None, C::on_complete)
        } else {
            self.read_configured::<false, false, false, C, _>(ctx, serial, None, C::on_complete)
        }
    }

    #[inline]
    pub(crate) fn read_configured<
        const ABORT: bool,
        const CHECK_TRUNCATIONS: bool,
        const CHECK_OCCUPIED: bool,
        C,
        F,
    >(
        &mut self,
        ctx: &mut C,
        serial: u64,
        prefetched_hash: Option<u64>,
        complete: F,
    ) -> Status
    where
        C: ReadContext<K, V> + Clone + 'static,
        F: FnMut(&mut C, Status) + 'static,
    {
        ctx.clear_read_result();
        #[cfg(feature = "stats")]
        let collect = self.store.stats.enabled();
        #[cfg(feature = "stats")]
        let op_start = collect.then(Instant::now);
        if self.phase != Phase::Rest {
            self.heavy_enter();
        }
        // The checkpoint persists the serial of the last version-v operation.
        // If this operation shifts to v+1, the previous serial is restored
        // while the session switches versions.
        let previous = std::mem::replace(&mut self.serial, serial);
        let mut complete = complete;
        // KeyContext keeps the hash stable through retries and pending clones.
        let hash = prefetched_hash.unwrap_or_else(|| ctx.key_hash());
        loop {
            let truncations = if CHECK_TRUNCATIONS {
                self.store.truncations.load(Ordering::Acquire)
            } else {
                0
            };
            match self
                .store
                .internal_read::<ABORT, CHECK_OCCUPIED, C>(hash, ctx, self.mode())
            {
                Outcome::Done(Status::NotFound)
                    if CHECK_TRUNCATIONS
                        && self.store.truncations.load(Ordering::Acquire) != truncations =>
                {
                    continue;
                }
                Outcome::Done(status) => {
                    #[cfg(feature = "stats")]
                    if collect {
                        self.store
                            .stats
                            .record_sync(crate::stats::StatsOpKind::Read, 0, 0);
                        if let Some(start) = op_start {
                            self.store
                                .stats
                                .latency
                                .record_us(start.elapsed().as_micros().min(u64::MAX as u128) as u64);
                        }
                    }
                    return status;
                }
                Outcome::Shift => self.shift(previous, serial),
                outcome => {
                    match self.suspend_read::<ABORT, CHECK_TRUNCATIONS, CHECK_OCCUPIED, C, F>(
                        outcome,
                        ctx,
                        complete,
                        truncations,
                        #[cfg(feature = "stats")]
                        collect,
                    ) {
                        ControlFlow::Break(status) => return status,
                        ControlFlow::Continue(returned) => complete = returned,
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn suspend_read<
        const ABORT: bool,
        const CHECK_TRUNCATIONS: bool,
        const CHECK_OCCUPIED: bool,
        C,
        F,
    >(
        &mut self,
        outcome: Outcome,
        ctx: &C,
        complete: F,
        truncations: u64,
        #[cfg(feature = "stats")] collect: bool,
    ) -> ControlFlow<Status, F>
    where
        C: ReadContext<K, V> + Clone + 'static,
        F: FnMut(&mut C, Status) + 'static,
    {
        if !outcome.pin_disk(self.store, self.disk_pin, self.mode(), ctx) {
            return ControlFlow::Continue(complete);
        }
        let observed = outcome.observed_address();
        let truncations = if CHECK_TRUNCATIONS {
            truncations
        } else {
            self.store.truncations.load(Ordering::Acquire)
        };
        let lock_guard = MarkedLockGuard::new(self.store, ctx.key_hash(), &outcome);
        let op = PendingRead::<C, F, ABORT, CHECK_OCCUPIED> {
            ctx: ctx.clone(),
            complete,
            observed,
            cold_begin: None,
            truncations,
        };
        ControlFlow::Break(self.suspend_tracked(
            outcome,
            op,
            lock_guard,
            #[cfg(feature = "stats")]
            collect.then_some((crate::stats::StatsOpKind::Read, 0)),
        ))
    }

    #[inline]
    pub fn upsert<C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: UpsertContext<K, V> + Clone + 'static,
    {
        ctx.clear_write_status();
        #[cfg(feature = "stats")]
        let collect = self.store.stats.enabled();
        #[cfg(feature = "stats")]
        let op_start = collect.then(Instant::now);
        #[cfg(feature = "stats")]
        let mut invalidations = 0u32;
        if !self.plain {
            self.heavy_enter();
            self.assist_compaction();
        }
        // The checkpoint persists the serial of the last version-v operation.
        // If this operation shifts to v+1, the previous serial is restored
        // while the session switches versions.
        let previous = std::mem::replace(&mut self.serial, serial);
        loop {
            match self.store.internal_upsert(
                self.slot(),
                ctx,
                self.mode(),
                #[cfg(feature = "stats")]
                &mut invalidations,
            ) {
                Outcome::Done(status) => {
                    #[cfg(feature = "stats")]
                    if collect {
                        self.store.stats.record_sync(
                            crate::stats::StatsOpKind::Upsert,
                            0,
                            invalidations,
                        );
                        if let Some(start) = op_start {
                            self.store
                                .stats
                                .latency
                                .record_us(start.elapsed().as_micros().min(u64::MAX as u128) as u64);
                        }
                    }
                    return status;
                }
                Outcome::Shift => self.shift(previous, serial),
                outcome => {
                    let lock_guard = MarkedLockGuard::new(self.store, ctx.key_hash(), &outcome);
                    let op = PendingUpsert { ctx: ctx.clone() };
                    return self.suspend_tracked(
                        outcome,
                        op,
                        lock_guard,
                        #[cfg(feature = "stats")]
                        collect.then_some((crate::stats::StatsOpKind::Upsert, invalidations)),
                    );
                }
            }
        }
    }

    #[inline(always)]
    pub fn rmw<C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        self.rmw_configured::<true, C>(ctx, serial)
    }

    pub fn rmw_with_options<C>(&mut self, ctx: &mut C, serial: u64, options: RmwOptions) -> Status
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        if options.create_if_not_exists {
            self.rmw_configured::<true, C>(ctx, serial)
        } else {
            self.rmw_configured::<false, C>(ctx, serial)
        }
    }

    #[inline(always)]
    fn rmw_configured<const CREATE: bool, C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        ctx.clear_write_status();
        #[cfg(feature = "stats")]
        let collect = self.store.stats.enabled();
        #[cfg(feature = "stats")]
        let op_start = collect.then(Instant::now);
        #[cfg(feature = "stats")]
        let mut invalidations = 0u32;
        if !self.plain {
            self.heavy_enter();
            self.assist_compaction();
        }
        // The checkpoint persists the serial of the last version-v operation.
        // If this operation shifts to v+1, the previous serial is restored
        // while the session switches versions.
        let previous = std::mem::replace(&mut self.serial, serial);
        loop {
            match self.store.internal_rmw::<CREATE, false, C>(
                self.slot(),
                ctx,
                self.mode(),
                #[cfg(feature = "stats")]
                &mut invalidations,
            ) {
                Outcome::Done(status) => {
                    #[cfg(feature = "stats")]
                    if collect {
                        self.store.stats.record_sync(
                            crate::stats::StatsOpKind::Rmw,
                            0,
                            invalidations,
                        );
                        if let Some(start) = op_start {
                            self.store
                                .stats
                                .latency
                                .record_us(start.elapsed().as_micros().min(u64::MAX as u128) as u64);
                        }
                    }
                    return status;
                }
                Outcome::Shift => self.shift(previous, serial),
                outcome => match self.suspend_rmw::<CREATE, C>(
                    outcome,
                    ctx,
                    #[cfg(feature = "stats")]
                    collect,
                    #[cfg(feature = "stats")]
                    invalidations,
                ) {
                    ControlFlow::Break(status) => return status,
                    ControlFlow::Continue(()) => continue,
                },
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn suspend_rmw<const CREATE: bool, C>(
        &mut self,
        outcome: Outcome,
        ctx: &C,
        #[cfg(feature = "stats")] collect: bool,
        #[cfg(feature = "stats")] invalidations: u32,
    ) -> ControlFlow<Status>
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        if !outcome.pin_disk(self.store, self.disk_pin, self.mode(), ctx) {
            return ControlFlow::Continue(());
        }
        let observed = outcome.observed_address();
        let lock_guard = MarkedLockGuard::new(self.store, ctx.key_hash(), &outcome);
        let op = PendingRmw::<C, CREATE, false> {
            ctx: ctx.clone(),
            on_miss: None,
            observed,
        };
        ControlFlow::Break(self.suspend_tracked(
            outcome,
            op,
            lock_guard,
            #[cfg(feature = "stats")]
            collect.then_some((crate::stats::StatsOpKind::Rmw, invalidations)),
        ))
    }

    #[inline]
    pub fn delete<C>(&mut self, ctx: &C, serial: u64) -> Status
    where
        C: DeleteContext<K> + Clone + 'static,
    {
        self.delete_configured::<false, C>(ctx, serial)
    }

    pub fn delete_with_options<C>(&mut self, ctx: &C, serial: u64, options: DeleteOptions) -> Status
    where
        C: DeleteContext<K> + Clone + 'static,
    {
        if options.force_tombstone {
            self.delete_configured::<true, C>(ctx, serial)
        } else {
            self.delete_configured::<false, C>(ctx, serial)
        }
    }

    #[inline]
    fn delete_configured<const FORCE: bool, C>(&mut self, ctx: &C, serial: u64) -> Status
    where
        C: DeleteContext<K> + Clone + 'static,
    {
        ctx.clear_write_status();
        #[cfg(feature = "stats")]
        let collect = self.store.stats.enabled();
        #[cfg(feature = "stats")]
        let op_start = collect.then(Instant::now);
        #[cfg(feature = "stats")]
        let mut invalidations = 0u32;
        if self.phase != Phase::Rest {
            self.heavy_enter();
        }
        // The checkpoint persists the serial of the last version-v operation.
        // If this operation shifts to v+1, the previous serial is restored
        // while the session switches versions.
        let previous = std::mem::replace(&mut self.serial, serial);
        loop {
            match self.store.internal_delete::<FORCE, C>(
                self.slot(),
                ctx,
                self.mode(),
                #[cfg(feature = "stats")]
                &mut invalidations,
            ) {
                Outcome::Done(status) => {
                    #[cfg(feature = "stats")]
                    if collect {
                        self.store.stats.record_sync(
                            crate::stats::StatsOpKind::Delete,
                            0,
                            invalidations,
                        );
                        if let Some(start) = op_start {
                            self.store
                                .stats
                                .latency
                                .record_us(start.elapsed().as_micros().min(u64::MAX as u128) as u64);
                        }
                    }
                    return status;
                }
                Outcome::Shift => self.shift(previous, serial),
                outcome => {
                    let lock_guard = MarkedLockGuard::new(self.store, ctx.key_hash(), &outcome);
                    let op = PendingDelete::<C, FORCE> { ctx: ctx.clone() };
                    return self.suspend_tracked(
                        outcome,
                        op,
                        lock_guard,
                        #[cfg(feature = "stats")]
                        collect.then_some((crate::stats::StatsOpKind::Delete, invalidations)),
                    );
                }
            }
        }
    }

    pub(crate) fn store(&self) -> &'a FasterKvCore<K, V> {
        self.store
    }

    pub(crate) fn copy_scan_page(
        &self,
        scanner: &mut LogScanner<'_, K, V>,
    ) -> Result<Option<ScanPage<K, V>>, Status> {
        scanner.next_page_with_slot(self.store, self.slot())
    }

    /// Copies a record to the tail if it is still the newest version of its
    /// key; used by compaction. Returns Ok (copied), Aborted or Pending.
    pub(super) fn copy_record(
        &mut self,
        request: CopyRequest<'_, K, V>,
        batch: &std::rc::Rc<CopyBatch>,
    ) -> Status {
        #[cfg(feature = "stats")]
        let collect = self.store.stats.enabled();
        #[cfg(feature = "stats")]
        let mut invalidations = 0u32;
        if self.phase != Phase::Rest {
            self.heavy_enter();
        }
        loop {
            #[cfg(feature = "stats")]
            let outcome = self.store.conditional_insert_tracked(
                self.slot(),
                &request,
                self.mode(),
                &mut invalidations,
            );
            #[cfg(not(feature = "stats"))]
            let outcome = self
                .store
                .conditional_insert(self.slot(), &request, self.mode());
            match outcome {
                Outcome::Done(status) => {
                    #[cfg(feature = "stats")]
                    if collect {
                        self.store.stats.record_sync(
                            crate::stats::StatsOpKind::ConditionalInsert,
                            0,
                            invalidations,
                        );
                        if status == Status::Ok {
                            self.store.stats.record_ci_copied();
                        }
                    }
                    return status;
                }
                Outcome::Shift => self.shift(self.serial, self.serial),
                outcome => {
                    let lock_guard =
                        MarkedLockGuard::new(self.store, KeyContext::key_hash(&request), &outcome);
                    let observed = outcome.observed_address();
                    let op = PendingCopy {
                        words: AlignedWords::from_words(request.words),
                        types: std::marker::PhantomData,
                        batch: batch.clone(),
                        search_min: request.search_min,
                        observed,
                        #[cfg(feature = "stats")]
                        track_stats: collect,
                    };
                    batch.pending.set(batch.pending.get() + 1);
                    return self.suspend_tracked(
                        outcome,
                        op,
                        lock_guard,
                        #[cfg(feature = "stats")]
                        collect.then_some((
                            crate::stats::StatsOpKind::ConditionalInsert,
                            invalidations,
                        )),
                    );
                }
            }
        }
    }
}

impl<K: Key, V: Value> Drop for Session<'_, K, V> {
    fn drop(&mut self) {
        struct ReleaseGuard<'s, 'a, K: Key, V: Value>(&'s mut Session<'a, K, V>);
        impl<K: Key, V: Value> Drop for ReleaseGuard<'_, '_, K, V> {
            fn drop(&mut self) {
                let store = self.0.store;
                if let Some(slot) = self.0.slot.take() {
                    struct SlotReleaseGuard<'a>(
                        &'a crate::common::epoch::LightEpoch,
                        Option<SlotId>,
                    );
                    impl Drop for SlotReleaseGuard<'_> {
                        fn drop(&mut self) {
                            if let Some(slot) = self.1.take() {
                                self.0.release(slot);
                            }
                        }
                    }
                    let slot_guard = SlotReleaseGuard(&store.epoch, Some(slot));
                    let slot_ref = slot_guard.1.as_ref().expect("held slot");

                    // Abandon any remaining pending entries and unlock any old-side
                    // checkpoint locks under epoch protection before demoting the slot.
                    let mut abandoned_old = false;
                    if !self.0.pending.is_empty() || !self.0.batches.is_empty() {
                        let _prot = store.epoch.scoped_protection(slot_ref);
                        abandoned_old = self.0.batches.iter().any(batch::PendingBatch::marked);
                        self.0.batches.clear();
                        let locks = store.locks();
                        for (_, entry) in self.0.pending.drain() {
                            if entry.marked
                                && let Some(locks) = locks
                            {
                                abandoned_old = true;
                                locks.unlock_old(entry.op.hash());
                            }
                        }
                        self.0.retry.clear();
                    }

                    // If this session already registered in `Phase::Prepare` for the
                    // active checkpoint but unwound before `WaitFlush`, persist its
                    // session record so recovery never misses a registered GUID.
                    let state = store.state.load();
                    if let Some((generation, version)) = self.0.registered_checkpoint
                        && state.generation == generation
                        && matches!(
                            state.phase,
                            Phase::Prepare
                                | Phase::InProgress
                                | Phase::WaitPending
                                | Phase::WaitFlush
                        )
                        && self.0.session_persisted_generation != Some(generation)
                    {
                        if abandoned_old {
                            store.fail_checkpoint();
                        } else {
                            let serial = if self.0.version == version {
                                self.0.serial
                            } else {
                                self.0.checkpoint_serial
                            };
                            store.persist_session(SessionRecord {
                                guid: self.0.guid,
                                serial,
                                version,
                            });
                        }
                    }

                    // Exclude this dying session from phase barriers immediately,
                    // keeping the slot as an unprotected helper to advance barriers.
                    store.epoch.demote_to_helper(slot_ref);
                    store
                        .active_guids
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .remove(&self.0.guid);
                    if store.state.load().phase != Phase::Rest {
                        store.advance_abandoned_barriers(slot_ref);
                    }
                    drop(slot_guard);
                    store.notify_admission_waiters();
                } else {
                    store
                        .active_guids
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .remove(&self.0.guid);
                    store.notify_admission_waiters();
                }
            }
        }
        let guard = ReleaseGuard(self);
        // Like StopSession: finish outstanding work and any checkpoint first.
        // Skip user continuations/callbacks when already unwinding so a panicking
        // callback cannot trigger a second panic (`SIGABRT`) or wedge `Drop`.
        if !std::thread::panicking() {
            guard.0.reservations.closing = true;
            guard.0.complete_pending(true);
        }
    }
}

impl<K: Key, V: Value> PendingDriver for Session<'_, K, V> {
    fn register_waker(&self, waker: &Waker) {
        self.notifier.register_waker(waker);
    }

    fn clear_waker(&self) {
        self.notifier.clear_waker();
    }

    fn notifier_seq(&self) -> u64 {
        self.notifier.seq()
    }

    fn wait_notifier(&self, seen_seq: u64, timeout: Option<Duration>) {
        self.notifier.wait_timeout(seen_seq, timeout);
    }

    fn step_nonblocking(&mut self) -> bool {
        self.complete_pending(false)
    }

    fn should_yield_immediately(&self) -> bool {
        self.has_retry() || self.growing()
    }

    fn in_phase_barrier(&self) -> bool {
        self.in_checkpoint()
    }

    fn has_in_flight_disk_io(&self) -> bool {
        Session::has_in_flight_disk_io(self)
    }
}
