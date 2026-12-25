//! Narrow `pub(crate)` session extension hooks used by the `tier` layer
//! (`ColdIndex`, `ColdStore`, `F2Kv`).
#[cfg(feature = "stats")]
use super::EntryStats;
use super::pending::{
    PendingExternal, PendingRead, PendingRoutedHotRmw, Step, unlock_discarded_old_lock,
};
use super::{Entry, MarkedLockGuard, Session};
use crate::common::epoch::{EpochGuard, SlotId};
use crate::common::notify::PendingNotifier;
use crate::common::reclaim::{DiskPin, pin_log};
use crate::store::cpr_gate::OpMode;
use crate::store::ops::Outcome;
use crate::store::state::{Action, Phase};
use crate::types::address::Address;
use crate::types::kv::{Key, ReadContext, RmwContext, UpsertContext, Value};
use crate::types::status::Status;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::Ordering;
#[cfg(feature = "stats")]
use std::time::Instant;

pub(crate) enum IndexHit<R, P = R> {
    Resident(R),
    Packed(P),
}

impl<'a, K: Key, V: Value> Session<'a, K, V> {
    /// Resolve the chain once. A resident record fills the read context and a
    /// packed disk head supplies a copied word for deferred delivery.
    #[inline(always)]
    pub(crate) fn read_index_head<C: ReadContext<K, V>>(
        &mut self,
        ctx: &mut C,
        slot: usize,
        serial: u64,
    ) -> Option<IndexHit<(), u64>> {
        #[cfg(feature = "stats")]
        if self.store.stats.enabled() {
            return None;
        }
        if !self.plain
            || self.phase != Phase::Rest
            || !self.pending.is_empty()
            || self.store.state.load().phase != Phase::Rest
        {
            return None;
        }
        debug_assert!(
            self.is_epoch_protected(),
            "read_index_head requires active epoch protection"
        );
        let store = self.store;
        let hash = ctx.key_hash();
        let address = match store.internal_read::<false, false, C>(hash, ctx, self.mode()) {
            Outcome::Done(Status::Ok) => {
                self.serial = serial;
                return Some(IndexHit::Resident(()));
            }
            Outcome::Disk {
                address,
                observed,
                marked: false,
            } if address == observed => address,
            _ => return None,
        };
        let word = self.packed_word(address, hash, slot)?;
        self.serial = serial;
        Some(IndexHit::Packed(word))
    }

    #[inline(never)]
    fn packed_word(&mut self, address: Address, hash: u64, slot: usize) -> Option<u64> {
        let store = self.store;
        let log = &store.hlog;
        if address.page() >= log.head.load().page() {
            return None;
        }
        let blocks = store.cold_blocks.as_ref()?;
        let value = blocks.index_word(address, hash, slot)?;
        // The epoch covers the lookup. Only a copied data address survives it,
        // so no outstanding I/O or continuation needs the index segment.
        if address < log.begin.load() {
            return None;
        }
        let mut pattern = self.read_pattern;
        // Only a direct device enables the packed index. A successful
        // lookup has already established the device mode.
        let sequential = pattern.observe(log.device_offset(address), true);
        if pattern.needs_prefetch(blocks, log.page_size(), sequential) {
            return None;
        }
        self.read_pattern = pattern;
        Some(value)
    }

    pub(crate) fn bucket_hint(&self) -> crate::index::BucketHint {
        let _guard = self.epoch_scope();
        self.store.index.table().read_hint()
    }

    pub(crate) fn set_disk_pin(&mut self, pin: DiskPin<'a>) {
        self.disk_pin = Some(pin);
    }

    pub(crate) fn set_notifier(&mut self, notifier: Arc<PendingNotifier>) {
        self.notifier = notifier;
    }

    pub(crate) fn has_in_flight_disk_io(&self) -> bool {
        self.pending.values().any(|e| e.awaiting_io)
    }

    pub(crate) fn has_retry(&self) -> bool {
        !self.retry.is_empty() || self.ready_response.is_some()
    }

    pub(crate) fn is_epoch_protected(&self) -> bool {
        self.store.epoch.is_protected(self.slot())
    }

    #[inline(always)]
    pub(crate) fn slot(&self) -> &SlotId {
        self.slot.as_ref().expect("live session")
    }

    #[inline(always)]
    pub(crate) fn slot_index(&self) -> usize {
        self.store.epoch.slot_index(self.slot())
    }

    pub(crate) fn park_epoch(&self) {
        self.store.epoch.unprotect(self.slot());
    }

    #[inline]
    pub(crate) fn epoch_scope(&self) -> EpochGuard<'a> {
        self.store.epoch.scoped_protection(self.slot())
    }

    pub(crate) fn set_serial(&mut self, serial: u64) {
        self.serial = serial;
    }

    pub(crate) fn phase(&self) -> Phase {
        self.phase
    }

    /// A parked tier can stay outside its epoch when there is no work to
    /// drain. Checkpoint participation and user refresh callbacks still run.
    #[inline]
    pub(crate) fn idle_while_parked(&self) -> bool {
        #[cfg(feature = "stats")]
        if self.store.stats.enabled() {
            return false;
        }
        self.pending.is_empty()
            && self.retry.is_empty()
            && self.ready_response.is_none()
            && !self.in_checkpoint()
            && !self.is_epoch_protected()
            && !self.store.epoch.has_deferred_actions()
            && !self.store.hlog.has_pending_flushes()
            && !self.store.has_background_reads()
            && !self.store.has_refresh_callback.load(Ordering::Relaxed)
    }

    pub(crate) fn in_checkpoint(&self) -> bool {
        let global = self.store.state.load();
        self.phase != Phase::Rest || global.phase != Phase::Rest || global.action != Action::None
    }

    /// Compacts `[begin, safe_head)` of this store's log without triggering
    /// single-store GC, then bumps `truncations`, advances `begin`, and
    /// garbage-collects all index chunks + retires emptied overflow buckets.
    ///
    /// Used by `ColdIndexSession::compact_prefix`. Callers must hold an active
    /// (unparked) epoch scope on this session.
    pub(crate) fn compact_prefix_and_gc_index(
        &mut self,
        threads: usize,
    ) -> Result<Address, Status> {
        debug_assert!(
            self.is_epoch_protected(),
            "compact_prefix_and_gc_index requires an active epoch scope"
        );
        let store = self.store;
        let begin = store.hlog.begin.load();
        let until = store.hlog.safe_head().max(begin);
        if until == begin {
            return Ok(begin);
        }
        let result = self.compact(until, false, threads, false)?;
        Ok(store.advance_begin_and_gc_index(result.until))
    }

    /// Reads a chain whose head was resolved by the cold index.
    /// Returns `ControlFlow::Continue(())` if `cold_data` compaction advanced
    /// `begin` before the slow-path pin took effect and the caller must retry
    /// from the cold index.
    pub(crate) fn read_cold<C>(
        &mut self,
        ctx: &mut C,
        entry: Address,
        begin: Address,
        #[cfg(feature = "stats")] tracker: Option<std::rc::Rc<crate::stats::ColdOpTracker>>,
    ) -> ControlFlow<Status>
    where
        C: ReadContext<K, V> + Clone + 'static,
    {
        if entry != Address::INVALID
            && (!self.store.hlog.valid_record_boundary(entry) || entry >= self.store.hlog.tail())
        {
            return ControlFlow::Break(Status::Corruption);
        }
        if self.phase != Phase::Rest {
            self.heavy_enter();
        }
        loop {
            let outcome = self.store.read_from_entry::<true, false, C>(
                ctx,
                self.mode(),
                ctx.key_hash(),
                entry,
                entry,
                Some(begin),
            );
            match outcome {
                Outcome::Done(status) => return ControlFlow::Break(status),
                Outcome::Shift => {
                    let serial = self.serial;
                    self.shift(serial, serial);
                    continue;
                }
                Outcome::Disk {
                    address, marked, ..
                } => {
                    if let Some(pin) = self.disk_pin {
                        let (b_data, freshly_pinned) = pin_log(pin, &self.store.hlog.begin);
                        if (freshly_pinned
                            && (self.store.hlog.begin.load() != b_data || b_data != begin))
                            || entry < b_data
                            || address < b_data
                        {
                            unlock_discarded_old_lock(
                                self.store,
                                ctx.key_hash(),
                                marked,
                                self.mode(),
                            );
                            return ControlFlow::Continue(());
                        }
                    }
                }
                Outcome::RetryLater { .. } => {}
            }
            #[cfg(feature = "stats")]
            if let Some(ref tracker) = tracker {
                tracker.mark_pending(&self.store.stats);
            }
            let lock_guard = MarkedLockGuard::new(self.store, ctx.key_hash(), &outcome);
            let op = PendingRead::<C, _, false> {
                ctx: ctx.clone(),
                complete: C::on_complete,
                observed: entry,
                cold_begin: Some(begin),
                truncations: self.store.truncations.load(Ordering::Acquire),
            };
            return ControlFlow::Break(self.suspend_with_entry_stats(
                outcome,
                op,
                lock_guard,
                #[cfg(feature = "stats")]
                tracker.map(EntryStats::External),
            ));
        }
    }

    pub(crate) fn append_cold_record<C: UpsertContext<K, V>>(
        &self,
        ctx: &mut C,
        previous: Address,
        tombstone: bool,
    ) -> Result<Address, Status> {
        self.store
            .append_upsert_record(self.slot(), ctx, previous, self.version, tombstone)
    }

    /// # Safety
    /// Any supplied `*const V` must be properly aligned and point to a complete,
    /// initialized `V` that stays live for the duration of this call.
    pub(crate) unsafe fn append_cold_rmw_record<C: RmwContext<K, V>>(
        &self,
        ctx: &mut C,
        previous: Address,
        source: Option<*const V>,
    ) -> Result<Address, Status> {
        // SAFETY: caller upholds source pointer validity.
        unsafe {
            self.store
                .append_rmw_record(self.slot(), ctx, previous, self.version, source)
        }
    }

    pub(crate) fn invalidate_cold_append(&self, address: Address) {
        // A record at or above `safe_read_only` has not yet been submitted for
        // device flush (this session holds epoch protection), so setting
        // `INVALID_BIT` atomically is data-race-free even when `mutable_fraction == 0.0`.
        if address >= self.store.hlog.safe_read_only() {
            self.store.record(address).set_invalid();
        }
    }

    pub(crate) fn raw_head(&self, hash: u64) -> Address {
        self.store
            .index
            .find(hash)
            .map_or(Address::INVALID, |slot| slot.entry.address())
    }

    pub(crate) fn rmw_head(&self, hash: u64) -> Address {
        self.store
            .index
            .find(hash)
            .map_or(Address::INVALID, |slot| {
                self.store.skip_read_cache(slot.entry.address())
            })
    }

    /// # Safety
    /// Any supplied `*const V` must be properly aligned and point to a complete,
    /// initialized `V` that stays live for the duration of this call.
    pub(crate) unsafe fn insert_rmw_if_head<C: RmwContext<K, V>>(
        &self,
        ctx: &mut C,
        mode: OpMode,
        expected: Address,
        source: Option<*const V>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> (Outcome, Option<u64>) {
        // SAFETY: caller upholds source pointer validity.
        unsafe {
            self.store.insert_rmw_if_head(
                self.slot(),
                ctx,
                mode,
                expected,
                source,
                #[cfg(feature = "stats")]
                invalidations,
            )
        }
    }

    /// Hot-tier RMW probe for F2 routed RMWs (`CREATE = false, ABORT = true`).
    /// Returns `(begin, head, status)` where `(begin, head)` is the fresh hot
    /// snapshot observed right before the attempt. If the hot lookup goes
    /// pending and later resolves to `NotFound`/`Aborted`, the entry stays
    /// parked in `self.pending` (keeping its version and any old-side lock)
    /// while `on_fallback` receives `(entry_id, begin, head, ctx, status)`.
    pub(crate) fn rmw_routed<C, F>(
        &mut self,
        ctx: &mut C,
        serial: u64,
        hash: u64,
        #[cfg(feature = "stats")] collect: bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
        on_fallback: F,
    ) -> (Address, Address, Status)
    where
        C: RmwContext<K, V> + Clone + 'static,
        F: FnMut(u64, Address, Address, &mut C, Status) + 'static,
    {
        if !self.plain {
            self.heavy_enter();
            self.assist_compaction();
        }
        let previous = std::mem::replace(&mut self.serial, serial);
        loop {
            let begin = self.store.hlog.begin.load();
            let head = self.rmw_head(hash);
            if self.plain && head == Address::INVALID {
                return (begin, head, Status::NotFound);
            }
            match self.store.internal_rmw::<false, true, C>(
                self.slot(),
                ctx,
                self.mode(),
                #[cfg(feature = "stats")]
                invalidations,
            ) {
                Outcome::Done(status) => return (begin, head, status),
                Outcome::Shift => self.shift(previous, serial),
                outcome => {
                    if !outcome.pin_disk(self.store, self.disk_pin, self.mode(), ctx) {
                        continue;
                    }
                    let lock_guard = MarkedLockGuard::new(self.store, hash, &outcome);
                    let op = PendingRoutedHotRmw {
                        id: self.next_id,
                        ctx: ctx.clone(),
                        on_fallback,
                        observed: outcome.observed_address(),
                        begin,
                        head,
                    };
                    let status = self.suspend_tracked(
                        outcome,
                        op,
                        lock_guard,
                        #[cfg(feature = "stats")]
                        collect.then_some((crate::stats::StatsOpKind::Rmw, *invalidations)),
                    );
                    return (begin, head, status);
                }
            }
        }
    }

    /// Re-runs a hot-tier RMW probe on an already-parked entry `id`, preserving
    /// its `version` and `marked` old-side lock across retries.
    pub(crate) fn retry_hot_rmw_on_entry<C, F>(
        &mut self,
        id: u64,
        ctx: &mut C,
        on_fallback: F,
    ) -> (Address, Address, Outcome)
    where
        C: RmwContext<K, V> + Clone + 'static,
        F: FnMut(u64, Address, Address, &mut C, Status) + 'static,
    {
        let hash = ctx.key_hash();
        let mode = self.entry_mode(self.pending.get(id).expect("pending entry"));
        loop {
            let begin = self.store.hlog.begin.load();
            let head = self.rmw_head(hash);
            if mode.plain && head == Address::INVALID {
                return (begin, head, Outcome::Done(Status::NotFound));
            }
            #[cfg(feature = "stats")]
            let mut invalidations = 0u32;
            let outcome = self.store.internal_rmw::<false, true, C>(
                self.slot(),
                ctx,
                mode,
                #[cfg(feature = "stats")]
                &mut invalidations,
            );
            #[cfg(feature = "stats")]
            if invalidations != 0 {
                self.add_entry_invalidations(id, invalidations);
            }
            if matches!(outcome, Outcome::Done(_) | Outcome::Shift) {
                return (begin, head, outcome);
            }
            if !outcome.pin_disk(self.store, self.disk_pin, mode, ctx) {
                continue;
            }
            let op = PendingRoutedHotRmw {
                id,
                ctx: ctx.clone(),
                on_fallback,
                observed: outcome.observed_address(),
                begin,
                head,
            };
            let step = Step::from_pending::<K, V>(outcome);
            let mut entry = self.pending.remove(id).expect("pending entry");
            entry.op = Box::new(op);
            self.advance(id, entry, step);
            return (begin, head, Outcome::Done(Status::Pending));
        }
    }

    /// Acquires the old-side checkpoint lock for a routed RMW about to consult
    /// cold storage during `Phase::Prepare`. Returns `Ok(true)` if locked,
    /// `Ok(false)` outside `Prepare`, or `Err(())` if a `v+1` writer won and
    /// the caller must shift.
    pub(crate) fn try_lock_old_for_routed(&self, hash: u64) -> Result<bool, ()> {
        if self.phase != Phase::Prepare {
            return Ok(false);
        }
        let locks = self
            .store
            .locks()
            .expect("checkpoint locks exist in PREPARE");
        if !locks.try_lock_old(hash) {
            return Err(());
        }
        let locked_latest = self.store.locked_latest_version(hash);
        if self.store.entry_requires_shift(locked_latest, self.version) {
            locks.unlock_old(hash);
            return Err(());
        }
        Ok(true)
    }

    pub(crate) fn unlock_old_for_routed(&self, hash: u64) {
        let locks = self
            .store
            .locks()
            .expect("marked requests outlive the checkpoint");
        locks.unlock_old(hash);
    }

    /// Inserts a parked external placeholder in `self.pending` (keeping `version`
    /// and any held `old_lock` alive across `Prepare` / `WaitPending`).
    pub(crate) fn park_external(
        &mut self,
        id: u64,
        hash: u64,
        marked: bool,
        #[cfg(feature = "stats")] tracked: Option<(crate::stats::StatsOpKind, u32)>,
    ) {
        #[cfg(feature = "stats")]
        let tracked = tracked.map(|(kind, invalidations)| {
            self.store.stats.record_pending_start(kind);
            EntryStats::Local {
                kind,
                iops: 0,
                invalidations,
                started: Instant::now(),
            }
        });
        let entry = Entry {
            op: Box::new(PendingExternal {
                hash,
                on_retry: None,
            }),
            version: self.version,
            marked,
            awaiting_io: false,
            #[cfg(feature = "stats")]
            tracked,
        };
        self.pending.insert(id, entry);
    }

    #[cfg(feature = "stats")]
    pub(crate) fn add_entry_invalidations(&mut self, id: u64, invalidations: u32) {
        if let Some(entry) = self.pending.get_mut(id)
            && let Some(EntryStats::Local {
                invalidations: inv, ..
            }) = entry.tracked.as_mut()
        {
            *inv = inv.saturating_add(invalidations);
        }
    }

    pub(crate) fn set_external_parked(&mut self, id: u64, hash: u64) {
        let entry = self.pending.get_mut(id).expect("pending entry");
        entry.op = Box::new(PendingExternal {
            hash,
            on_retry: None,
        });
    }

    pub(crate) fn set_external_retry(
        &mut self,
        id: u64,
        hash: u64,
        marked: bool,
        on_retry: Box<dyn FnMut()>,
    ) {
        let entry = self.pending.get_mut(id).expect("pending entry");
        entry.op = Box::new(PendingExternal {
            hash,
            on_retry: Some(on_retry),
        });
        entry.marked |= marked;
        self.retry.push(id);
    }

    pub(crate) fn finish_pending_entry(&mut self, id: u64) {
        let entry = self.pending.remove(id).expect("pending entry");
        self.advance(id, entry, Step::Done);
    }

    pub(crate) fn entry_mode_by_id(&self, id: u64) -> OpMode {
        self.entry_mode(self.pending.get(id).expect("pending entry"))
    }

    pub(crate) fn release_pending_old_lock(&mut self, id: u64) {
        let entry = self.pending.get_mut(id).expect("pending entry");
        if entry.marked {
            let locks = self
                .store
                .locks()
                .expect("marked requests outlive the checkpoint");
            locks.unlock_old(entry.op.hash());
            entry.marked = false;
        }
    }

    pub(crate) fn reset_pending_version(&mut self, id: u64) {
        self.release_pending_old_lock(id);
        let entry = self.pending.get_mut(id).expect("pending entry");
        entry.version = self.version;
    }
}
