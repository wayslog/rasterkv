//! Core read, upsert, RMW, delete, allocation, and chain-traversal algorithms
//! on [`FasterKvCore`].
use super::FasterKvCore;
use super::cpr_gate::{Gate, LockGuard, OpMode};
use super::state::Phase;
use crate::common::epoch::SlotId;
use crate::index::{Entry as IndexEntry, Slot};
use crate::log::{Allocation, FIRST_VALID_OFFSET, NewPageResult};
use crate::types::address::Address;
use crate::types::kv::{
    DeleteContext, Key, KeyContext, ReadContext, RmwContext, UpsertContext, Value,
};
use crate::types::record::{Layout, Record, RecordInfo, ReservationGuard};
use crate::types::status::Status;

/// Outcome of an internal attempt that may need to be re-run.
enum Attempt {
    Done(Status),
    /// Mutation succeeded in RAM and enqueued a WAL frame at `lsn`; wait for
    /// batch `fdatasync` outside all spinlocks and CPR guards.
    WalSync(u64),
    Retry,
    /// Read from the device: address, observed entry, old lock marked.
    Disk(Address, Address, bool),
    ColdMiss(Address, bool),
    /// Retry after refresh; the flag says whether the old lock is marked.
    RetryLater(bool),
    /// CPR shift detected: the session must move to v+1 and retry.
    Shift,
}

enum PublishSlot {
    Published { wal_lsn: Option<u64> },
    CasRetry,
}

/// Promotion never issues disk I/O. A conflicting head requires a hot probe.
pub(super) enum Promotion {
    Done(Status, Option<u64>),
    HeadChanged,
    Shift,
    RetryLater,
}

/// Result of an operation that may need a record read from the device.
pub(crate) enum Outcome {
    Done(Status),
    /// No matching hot record. A tombstone is resolved in the hot store.
    ColdMiss {
        head: Address,
        marked: bool,
    },
    /// Read the record at `address`; `observed` is the index entry seen.
    Disk {
        address: Address,
        observed: Address,
        /// The request holds the old-side checkpoint lock for its key.
        marked: bool,
    },
    /// Retry after the session refreshes (fuzzy region or CPR lock conflict).
    RetryLater {
        marked: bool,
    },
    /// CPR shift detected: refresh into version v+1 and retry.
    Shift,
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    #[inline(always)]
    pub(crate) fn record(&self, address: Address) -> Record<K, V> {
        // SAFETY: callers only pass addresses in [head, tail) under epoch
        // protection; such addresses are aligned to `Layout::<K, V>::RECORD_ALIGN`.
        unsafe { Record::from_ptr(self.hlog.get(address)) }
    }

    /// True when `previous` is either `Address::INVALID` (end of chain) or a
    /// strictly older record-aligned address in the main hybrid log.
    #[inline(always)]
    pub(crate) fn valid_previous(&self, previous: Address, current: Address) -> bool {
        previous == Address::INVALID
            || (previous < current
                && previous >= Address::new(0, FIRST_VALID_OFFSET)
                && self.hlog.valid_record_boundary(previous))
    }

    /// Steps one `previous` link from `record` at `current_addr`, enforcing
    /// strict monotonic descent and valid record alignment (`Address::INVALID`
    /// ends the chain). Returns `None` if the link is corrupt.
    #[inline(always)]
    pub(super) fn prev_in_chain(
        &self,
        record: Record<K, V>,
        current_addr: Address,
    ) -> Option<Address> {
        let prev = record.info().previous();
        self.valid_previous(prev, current_addr).then_some(prev)
    }

    /// Follows `previous` links from `address` while it is in memory.
    #[inline(always)]
    fn trace_back<C: KeyContext<K>>(
        &self,
        ctx: &C,
        mut address: Address,
        head: Address,
    ) -> (Address, Option<Record<K, V>>) {
        while address >= head {
            let record = self.record(address);
            // SAFETY: published records have initialized keys.
            if unsafe { ctx.key_equals_ptr(record.key_ptr()) } {
                return (address, Some(record));
            }
            let Some(prev) = self.prev_in_chain(record, address) else {
                address = Address::INVALID;
                break;
            };
            address = prev;
        }
        (address, None)
    }

    #[cfg(test)]
    pub(crate) fn block_allocate(&self, slot: &SlotId, size: u64) -> Result<Address, Status> {
        self.block_allocate_tracked(slot, size)
            .map(|(addr, _)| addr)
    }

    /// Allocates `size` bytes from the hybrid log, returning `Ok((address, refreshed))`
    /// where `refreshed` is true iff the session advanced its epoch while
    /// waiting for a log frame (in which case any previously located index
    /// `Slot` must not be dereferenced directly).
    ///
    /// Returns `Err(Status::IoError)` when an earlier log flush failed and no
    /// frame can be freed to open the next page, or `Err(Status::OutOfMemory)`
    /// when [`Address::MAX_PAGE`] has been exhausted.
    pub(super) fn block_allocate_tracked(
        &self,
        slot: &SlotId,
        size: u64,
    ) -> Result<(Address, bool), Status> {
        let mut refreshed = false;
        loop {
            // SAFETY: the session retains its reserved epoch slot throughout
            // this synchronous call and cannot reserve concurrently with it.
            // Waiting for the closed page also avoids repeated rejected work.
            match unsafe {
                self.hlog
                    .reserve_for_session_aligned(size, Layout::<K, V>::RECORD_ALIGN as u64)
            } {
                Allocation::Ok(address) => return Ok((address, refreshed)),
                Allocation::PageFull(page) | Allocation::Retry(page) => loop {
                    let result = match &self.cold_blocks {
                        Some(cache) => self.hlog.new_page_with(page, |from, to| {
                            cache.retain_flushed(&self.hlog, from, to)
                        }),
                        _ => self.hlog.new_page(page),
                    };
                    match result {
                        NewPageResult::Opened => break,
                        NewPageResult::Exhausted => return Err(Status::OutOfMemory),
                        NewPageResult::Wait => {
                            if self.hlog.flush_failed() {
                                return Err(Status::IoError);
                            }
                            refreshed = true;
                            self.hlog.try_complete_device();
                            self.epoch.protect_and_drain(slot);
                            std::thread::yield_now();
                        }
                    }
                },
            }
        }
    }

    /// Publishes `new_address` into `slot` when `block_allocate_tracked` did
    /// not advance the epoch; otherwise re-locates the entry by `hash()` to
    /// avoid touching an overflow bucket that may have been reclaimed during
    /// the epoch refresh.
    #[inline(always)]
    pub(super) fn try_update_after_alloc(
        &self,
        slot: Slot<'_>,
        new_address: Address,
        refreshed: bool,
        hash: impl FnOnce() -> u64,
    ) -> bool {
        if !refreshed {
            slot.try_update(new_address)
        } else {
            self.try_update_after_refresh(hash(), slot.entry, new_address)
        }
    }

    #[cold]
    #[inline(never)]
    fn try_update_after_refresh(
        &self,
        hash: u64,
        expected: IndexEntry,
        new_address: Address,
    ) -> bool {
        self.index
            .find(hash)
            .is_some_and(|fresh| fresh.entry == expected && fresh.try_update(new_address))
    }

    #[inline(always)]
    pub(super) fn internal_read<
        const ABORT: bool,
        const CHECK_OCCUPIED: bool,
        C: ReadContext<K, V>,
    >(
        &self,
        hash: u64,
        ctx: &mut C,
        mode: OpMode,
    ) -> Outcome {
        if mode.plain {
            self.read_attempt::<false, ABORT, CHECK_OCCUPIED, C>(hash, ctx, mode)
        } else {
            self.read_general::<ABORT, CHECK_OCCUPIED, C>(hash, ctx, mode)
        }
    }

    /// Reads outside the plain fast path, kept out of line so the fast path
    /// stays small enough to inline fully.
    #[inline(never)]
    fn read_general<const ABORT: bool, const CHECK_OCCUPIED: bool, C: ReadContext<K, V>>(
        &self,
        hash: u64,
        ctx: &mut C,
        mode: OpMode,
    ) -> Outcome {
        self.read_attempt::<true, ABORT, CHECK_OCCUPIED, C>(hash, ctx, mode)
    }

    /// `RC`: index entries may point into the read cache.
    #[inline(always)]
    fn read_attempt<
        const RC: bool,
        const ABORT: bool,
        const CHECK_OCCUPIED: bool,
        C: ReadContext<K, V>,
    >(
        &self,
        hash: u64,
        ctx: &mut C,
        mode: OpMode,
    ) -> Outcome {
        let Some(slot) = self.index.find_for_read::<CHECK_OCCUPIED>(hash) else {
            return Outcome::Done(Status::NotFound);
        };
        let mut entry = slot.entry.address();
        if RC && entry.in_read_cache() {
            if mode.phase == Phase::Prepare {
                // During PREPARE, read-cache records do not carry a CPR version;
                // bypass the cache so `read_from_entry` evaluates the underlying
                // log entry's version and shifts to `v + 1` if needed.
                entry = self.skip_read_cache(entry);
            } else {
                match self.read_cached(ctx, slot, entry) {
                    Ok(status) => return Outcome::Done(status),
                    Err(address) => entry = address,
                }
            }
        }
        self.read_from_entry::<RC, ABORT, C>(ctx, mode, hash, entry, slot.entry.address(), None)
    }

    #[inline(always)]
    pub(super) fn read_from_entry<
        const CHECKPOINT: bool,
        const ABORT: bool,
        C: ReadContext<K, V>,
    >(
        &self,
        ctx: &mut C,
        mode: OpMode,
        hash: u64,
        entry: Address,
        observed: Address,
        cold_begin: Option<Address>,
    ) -> Outcome {
        let head = self.hlog.head.load();
        if CHECKPOINT
            && mode.phase == Phase::Prepare
            && !mode.holds_old
            && self.entry_requires_shift(self.latest_version(entry, head), mode.version)
        {
            return Outcome::Shift;
        }
        let (address, record) = self.trace_back(ctx, entry, head);
        if let Some(record) = record {
            if record.info().tombstone() {
                return Outcome::Done(if ABORT {
                    Status::Aborted
                } else {
                    Status::NotFound
                });
            }
            // safe_read_only never exceeds read_only. Mutable-tail reads can
            // use the inline boundary without following shared flush state;
            // the fuzzy region still needs the epoch-safe boundary.
            let atomic =
                address >= self.hlog.read_only.load() || address >= self.hlog.safe_read_only();
            // SAFETY: The complete published value stays live under the epoch.
            unsafe { ctx.get_from_log(record.value_ptr(), atomic) };
            Outcome::Done(Status::Ok)
        } else if address < cold_begin.unwrap_or_else(|| self.hlog.begin.load()) {
            Outcome::Done(Status::NotFound)
        } else if !CHECKPOINT {
            Outcome::Disk {
                address,
                observed,
                marked: mode.holds_old,
            }
        } else {
            match self.mark_pending(mode, hash, LockGuard::none()) {
                Some(marked) => Outcome::Disk {
                    address,
                    observed,
                    marked,
                },
                None => Outcome::Shift,
            }
        }
    }

    #[inline(always)]
    pub(super) fn internal_upsert<C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        if mode.plain {
            self.upsert_loop::<true, false, false, C>(
                slot_id,
                ctx,
                mode,
                None,
                #[cfg(feature = "stats")]
                invalidations,
            )
        } else {
            self.upsert_general(
                slot_id,
                ctx,
                mode,
                None,
                #[cfg(feature = "stats")]
                invalidations,
            )
        }
    }

    pub(super) fn internal_upsert_pending<C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        pending_marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        self.upsert_general(
            slot_id,
            ctx,
            mode,
            Some(pending_marked),
            #[cfg(feature = "stats")]
            invalidations,
        )
    }

    /// Upserts outside the plain fast path, kept out of line.
    #[inline(never)]
    fn upsert_general<C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        pending_marked: Option<&mut bool>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        if mode.phase == Phase::Rest {
            self.upsert_loop::<true, true, true, C>(
                slot_id,
                ctx,
                mode,
                pending_marked,
                #[cfg(feature = "stats")]
                invalidations,
            )
        } else {
            self.upsert_loop::<false, true, true, C>(
                slot_id,
                ctx,
                mode,
                pending_marked,
                #[cfg(feature = "stats")]
                invalidations,
            )
        }
    }

    #[inline(always)]
    fn upsert_loop<const REST: bool, const RC: bool, const WAL: bool, C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        pending_marked: Option<&mut bool>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        let hash = ctx.key_hash();
        loop {
            if WAL && self.has_poisoned_wal() {
                return Outcome::Done(Status::IoError);
            }
            match self.upsert_attempt::<REST, RC, WAL, C>(
                slot_id,
                ctx,
                mode,
                hash,
                #[cfg(feature = "stats")]
                invalidations,
            ) {
                Attempt::Done(status) => return Outcome::Done(status),
                Attempt::WalSync(lsn) => {
                    return Outcome::Done(self.wait_wal_lsn_releasing_old(
                        slot_id,
                        lsn,
                        hash,
                        pending_marked,
                    ));
                }
                Attempt::Retry => {}
                Attempt::Shift => return Outcome::Shift,
                Attempt::RetryLater(marked) => return Outcome::RetryLater { marked },
                Attempt::Disk(..) | Attempt::ColdMiss(..) => unreachable!("blind upsert"),
            }
        }
    }

    #[inline(always)]
    fn upsert_attempt<const REST: bool, const RC: bool, const WAL: bool, C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        hash: u64,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Attempt {
        let slot = self.index.find_or_create(hash);
        self.hlog.prefetch_for_write(slot.entry.address());
        // Load both boundaries before touching the record, as FASTER does.
        let head = self.hlog.head.load();
        let read_only = self.hlog.read_only.load();
        let entry = if RC {
            self.skip_and_invalidate(slot.entry.address(), ctx)
        } else {
            slot.entry.address()
        };
        let (gate, _guard) = if REST {
            (Gate::Normal, LockGuard::none())
        } else {
            self.cpr_gate(mode, hash, self.latest_version(entry, head))
        };
        match gate {
            Gate::Normal => {}
            Gate::ForceRcu => {}
            Gate::Shift => return Attempt::Shift,
            Gate::RetryLater => return Attempt::RetryLater(mode.holds_old),
        }
        let (address, record) = self.trace_back(ctx, entry, head);
        if gate == Gate::Normal
            && address >= read_only
            && let Some(record) = record
        {
            let wal = if WAL { self.active_wal() } else { None };
            let _stripe = wal.map(|w| w.engine.lock_stripe(hash));
            if WAL && wal.is_some() && self.skip_read_cache(slot.reload().entry.address()) != entry
            {
                return Attempt::Retry;
            }
            let info = record.info();
            if !info.tombstone()
                && (REST || self.cpr_allows_in_place(mode, address, info))
                // SAFETY: published record in the mutable region.
                && unsafe { ctx.put_atomic_ptr(record.value_ptr()) }
            {
                // SAFETY: `record` stays protected by the session's epoch.
                return unsafe { Self::finish_in_place_write::<WAL>(wal, mode.version, record) };
            }
        }
        self.upsert_append::<WAL, C>(
            slot_id,
            ctx,
            slot,
            entry,
            mode.version,
            #[cfg(feature = "stats")]
            invalidations,
        )
    }

    /// Finalizes a completed in-place upsert/RMW by enqueueing its post-image
    /// into WAL (if enabled) while the caller still holds the key's WAL stripe lock.
    ///
    /// # Safety
    /// `record` must point to a complete, published record protected by the caller's epoch.
    #[inline(always)]
    unsafe fn finish_in_place_write<const WAL: bool>(
        wal: Option<&super::wal_hook::StoreWal<K, V>>,
        version: u32,
        record: crate::types::record::Record<K, V>,
    ) -> Attempt {
        if WAL && let Some(wal) = wal {
            // SAFETY: `record` stays protected by the session's epoch.
            let lsn = unsafe { wal.enqueue_upsert(version, record.key_ptr(), record.value_ptr()) };
            Attempt::WalSync(lsn)
        } else {
            Attempt::Done(Status::Ok)
        }
    }

    /// Out-of-line WAL publication for an appended upsert, RMW, or delete record.
    #[cold]
    #[inline(never)]
    fn publish_appended_wal_record(
        &self,
        wal: &super::wal_hook::StoreWal<K, V>,
        slot: Slot<'_>,
        new_address: Address,
        refreshed: bool,
        hash: u64,
        enqueue: impl FnOnce(crate::types::record::Record<K, V>) -> u64,
    ) -> Option<u64> {
        let _stripe = wal.engine.lock_stripe(hash);
        self.try_update_after_alloc(slot, new_address, refreshed, || hash)
            .then(|| enqueue(self.record(new_address)))
    }

    /// Publishes an appended upsert/RMW record into `slot`, serializing WAL
    /// post-image logging under the key's WAL stripe lock when WAL is active.
    ///
    /// # Safety
    /// `new_address` must point to a complete, initialized, published record
    /// protected by the caller's epoch.
    #[inline(always)]
    unsafe fn publish_appended_write<const WAL: bool>(
        &self,
        slot: Slot<'_>,
        new_address: Address,
        refreshed: bool,
        version: u32,
        hash: impl FnOnce() -> u64,
    ) -> PublishSlot {
        if WAL && let Some(wal) = self.active_wal() {
            match self.publish_appended_wal_record(
                wal,
                slot,
                new_address,
                refreshed,
                hash(),
                |record| {
                    // SAFETY: caller guarantees `new_address` is published and epoch-protected.
                    unsafe { wal.enqueue_upsert(version, record.key_ptr(), record.value_ptr()) }
                },
            ) {
                Some(lsn) => PublishSlot::Published { wal_lsn: Some(lsn) },
                None => PublishSlot::CasRetry,
            }
        } else if self.try_update_after_alloc(slot, new_address, refreshed, hash) {
            PublishSlot::Published { wal_lsn: None }
        } else {
            PublishSlot::CasRetry
        }
    }

    /// Appends a new record for an upsert. Kept out of line so the in-place
    /// update stays on the straight-line hot path.
    #[cold]
    #[inline(never)]
    fn upsert_append<const WAL: bool, C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        slot: Slot<'_>,
        previous: Address,
        version: u32,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Attempt {
        let (new_address, refreshed) =
            match self.append_upsert_record_tracked(slot_id, ctx, previous, version, false) {
                Ok(alloc) => alloc,
                Err(status) => return Attempt::Done(status),
            };
        // SAFETY: `new_address` was just allocated and published under our epoch.
        if let PublishSlot::Published { wal_lsn } = unsafe {
            self.publish_appended_write::<WAL>(slot, new_address, refreshed, version, || {
                ctx.key_hash()
            })
        } {
            return wal_lsn.map_or(Attempt::Done(Status::Ok), Attempt::WalSync);
        }
        self.record(new_address).set_invalid();
        #[cfg(feature = "stats")]
        {
            *invalidations = invalidations.saturating_add(1);
        }
        Attempt::Retry
    }

    #[inline(always)]
    pub(super) fn append_upsert_record<C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        previous: Address,
        version: u32,
        tombstone: bool,
    ) -> Result<Address, Status> {
        self.append_upsert_record_tracked(slot_id, ctx, previous, version, tombstone)
            .map(|(addr, _)| addr)
    }

    #[inline(always)]
    fn append_upsert_record_tracked<C: UpsertContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        previous: Address,
        version: u32,
        tombstone: bool,
    ) -> Result<(Address, bool), Status> {
        let value_size = ctx.value_size();
        let size = Layout::<K, V>::size(ctx.key_size(), value_size);
        let (new_address, refreshed) = self.block_allocate_tracked(slot_id, size as u64)?;
        let record = self.record(new_address);
        let info = RecordInfo::new(previous, version, tombstone);
        // SAFETY: freshly allocated and not yet published.
        let guard = unsafe { ReservationGuard::new(record, size) };
        // SAFETY: freshly allocated and not yet published.
        unsafe {
            let value = record.initialize_key(ctx, value_size);
            ctx.put(value);
            record.publish(info);
        };
        guard.disarm();
        Ok((new_address, refreshed))
    }

    #[inline(always)]
    pub(super) fn internal_rmw<const CREATE: bool, const ROUTED: bool, C: RmwContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        if mode.plain {
            self.rmw_loop::<true, false, false, CREATE, ROUTED, C>(
                slot_id,
                ctx,
                mode,
                None,
                #[cfg(feature = "stats")]
                invalidations,
            )
        } else {
            self.rmw_general::<CREATE, ROUTED, C>(
                slot_id,
                ctx,
                mode,
                None,
                #[cfg(feature = "stats")]
                invalidations,
            )
        }
    }

    pub(super) fn internal_rmw_pending<
        const CREATE: bool,
        const ROUTED: bool,
        C: RmwContext<K, V>,
    >(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        pending_marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        self.rmw_general::<CREATE, ROUTED, C>(
            slot_id,
            ctx,
            mode,
            Some(pending_marked),
            #[cfg(feature = "stats")]
            invalidations,
        )
    }

    /// RMWs outside the plain fast path, kept out of line.
    #[inline(never)]
    fn rmw_general<const CREATE: bool, const ROUTED: bool, C: RmwContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        pending_marked: Option<&mut bool>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        if mode.phase == Phase::Rest {
            self.rmw_loop::<true, true, true, CREATE, ROUTED, C>(
                slot_id,
                ctx,
                mode,
                pending_marked,
                #[cfg(feature = "stats")]
                invalidations,
            )
        } else {
            self.rmw_loop::<false, true, true, CREATE, ROUTED, C>(
                slot_id,
                ctx,
                mode,
                pending_marked,
                #[cfg(feature = "stats")]
                invalidations,
            )
        }
    }

    #[inline(always)]
    fn rmw_loop<
        const REST: bool,
        const RC: bool,
        const WAL: bool,
        const CREATE: bool,
        const ROUTED: bool,
        C: RmwContext<K, V>,
    >(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        pending_marked: Option<&mut bool>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        let hash = ctx.key_hash();
        loop {
            if WAL && self.has_poisoned_wal() {
                return Outcome::Done(Status::IoError);
            }
            match self.rmw_attempt::<REST, RC, WAL, CREATE, ROUTED, C>(
                slot_id,
                ctx,
                mode,
                hash,
                #[cfg(feature = "stats")]
                invalidations,
            ) {
                Attempt::Done(status) => return Outcome::Done(status),
                Attempt::WalSync(lsn) => {
                    return Outcome::Done(self.wait_wal_lsn_releasing_old(
                        slot_id,
                        lsn,
                        hash,
                        pending_marked,
                    ));
                }
                Attempt::ColdMiss(head, marked) => return Outcome::ColdMiss { head, marked },
                Attempt::Disk(address, observed, marked) => {
                    return Outcome::Disk {
                        address,
                        observed,
                        marked,
                    };
                }
                Attempt::RetryLater(marked) => return Outcome::RetryLater { marked },
                Attempt::Shift => return Outcome::Shift,
                Attempt::Retry => {}
            }
        }
    }

    /// Continues an RMW whose source came from the device (`None` if the key
    /// was not found there). Restarts if a newer record was published meanwhile.
    ///
    /// # Safety
    /// Any supplied `*const V` must be properly aligned and point to a complete,
    /// initialized `V` that stays live for the duration of this call.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn rmw_from_disk<
        const CREATE: bool,
        const ROUTED: bool,
        C: RmwContext<K, V>,
    >(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        observed: Address,
        source: Option<(*const V, bool)>,
        pending_marked: Option<&mut bool>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        if self.has_poisoned_wal() {
            return Outcome::Done(Status::IoError);
        }
        let hash = ctx.key_hash();
        let slot = self.index.find_or_create(hash);
        if self.skip_and_invalidate(slot.entry.address(), ctx) != observed {
            return self.rmw_general::<CREATE, ROUTED, C>(
                slot_id,
                ctx,
                mode,
                pending_marked,
                #[cfg(feature = "stats")]
                invalidations,
            );
        }
        // The request released any checkpoint lock when it went pending, so
        // apply the CPR rules again before appending: a v+1 copy must not
        // overtake a still-pending v request on the same key.
        let (gate, _guard) = if mode.phase == Phase::Rest {
            (Gate::Normal, LockGuard::none())
        } else {
            let head = self.hlog.head.load();
            self.cpr_gate(mode, hash, self.latest_version(observed, head))
        };
        match gate {
            Gate::Normal | Gate::ForceRcu => {}
            Gate::Shift => return Outcome::Shift,
            Gate::RetryLater => {
                return Outcome::RetryLater {
                    marked: mode.holds_old,
                };
            }
        }
        let value = source
            .filter(|(_, tombstone)| !tombstone)
            .map(|(value, _)| value);
        if ROUTED && source.is_none() {
            return match self.mark_pending(mode, hash, _guard) {
                Some(marked) => Outcome::ColdMiss {
                    head: observed,
                    marked,
                },
                None => Outcome::Shift,
            };
        }
        if !CREATE && value.is_none() {
            return Outcome::Done(Status::NotFound);
        }
        // SAFETY: caller guarantees `value` stays live and valid during this call.
        match unsafe {
            self.publish_rmw(
                slot_id,
                ctx,
                slot,
                observed,
                mode.version,
                value,
                #[cfg(feature = "stats")]
                invalidations,
            )
        } {
            Ok(PublishSlot::Published { wal_lsn }) => {
                drop(_guard);
                match wal_lsn {
                    Some(lsn) => Outcome::Done(self.wait_wal_lsn_releasing_old(
                        slot_id,
                        lsn,
                        hash,
                        pending_marked,
                    )),
                    None => Outcome::Done(Status::Ok),
                }
            }
            Ok(PublishSlot::CasRetry) => {
                drop(_guard);
                self.rmw_general::<CREATE, ROUTED, C>(
                    slot_id,
                    ctx,
                    mode,
                    pending_marked,
                    #[cfg(feature = "stats")]
                    invalidations,
                )
            }
            Err(status) => Outcome::Done(status),
        }
    }

    /// Publishes a routed RMW only against the hot chain it checked before
    /// falling back. Read-cache insertion and eviction preserve that chain.
    ///
    /// # Safety
    /// Any supplied `*const V` must be properly aligned and point to a complete,
    /// initialized `V` that stays live for the duration of this call.
    pub(super) unsafe fn try_promote_rmw<C: RmwContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        expected: Address,
        source: Option<*const V>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Promotion {
        if self.has_poisoned_wal() {
            return Promotion::Done(Status::IoError, None);
        }
        let hash = ctx.key_hash();
        let slot = self.index.find_or_create(hash);
        if self.skip_read_cache(slot.entry.address()) != expected {
            return Promotion::HeadChanged;
        }
        let (gate, _guard) = if mode.phase == Phase::Rest {
            (Gate::Normal, LockGuard::none())
        } else {
            let head = self.hlog.head.load();
            self.cpr_gate(mode, hash, self.latest_version(expected, head))
        };
        match gate {
            Gate::Normal | Gate::ForceRcu => {}
            Gate::Shift => return Promotion::Shift,
            Gate::RetryLater => return Promotion::RetryLater,
        }
        self.skip_and_invalidate(slot.entry.address(), ctx);
        // SAFETY: caller guarantees `source` stays live and valid during this call.
        match unsafe {
            self.publish_rmw(
                slot_id,
                ctx,
                slot,
                expected,
                mode.version,
                source,
                #[cfg(feature = "stats")]
                invalidations,
            )
        } {
            Ok(PublishSlot::Published { wal_lsn }) => Promotion::Done(Status::Ok, wal_lsn),
            Ok(PublishSlot::CasRetry) => Promotion::HeadChanged,
            Err(status) => Promotion::Done(status, None),
        }
    }

    /// Appends an RMW record directly to the log without touching the in-memory
    /// hash index; used by `ColdStore` where `ColdIndex` owns chain heads.
    ///
    /// # Safety
    /// Any supplied `*const V` must be properly aligned and point to a complete,
    /// initialized `V` that stays live for the duration of this call.
    pub(super) unsafe fn append_rmw_record<C: RmwContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        previous: Address,
        version: u32,
        source: Option<*const V>,
    ) -> Result<Address, Status> {
        let value_size = source.map_or_else(
            || ctx.initial_value_size(),
            // SAFETY: caller guarantees `old` points to a complete, live `V`.
            |old| unsafe { ctx.copy_value_size_ptr(old) },
        );
        let size = Layout::<K, V>::size(ctx.key_size(), value_size);
        let (new_address, _) = self.block_allocate_tracked(slot_id, size as u64)?;
        let record = self.record(new_address);
        let info = RecordInfo::new(previous, version, false);
        // SAFETY: freshly allocated and not yet published.
        let guard = unsafe { ReservationGuard::new(record, size) };
        // SAFETY: freshly allocated and not yet published; `source` stays owned
        // by the caller for the duration of this call.
        unsafe {
            let value = record.initialize_key(ctx, value_size);
            match source {
                Some(old) => ctx.rmw_copy_ptr(old, value),
                None => ctx.rmw_initial(value),
            }
            record.publish(info);
        }
        guard.disarm();
        Ok(new_address)
    }

    /// Appends from an owned source that cannot be evicted by allocation.
    ///
    /// # Safety
    /// Any supplied `source` (`*const V`) must be properly aligned and point to
    /// a complete, initialized `V` that remains live for the duration of this call.
    #[allow(clippy::too_many_arguments)]
    unsafe fn publish_rmw<C: RmwContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        slot: Slot<'_>,
        previous: Address,
        version: u32,
        source: Option<*const V>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Result<PublishSlot, Status> {
        let value_size = source.map_or_else(
            || ctx.initial_value_size(),
            // SAFETY: caller guarantees `old` points to a complete, live `V`.
            |old| unsafe { ctx.copy_value_size_ptr(old) },
        );
        let size = Layout::<K, V>::size(ctx.key_size(), value_size);
        let (new_address, refreshed) = self.block_allocate_tracked(slot_id, size as u64)?;
        let record = self.record(new_address);
        let info = RecordInfo::new(previous, version, false);
        // SAFETY: freshly allocated and not yet published.
        let guard = unsafe { ReservationGuard::new(record, size) };
        // SAFETY: freshly allocated; the source remains owned by the caller.
        unsafe {
            let value = record.initialize_key(ctx, value_size);
            match source {
                Some(old) => ctx.rmw_copy_ptr(old, value),
                None => ctx.rmw_initial(value),
            }
            record.publish(info);
        };
        guard.disarm();
        // SAFETY: `new_address` was just allocated and published under our epoch.
        if let ret @ PublishSlot::Published { .. } = unsafe {
            self.publish_appended_write::<true>(slot, new_address, refreshed, version, || {
                ctx.key_hash()
            })
        } {
            return Ok(ret);
        }
        record.set_invalid();
        #[cfg(feature = "stats")]
        {
            *invalidations = invalidations.saturating_add(1);
        }
        Ok(PublishSlot::CasRetry)
    }

    #[inline(always)]
    fn rmw_attempt<
        const REST: bool,
        const RC: bool,
        const WAL: bool,
        const CREATE: bool,
        const ROUTED: bool,
        C: RmwContext<K, V>,
    >(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        mode: OpMode,
        hash: u64,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Attempt {
        let slot = if ROUTED {
            // A cold miss with creation disabled must not allocate a hot slot.
            let Some(slot) = self.index.find(hash) else {
                let guard = if mode.phase == Phase::Prepare {
                    let (gate, guard) =
                        self.cpr_gate(mode, hash, super::cpr_gate::EntryVersion::Prior);
                    if gate == Gate::Shift {
                        return Attempt::Shift;
                    }
                    guard
                } else {
                    LockGuard::none()
                };
                return self.cold_miss(mode, hash, guard, Address::INVALID);
            };
            slot
        } else {
            self.index.find_or_create(hash)
        };
        #[cfg(not(target_arch = "aarch64"))]
        self.hlog.prefetch_for_write(slot.entry.address());
        let head = self.hlog.head.load();
        let read_only = self.hlog.read_only.load();
        let entry = if RC {
            self.skip_and_invalidate(slot.entry.address(), ctx)
        } else {
            slot.entry.address()
        };
        let (gate, guard) = if REST {
            (Gate::Normal, LockGuard::none())
        } else {
            self.cpr_gate(mode, hash, self.latest_version(entry, head))
        };
        match gate {
            Gate::Normal | Gate::ForceRcu => {}
            Gate::Shift => return Attempt::Shift,
            Gate::RetryLater => return Attempt::RetryLater(mode.holds_old),
        }
        let mut address = entry;
        while address >= head {
            #[cfg(target_arch = "aarch64")]
            if address >= read_only && gate == Gate::Normal {
                self.hlog.prefetch_for_write(address);
            }
            let record = self.record(address);
            // SAFETY: published record protected by the session's epoch.
            if unsafe { ctx.key_equals_ptr(record.key_ptr()) } {
                // Reuse the matching record instead of resolving its frame again.
                if address >= read_only && gate == Gate::Normal {
                    let wal = if WAL { self.active_wal() } else { None };
                    let _stripe = wal.map(|w| w.engine.lock_stripe(hash));
                    if WAL
                        && wal.is_some()
                        && self.skip_read_cache(slot.reload().entry.address()) != entry
                    {
                        return Attempt::Retry;
                    }
                    let info = record.info();
                    if !info.tombstone()
                        && (REST || self.cpr_allows_in_place(mode, address, info))
                        // SAFETY: published record in the mutable region.
                        && unsafe { ctx.rmw_atomic_ptr(record.value_ptr()) }
                    {
                        // SAFETY: `record` stays protected by the session's epoch.
                        return unsafe {
                            Self::finish_in_place_write::<WAL>(wal, mode.version, record)
                        };
                    }
                }
                break;
            }
            let Some(prev) = self.prev_in_chain(record, address) else {
                address = Address::INVALID;
                break;
            };
            address = prev;
        }
        if address < read_only {
            if address >= self.hlog.safe_read_only() {
                // Fuzzy region: another session may still update in place, so a
                // copy could lose its update. Retry once safe_read_only advances.
                return match self.mark_pending(mode, hash, guard) {
                    Some(marked) => Attempt::RetryLater(marked),
                    None => Attempt::Shift,
                };
            } else if address >= self.hlog.begin.load() && address < head {
                return match self.mark_pending(mode, hash, guard) {
                    Some(marked) => Attempt::Disk(address, entry, marked),
                    None => Attempt::Shift,
                };
            }
        }
        if ROUTED && address < head {
            return self.cold_miss(mode, hash, guard, entry);
        }
        self.rmw_append::<WAL, CREATE, C>(
            slot_id,
            ctx,
            slot,
            RecordInfo::new(entry, mode.version, false),
            mode.version,
            address,
            head,
            #[cfg(feature = "stats")]
            invalidations,
        )
    }

    fn cold_miss(&self, mode: OpMode, hash: u64, guard: LockGuard<'_>, head: Address) -> Attempt {
        match self.mark_pending(mode, hash, guard) {
            Some(marked) => Attempt::ColdMiss(head, marked),
            None => Attempt::Shift,
        }
    }

    /// Keeps allocation and copying out of the in-place update's hot path.
    /// The caller retains its CPR guard until this attempt returns.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn rmw_append<const WAL: bool, const CREATE: bool, C: RmwContext<K, V>>(
        &self,
        slot_id: &SlotId,
        ctx: &mut C,
        slot: Slot<'_>,
        info: RecordInfo,
        version: u32,
        address: Address,
        head: Address,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Attempt {
        let record = (address >= head).then(|| self.record(address));
        let source = record.as_ref().filter(|record| !record.info().tombstone());
        if !CREATE && source.is_none() {
            return Attempt::Done(Status::NotFound);
        }
        let value_size = source.map_or_else(
            || ctx.initial_value_size(),
            |old| {
                // SAFETY: published source still protected before allocation.
                unsafe { ctx.copy_value_size_ptr(old.value_ptr()) }
            },
        );
        let size = Layout::<K, V>::size(ctx.key_size(), value_size);
        let (new_address, refreshed) = match self.block_allocate_tracked(slot_id, size as u64) {
            Ok(alloc) => alloc,
            Err(status) => return Attempt::Done(status),
        };
        let record = self.record(new_address);
        // SAFETY: freshly allocated and not yet published.
        let guard = unsafe { ReservationGuard::new(record, size) };
        if source.is_some() && address < self.hlog.head.load() {
            // Allocation refreshed the epoch and evicted the source. Initialize
            // key and empty value headers with `INVALID` set so both Rust and C++
            // FASTER page scanners/recovery compute the exact allocated `Record::size()`.
            // SAFETY: freshly allocated and not yet published.
            unsafe { record.initialize_tombstone(info.with_invalid(), ctx, value_size) };
            guard.disarm();
            #[cfg(feature = "stats")]
            {
                *invalidations = invalidations.saturating_add(1);
            }
            return Attempt::Retry;
        }
        // SAFETY: fresh destination; any source is still resident and protected.
        unsafe {
            let value = record.initialize_key(ctx, value_size);
            match source {
                Some(old) => ctx.rmw_copy_ptr(old.value_ptr(), value),
                None => ctx.rmw_initial(value),
            }
            record.publish(info);
        };
        guard.disarm();
        // SAFETY: `new_address` was just allocated and published under our epoch.
        if let PublishSlot::Published { wal_lsn } = unsafe {
            self.publish_appended_write::<WAL>(slot, new_address, refreshed, version, || {
                ctx.key_hash()
            })
        } {
            return wal_lsn.map_or(Attempt::Done(Status::Ok), Attempt::WalSync);
        }
        record.set_invalid();
        #[cfg(feature = "stats")]
        {
            *invalidations = invalidations.saturating_add(1);
        }
        Attempt::Retry
    }

    #[inline]
    pub(super) fn internal_delete<const FORCE: bool, C: DeleteContext<K>>(
        &self,
        slot_id: &SlotId,
        ctx: &C,
        mode: OpMode,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        if mode.plain {
            self.internal_delete_inner::<false, FORCE, C>(
                slot_id,
                ctx,
                mode,
                None,
                #[cfg(feature = "stats")]
                invalidations,
            )
        } else {
            self.internal_delete_general::<FORCE, C>(
                slot_id,
                ctx,
                mode,
                None,
                #[cfg(feature = "stats")]
                invalidations,
            )
        }
    }

    pub(super) fn internal_delete_pending<const FORCE: bool, C: DeleteContext<K>>(
        &self,
        slot_id: &SlotId,
        ctx: &C,
        mode: OpMode,
        pending_marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        self.internal_delete_general::<FORCE, C>(
            slot_id,
            ctx,
            mode,
            Some(pending_marked),
            #[cfg(feature = "stats")]
            invalidations,
        )
    }

    #[inline(never)]
    fn internal_delete_general<const FORCE: bool, C: DeleteContext<K>>(
        &self,
        slot_id: &SlotId,
        ctx: &C,
        mode: OpMode,
        pending_marked: Option<&mut bool>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        self.internal_delete_inner::<true, FORCE, C>(
            slot_id,
            ctx,
            mode,
            pending_marked,
            #[cfg(feature = "stats")]
            invalidations,
        )
    }

    #[inline]
    fn internal_delete_inner<const WAL: bool, const FORCE: bool, C: DeleteContext<K>>(
        &self,
        slot_id: &SlotId,
        ctx: &C,
        mode: OpMode,
        pending_marked: Option<&mut bool>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        let hash = ctx.key_hash();
        loop {
            if WAL && self.has_poisoned_wal() {
                return Outcome::Done(Status::IoError);
            }
            let Some(slot) = (if FORCE {
                Some(self.index.find_or_create(hash))
            } else {
                self.index.find(hash)
            }) else {
                return Outcome::Done(Status::NotFound);
            };
            let head = self.hlog.head.load();
            let read_only = self.hlog.read_only.load();
            let entry = if WAL {
                self.skip_and_invalidate(slot.entry.address(), ctx)
            } else {
                slot.entry.address()
            };
            let (gate, _guard) = if mode.phase == Phase::Rest {
                (Gate::Normal, LockGuard::none())
            } else {
                self.cpr_gate(mode, hash, self.latest_version(entry, head))
            };
            match gate {
                Gate::Normal | Gate::ForceRcu => {}
                Gate::Shift => return Outcome::Shift,
                Gate::RetryLater => {
                    return Outcome::RetryLater {
                        marked: mode.holds_old,
                    };
                }
            }
            let (address, record) = self.trace_back(ctx, entry, head);
            if gate == Gate::Normal
                && address >= read_only
                && let Some(record) = record
            {
                let wal = if WAL { self.active_wal() } else { None };
                let _stripe = wal.map(|w| w.engine.lock_stripe(hash));
                if WAL
                    && wal.is_some()
                    && self.skip_read_cache(slot.reload().entry.address()) != entry
                {
                    continue;
                }
                let info = record.info();
                if mode.phase == Phase::Rest || self.cpr_allows_in_place(mode, address, info) {
                    let previous = info.previous();
                    record.set_tombstone();
                    if !FORCE
                        && slot.entry.address() == address
                        && previous < self.hlog.begin.load()
                    {
                        let _ = slot.try_clear();
                    }
                    if WAL && let Some(wal) = wal {
                        // SAFETY: `record` stays protected by the session's epoch.
                        let lsn =
                            unsafe { wal.enqueue_delete(mode.version, FORCE, record.key_ptr()) };
                        drop(_stripe);
                        drop(_guard);
                        return Outcome::Done(self.wait_wal_lsn_releasing_old(
                            slot_id,
                            lsn,
                            hash,
                            pending_marked,
                        ));
                    }
                    return Outcome::Done(Status::Ok);
                }
            }
            if !FORCE && address < self.hlog.begin.load() {
                return Outcome::Done(Status::NotFound);
            }
            let value_size = ctx.value_size().unwrap_or(size_of::<V>() as u32);
            let size = Layout::<K, V>::size(ctx.key_size(), value_size);
            let (new_address, refreshed) = match self.block_allocate_tracked(slot_id, size as u64) {
                Ok(alloc) => alloc,
                Err(status) => return Outcome::Done(status),
            };
            let record = self.record(new_address);
            let info = RecordInfo::new(entry, mode.version, true);
            // SAFETY: freshly allocated and not yet published.
            let guard = unsafe { ReservationGuard::new(record, size) };
            // SAFETY: freshly allocated and not yet published.
            unsafe { record.initialize_tombstone(info, ctx, value_size) };
            guard.disarm();
            if WAL && let Some(wal) = self.active_wal() {
                if let Some(lsn) = self.publish_appended_wal_record(
                    wal,
                    slot,
                    new_address,
                    refreshed,
                    hash,
                    |rec| {
                        // SAFETY: `new_address` was just allocated and published under our epoch.
                        unsafe { wal.enqueue_delete(mode.version, FORCE, rec.key_ptr()) }
                    },
                ) {
                    drop(_guard);
                    return Outcome::Done(self.wait_wal_lsn_releasing_old(
                        slot_id,
                        lsn,
                        hash,
                        pending_marked,
                    ));
                }
            } else if self.try_update_after_alloc(slot, new_address, refreshed, || hash) {
                return Outcome::Done(Status::Ok);
            }
            record.set_invalid();
            #[cfg(feature = "stats")]
            {
                *invalidations = invalidations.saturating_add(1);
            }
        }
    }
}
