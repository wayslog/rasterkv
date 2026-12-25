use super::{DiskError, DiskRecord, Step};
use crate::common::epoch::SlotId;
use crate::common::reclaim::DiskPin;
use crate::store::FasterKvCore;
use crate::store::cpr_gate::OpMode;
use crate::store::ops::Outcome;
use crate::types::address::Address;
use crate::types::kv::{
    DeleteContext, Key, KeyContext, ReadContext, RmwContext, UpsertContext, Value,
};
use crate::types::record::Layout;
use crate::types::status::Status;
use std::sync::atomic::Ordering;

pub(crate) trait PendingOp<K: Key, V: Value> {
    fn hash(&self) -> u64;
    /// Continues with the record read at the requested address, or `None` on I/O failure.
    #[allow(clippy::too_many_arguments)]
    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        record: Option<DiskRecord>,
        disk_pin: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step;
    /// Re-runs an operation queued with `Step::RetryLater`.
    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        disk_pin: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step;
}

/// Where a disk lookup for `key` landed.
enum Lookup<V> {
    // The value pointer remains valid only while the disk record is borrowed.
    Found(*const V, bool),
    Previous(Address),
    Missing,
    NeedMore(usize),
    Failed(Status),
}

fn lookup<K: Key, V: Value, C: KeyContext<K>>(
    store: &FasterKvCore<K, V>,
    ctx: &C,
    disk: &mut Option<DiskRecord>,
    begin: Address,
) -> Lookup<V> {
    let current = disk.as_ref().map_or(Address::INVALID, |d| d.address);
    let record = match disk.as_mut() {
        None => return Lookup::Failed(Status::IoError),
        Some(disk) => match disk.record::<K, V>(store.hlog.page_size()) {
            Ok(record) => record,
            Err(DiskError::NeedMore(len)) => return Lookup::NeedMore(len),
            Err(DiskError::Corruption) => return Lookup::Failed(Status::Corruption),
        },
    };
    let info = record.info();
    // SAFETY: the record was fully written before its page was flushed.
    if unsafe { ctx.key_equals_ptr(record.key_ptr()) } {
        // SAFETY: as above; the buffer lives as long as `disk`.
        let value = unsafe { record.value_ptr() };
        return Lookup::Found(value, info.tombstone());
    }
    let previous = info.previous();
    if !store.valid_previous(previous, current) {
        return Lookup::Failed(Status::Corruption);
    }
    if previous >= begin {
        Lookup::Previous(previous)
    } else {
        Lookup::Missing
    }
}

pub(in crate::store::session) struct PendingRead<
    C,
    F,
    const ABORT: bool,
    const CHECK_OCCUPIED: bool = false,
> {
    pub ctx: C,
    pub complete: F,
    /// Index entry seen when the read went to the device; the record found
    /// is cached only if the entry is still unchanged.
    pub observed: Address,
    /// Begin-address shifts seen when the read was issued. If the chain walk
    /// runs off the log after a shift, compaction may have moved the record
    /// to the tail, so the read restarts from the index.
    pub truncations: u64,
    /// A cold read keeps the data-log boundary paired with its index lookup.
    pub cold_begin: Option<Address>,
}

impl<
    K: Key,
    V: Value,
    C: ReadContext<K, V>,
    F: FnMut(&mut C, Status),
    const ABORT: bool,
    const CHECK_OCCUPIED: bool,
> PendingOp<K, V> for PendingRead<C, F, ABORT, CHECK_OCCUPIED>
{
    fn hash(&self) -> u64 {
        self.ctx.key_hash()
    }

    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        _: &SlotId,
        mode: OpMode,
        mut disk: Option<DiskRecord>,
        _: Option<DiskPin<'_>>,
        _: &mut bool,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        let address = disk.as_ref().map_or(Address::INVALID, |disk| disk.address);
        let begin = self.cold_begin.unwrap_or_else(|| store.hlog.begin.load());
        let lookup = lookup(store, &self.ctx, &mut disk, begin);
        if self.cold_begin.is_none()
            && matches!(lookup, Lookup::Missing | Lookup::Failed(Status::IoError))
        {
            let truncations = store.truncations.load(Ordering::Acquire);
            if truncations != self.truncations {
                self.truncations = truncations;
                return Step::RetryLater {
                    marked: mode.holds_old,
                };
            }
        }
        let status = match lookup {
            Lookup::Found(_, true) => {
                if ABORT {
                    Status::Aborted
                } else {
                    Status::NotFound
                }
            }
            Lookup::Missing => Status::NotFound,
            Lookup::Found(value, false) => {
                // SAFETY: The disk buffer owns the complete immutable value.
                unsafe { self.ctx.get_from_log(value, false) };
                if store.read_cache.is_some()
                    && let Some(record) = disk
                        .as_mut()
                        .and_then(|disk| disk.record::<K, V>(store.hlog.page_size()).ok())
                {
                    let _ = store.insert_cached(self.observed, &record, false);
                }
                Status::Ok
            }
            Lookup::Previous(address) => {
                return Step::Read {
                    address,
                    len: Layout::<K, V>::min_io_size(),
                    marked: mode.holds_old,
                };
            }
            Lookup::NeedMore(len) => {
                return Step::Read {
                    address,
                    len,
                    marked: mode.holds_old,
                };
            }
            Lookup::Failed(status) => status,
        };
        (self.complete)(&mut self.ctx, status);
        Step::Done
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        _: &SlotId,
        mode: OpMode,
        disk_pin: Option<DiskPin<'_>>,
        _: &mut bool,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        loop {
            let truncations = store.truncations.load(Ordering::Acquire);
            let outcome = store.internal_read::<ABORT, CHECK_OCCUPIED, C>(
                self.ctx.key_hash(),
                &mut self.ctx,
                mode,
            );
            if matches!(outcome, Outcome::Done(Status::NotFound))
                && store.truncations.load(Ordering::Acquire) != truncations
            {
                continue;
            }
            if !outcome.pin_disk(store, disk_pin, mode, &self.ctx) {
                continue;
            }
            if let Outcome::Disk { observed, .. } = outcome {
                self.observed = observed;
                self.truncations = truncations;
            }
            return Step::from_outcome::<K, V>(outcome, |status| {
                (self.complete)(&mut self.ctx, status)
            });
        }
    }
}

pub(in crate::store::session) struct PendingRmw<C, F, const CREATE: bool, const ABORT: bool> {
    pub ctx: C,
    pub complete: F,
    pub observed: Address,
}

impl<
    K: Key,
    V: Value,
    C: RmwContext<K, V>,
    F: FnMut(&mut C, Status),
    const CREATE: bool,
    const ABORT: bool,
> PendingOp<K, V> for PendingRmw<C, F, CREATE, ABORT>
{
    fn hash(&self) -> u64 {
        self.ctx.key_hash()
    }

    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        mut disk: Option<DiskRecord>,
        disk_pin: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let address = disk.as_ref().map_or(Address::INVALID, |disk| disk.address);
        let outcome = match lookup(store, &self.ctx, &mut disk, store.hlog.begin.load()) {
            Lookup::Found(value, tombstone) => {
                // SAFETY: The disk buffer stays live through the append.
                unsafe {
                    store.rmw_from_disk::<CREATE, ABORT, C>(
                        slot,
                        &mut self.ctx,
                        mode,
                        self.observed,
                        Some((value, tombstone)),
                        Some(marked),
                        #[cfg(feature = "stats")]
                        invalidations,
                    )
                }
            }
            Lookup::Missing => {
                // SAFETY: `None` carries no pointer.
                unsafe {
                    store.rmw_from_disk::<CREATE, ABORT, C>(
                        slot,
                        &mut self.ctx,
                        mode,
                        self.observed,
                        None,
                        Some(marked),
                        #[cfg(feature = "stats")]
                        invalidations,
                    )
                }
            }
            Lookup::Previous(address) => {
                return Step::Read {
                    address,
                    len: Layout::<K, V>::min_io_size(),
                    marked: mode.holds_old,
                };
            }
            Lookup::NeedMore(len) => {
                return Step::Read {
                    address,
                    len,
                    marked: mode.holds_old,
                };
            }
            Lookup::Failed(status) => Outcome::Done(status),
        };
        if !outcome.pin_disk(store, disk_pin, mode, &self.ctx) {
            return self.retry(
                store,
                slot,
                mode,
                disk_pin,
                marked,
                #[cfg(feature = "stats")]
                invalidations,
            );
        }
        self.step(outcome)
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        disk_pin: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        loop {
            let outcome = store.internal_rmw_pending::<CREATE, ABORT, C>(
                slot,
                &mut self.ctx,
                mode,
                marked,
                #[cfg(feature = "stats")]
                invalidations,
            );
            if !outcome.pin_disk(store, disk_pin, mode, &self.ctx) {
                continue;
            }
            return self.step(outcome);
        }
    }
}

impl<C, F: FnMut(&mut C, Status), const CREATE: bool, const ABORT: bool>
    PendingRmw<C, F, CREATE, ABORT>
{
    fn step<K: Key, V: Value>(&mut self, outcome: Outcome) -> Step
    where
        C: RmwContext<K, V>,
    {
        if let Outcome::Disk { observed, .. } = outcome {
            self.observed = observed;
        }
        Step::from_outcome::<K, V>(outcome, |status| (self.complete)(&mut self.ctx, status))
    }
}

/// Hot-tier pending RMW for F2 routed operations (`CREATE = false, ABORT = true`).
///
/// When the hot lookup finishes with `NotFound` or `Aborted`, this hands off to
/// `on_fallback` and returns `Step::Park` so the entry's version and any held
/// old-side checkpoint lock stay alive in `hot.pending` across the cold-read handoff.
pub(in crate::store::session) struct PendingRoutedHotRmw<C, F> {
    pub id: u64,
    pub ctx: C,
    pub on_fallback: F,
    pub observed: Address,
    pub begin: Address,
    pub head: Address,
}

impl<K: Key, V: Value, C: RmwContext<K, V>, F: FnMut(u64, Address, Address, &mut C, Status)>
    PendingOp<K, V> for PendingRoutedHotRmw<C, F>
{
    fn hash(&self) -> u64 {
        self.ctx.key_hash()
    }

    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        mut disk: Option<DiskRecord>,
        disk_pin: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let address = disk.as_ref().map_or(Address::INVALID, |disk| disk.address);
        let outcome = match lookup(store, &self.ctx, &mut disk, store.hlog.begin.load()) {
            Lookup::Found(value, tombstone) => {
                // SAFETY: The disk buffer stays live through the append.
                unsafe {
                    store.rmw_from_disk::<false, true, C>(
                        slot,
                        &mut self.ctx,
                        mode,
                        self.observed,
                        Some((value, tombstone)),
                        Some(marked),
                        #[cfg(feature = "stats")]
                        invalidations,
                    )
                }
            }
            Lookup::Missing => {
                // SAFETY: `None` carries no pointer.
                unsafe {
                    store.rmw_from_disk::<false, true, C>(
                        slot,
                        &mut self.ctx,
                        mode,
                        self.observed,
                        None,
                        Some(marked),
                        #[cfg(feature = "stats")]
                        invalidations,
                    )
                }
            }
            Lookup::Previous(address) => {
                return Step::Read {
                    address,
                    len: Layout::<K, V>::min_io_size(),
                    marked: mode.holds_old,
                };
            }
            Lookup::NeedMore(len) => {
                return Step::Read {
                    address,
                    len,
                    marked: mode.holds_old,
                };
            }
            Lookup::Failed(status) => Outcome::Done(status),
        };
        if !outcome.pin_disk(store, disk_pin, mode, &self.ctx) {
            return self.retry(
                store,
                slot,
                mode,
                disk_pin,
                marked,
                #[cfg(feature = "stats")]
                invalidations,
            );
        }
        self.step(mode, outcome)
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        disk_pin: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        loop {
            let hash = self.ctx.key_hash();
            self.begin = store.hlog.begin.load();
            self.head = store.index.find(hash).map_or(Address::INVALID, |s| {
                store.skip_read_cache(s.entry.address())
            });
            let outcome = store.internal_rmw_pending::<false, true, C>(
                slot,
                &mut self.ctx,
                mode,
                marked,
                #[cfg(feature = "stats")]
                invalidations,
            );
            if !outcome.pin_disk(store, disk_pin, mode, &self.ctx) {
                continue;
            }
            return self.step(mode, outcome);
        }
    }
}

impl<C, F: FnMut(u64, Address, Address, &mut C, Status)> PendingRoutedHotRmw<C, F> {
    fn step<K: Key, V: Value>(&mut self, mode: OpMode, outcome: Outcome) -> Step
    where
        C: RmwContext<K, V>,
    {
        match outcome {
            Outcome::Done(status @ (Status::NotFound | Status::Aborted)) => {
                (self.on_fallback)(self.id, self.begin, self.head, &mut self.ctx, status);
                Step::Park {
                    marked: mode.holds_old,
                }
            }
            Outcome::Done(status) => {
                self.ctx.on_complete(status);
                Step::Done
            }
            Outcome::Disk {
                address,
                observed,
                marked,
            } => {
                self.observed = observed;
                Step::Read {
                    address,
                    len: Layout::<K, V>::min_io_size(),
                    marked,
                }
            }
            Outcome::RetryLater { marked } => Step::RetryLater { marked },
            Outcome::Shift => Step::RetryLater {
                marked: mode.holds_old,
            },
        }
    }
}

/// Placeholder entry kept in `Session::pending` while an external tier
/// (F2 cold read or routed publish retry) finishes.
pub(in crate::store::session) struct PendingExternal {
    pub hash: u64,
    pub on_retry: Option<Box<dyn FnMut()>>,
}

impl<K: Key, V: Value> PendingOp<K, V> for PendingExternal {
    fn hash(&self) -> u64 {
        self.hash
    }

    fn resume(
        &mut self,
        _: &FasterKvCore<K, V>,
        _: &SlotId,
        _: OpMode,
        _: Option<DiskRecord>,
        _: Option<DiskPin<'_>>,
        _: &mut bool,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        unreachable!("external pending ops do not issue hot disk reads")
    }

    fn retry(
        &mut self,
        _: &FasterKvCore<K, V>,
        _: &SlotId,
        mode: OpMode,
        _: Option<DiskPin<'_>>,
        _: &mut bool,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        if let Some(callback) = self.on_retry.as_mut() {
            callback();
        }
        Step::Park {
            marked: mode.holds_old,
        }
    }
}

pub(in crate::store::session) struct PendingUpsert<C> {
    pub ctx: C,
}

impl<K: Key, V: Value, C: UpsertContext<K, V>> PendingOp<K, V> for PendingUpsert<C> {
    fn hash(&self) -> u64 {
        self.ctx.key_hash()
    }

    fn resume(
        &mut self,
        _: &FasterKvCore<K, V>,
        _: &SlotId,
        _: OpMode,
        _: Option<DiskRecord>,
        _: Option<DiskPin<'_>>,
        _: &mut bool,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        unreachable!("blind upserts never read the device")
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        _: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let outcome = store.internal_upsert_pending(
            slot,
            &mut self.ctx,
            mode,
            marked,
            #[cfg(feature = "stats")]
            invalidations,
        );
        Step::from_outcome::<K, V>(outcome, |status| self.ctx.on_complete(status))
    }
}

pub(in crate::store::session) struct PendingDelete<C, const FORCE: bool> {
    pub ctx: C,
}

impl<K: Key, V: Value, C: DeleteContext<K>, const FORCE: bool> PendingOp<K, V>
    for PendingDelete<C, FORCE>
{
    fn hash(&self) -> u64 {
        self.ctx.key_hash()
    }

    fn resume(
        &mut self,
        _: &FasterKvCore<K, V>,
        _: &SlotId,
        _: OpMode,
        _: Option<DiskRecord>,
        _: Option<DiskPin<'_>>,
        _: &mut bool,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        unreachable!("deletes never read the device")
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        mode: OpMode,
        _: Option<DiskPin<'_>>,
        marked: &mut bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let outcome = store.internal_delete_pending::<FORCE, C>(
            slot,
            &self.ctx,
            mode,
            marked,
            #[cfg(feature = "stats")]
            invalidations,
        );
        Step::from_outcome::<K, V>(outcome, |status| self.ctx.on_complete(status))
    }
}
