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
use crate::types::record::{Layout, Record};
use crate::types::status::Status;
use std::sync::atomic::Ordering;

pub(crate) struct PendingRun<'a> {
    pub slot: &'a SlotId,
    pub mode: OpMode,
    pub disk_pin: Option<DiskPin<'a>>,
    pub marked: &'a mut bool,
}

pub(crate) trait PendingOp<K: Key, V: Value> {
    fn hash(&self) -> u64;
    /// Continues with the record read at the requested address, or `None` on I/O failure.
    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        record: Option<DiskRecord>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step;
    /// Re-runs an operation queued with `Step::RetryLater`.
    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step;
}

/// Where a disk lookup for `key` landed.
enum Lookup<K, V> {
    // The record remains valid only while the disk buffer is live.
    Found(Record<K, V>, bool),
    Previous(Address),
    Missing,
    NeedMore(usize),
    Failed(Status),
}

fn lookup<K: Key, V: Value, C: KeyContext<K>, const KEY_ONLY: bool>(
    store: &FasterKvCore<K, V>,
    ctx: &C,
    disk: &mut Option<DiskRecord>,
    begin: Address,
) -> Lookup<K, V> {
    let current = disk.as_ref().map_or(Address::INVALID, |d| d.address);
    let record = match disk.as_mut() {
        None => return Lookup::Failed(Status::IoError),
        Some(disk) => match disk.prefix::<K, V, KEY_ONLY>(store.hlog.page_size()) {
            Ok(record) => record,
            Err(DiskError::NeedMore(len)) => return Lookup::NeedMore(len),
            Err(DiskError::Corruption) => return Lookup::Failed(Status::Corruption),
        },
    };
    let info = record.info();
    // SAFETY: the record was fully written before its page was flushed.
    if unsafe { ctx.key_equals_ptr(record.key_ptr()) } {
        return Lookup::Found(record, info.tombstone());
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
    const KEY_ONLY: bool = false,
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
    const KEY_ONLY: bool,
> PendingOp<K, V> for PendingRead<C, F, ABORT, CHECK_OCCUPIED, KEY_ONLY>
{
    fn hash(&self) -> u64 {
        self.ctx.key_hash()
    }

    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        mut disk: Option<DiskRecord>,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        let mode = run.mode;
        let address = disk.as_ref().map_or(Address::INVALID, |disk| disk.address);
        let begin = self.cold_begin.unwrap_or_else(|| store.hlog.begin.load());
        let lookup = lookup::<_, _, _, KEY_ONLY>(store, &self.ctx, &mut disk, begin);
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
            Lookup::Found(_, false) if KEY_ONLY => Status::Ok,
            Lookup::Found(record, false) => {
                // SAFETY: the full lookup validated the complete immutable
                // value in the still-live disk buffer.
                unsafe { self.ctx.get_from_log(record.value_ptr(), false) };
                if store.read_cache.is_some() {
                    let _ = store.insert_cached(self.observed, &record, false);
                }
                Status::Ok
            }
            Lookup::Previous(address) => {
                return Step::Read {
                    address,
                    len: if KEY_ONLY {
                        Layout::<K, V>::min_disk_key_size()
                    } else {
                        Layout::<K, V>::min_io_size()
                    },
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
        run: PendingRun<'_>,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        let PendingRun { mode, disk_pin, .. } = run;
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

pub(in crate::store::session) struct PendingRmw<
    C,
    const CREATE: bool,
    const ROUTED: bool,
    F = fn(&mut C, Address),
> {
    pub ctx: C,
    pub on_miss: Option<F>,
    pub observed: Address,
}

impl<
    K: Key,
    V: Value,
    C: RmwContext<K, V>,
    F: FnOnce(&mut C, Address),
    const CREATE: bool,
    const ROUTED: bool,
> PendingOp<K, V> for PendingRmw<C, CREATE, ROUTED, F>
{
    fn hash(&self) -> u64 {
        self.ctx.key_hash()
    }

    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        mut disk: Option<DiskRecord>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let PendingRun {
            slot,
            mode,
            disk_pin,
            marked,
        } = run;
        let address = disk.as_ref().map_or(Address::INVALID, |disk| disk.address);
        let outcome =
            match lookup::<_, _, _, false>(store, &self.ctx, &mut disk, store.hlog.begin.load()) {
                Lookup::Found(record, tombstone) => {
                    // SAFETY: The disk buffer stays live through the append.
                    unsafe {
                        store.rmw_from_disk::<CREATE, ROUTED, C>(
                            slot,
                            &mut self.ctx,
                            mode,
                            self.observed,
                            Some((record.value_ptr(), tombstone)),
                            Some(marked),
                            #[cfg(feature = "stats")]
                            invalidations,
                        )
                    }
                }
                Lookup::Missing => {
                    // SAFETY: `None` carries no pointer.
                    unsafe {
                        store.rmw_from_disk::<CREATE, ROUTED, C>(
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
                PendingRun {
                    slot,
                    mode,
                    disk_pin,
                    marked,
                },
                #[cfg(feature = "stats")]
                invalidations,
            );
        }
        self.step(outcome)
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let PendingRun {
            slot,
            mode,
            disk_pin,
            marked,
        } = run;
        loop {
            let outcome = store.internal_rmw_pending::<CREATE, ROUTED, C>(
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

impl<C, F: FnOnce(&mut C, Address), const CREATE: bool, const ROUTED: bool>
    PendingRmw<C, CREATE, ROUTED, F>
{
    fn step<K: Key, V: Value>(&mut self, outcome: Outcome) -> Step
    where
        C: RmwContext<K, V>,
    {
        if let Outcome::Disk { observed, .. } = outcome {
            self.observed = observed;
        }
        if let Outcome::ColdMiss { head, marked } = outcome {
            self.on_miss.take().expect("cross-tier RMW")(&mut self.ctx, head);
            return Step::Park { marked };
        }
        Step::from_outcome::<K, V>(outcome, |status| self.ctx.on_complete(status))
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
        _: PendingRun<'_>,
        _: Option<DiskRecord>,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        unreachable!("blind upserts never read the device")
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let outcome = store.internal_upsert_pending(
            run.slot,
            &mut self.ctx,
            run.mode,
            run.marked,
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
        _: PendingRun<'_>,
        _: Option<DiskRecord>,
        #[cfg(feature = "stats")] _: &mut u32,
    ) -> Step {
        unreachable!("deletes never read the device")
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let outcome = store.internal_delete_pending::<FORCE, C>(
            run.slot,
            &self.ctx,
            run.mode,
            run.marked,
            #[cfg(feature = "stats")]
            invalidations,
        );
        Step::from_outcome::<K, V>(outcome, |status| self.ctx.on_complete(status))
    }
}
