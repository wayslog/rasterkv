//! Phased prefetch. A hot tombstone is a definitive miss. Only keys
//! absent from the entire hot chain are passed to the cold reader.

use super::plan::{BatchKey, Item, Plan};
use super::{BatchRoute, Session};
use crate::common::reclaim::pin_for_disk;
use crate::store::FasterKvCore;
use crate::store::session::Entry;
use crate::store::session::pending::{PendingRead, Step};
use crate::store::session::reservation::ColdValueBuf;
use crate::types::batch::Kind;
use crate::types::kv::delegate_key_context;
use crate::types::record::Layout;
use crate::types::{
    Address, AtomicSpanByte, Key, ReadContext, SpanByte, Status, Value, WriteBatch,
};
use std::any::TypeId;
use std::cell::Cell;
use std::rc::Rc;

struct ReadResult<V> {
    status: Cell<Status>,
    value: Cell<Option<ColdValueBuf<V>>>,
}

/// Private to batch routing. User requests never receive these completions.
pub(crate) struct BatchRead<K, V> {
    key: BatchKey<K>,
    result: Rc<ReadResult<V>>,
}

impl<K, V> Clone for BatchRead<K, V> {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
            result: self.result.clone(),
        }
    }
}

delegate_key_context!([K: Key, V] BatchRead<K,V> => |self| self.key);

impl<K: Key, V: Value> ReadContext<K, V> for BatchRead<K, V> {
    fn get(&mut self, _: &V) {
        unreachable!("batch reads provide the full inline allocation")
    }

    unsafe fn get_from_log(&mut self, value: *const V, _: bool) {
        // SAFETY: this internal context is only issued for immutable device
        // buffers and append-only cold records. Copy before the epoch ends.
        self.result
            .value
            .set(Some(unsafe { ColdValueBuf::copy(value, None) }));
    }

    fn on_complete(&mut self, status: Status) {
        self.result.status.set(status);
    }
}

#[derive(Default)]
enum Fetch<V> {
    #[default]
    Unissued,
    Issued(Rc<ReadResult<V>>),
    Done(Status, Option<ColdValueBuf<V>>),
}

impl<V> Fetch<V> {
    fn start<K>(&mut self, key: &BatchKey<K>) -> BatchRead<K, V> {
        let result = Rc::new(ReadResult {
            status: Cell::new(Status::Pending),
            value: Cell::new(None),
        });
        *self = Self::Issued(result.clone());
        BatchRead {
            key: key.clone(),
            result,
        }
    }

    fn poll(&mut self) -> Status {
        match self {
            Self::Unissued => Status::NotFound,
            Self::Issued(result) => {
                let status = result.status.get();
                if status != Status::Pending {
                    *self = Self::Done(status, result.value.take());
                }
                status
            }
            Self::Done(status, _) => *status,
        }
    }

    fn pending(&self) -> bool {
        matches!(self, Self::Issued(result) if result.status.get() == Status::Pending)
    }
}

pub(super) struct Sources<V> {
    pub(super) entry: Address,
    begin: Address,
    pub(super) resident: Option<Address>,
    tombstone: bool,
    present: bool,
    need_cold: bool,
    hot: Fetch<V>,
    cold: Fetch<V>,
}

impl<V> Default for Sources<V> {
    fn default() -> Self {
        Self {
            entry: Address::INVALID,
            begin: Address::INVALID,
            resident: None,
            tombstone: false,
            present: false,
            need_cold: false,
            hot: Fetch::Unissued,
            cold: Fetch::Unissued,
        }
    }
}

impl<V: Value> Sources<V> {
    pub(super) fn present(&self) -> bool {
        self.present
    }

    pub(super) fn pending_hot(&self) -> bool {
        self.hot.pending()
    }

    pub(super) fn pending(&self) -> bool {
        self.pending_hot() || self.cold.pending()
    }

    pub(super) fn value<K: Key>(&mut self, store: &FasterKvCore<K, V>) -> Option<*const V> {
        if self.tombstone {
            return None;
        }
        if let Some(address) = self.resident {
            // SAFETY: this attempt observed a live published record under
            // the same epoch. No suspension can reach value materialization.
            return Some(unsafe { store.record(address).value_ptr() });
        }
        match (&mut self.hot, &mut self.cold) {
            (Fetch::Done(_, Some(v)), _) | (_, Fetch::Done(_, Some(v))) => Some(v.as_ptr()),
            _ => None,
        }
    }

    pub(super) fn current<K: Key>(&self, store: &FasterKvCore<K, V>, hash: u64) -> bool {
        let begin = store.hlog.begin.load();
        self.begin == begin
            && self.entry == logical_head(store, hash, begin)
            && self.resident.is_none_or(|a| {
                a < store.hlog.head.load() || store.record(a).info().tombstone() == self.tombstone
            })
    }
}

pub(super) fn logical_head<K: Key, V: Value>(
    store: &FasterKvCore<K, V>,
    hash: u64,
    begin: Address,
) -> Address {
    let head = store.index.find(hash).map_or(Address::INVALID, |slot| {
        store.skip_read_cache(slot.entry.address())
    });
    if head < begin { Address::INVALID } else { head }
}

impl<K: Key, V: Value> Item<K, V> {
    fn probe(
        &mut self,
        session: &mut Session<'_, K, V>,
        kind: Kind,
        single: bool,
        routed: bool,
        version: u32,
    ) -> Result<bool, Status> {
        let store = session.store;
        let hash = self.key.hash;
        let begin = store.hlog.begin.load();
        let entry = logical_head(store, hash, begin);
        if self.sources.begin != begin || self.sources.entry != entry {
            self.invalidate();
        } else if self.staged.is_some() {
            return Ok(true);
        }
        self.stamp = (entry >= store.hlog.safe_read_only()
            && matches!(kind, Kind::Rmw(_) | Kind::Delete(_)))
        .then(|| store.wal_rmw_stamp(true, hash));
        let source = &mut self.sources;
        source.entry = entry;
        source.begin = begin;
        let needs_value = matches!(kind, Kind::Rmw(_));
        let check_delete = self.check_delete && !routed;
        let try_in_place = matches!(kind, Kind::Put) && single && !routed;
        if !needs_value && !check_delete && !try_in_place {
            return Ok(true);
        }
        let head = store.hlog.head.load().max(begin);
        let (address, record) = store.trace_back(&self.key, source.entry, head);
        source.present = address >= begin;
        source.resident = record.map(|_| address);
        source.tombstone = record.is_some_and(|r| r.info().tombstone());
        source.present &= !source.tombstone;
        if try_in_place || source.tombstone {
            return Ok(true);
        }
        if record.is_some() {
            // A writer may still own an in-place update in the fuzzy region.
            // Retry after an epoch refresh rather than reading unstable bytes.
            return Ok(check_delete
                || address >= store.hlog.read_only.load()
                || address < store.hlog.safe_read_only());
        }
        if address >= begin && matches!(source.hot, Fetch::Unissued) {
            if !pin_for_disk(session.disk_pin, &store.hlog.begin, address) {
                return Ok(false);
            }
            let read = source.hot.start(&self.key);
            // A disk chain can end in a tombstone or contain only other
            // keys with the same hash tag. Inspect just the key prefixes
            // for an unforced delete, without fetching or caching values.
            if check_delete {
                session.issue_batch_read::<true>(read, version, address, source.entry, begin);
            } else {
                session.issue_batch_read::<false>(read, version, address, source.entry, begin);
            }
        }
        match source.hot.poll() {
            Status::Pending => return Ok(false),
            Status::Ok => source.present = true,
            Status::Aborted => source.present = false,
            Status::NotFound => {
                source.present = false;
                source.need_cold = needs_value;
            }
            error => return Err(error),
        }
        Ok(true)
    }
}

impl<K: Key, V: Value> Plan<K, V> {
    pub(super) fn prefetch(
        &mut self,
        session: &mut Session<'_, K, V>,
        batch: &WriteBatch<K, V>,
        route: &mut Option<BatchRoute<'_, K, V>>,
        version: u32,
        serial: u64,
    ) -> Result<bool, Status> {
        if self.items.iter().any(|it| it.sources.pending()) {
            return Ok(false);
        }
        let mut ready = true;
        for item in self.items.iter_mut().filter(|it| !it.published) {
            ready &= item.probe(
                session,
                batch.kind(item.first),
                self.single,
                route.is_some(),
                version,
            )?;
        }
        // A generic value can support arbitrary in-place mutation and has no
        // mandatory seqlock. For an append-only RMW, close its source using
        // the existing read-only boundary before copying. The common byte
        // types either never change or provide their own generation. WAL
        // stores protect arbitrary values with the stripe sequence instead.
        let store = session.store;
        while ready
            && store.active_wal().is_none()
            && TypeId::of::<V>() != TypeId::of::<SpanByte>()
            && TypeId::of::<V>() != TypeId::of::<AtomicSpanByte>()
            && self.items.iter().any(|it| {
                !it.published
                    && (route.is_some() || !self.single || it.first != it.last)
                    && matches!(batch.kind(it.first), Kind::Rmw(_))
                    && it.sources.present
                    && it
                        .sources
                        .resident
                        .is_some_and(|a| a >= store.hlog.safe_read_only())
            })
        {
            store.hlog.shift_read_only_to(store.hlog.tail());
            store.epoch.protect_and_drain(session.slot());
            // Re-probe every address after refreshing the epoch.
            for item in self.items.iter_mut().filter(|it| !it.published) {
                ready &= item.probe(
                    session,
                    batch.kind(item.first),
                    self.single,
                    route.is_some(),
                    version,
                )?;
            }
        }
        if ready && let Some(route) = route {
            for item in self
                .items
                .iter_mut()
                .filter(|it| !it.published && it.sources.need_cold)
            {
                let cold = &mut item.sources.cold;
                if matches!(cold, Fetch::Unissued) {
                    let mut read = cold.start(&item.key);
                    let status = (route.read)(&mut read, serial);
                    if status != Status::Pending {
                        read.on_complete(status);
                    }
                }
                match cold.poll() {
                    Status::Pending => ready = false,
                    Status::Ok | Status::NotFound => {}
                    error => return Err(error),
                }
            }
        }
        Ok(ready)
    }
}

impl<K: Key, V: Value> Session<'_, K, V> {
    fn issue_batch_read<const KEY_ONLY: bool>(
        &mut self,
        ctx: BatchRead<K, V>,
        version: u32,
        address: Address,
        observed: Address,
        begin: Address,
    ) {
        let id = self.reserve_pending_id();
        // The parent reservation owns every CPR mark, including while a
        // device read hands off to the cold store or waits to be retried.
        let op = PendingRead::<_, _, true, false, KEY_ONLY> {
            ctx,
            complete: |ctx: &mut BatchRead<K, V>, status| ctx.on_complete(status),
            observed,
            cold_begin: Some(begin),
            truncations: 0,
        };
        self.advance(
            id,
            Entry {
                op: Box::new(op),
                version,
                marked: false,
                parked: false,
                awaiting_io: false,
                #[cfg(feature = "stats")]
                tracked: None,
            },
            Step::Read {
                address,
                len: if KEY_ONLY {
                    Layout::<K, V>::min_disk_key_size()
                } else {
                    Layout::<K, V>::min_io_size()
                },
                marked: false,
            },
        );
    }
}
