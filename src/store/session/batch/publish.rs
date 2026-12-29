//! Allocation precedes the migration cut and sorted WAL stripes. Every
//! speculative allocation has a scannable invalid header until publication.

use super::plan::{Item, Plan};
use super::{BatchRoute, Session};
use crate::log::NewPageResult;
use crate::store::FasterKvCore;
use crate::store::cpr_gate::OpMode;
use crate::store::wal_hook::{BatchWalGuard, WalSyncTicket};
use crate::types::batch::Kind;
use crate::types::record::ReservationGuard;
use crate::types::{
    Address, AtomicSpanByte, Key, RecordInfo, Status, Value, WalWriteMode, WriteBatch,
    WriteBatchError,
};
use std::any::Any;
use std::sync::PoisonError;

impl<K: Key, V: Value> Plan<K, V> {
    /// `None` requests another probe, retaining successful keys on a
    /// non-WAL CAS race. Never retry a key that has already been published.
    pub(super) fn execute(
        &mut self,
        session: &Session<'_, K, V>,
        batch: &WriteBatch<K, V>,
        route: Option<&BatchRoute<'_, K, V>>,
        mode: OpMode,
        wal_mode: WalWriteMode,
    ) -> Result<Option<WalSyncTicket>, WriteBatchError> {
        let store = session.store;
        // F2 reserves a single migration cut for the append loop. Typed
        // codecs can grow beyond the WAL limit, so validate their staged
        // encoding before any logged mutation. For byte operations, stage
        // once outside the stripe and reuse the same result on growth.
        let first = self.items[0].first;
        let typed = batch.is_custom(first);
        let direct = self.single
            && route.is_none()
            && first == self.items[0].last
            && !matches!(batch.kind(first), Kind::Delete(_))
            && (!typed || store.active_wal().is_none() || wal_mode == WalWriteMode::Disabled);
        if direct && !typed {
            self.stage(store, batch, false)?;
        }
        if direct && let Some(ticket) = self.items[0].in_place(store, batch, mode, wal_mode)? {
            return Ok(Some(ticket));
        }
        if !direct || typed {
            self.stage(store, batch, route.is_some())?;
        }
        if self
            .items
            .iter()
            .all(|it| it.published || it.staged.is_none())
        {
            return Ok(Some(WalSyncTicket::noop()));
        }
        self.allocate(session, batch, mode.version)?;
        let mut order: Vec<_> = self
            .items
            .iter()
            .enumerate()
            .filter_map(|(i, it)| {
                if it.published {
                    None
                } else {
                    it.staged.as_ref().map(|s| (s.address.unwrap(), i))
                }
            })
            .collect();
        // Multiple distinct keys can share a single bucket/tag chain. A
        // reallocated key may now follow an otherwise later input record.
        order.sort_unstable_by_key(|&(address, _)| address);

        let _cut = route.map(|r| r.hot_cut.read().unwrap_or_else(PoisonError::into_inner));
        let mut wal = store.lock_batch_wal(self.items.iter().map(|it| it.key.hash), wal_mode)?;
        let mut retry = false;
        for item in self.items.iter_mut().filter(|it| !it.published) {
            if !item.current(store, &wal) {
                item.invalidate();
                retry = true;
            }
        }
        if retry {
            return Ok(None);
        }
        // Capture and validate the complete encoded size before the first
        // index CAS. Failure leaves only ordinary invalid log records.
        for &(address, i) in &order {
            let staged = self.items[i].staged.as_ref().unwrap();
            let delete = staged.image.is_none().then_some(staged.force);
            // SAFETY: allocate initialized all records in this protected epoch.
            unsafe { wal.capture(store.record(address), delete)? };
        }
        // Freeze mutable byte sources only after validation. An intervening
        // in-place writer invalidates just that key's staged post-image.
        for &(_, i) in &order {
            if !self.items[i].retire_source(store, mode) {
                self.items[i].invalidate();
                return Ok(None);
            }
        }
        for (n, &(address, i)) in order.iter().enumerate() {
            let item = &mut self.items[i];
            if !item.publish(store, address, mode, &order[..n]) {
                // WAL writers and compaction must hold this same stripe.
                // Cache-only races retry inside publish, still under the cut.
                debug_assert!(store.active_wal().is_none());
                item.invalidate();
                return Ok(None);
            }
            item.published = true;
        }
        Ok(Some(wal.commit(mode.version)))
    }

    fn allocate(
        &mut self,
        session: &Session<'_, K, V>,
        batch: &WriteBatch<K, V>,
        version: u32,
    ) -> Result<(), Status> {
        let store = session.store;
        let log = &store.hlog;
        let mut records = Vec::new();
        loop {
            records.clear();
            let read_only = log.read_only.load();
            for item in self.items.iter_mut().filter(|it| !it.published) {
                if let Some(staged) = &mut item.staged
                    && staged.address.is_none_or(|a| a < read_only)
                {
                    staged.address = None;
                    records.push((staged.size, Address::INVALID));
                }
            }
            if records.is_empty() {
                return Ok(());
            }
            match log.reserve_batch(&mut records, |from, to| {
                if let Some(cache) = &store.cold_blocks {
                    cache.retain_flushed(log, from, to);
                }
            }) {
                NewPageResult::Opened => break,
                NewPageResult::Exhausted => return Err(Status::OutOfMemory),
                NewPageResult::Wait => {
                    if log.flush_failed() {
                        return Err(Status::IoError);
                    }
                    log.try_complete_device();
                    store.epoch.protect_and_drain(session.slot());
                    std::thread::yield_now();
                }
            }
        }
        // Arm every allocation before calling even the first custom
        // initializer. Unwinding cannot strand an unscannable hole.
        let mut guards: Vec<_> = records
            .iter()
            .rev()
            .map(|&(size, address)| {
                // SAFETY: the successful tail CAS reserved these disjoint,
                // aligned allocations. This epoch protects all of them.
                unsafe { ReservationGuard::new(store.record(address), size) }
            })
            .collect();
        let mut records = records.into_iter();
        for item in self.items.iter_mut().filter(|it| !it.published) {
            let Some(staged) = &mut item.staged else {
                continue;
            };
            if staged.address.is_some() {
                continue;
            }
            let (_, address) = records.next().unwrap();
            let record = store.record(address);
            let info =
                RecordInfo::new(item.sources.entry, version, staged.image.is_none()).with_invalid();
            // SAFETY: the checked layout matches the staged key and value.
            // The record is exclusively owned until its slot CAS succeeds.
            unsafe {
                if let Some(image) = &staged.image {
                    batch.write_value(image, record.initialize_key(&item.key, staged.value_size));
                    record.publish(info);
                } else {
                    record.initialize_tombstone(info, &item.key, staged.value_size);
                }
            }
            guards.pop().unwrap().disarm();
            staged.address = Some(address);
        }
        Ok(())
    }
}

impl<K: Key, V: Value> Item<K, V> {
    fn current(&self, store: &FasterKvCore<K, V>, wal: &BatchWalGuard<'_, K, V>) -> bool {
        self.sources.current(store, self.key.hash)
            && self
                .stamp
                .is_none_or(|stamp| wal.unchanged(self.key.hash, stamp))
    }

    fn retire_source(&mut self, store: &FasterKvCore<K, V>, mode: OpMode) -> bool {
        // A successfully retired source can never be updated in place
        // again. Keep its staged output if another key needs a fresh probe.
        let Some(generation) = self.staged.as_mut().unwrap().generation.take() else {
            return true;
        };
        let address = self.sources.resident.unwrap();
        if address < store.hlog.head.load() {
            return false;
        }
        let record = store.record(address);
        let mutable = address >= store.hlog.safe_read_only()
            && store.cpr_allows_in_place(mode, address, record.info());
        // SAFETY: the record is resident under this epoch. Only the atomic
        // generation word in its fixed header is accessed.
        let value = unsafe { &*record.value_ptr() } as &dyn Any;
        value
            .downcast_ref::<AtomicSpanByte>()
            .unwrap()
            .retire_for_copy(generation, mutable)
    }

    fn in_place(
        &self,
        store: &FasterKvCore<K, V>,
        batch: &WriteBatch<K, V>,
        mode: OpMode,
        wal_mode: WalWriteMode,
    ) -> Result<Option<WalSyncTicket>, WriteBatchError> {
        let Some(address) = self.sources.resident else {
            return Ok(None);
        };
        if address < store.hlog.read_only.load() {
            return Ok(None);
        }
        let record = store.record(address);
        let mut wal = store.lock_batch_wal(std::iter::once(self.key.hash), wal_mode)?;
        let info = record.info();
        if info.tombstone()
            || !store.cpr_allows_in_place(mode, address, info)
            || !self.current(store, &wal)
        {
            return Ok(None);
        }
        let staged = self
            .staged
            .as_ref()
            .map(|s| (s.image.as_ref().expect("live post-image"), s.generation));
        // SAFETY: the complete mutable value is epoch-protected, admitted
        // for this CPR version and, when enabled, protected by its stripe.
        if !unsafe { batch.try_atomic(self.first, record.value_ptr(), staged) } {
            return Ok(None);
        }
        // SAFETY: a successful atomic update leaves an initialized post-image.
        unsafe { wal.capture(record, None)? };
        Ok(Some(wal.commit(mode.version)))
    }

    fn publish(
        &self,
        store: &FasterKvCore<K, V>,
        address: Address,
        mode: OpMode,
        published: &[(Address, usize)],
    ) -> bool {
        let record = store.record(address);
        let delete = self.staged.as_ref().unwrap().image.is_none();
        loop {
            let slot = store.index.find_or_create(self.key.hash);
            let mut previous = store.skip_and_invalidate(slot.entry.address(), &self.key);
            // GC may have retired the observed chain after the pre-check.
            // Compare both addresses against the same logical begin so a
            // cleared slot and the retired head are equivalent.
            let begin = store.hlog.begin.load();
            if previous < begin {
                previous = Address::INVALID;
            }
            let expected = if self.sources.entry < begin {
                Address::INVALID
            } else {
                self.sources.entry
            };
            if previous != expected
                && published
                    .binary_search_by_key(&previous, |&(a, _)| a)
                    .is_err()
            {
                return false;
            }
            debug_assert!(previous < address);
            // SAFETY: this is a complete, protected and still unlinked
            // allocation. A cache CAS can change the slot but not the bytes.
            unsafe { record.publish(RecordInfo::new(previous, mode.version, delete)) };
            if slot.try_update(address) {
                return true;
            }
            record.set_invalid();
        }
    }
}
