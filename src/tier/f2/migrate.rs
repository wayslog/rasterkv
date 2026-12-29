//! Hot-to-cold and cold-to-cold live record liveness checks and migration.

use super::F2Session;
use crate::store::maintenance::CompactionWork;
use crate::store::scan::{LogBuffering, ScannedRecord};
use crate::store::session::pending::{DiskError, DiskRecord};
use crate::store::{FasterKv, Session, Status};
use crate::tier::cold_index::{ColdIndexEntry, ColdIndexOutcome, ColdIndexResult};
use crate::tier::cold_store::ColdStoreSession;
use crate::types::address::Address;
use crate::types::kv::{Key, KeyContext, UpsertContext, Value, ValueSlot};
use crate::types::record::{AlignedCellBlock, Layout, Record};
use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::mpsc;

struct MigrateScratch {
    lookup_result: Rc<Cell<Option<ColdIndexResult>>>,
    copy_status: Rc<Cell<Option<Status>>>,
}

impl MigrateScratch {
    fn new() -> Self {
        Self {
            lookup_result: Rc::new(Cell::new(None)),
            copy_status: Rc::new(Cell::new(None)),
        }
    }
}

fn migrate_hot_record<K: Key, V: Value>(
    session: &mut F2Session<'_, K, V>,
    record: &ScannedRecord<'_, K, V>,
    serial: &mut u64,
    scratch: &MigrateScratch,
) -> Result<(), Status> {
    if record.info.invalid() {
        return Ok(());
    }
    *serial += 1;
    let key_ptr = record.key_ptr();
    // SAFETY: `record` holds a complete, aligned, live scanned key.
    let hash = unsafe { K::hash_ptr(key_ptr) };
    let origin = record.address;
    let head = session.with_hot(|hot| hot.store().skip_read_cache(hot.raw_head(hash)));
    // SAFETY: `key_ptr` stays valid for the duration of `is_live`.
    if !unsafe { is_live(session.hot(), key_ptr, origin, head) }? {
        return Ok(());
    }
    // SAFETY: `key_ptr` stays valid while `record` is borrowed.
    unsafe {
        migrate_record(
            session.cold_mut(),
            hash,
            key_ptr,
            origin,
            record.info.tombstone(),
            record.raw_ptr(),
            *serial,
            true,
            scratch,
        )
    }
}

fn migrate_cold_record<K: Key, V: Value>(
    cold: &mut ColdStoreSession<'_, K, V>,
    record: &ScannedRecord<'_, K, V>,
    serial: &mut u64,
    scratch: &MigrateScratch,
) -> Result<(), Status> {
    if record.info.invalid() {
        return Ok(());
    }
    *serial += 1;
    let key_ptr = record.key_ptr();
    // SAFETY: `record` holds a complete, aligned, live scanned key.
    let hash = unsafe { K::hash_ptr(key_ptr) };
    let origin = record.address;
    // SAFETY: `key_ptr` stays valid while `record` is borrowed.
    unsafe {
        migrate_record(
            cold,
            hash,
            key_ptr,
            origin,
            record.info.tombstone(),
            record.raw_ptr(),
            *serial,
            false,
            scratch,
        )
    }
}

pub(super) fn copy_pages_hot_single<K: Key, V: Value>(
    session: &mut F2Session<'_, K, V>,
    source: &FasterKv<K, V>,
    begin: Address,
    until: Address,
) -> Result<(), Status> {
    let mut iter = source.scan_records(begin, until, LogBuffering::SinglePage);
    let scratch = MigrateScratch::new();
    let mut serial = 0;
    while let Some(record) = iter.next_record()? {
        migrate_hot_record(session, &record, &mut serial, &scratch)?;
    }
    Ok(())
}

pub(super) fn copy_pages_cold_single<K: Key, V: Value>(
    cold: &mut ColdStoreSession<'_, K, V>,
    source: &FasterKv<K, V>,
    begin: Address,
    until: Address,
) -> Result<(), Status> {
    let mut iter = source.scan_records(begin, until, LogBuffering::SinglePage);
    let scratch = MigrateScratch::new();
    let mut serial = 0;
    while let Some(record) = iter.next_record()? {
        migrate_cold_record(cold, &record, &mut serial, &scratch)?;
    }
    Ok(())
}

pub(super) fn copy_pages_hot<K: Key, V: Value>(
    session: &mut F2Session<'_, K, V>,
    source: &FasterKv<K, V>,
    work: &CompactionWork,
) -> Result<(), Status> {
    let mut scan = source.scan(work.begin, work.until);
    let scratch = MigrateScratch::new();
    let mut serial = 0;
    while let Some(start) = work.claim() {
        scan.seek(start);
        let Some(mut page) = scan.next_page()? else {
            break;
        };
        for record in page.records() {
            migrate_hot_record(session, &record, &mut serial, &scratch)?;
        }
        if let Some(status) = page.error() {
            return Err(status);
        }
    }
    Ok(())
}

pub(super) fn copy_pages_cold<K: Key, V: Value>(
    cold: &mut ColdStoreSession<'_, K, V>,
    source: &FasterKv<K, V>,
    work: &CompactionWork,
) -> Result<(), Status> {
    let mut scan = source.scan(work.begin, work.until);
    let scratch = MigrateScratch::new();
    let mut serial = 0;
    while let Some(start) = work.claim() {
        scan.seek(start);
        let Some(mut page) = scan.next_page()? else {
            break;
        };
        for record in page.records() {
            migrate_cold_record(cold, &record, &mut serial, &scratch)?;
        }
        if let Some(status) = page.error() {
            return Err(status);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn migrate_record<K: Key, V: Value>(
    cold: &mut ColdStoreSession<'_, K, V>,
    hash: u64,
    key: *const K,
    origin: Address,
    tombstone: bool,
    raw_record: (*const u64, usize),
    serial: u64,
    hot_source: bool,
    scratch: &MigrateScratch,
) -> Result<(), Status> {
    let (raw_ptr, word_len) = raw_record;
    loop {
        debug_assert_eq!(Rc::strong_count(&scratch.lookup_result), 1);
        scratch.lookup_result.set(None);
        let result = cold.lookup_head(hash, serial, {
            let completed = scratch.lookup_result.clone();
            move |result| completed.set(Some(result))
        });
        let result = if result == Err(Status::Pending) {
            cold.complete_pending(true);
            scratch
                .lookup_result
                .take()
                .expect("cold index lookup completed")
        } else {
            result
        };
        let ColdIndexOutcome::Entry(expected) = result? else {
            unreachable!("lookup cannot conflict");
        };
        if !hot_source {
            let ColdIndexEntry::Published(head) = expected else {
                return Ok(());
            };
            // SAFETY: caller guarantees `key` stays live through this call.
            if !unsafe { is_live(cold.data_session(), key, origin, head) }? {
                return Ok(());
            }
        }
        debug_assert_eq!(Rc::strong_count(&scratch.copy_status), 1);
        scratch.copy_status.set(None);
        let mut copy = MigrationRecord::<K, V> {
            words: MigrationWords::Borrowed(raw_ptr, word_len),
            status: scratch.copy_status.clone(),
            types: PhantomData,
        };
        let status = cold.copy_if_head(&mut copy, expected, tombstone, serial);
        let status = if status == Status::Pending {
            cold.complete_pending(true);
            copy.status.take().expect("cold copy completed")
        } else {
            status
        };
        match status {
            Status::Ok => return Ok(()),
            Status::Aborted => continue,
            status => return Err(status),
        }
    }
}

/// Tests whether the source is reachable and no later record shadows it.
/// The foreground may publish newer hot records after this check; those
/// records stay above the cutoff and take precedence over the cold copy.
unsafe fn is_live<K: Key, V: Value>(
    session: &Session<'_, K, V>,
    key: *const K,
    origin: Address,
    mut cursor: Address,
) -> Result<bool, Status> {
    let store = session.store();
    while cursor > origin {
        {
            let _epoch = session.epoch_scope();
            let head = store.hlog().head.load();
            while cursor > origin && cursor >= head {
                let record = store.record(cursor);
                // SAFETY: The epoch protects the published record; caller keeps `key` live.
                if unsafe { K::eq_ptr(record.key_ptr(), key) } {
                    return Ok(false);
                }
                let prev = record.info().previous();
                if !store.valid_previous(prev, cursor) {
                    return Err(Status::Corruption);
                }
                cursor = prev;
            }
        }
        if cursor > origin {
            let mut len = Layout::<K, V>::min_io_size();
            loop {
                let (tx, rx) = mpsc::channel();
                store
                    .hlog()
                    .read_async(cursor, len, Box::new(move |result| drop(tx.send(result))));
                let bytes = store
                    .hlog()
                    .device
                    .wait_for_completion(rx)
                    .map_err(|_| Status::IoError)?
                    .map_err(|_| Status::IoError)?;
                if bytes.len() != len {
                    return Err(Status::IoError);
                }
                let mut disk = DiskRecord::new_aligned(bytes, cursor, Layout::<K, V>::RECORD_ALIGN);
                match disk.record::<K, V>(store.hlog().page_size()) {
                    Ok(record) => {
                        // SAFETY: The owned disk record has a validated key.
                        if unsafe { K::eq_ptr(record.key_ptr(), key) } {
                            return Ok(false);
                        }
                        let prev = record.info().previous();
                        if !store.valid_previous(prev, cursor) {
                            return Err(Status::Corruption);
                        }
                        cursor = prev;
                        break;
                    }
                    Err(DiskError::NeedMore(needed)) => len = needed,
                    Err(DiskError::Corruption) => return Err(Status::Corruption),
                }
            }
        }
    }
    Ok(cursor == origin)
}

enum MigrationWords {
    Borrowed(*const u64, usize),
    Owned(Rc<[AlignedCellBlock]>),
}

impl Clone for MigrationWords {
    fn clone(&self) -> Self {
        match *self {
            Self::Borrowed(ptr, word_len) => {
                let blocks = word_len.div_ceil(8);
                let mut vec: Vec<AlignedCellBlock> = Vec::with_capacity(blocks);
                for _ in 0..blocks {
                    vec.push(AlignedCellBlock(std::array::from_fn(|_| {
                        UnsafeCell::new(0)
                    })));
                }
                if word_len > 0 {
                    // SAFETY: `AlignedCellBlock` is 64-byte aligned, owns `blocks * 64 >= word_len * 8`
                    // writable bytes with `SharedReadWrite` provenance, and `ptr` points to
                    // `word_len * 8` readable bytes of the live scan record without forming `&[u64]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            ptr.cast::<u8>(),
                            vec.as_mut_ptr().cast::<u8>(),
                            word_len * 8,
                        );
                    }
                }
                Self::Owned(Rc::from(vec))
            }
            Self::Owned(ref rc) => Self::Owned(Rc::clone(rc)),
        }
    }
}

struct MigrationRecord<K, V> {
    words: MigrationWords,
    status: Rc<Cell<Option<Status>>>,
    types: PhantomData<(K, V)>,
}

impl<K, V> Clone for MigrationRecord<K, V> {
    fn clone(&self) -> Self {
        Self {
            words: self.words.clone(),
            status: self.status.clone(),
            types: PhantomData,
        }
    }
}

impl<K: Key, V: Value> MigrationRecord<K, V> {
    fn as_ptr(&self) -> *mut u8 {
        match &self.words {
            MigrationWords::Borrowed(ptr, _) => ptr.cast_mut().cast::<u8>(),
            MigrationWords::Owned(rc) => {
                if rc.is_empty() {
                    std::ptr::NonNull::<AlignedCellBlock>::dangling()
                        .as_ptr()
                        .cast::<u8>()
                } else {
                    // Derive from the full `&[AlignedCellBlock]` slice (not `rc[0]`)
                    // so `SharedReadWrite` provenance spans all `rc.len() * 64` bytes.
                    rc.as_ptr().cast::<u8>().cast_mut()
                }
            }
        }
    }

    fn record(&self) -> Record<K, V> {
        // SAFETY: `as_ptr()` yields a record-aligned pointer with `SharedReadWrite`
        // provenance over the complete borrowed or owned record allocation.
        unsafe { Record::from_ptr(self.as_ptr()) }
    }
}

// SAFETY: The context borrows or owns a complete aligned key through all pending clones.
unsafe impl<K: Key, V: Value> KeyContext<K> for MigrationRecord<K, V> {
    fn key(&self) -> &K {
        // SAFETY: The scan key lives as long as this context.
        unsafe { &*self.record().key_ptr() }
    }

    fn key_hash(&self) -> u64 {
        // SAFETY: `key_ptr` retains full-record provenance.
        unsafe { K::hash_ptr(self.record().key_ptr()) }
    }

    fn key_size(&self) -> u32 {
        // SAFETY: `key_ptr` points to the initialized key header.
        unsafe { K::size_ptr(self.record().key_ptr()) }
    }

    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: both pointers reference complete, aligned, initialized keys.
        unsafe { K::eq_ptr(stored, self.record().key_ptr()) }
    }

    unsafe fn write_key(&self, dst: *mut K) {
        // SAFETY: The raw allocation includes the entire key, and the caller
        // supplied a disjoint destination of that same size.
        unsafe {
            let key_ptr = self.record().key_ptr();
            let size = K::size_ptr(key_ptr) as usize;
            std::ptr::copy_nonoverlapping(key_ptr.cast::<u8>(), dst.cast::<u8>(), size);
        }
    }
}

// SAFETY: put copies the complete immutable value to its unpublished slot.
unsafe impl<K: Key, V: Value> UpsertContext<K, V> for MigrationRecord<K, V> {
    fn value_size(&self) -> u32 {
        // SAFETY: The value header is part of the owned scan record.
        unsafe { V::size_ptr(self.record().value_ptr()) }
    }

    fn put(&mut self, mut slot: ValueSlot<'_, V>) {
        // SAFETY: Both disjoint ranges contain the full value allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.record().value_ptr().cast::<u8>(),
                slot.as_mut_ptr().cast::<u8>(),
                slot.len() as usize,
            );
        }
    }

    fn put_atomic(&mut self, _: &V) -> bool {
        false
    }

    fn on_complete(&mut self, status: Status) {
        self.status.set(Some(status));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::bytes::{AtomicSpanByte, BytesUpsert, SpanByteKey};
    use crate::types::record::RecordInfo;

    #[test]
    fn migration_words_owned_over_64_bytes_preserves_full_provenance() {
        let key_bytes = vec![b'k'; 96];
        let val_bytes = vec![b'v'; 128];
        let mut up = BytesUpsert::<AtomicSpanByte>::new(key_bytes.clone(), val_bytes.clone())
            .with_min_capacity(144);
        let key_size = up.key_size();
        let val_size = up.value_size();
        let total_size = Layout::<SpanByteKey, AtomicSpanByte>::size(key_size, val_size) as usize;
        assert!(total_size > 192);

        let blocks = total_size.div_ceil(64);
        let mut src_buf: Vec<AlignedCellBlock> = (0..blocks)
            .map(|_| AlignedCellBlock(std::array::from_fn(|_| UnsafeCell::new(0))))
            .collect();
        let src_ptr = src_buf.as_mut_ptr().cast::<u8>();
        // SAFETY: `src_buf` is 64-byte aligned and holds `total_size` writable bytes.
        let src_record = unsafe { Record::<SpanByteKey, AtomicSpanByte>::from_ptr(src_ptr) };
        // SAFETY: fresh exclusive buffer; initializes key, value, and header.
        unsafe {
            let slot = src_record.initialize_key(&up, val_size);
            up.put(slot);
            src_record.publish(RecordInfo::new(Address::INVALID, 1, false));
        }

        // Transition from `Borrowed` to `Owned(Rc<[AlignedCellBlock]>)` via `Clone`.
        let borrowed = MigrationRecord::<SpanByteKey, AtomicSpanByte> {
            words: MigrationWords::Borrowed(src_ptr.cast::<u64>(), total_size / 8),
            status: Rc::new(Cell::new(None)),
            types: PhantomData,
        };
        let mut owned = borrowed.clone();
        drop(borrowed);
        drop(src_buf);

        // Exercise every KeyContext & UpsertContext method beyond byte 64 under Miri.
        assert_eq!(owned.key_size(), key_size);
        assert_eq!(owned.key_hash(), up.key_hash());
        assert_eq!(owned.value_size(), val_size);
        // SAFETY: `owned` holds a complete aligned key.
        assert!(unsafe { up.key_equals_ptr(owned.record().key_ptr()) });
        // SAFETY: `owned` holds a complete aligned key.
        assert!(unsafe { owned.key_equals_ptr(owned.record().key_ptr()) });

        let mut dst_buf: Vec<AlignedCellBlock> = (0..blocks)
            .map(|_| AlignedCellBlock(std::array::from_fn(|_| UnsafeCell::new(0))))
            .collect();
        let dst_ptr = dst_buf.as_mut_ptr().cast::<u8>();
        // SAFETY: `dst_buf` is 64-byte aligned and holds `total_size` writable bytes.
        let dst_record = unsafe { Record::<SpanByteKey, AtomicSpanByte>::from_ptr(dst_ptr) };
        // SAFETY: fresh exclusive destination buffer.
        unsafe {
            let dst_slot = dst_record.initialize_key(&owned, owned.value_size());
            owned.put(dst_slot);
            dst_record.publish(RecordInfo::new(Address::INVALID, 1, false));
            assert_eq!(SpanByteKey::as_bytes_ptr(dst_record.key_ptr()), key_bytes);
            assert_eq!(
                AtomicSpanByte::snapshot_ptr(dst_record.value_ptr()),
                val_bytes
            );
        }
    }
}
