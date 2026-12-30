use super::*;
use crate::types::{AtomicSpanByte, KeyContext, Status, ValueSlot};
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn shared_handles_observe_one_whole_batch_result() {
    fn shareable<T: Send + Sync>() {}
    shareable::<WriteBatch>();
    shareable::<WriteBatch<SpanByteKey, AtomicSpanByte>>();
    shareable::<WriteBatch<u64, AtomicU64>>();
    shareable::<BatchSubmit>();
    shareable::<BatchHandle>();
    assert_eq!(WriteOptions::new().wal_mode, WalWriteMode::StoreDefault);
    let submit = BatchSubmit::Done(Status::Ok);
    assert_eq!(submit.status(), Status::Ok);
    assert!(!submit.is_pending());
    for status in [
        Status::Ok,
        Status::NotFound,
        Status::Aborted,
        Status::OutOfMemory,
        Status::IoError,
        Status::Corruption,
        Status::InvalidArgument,
    ] {
        let handle = BatchHandle::pending();
        let submit = BatchSubmit::Pending(handle.clone());
        assert!(handle.is_pending() && submit.is_pending());
        std::thread::spawn(move || handle.finish(status))
            .join()
            .unwrap();
        assert_eq!(submit.status(), status);
        assert!(!submit.is_pending());
    }
}

#[test]
fn errors_preserve_engine_status_and_explain_limits() {
    for (error, status, message) in [
        (WriteBatchError::NoSavePoint, Status::NotFound, "save point"),
        (
            WriteBatchError::WalSyncUnavailable,
            Status::InvalidArgument,
            "WAL",
        ),
        (
            WriteBatchError::from(Status::IoError),
            Status::IoError,
            "IoError",
        ),
        (
            WriteBatchError::RecordTooLarge {
                op_index: 15,
                record_bytes: 80,
                page_bytes: 64,
            },
            Status::InvalidArgument,
            "operation 15",
        ),
        (
            WriteBatchError::BatchTooLarge {
                batch_bytes: 256,
                limit_bytes: 128,
            },
            Status::InvalidArgument,
            "128-byte",
        ),
    ] {
        let e: &dyn std::error::Error = &error;
        assert!(e.to_string().contains(message));
        assert_eq!(error.to_status(), status);
    }
}

#[derive(Default)]
struct Visit(Vec<Vec<u8>>);
impl WriteBatchHandler for Visit {
    fn put(&mut self, key: &[u8], value: &[u8]) {
        self.0.push([key, b"=", value].concat());
    }
    fn delete(&mut self, key: &[u8]) {
        self.0.push([b"-".as_slice(), key].concat());
    }
    fn rmw(&mut self, key: &[u8], initial: &[u8]) {
        self.0.push([key, b"+", initial].concat());
    }
    fn custom_op(&mut self, index: usize) {
        self.0.push(format!("custom-{index}").into_bytes());
    }
}

#[derive(Clone)]
struct EmptyDelete;

// SAFETY: the empty key has exactly its fixed header size.
unsafe impl KeyContext<SpanByteKey> for EmptyDelete {
    fn key(&self) -> &SpanByteKey {
        &SpanByteKey::EMPTY
    }
}
// SAFETY: both byte layouts support an empty value of header size.
unsafe impl DeleteContext<SpanByteKey> for EmptyDelete {}

#[test]
fn nested_save_points_restore_every_table_and_iteration_preserves_order() {
    let mut batch = WriteBatch::<SpanByteKey, AtomicSpanByte>::with_capacity(1024);
    batch.put_with_min_capacity(b"a", b"old", 64);
    batch.set_save_point();
    batch.delete(b"a");
    batch.delete_context(EmptyDelete);
    batch.rmw_with_min_capacity(b"a", b"b", |_| panic!("iteration executed RMW"), 32);
    batch.set_save_point();
    batch.rmw(b"a", b"other", <[u8]>::to_vec);
    batch.delete_context_with_options(
        EmptyDelete,
        DeleteOptions {
            force_tombstone: true,
        },
    );
    batch.set_save_point();
    batch.put(b"b", b"c");
    batch.pop_save_point().unwrap();
    assert_eq!(batch.len(), 7);
    batch.rollback_to_save_point().unwrap();
    let mut visit = Visit::default();
    batch.iterate(&mut visit);
    assert_eq!(
        visit.0,
        [
            b"a=old".to_vec(),
            b"-a".to_vec(),
            b"custom-2".to_vec(),
            b"a+b".to_vec()
        ]
    );
    assert_eq!(batch.contexts.len(), 1);
    assert_eq!(batch.updates.len(), 1);
    assert_eq!(batch.data_size(), 7);
    batch.rollback_to_save_point().unwrap();
    assert_eq!(batch.len(), 1);
    assert_eq!(batch.data_size(), 4);
    assert_eq!(
        batch.rollback_to_save_point(),
        Err(WriteBatchError::NoSavePoint)
    );
    batch.set_save_point();
    batch.clear();
    assert_eq!(batch.pop_save_point(), Err(WriteBatchError::NoSavePoint));
    assert!(batch.is_empty());
    assert!(batch.arena.capacity() >= 1024);
}

#[test]
fn closure_storage_reuses_capacity_and_pending_copies_keep_their_inputs() {
    let mut batch = WriteBatch::<SpanByteKey, SpanByte>::default();
    let mut ptr = None;
    let mut arena = None;
    let mut ops = None;
    for n in 0..5u8 {
        batch.clear();
        batch.rmw(b"k", [n], move |v| vec![n, v[0]]);
        let slot = batch.updates.get(0) as *const dyn bytes::Update as *const ();
        assert_eq!(*ptr.get_or_insert(slot), slot);
        assert_eq!(
            *arena.get_or_insert(batch.arena.as_ptr()),
            batch.arena.as_ptr()
        );
        assert_eq!(*ops.get_or_insert(batch.ops.as_ptr()), batch.ops.as_ptr());
        assert_eq!(batch.updates.get(0).apply(b"a"), [n, b'a']);
    }
    let pending = batch.pending_copy();
    batch.clear();
    batch.rmw(b"other", [], |_| Vec::new());
    assert_eq!(pending.byte_slices(0), (b"k".as_slice(), [4u8].as_slice()));
    assert_eq!(pending.updates.get(0).apply(b"c"), [4, b'c']);
    assert_eq!(batch.updates.get(0).apply(b"c"), []);
}

#[repr(C, align(64))]
struct Wide(AtomicU64, [u8; 56]);
// SAFETY: the whole aligned value accepts every bit pattern and relocates
// without resources or pointers.
unsafe impl Value for Wide {
    fn initialize_empty(slot: ValueSlot<'_, Self>) {
        slot.write(Self(AtomicU64::new(0), [0; 56]));
    }
}

#[derive(Clone)]
struct Add(u64);
// SAFETY: the entire key is the referenced u64.
unsafe impl KeyContext<u64> for Add {
    fn key(&self) -> &u64 {
        &self.0
    }
}
// SAFETY: every path initializes one complete aligned Wide value. The
// in-place path only performs an atomic increment.
unsafe impl RmwContext<u64, Wide> for Add {
    fn rmw_initial(&mut self, slot: ValueSlot<'_, Wide>) {
        slot.write(Wide(AtomicU64::new(self.0), [0; 56]));
    }
    fn rmw_copy(&mut self, old: &Wide, slot: ValueSlot<'_, Wide>) {
        assert_eq!((old as *const _ as usize) % 64, 0);
        slot.write(Wide(
            AtomicU64::new(old.0.load(Ordering::Acquire) + self.0),
            [0; 56],
        ));
    }
    fn rmw_atomic(&mut self, value: &Wide) -> bool {
        value.0.fetch_add(self.0, Ordering::SeqCst);
        true
    }
    fn on_complete(&mut self, _: Status) {
        panic!("individual completion")
    }
}

#[test]
fn non_clone_values_fold_in_aligned_storage_without_codec_bounds() {
    let mut batch = WriteBatch::<u64, Wide>::new();
    batch.rmw_context(Add(7));
    batch.rmw_context_with_options(
        Add(7),
        RmwOptions {
            create_if_not_exists: false,
        },
    );
    // SAFETY: only private, initialized buffers are used for the source.
    unsafe {
        assert!(matches!(batch.stage_value(0, None, None, 63), Err(64)));
        let mut first = batch.stage_value(0, None, None, 64).unwrap();
        let result = batch.stage_value(1, None, Some(&mut first), 64).unwrap();
        let mut dst = std::mem::MaybeUninit::<Wide>::uninit();
        batch.write_value(&result, ValueSlot::new(dst.as_mut_ptr(), 64));
        let dst = dst.assume_init();
        assert_eq!(dst.0.load(Ordering::Acquire), 14);
        assert!(batch.try_atomic(0, &dst, None));
        assert_eq!(dst.0.load(Ordering::Acquire), 21);
    }
}

#[derive(Clone)]
struct Suffix;

// SAFETY: the empty key has no inline tail.
unsafe impl KeyContext<SpanByteKey> for Suffix {
    fn key(&self) -> &SpanByteKey {
        &SpanByteKey::EMPTY
    }
}

// SAFETY: the copied value always appends one byte to the source. The
// supplied allocation is completely initialized and immutable thereafter.
unsafe impl RmwContext<SpanByteKey, SpanByte> for Suffix {
    fn initial_value_size(&self) -> u32 {
        5
    }
    fn copy_value_size(&self, old: &SpanByte) -> u32 {
        old.size() + 1
    }
    fn rmw_initial(&mut self, slot: ValueSlot<'_, SpanByte>) {
        SpanByte::write_into(b"!", slot)
    }
    fn rmw_copy(&mut self, _: &SpanByte, _: ValueSlot<'_, SpanByte>) {
        unreachable!()
    }
    unsafe fn rmw_copy_ptr(&mut self, old: *const SpanByte, slot: ValueSlot<'_, SpanByte>) {
        // SAFETY: the engine supplies the full, initialized source including its tail.
        let bytes = unsafe { SpanByte::as_bytes_ptr(old) };
        SpanByte::write_into(&[bytes, b"!"].concat(), slot);
    }
    fn rmw_atomic(&mut self, _: &SpanByte) -> bool {
        false
    }
}

#[test]
fn mixed_byte_and_typed_updates_preserve_inline_tails_across_every_transition() {
    let mut b = WriteBatch::<SpanByteKey, SpanByte>::new();
    b.put([], b"first");
    b.rmw([], [], |v| [v, b" second"].concat());
    b.rmw_context(Suffix);
    b.rmw([], [], |v| [v, b" third"].concat());
    let mut previous = None;
    for i in 0..b.len() {
        assert_eq!(b.key_hash(i), crate::types::faster_hash(&[]));
        // SAFETY: each previous stage owns a full initialized value.
        let value = unsafe { b.stage_value(i, None, previous.as_mut(), 64) }.unwrap();
        previous = Some(value);
    }
    let Some(BatchValue::Bytes(result, 0)) = previous else {
        panic!("the final byte transform did not produce a byte value");
    };
    assert_eq!(result, b"first second! third");
    let mut handler = Visit::default();
    b.iterate(&mut handler);
    assert_eq!(handler.0[2], b"custom-2");
}

#[test]
fn typed_slots_reuse_allocations_and_pending_submissions_keep_the_original_context() {
    let mut b = WriteBatch::<u64, Wide>::new();
    let addr = |batch: &WriteBatch<u64, Wide>| {
        batch.contexts.get(0) as *const dyn Custom<u64, Wide> as *const ()
    };
    b.rmw_context(Add(42));
    let first = addr(&b);
    b.clear();
    b.rmw_context(Add(2));
    assert_eq!(addr(&b), first);
    let pending = b.pending_copy();
    b.clear();
    b.rmw_context(Add(8));
    assert_ne!(addr(&b), addr(&pending));
    assert_eq!(*b.contexts.get(0).key().key(), 8);
    assert_eq!(*pending.contexts.get(0).key().key(), 2);
}
