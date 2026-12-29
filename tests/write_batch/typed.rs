use super::*;
use rasterkv::{Key, Value};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone)]
struct Counter(u64, u64);

// SAFETY: all clones retain the same fixed inline key.
unsafe impl KeyContext<u64> for Counter {
    fn key(&self) -> &u64 {
        &self.0
    }
}

impl ReadContext<u64, AtomicU64> for Counter {
    fn get(&mut self, value: &AtomicU64) {
        self.1 = value.load(Ordering::SeqCst);
    }
}

// SAFETY: the complete fixed-size post-image is initialized atomically.
unsafe impl UpsertContext<u64, AtomicU64> for Counter {
    fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(self.1));
    }
    fn put_atomic(&mut self, value: &AtomicU64) -> bool {
        value.store(self.1, Ordering::SeqCst);
        true
    }
    fn on_complete(&mut self, _: Status) {
        panic!("unexpected individual put completion")
    }
}

// SAFETY: allocated values are completely initialized. In-place adds use fetch_add.
unsafe impl RmwContext<u64, AtomicU64> for Counter {
    fn rmw_initial(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        self.put(slot);
    }
    fn rmw_copy(&mut self, old: &AtomicU64, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(old.load(Ordering::SeqCst) + self.1));
    }
    fn rmw_atomic(&mut self, value: &AtomicU64) -> bool {
        value.fetch_add(self.1, Ordering::SeqCst);
        true
    }
    fn on_complete(&mut self, _: Status) {
        panic!("unexpected individual RMW completion")
    }
}

// SAFETY: the default tombstone uses the fixed value header.
unsafe impl DeleteContext<u64> for Counter {
    fn on_complete(&mut self, _: Status) {
        panic!("unexpected individual delete completion")
    }
}

#[test]
fn non_clone_values_fold_and_pending_contexts_report_only_one_completion() {
    let root = Dir::new();
    let store = FasterKv::<u64, AtomicU64>::open(root.config()).unwrap();
    let mut s = store.start_session();
    let mut b = WriteBatch::new();
    b.upsert_context(Counter(1, 10));
    b.rmw_context(Counter(1, 5));
    b.rmw_context(Counter(2, 20));
    b.rmw_context_with_options(Counter(3, 30), EXISTING);
    assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
    b.clear();
    b.upsert_context(Counter(1, 20));
    let before = store.tail_address();
    assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::Ok);
    b.clear();
    b.rmw_context(Counter(1, 2));
    assert_eq!(s.write(&mut b, 3).unwrap().status(), Status::Ok);
    assert_eq!(store.tail_address(), before);
    b.rmw_context(Counter(2, 3));
    b.delete_context(Counter(3, 0));
    assert_eq!(s.write(&mut b, 4).unwrap().status(), Status::Ok);
    assert!(store.tail_address() > before);
    let mut read = Counter(1, 0);
    assert_eq!(s.read(&mut read, 5), Status::Ok);
    assert_eq!(read.1, 24);
    for key in 10..910 {
        assert_eq!(s.upsert(&mut Counter(key, key), key), Status::Ok);
    }
    b.clear();
    b.rmw_context(Counter(1, 3));
    b.rmw_context(Counter(1, 5));
    b.delete_context_with_options(Counter(2, 0), FORCE);
    b.upsert_context(Counter(3, 45));
    let pending = s.write(&mut b, 1000).unwrap();
    assert!(pending.is_pending());
    b.clear();
    assert!(s.complete_pending(true));
    assert_eq!(pending.status(), Status::Ok);
    for (key, expected) in [(1, 32), (3, 45)] {
        let mut read = Counter(key, 0);
        assert_eq!(s.read(&mut read, 1000 + key), Status::Ok);
        assert_eq!(read.1, expected);
    }
    assert_eq!(s.read(&mut Counter(2, 0), 1004), Status::NotFound);
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
struct Clash(u64);

// SAFETY: a relocatable integer. All keys deliberately share one hash chain.
unsafe impl Key for Clash {
    fn hash(&self) -> u64 {
        0
    }
}

#[repr(C, align(64))]
struct Tail {
    bytes: u32,
    padding: [u8; 60],
}

// SAFETY: the fixed header accepts all bits, owns no pointers and its
// allocation length never changes. The tail is written before publication.
unsafe impl Value for Tail {
    fn size(&self) -> u32 {
        self.bytes + 64
    }
    fn initialize_empty(mut slot: ValueSlot<'_, Self>) {
        let len = slot.len();
        let ptr = slot.as_mut_ptr();
        assert!(ptr.is_aligned());
        // SAFETY: the allocation contains exactly len writable bytes.
        unsafe {
            ptr.cast::<u8>().write_bytes(0, len as usize);
            (*ptr).bytes = len - 64;
        }
    }
}

#[derive(Clone)]
struct Append(Clash, Vec<u8>);

// SAFETY: the fixed-size integer key is stable in every clone.
unsafe impl KeyContext<Clash> for Append {
    fn key(&self) -> &Clash {
        &self.0
    }
}

impl Append {
    fn new(key: u64, payload: &[u8]) -> Self {
        Self(Clash(key), payload.to_vec())
    }

    fn write(&self, mut slot: ValueSlot<'_, Tail>, prefix: &[u8]) {
        let ptr = slot.as_mut_ptr();
        assert_eq!(slot.len() as usize, 64 + prefix.len() + self.1.len());
        assert!(ptr.is_aligned());
        // SAFETY: the size assertion covers the header and both disjoint
        // copies. The engine supplies full allocation provenance.
        unsafe {
            ptr.write(Tail {
                bytes: slot.len() - 64,
                padding: [0; 60],
            });
            let payload = ptr.add(1).cast::<u8>();
            std::ptr::copy_nonoverlapping(prefix.as_ptr(), payload, prefix.len());
            std::ptr::copy_nonoverlapping(self.1.as_ptr(), payload.add(prefix.len()), self.1.len());
        }
    }
}

// SAFETY: put supplies exactly the requested header plus immutable payload.
unsafe impl UpsertContext<Clash, Tail> for Append {
    fn value_size(&self) -> u32 {
        64 + self.1.len() as u32
    }
    fn put(&mut self, slot: ValueSlot<'_, Tail>) {
        self.write(slot, &[])
    }
    fn put_atomic(&mut self, _: &Tail) -> bool {
        false
    }
}

// SAFETY: initial and copy initialize the complete sized allocation and
// use the full pointer for all tail access. No in-place edits are allowed.
unsafe impl RmwContext<Clash, Tail> for Append {
    fn initial_value_size(&self) -> u32 {
        UpsertContext::value_size(self)
    }
    fn copy_value_size(&self, old: &Tail) -> u32 {
        old.size() + self.1.len() as u32
    }
    fn rmw_initial(&mut self, slot: ValueSlot<'_, Tail>) {
        self.put(slot)
    }
    fn rmw_copy(&mut self, _: &Tail, _: ValueSlot<'_, Tail>) {
        unreachable!()
    }
    unsafe fn rmw_copy_ptr(&mut self, old: *const Tail, slot: ValueSlot<'_, Tail>) {
        assert!(old.is_aligned());
        // SAFETY: the engine protects this complete source allocation.
        let prefix =
            unsafe { std::slice::from_raw_parts(old.add(1).cast::<u8>(), (*old).bytes as usize) };
        self.write(slot, prefix);
    }
    fn rmw_atomic(&mut self, _: &Tail) -> bool {
        false
    }
}

// SAFETY: initialize_empty accepts every allocation of at least 64 bytes.
unsafe impl DeleteContext<Clash> for Append {
    fn value_size(&self) -> Option<u32> {
        Some(80)
    }
}

impl ReadContext<Clash, Tail> for Append {
    fn get(&mut self, _: &Tail) {
        unreachable!()
    }
    unsafe fn get_from_log(&mut self, value: *const Tail, _: bool) {
        assert!(value.is_aligned());
        // SAFETY: the engine protects this entire immutable payload.
        self.1 = unsafe {
            std::slice::from_raw_parts(value.add(1).cast::<u8>(), (*value).bytes as usize)
        }
        .to_vec();
    }
}

#[test]
fn aligned_variable_values_and_colliding_keys_need_no_wal_codec() {
    let store = FasterKv::<Clash, Tail>::new(config());
    let mut s = store.start_session();
    let mut b = WriteBatch::new();
    b.upsert_context(Append::new(1, b"A"));
    b.upsert_context(Append::new(2, b"B"));
    b.rmw_context(Append::new(1, b"BC"));
    b.rmw_context(Append::new(2, b"CD"));
    b.rmw_context(Append::new(1, b"DEF"));
    b.rmw_context(Append::new(3, b"C"));
    assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
    b.clear();
    b.delete_context(Append::new(2, b""));
    b.rmw_context(Append::new(3, b"D"));
    b.rmw_context(Append::new(1, b"G"));
    assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::Ok);
    for (key, expected) in [(1, b"ABCDEFG".as_slice()), (3, b"CD")] {
        let mut read = Append::new(key, b"");
        assert_eq!(s.read(&mut read, 2 + key), Status::Ok);
        assert_eq!(read.1, expected);
    }
    assert_eq!(s.read(&mut Append::new(2, b""), 6), Status::NotFound);
    let before = store.tail_address();
    b.clear();
    b.upsert_context(Append::new(4, b"ok"));
    b.rmw_context(Append::new(1, &[8; 3900]));
    b.rmw_context(Append::new(1, &[9; 100]));
    assert!(matches!(
        s.write(&mut b, 7),
        Err(WriteBatchError::RecordTooLarge { op_index: 2, .. })
    ));
    assert_eq!(store.tail_address(), before);
    assert_eq!(s.read(&mut Append::new(4, b""), 8), Status::NotFound);
}

#[test]
fn a_disk_hash_collision_is_not_evidence_that_a_deleted_key_exists() {
    let root = Dir::new();
    let store = FasterKv::<Clash, Tail>::open(root.config()).unwrap();
    let mut s = store.start_session();
    for i in 1u64..=80 {
        let mut op = Append::new(i, &[i as u8; 320]);
        assert_eq!(s.upsert(&mut op, i), Status::Ok);
    }
    assert!(store.head_address().page() > 0);
    let before = store.tail_address();
    let mut batch = WriteBatch::new();
    batch.delete_context(Append::new(99, b""));
    let absent = s.write(&mut batch, 81).unwrap();
    assert!(absent.is_pending());
    assert!(s.complete_pending_wait(Some(Duration::from_secs(10))));
    assert_eq!(absent.status(), Status::Ok);
    assert_eq!(store.tail_address(), before);
    batch.clear();
    batch.delete_context(Append::new(1, b""));
    let present = s.write(&mut batch, 82).unwrap();
    assert!(present.is_pending());
    assert!(s.complete_pending(true));
    assert_eq!(present.status(), Status::Ok);
    assert!(store.tail_address() > before);
    assert_eq!(s.read(&mut Append::new(1, b""), 83), Status::NotFound);
}
