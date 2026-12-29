use super::*;
use crate::log::LogConfig;
use crate::store::{FasterKv, StoreConfig};
use crate::types::{Address, BytesRead, BytesUpsert, Guid, SpanByte, SpanByteKey, faster_hash};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

type Store = FasterKv<SpanByteKey, SpanByte>;
type Hot<'a> = Session<'a, SpanByteKey, SpanByte>;

fn config() -> StoreConfig {
    StoreConfig {
        index_buckets: 64,
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    }
}

fn increment(old: &[u8]) -> Vec<u8> {
    vec![old[0] + 1]
}

fn checkpoint(store: &Store, old: &mut Hot<'_>, next: &mut Hot<'_>) -> Guid {
    let token = store.checkpoint(None, None).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while store.system_state().phase != Phase::Prepare {
        assert!(Instant::now() < deadline);
        old.refresh();
        if store.system_state().phase != Phase::Prepare {
            next.refresh();
        }
    }
    old.refresh();
    assert_eq!(old.phase(), Phase::Prepare);
    next.refresh();
    next.refresh();
    assert_eq!(next.phase(), Phase::InProgress);
    token
}

fn finish(old: &mut Hot<'_>, next: &mut Hot<'_>) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !old.complete_pending(false) | !next.complete_pending(false) {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}

fn read(session: &mut Hot<'_>, key: &[u8]) -> Option<Vec<u8>> {
    let mut read = BytesRead::<SpanByte>::new(key);
    match session.read(&mut read, session.serial() + 1) {
        Status::Ok => read.bytes().map(ToOwned::to_owned),
        Status::NotFound => None,
        Status::Pending => {
            assert!(session.complete_pending(true));
            read.take_result().unwrap().1
        }
        s => panic!("unexpected read status {s:?}"),
    }
}

#[test]
fn prepare_moves_the_whole_batch_before_mutation_if_any_bucket_requires_shift() {
    for hold_new in [false, true] {
        let root = std::env::temp_dir().join(format!("batch-shift-{}", Guid::new()));
        let cfg = StoreConfig {
            filepath: Some(root.clone()),
            ..config()
        };
        let store = Store::open(cfg.clone()).unwrap();
        let mut old = store.start_session();
        let mut next = store.start_session();
        let guid = old.guid();
        old.set_serial(5);
        let token = checkpoint(&store, &mut old, &mut next);
        let locks = store.core().locks().unwrap();
        let hash = faster_hash(b"conflict");
        if hold_new {
            assert!(locks.try_lock_new(hash));
        } else {
            assert_eq!(
                next.upsert(&mut BytesUpsert::<SpanByte>::new(b"conflict", [10]), 1),
                Status::Ok
            );
        }
        let mut batch = WriteBatch::new();
        batch.put("first", [1]);
        batch.rmw("conflict", [2], increment);
        assert_eq!(old.write(&mut batch, 6).unwrap().status(), Status::Ok);
        assert_eq!((old.checkpoint_serial, old.serial()), (5, 6));
        assert!(!locks.old_locked(faster_hash(b"first")));
        if hold_new {
            locks.unlock_new(hash);
        }
        finish(&mut old, &mut next);
        assert_eq!(read(&mut old, b"first"), Some(vec![1]));
        assert_eq!(
            read(&mut old, b"conflict"),
            Some(vec![if hold_new { 2 } else { 11 }])
        );
        drop(old);
        drop(next);
        drop(store);
        let mut store = Store::open(cfg).unwrap();
        store.recover(token, token).unwrap();
        let (mut s, serial) = store.continue_session(guid).unwrap();
        assert_eq!(serial, 5);
        assert!(read(&mut s, b"first").is_none());
        assert!(read(&mut s, b"conflict").is_none());
        drop(s);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn pending_old_batch_blocks_new_side_and_recovers_as_a_unit() {
    for begin_in_prepare in [false, true] {
        let root = std::env::temp_dir().join(format!("batch-pending-{}", Guid::new()));
        let cfg = StoreConfig {
            filepath: Some(root.clone()),
            ..config()
        };
        let store = Store::open(cfg.clone()).unwrap();
        let mut old = store.start_session();
        let guid = old.guid();
        for i in 0..144u64 {
            let mut put = BytesUpsert::<SpanByte>::new(i.to_le_bytes(), [i as u8; 256]);
            assert_eq!(old.upsert(&mut put, i + 1), Status::Ok);
        }
        let mut next = store.start_session();
        let mut b = WriteBatch::new();
        b.put("sibling", [9]);
        b.rmw(1u64.to_le_bytes(), [0], increment);
        b.rmw(2u64.to_le_bytes(), [0], increment);
        let before = store.tail_address();
        let (token, pending) = if begin_in_prepare {
            let token = checkpoint(&store, &mut old, &mut next);
            (token, old.write(&mut b, 145).unwrap())
        } else {
            let pending = old.write(&mut b, 145).unwrap();
            (checkpoint(&store, &mut old, &mut next), pending)
        };
        assert!(pending.is_pending());
        let locks = store.core().locks().unwrap();
        assert!(locks.old_locked(faster_hash(b"sibling")));
        assert!(locks.old_locked(faster_hash(&1u64.to_le_bytes())));
        b.clear();
        b.put("sibling", [10]);
        b.put("new", [20]);
        let new = next.write(&mut b, 1).unwrap();
        assert!(new.is_pending());
        old.refresh();
        next.refresh();
        assert_eq!(next.phase(), Phase::WaitPending);
        assert!(!next.complete_pending(false));
        assert!(new.is_pending());
        assert_eq!(store.tail_address(), before);
        finish(&mut old, &mut next);
        assert_eq!(pending.status(), Status::Ok);
        assert_eq!(new.status(), Status::Ok);
        assert_eq!(read(&mut old, b"sibling"), Some(vec![10]));
        assert_eq!(read(&mut old, b"new"), Some(vec![20]));
        drop(old);
        drop(next);
        drop(store);
        let mut store = Store::open(cfg).unwrap();
        store.recover(token, token).unwrap();
        let (mut session, serial) = store.continue_session(guid).unwrap();
        assert_eq!(serial, 145);
        assert_eq!(read(&mut session, b"sibling"), Some(vec![9]));
        assert_eq!(read(&mut session, &1u64.to_le_bytes()), Some(vec![2]));
        assert_eq!(read(&mut session, &2u64.to_le_bytes()), Some(vec![3]));
        assert!(read(&mut session, b"new").is_none());
        drop(session);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn unwind_releases_every_prepare_mark_and_abandonment_finishes_handles() {
    let root = std::env::temp_dir().join(format!("batch-unwind-{}", Guid::new()));
    let store = Store::new(StoreConfig {
        checkpoint_dir: Some(root.clone()),
        ..config()
    });
    let mut old = store.start_session();
    let mut next = store.start_session();
    let _ = checkpoint(&store, &mut old, &mut next);
    let mut batch = WriteBatch::new();
    batch.put("left", [3]);
    batch.put("right", [2]);
    batch.rmw("right", [], |_| panic!("injected transformation panic"));
    let before = store.tail_address();
    assert!(catch_unwind(AssertUnwindSafe(|| old.write(&mut batch, 10))).is_err());
    assert_eq!(store.tail_address(), before);
    for key in [b"left".as_slice(), b"right"] {
        assert!(!store.core().locks().unwrap().old_locked(faster_hash(key)));
    }
    finish(&mut old, &mut next);
    drop((old, next));
    let mut handle = None;
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut s = store.start_session();
        assert_eq!(
            s.upsert(&mut BytesUpsert::<SpanByte>::new(b"fuzzy", [1]), 1),
            Status::Ok
        );
        let _ = store.checkpoint_hybrid_log(None).unwrap();
        s.refresh();
        store.core().hlog.shift_read_only_to(store.tail_address());
        batch.clear();
        batch.rmw("fuzzy", [], increment);
        batch.put("side", [5]);
        let outcome = s.write(&mut batch, 2).unwrap();
        assert!(outcome.is_pending());
        handle = Some(outcome);
        panic!("abandon a pending batch");
    }));
    assert!(result.is_err());
    assert_eq!(handle.unwrap().status(), Status::Aborted);
    assert_eq!(store.num_active_sessions(), 0);
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn fuzzy_region_retries_and_exhausted_tail_rejects_before_writing_a_prefix() {
    let store = Store::new(config());
    let mut s = store.start_session();
    let mut batch = WriteBatch::new();
    batch.put("key", [7]);
    assert_eq!(s.write(&mut batch, 1).unwrap().status(), Status::Ok);
    store.core().hlog.shift_read_only_to(store.tail_address());
    batch.clear();
    batch.rmw("key", [], increment);
    batch.put("second", [11]);
    let pending = s.write(&mut batch, 2).unwrap();
    assert!(pending.is_pending());
    let Err((mut s, status)) = s.pause() else {
        panic!("paused a pending write batch")
    };
    assert_eq!(status, Status::Pending);
    assert!(s.complete_pending(true));
    assert_eq!(pending.status(), Status::Ok);
    assert_eq!(read(&mut s, b"key"), Some(vec![8]));
    assert_eq!(read(&mut s, b"second"), Some(vec![11]));
    drop(s);
    drop(store);

    let store = Store::new(config());
    store.core().hlog.set_tail_page_for_test(Address::MAX_PAGE);
    let mut s = store.start_session();
    batch.clear();
    batch.put("first", [1]);
    batch.put("too big", [0; 4050]);
    let before = store.tail_address();
    assert_eq!(
        s.write(&mut batch, 1).unwrap_err(),
        WriteBatchError::Engine(Status::OutOfMemory)
    );
    assert_eq!(store.tail_address(), before);
    assert!(read(&mut s, b"first").is_none());
}

mod cache;

#[test]
fn shifted_dynamic_validation_failure_preserves_the_previous_serial() {
    let root = std::env::temp_dir().join(format!("batch-reject-{}", Guid::new()));
    let store = Store::new(StoreConfig {
        checkpoint_dir: Some(root.clone()),
        ..config()
    });
    let mut old = store.start_session();
    let mut next = store.start_session();
    old.set_serial(17);
    let _ = checkpoint(&store, &mut old, &mut next);
    assert_eq!(
        next.upsert(&mut BytesUpsert::<SpanByte>::new("n", [4]), 1),
        Status::Ok
    );
    let mut b = WriteBatch::new();
    b.put("unpublished", [1]);
    b.rmw("n", [], |_| vec![0; 4096]);
    assert!(matches!(
        old.write(&mut b, 18),
        Err(WriteBatchError::RecordTooLarge { op_index: 1, .. })
    ));
    assert_eq!((old.checkpoint_serial, old.serial()), (17, 17));
    assert_eq!(old.version, next.version);
    finish(&mut old, &mut next);
    assert_eq!(read(&mut old, b"unpublished"), None);
    assert_eq!(read(&mut old, b"n"), Some(vec![4]));
    drop((old, next));
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}
