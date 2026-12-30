use super::*;
use crate::tier::f2::test_device::{assert_value, fill, gated_read, store};
use crate::types::bytes::{BytesDelete, BytesRead, BytesRmw, BytesUpsert, SpanByte};
use std::time::Duration;

const EXISTING: RmwOptions = RmwOptions {
    create_if_not_exists: false,
};

fn update(key: impl Into<Vec<u8>>) -> BytesRmw<SpanByte> {
    BytesRmw::<SpanByte>::new(key, [7], |v| vec![v[0].wrapping_add(1)])
}

#[test]
fn absent_and_deleted_keys_respect_creation_on_hot_memory_and_disk() {
    let (store, hot, _) = store();
    let mut s = store.start_session();
    let mut op = update(b"absent");
    let before = store.hot_log_size();
    assert_eq!(s.rmw_with_options(&mut op, 1, EXISTING), Status::NotFound);
    assert_eq!(store.hot_log_size(), before);
    for (n, key) in [b"a", b"b", b"c", b"d"].into_iter().enumerate() {
        assert_eq!(s.delete(&BytesDelete::new(key), n as u64 + 2), Status::Ok);
    }
    let mut init = update(b"a");
    assert_eq!(s.rmw(&mut init, 6), Status::Ok);
    assert_eq!(init.status(), None);
    let before = store.hot_log_size();
    assert_eq!(
        s.rmw_with_options(&mut update(b"b"), 7, EXISTING),
        Status::NotFound
    );
    assert_eq!(store.hot_log_size(), before);
    assert_value(&store, b"a", 7);
    fill(&store, 1);
    let before = store.hot_log_size();
    let ready = gated_read(&hot);
    let mut missing = update(b"c");
    assert_eq!(
        s.rmw_with_options(&mut missing, 8, EXISTING),
        Status::Pending
    );
    assert!(!s.complete_pending(false));
    ready.recv_timeout(Duration::from_secs(5)).unwrap()();
    assert!(s.complete_pending(true));
    assert_eq!(missing.status(), Some(Status::NotFound));
    assert_eq!(store.hot_log_size(), before);
    let mut create = update(b"d");
    assert_eq!(s.rmw(&mut create, 9), Status::Pending);
    assert!(s.complete_pending(true));
    assert_eq!(create.status(), Some(Status::Ok));
    assert_value(&store, b"d", 7);
    #[cfg(feature = "stats")]
    {
        let rmws = store.stats().hot.rmws;
        assert_eq!((rmws.total, rmws.sync, rmws.pending), (5, 3, 2));
        assert!(rmws.iops >= 2);
    }
}

#[test]
fn cold_promotion_observes_concurrent_hot_updates_and_tombstones() {
    for delete in [false, true] {
        let (store, _, cold) = store();
        fill(&store, 1);
        let until = store.hot_compaction_limit();
        assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
        let mut s = store.start_session();
        let key = 1u64.to_le_bytes();
        let mut op = update(key);
        let ready = gated_read(&cold);
        assert_eq!(s.rmw_with_options(&mut op, 1, EXISTING), Status::Pending);
        let complete = ready.recv_timeout(Duration::from_secs(5)).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut other = store.start_session();
                let status = if delete {
                    other.delete(&BytesDelete::new(key), 1)
                } else {
                    other.upsert(&mut BytesUpsert::<SpanByte>::new(key, [80]), 1)
                };
                assert_eq!(status, Status::Ok);
                complete();
            });
            assert!(s.complete_pending_wait(Some(Duration::from_secs(10))));
        });
        assert_eq!(
            op.status(),
            Some(if delete { Status::NotFound } else { Status::Ok })
        );
        if delete {
            assert_eq!(s.read(&mut BytesRead::new(key), 2), Status::NotFound);
            assert_eq!(s.rmw(&mut op, 3), Status::Ok);
            assert_eq!(op.status(), None);
            assert_value(&store, &key, 7);
        } else {
            assert_value(&store, &key, 81);
        }
    }
}

#[test]
fn migration_during_a_cold_read_forces_a_new_lookup_and_keeps_later_serials() {
    let (store, _, cold) = store();
    fill(&store, 1);
    let _ = store.compact_hot(store.hot_compaction_limit(), 1).unwrap();
    let mut s = store.start_session();
    let key = 1u64.to_le_bytes();
    let mut op = update(key);
    let ready = gated_read(&cold);
    assert_eq!(s.rmw(&mut op, 1), Status::Pending);
    let complete = ready.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        s.upsert(&mut BytesUpsert::<SpanByte>::new(key, [50]), 2),
        Status::Ok
    );
    fill(&store, 500);
    let _ = store.compact_hot(store.hot_compaction_limit(), 1).unwrap();
    complete();
    assert!(s.complete_pending(true));
    assert_eq!(s.serial(), 2);
    assert_eq!(op.status(), Some(Status::Ok));
    assert_value(&store, &key, 51);
}
