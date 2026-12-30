use super::*;
use crate::tier::f2::test_device::{assert_value, fill, gated_read, store};
use crate::types::Status;
use crate::types::{BytesRead, BytesUpsert, RmwOptions, SpanByte};
use std::sync::atomic::Ordering;
use std::task::{Context, Waker};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(5);

fn increment(v: &[u8]) -> Vec<u8> {
    vec![v[0].wrapping_add(1)]
}

#[test]
fn hot_then_cold_parallel_reads_publish_once_after_the_last_completion() {
    let (store, hot, cold) = store();
    fill(&store, 1);
    let _ = store.compact_hot(store.hot_compaction_limit(), 1).unwrap();
    fill(&store, 500);
    let mut s = store.start_session();
    let mut batch = WriteBatch::new();
    // Deliberately interleave tiers in the input.
    for key in [1u64, 500, 2, 3, 7, 23, 44, 57, 555] {
        batch.rmw(key.to_le_bytes(), [0], increment);
    }
    batch.put("marker", [8]);
    let hot_gate = gated_read(&hot);
    let cold_gate = gated_read(&cold);
    let before = store.hot_log_size();
    let hot_reads = hot.reads.load(Ordering::Relaxed);
    let cold_reads = cold.reads.load(Ordering::Relaxed);
    let pending = s.write(&mut batch, 1).unwrap();
    assert!(pending.is_pending());
    batch.clear();
    batch.put("reused", [4]);
    let release_hot = hot_gate.recv_timeout(TIMEOUT).unwrap();
    assert!(hot.reads.load(Ordering::Relaxed) >= hot_reads + 2);
    assert_eq!(cold.reads.load(Ordering::Relaxed), cold_reads);
    assert!(!s.complete_pending(false));
    assert_eq!(store.hot_log_size(), before);
    assert_eq!(cold.reads.load(Ordering::Relaxed), cold_reads);
    release_hot();
    for _ in 0..32 {
        assert!(!s.complete_pending(false));
        if cold.reads.load(Ordering::Relaxed) >= cold_reads + 2 {
            break;
        }
    }
    let release_cold = cold_gate.recv_timeout(TIMEOUT).unwrap();
    assert!(cold.reads.load(Ordering::Relaxed) >= cold_reads + 2);
    assert_eq!(store.hot_log_size(), before);
    assert!(pending.is_pending());
    s = match s.pause() {
        Ok(_) => panic!("paused with a pending cold read"),
        Err((session, status)) => {
            assert_eq!(status, Status::Pending);
            session
        }
    };
    assert!(!s.complete_pending_wait(Some(Duration::ZERO)));
    assert_eq!(s.write(&mut batch, 2).unwrap().status(), Status::Ok);
    assert_value(&store, b"reused", 4);
    {
        let mut cx = Context::from_waker(Waker::noop());
        let mut future = std::pin::pin!(s.complete_pending_future());
        assert!(future.as_mut().poll(&mut cx).is_pending());
        release_cold();
        assert!((0..64).any(|_| future.as_mut().poll(&mut cx).is_ready()));
    }
    assert_eq!(pending.status(), Status::Ok);
    assert_eq!(s.serial(), 2);
    for key in [1u64, 500, 2, 3, 7, 23, 44, 57, 555] {
        assert_value(&store, &key.to_le_bytes(), (key as u8).wrapping_add(1));
    }
    assert_value(&store, b"marker", 8);
}

#[test]
fn hot_and_cold_read_failures_leave_every_key_unchanged() {
    for cold_read in [false, true] {
        let (store, hot, cold) = store();
        fill(&store, 1);
        if cold_read {
            let _ = store.compact_hot(store.hot_compaction_limit(), 1).unwrap();
        }
        let mut s = store.start_session();
        let mut b = WriteBatch::new();
        b.put("unpublished", [8]);
        b.rmw(1u64.to_le_bytes(), [0], increment);
        let input = if cold_read { cold } else { hot };
        input.fail_reads.store(true, Ordering::Release);
        let before = store.hot_log_size();
        let pending = s
            .write_with_options(&mut b, 1, WriteOptions::new())
            .unwrap();
        assert!(pending.is_pending());
        b.clear();
        assert!(s.complete_pending_wait(Some(TIMEOUT)));
        assert_eq!(pending.status(), Status::IoError);
        assert_eq!(store.hot_log_size(), before);
        input.fail_reads.store(false, Ordering::Release);
        assert_eq!(
            s.read(&mut BytesRead::new(b"unpublished"), 2),
            Status::NotFound
        );
    }
}

#[test]
fn prefetch_does_not_resurrect_deleted_cold_records_or_overwrite_hot_winners() {
    let (store, _, cold) = store();
    fill(&store, 1);
    let _ = store.compact_hot(store.hot_compaction_limit(), 1).unwrap();
    let mut s = store.start_session();
    let key = 1u64.to_le_bytes();
    let other = 2u64.to_le_bytes();
    let mut b = WriteBatch::new();
    b.delete(other);
    b.delete(b"absent");
    let before = store.hot_log_size();
    assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
    assert!(store.hot_log_size() > before);
    assert_eq!(s.read(&mut BytesRead::new(other), 2), Status::NotFound);
    let cold_gate = gated_read(&cold);
    b.clear();
    b.rmw_with_options(
        other,
        [7],
        increment,
        RmwOptions {
            create_if_not_exists: false,
        },
    );
    b.rmw(key, [7], increment);
    b.put("sibling", [5]);
    let pending = s.write(&mut b, 3).unwrap();
    assert!(pending.is_pending());
    let release = cold_gate.recv_timeout(TIMEOUT).unwrap();
    let mut winner = BytesUpsert::<SpanByte>::new(key, [80]);
    assert_eq!(s.upsert(&mut winner, 4), Status::Ok);
    release();
    assert!(s.complete_pending(true));
    assert_eq!(pending.status(), Status::Ok);
    assert_value(&store, &key, 81);
    assert_value(&store, b"sibling", 5);
    assert_eq!(s.read(&mut BytesRead::new(other), 5), Status::NotFound);
    fill(&store, 500);
    let cold_before = cold.reads.load(Ordering::Relaxed);
    b.clear();
    b.rmw(other, [7], increment);
    let pending = s.write(&mut b, 6).unwrap();
    assert!(pending.is_pending());
    assert!(s.complete_pending(true));
    assert_eq!(pending.status(), Status::Ok);
    assert_eq!(cold.reads.load(Ordering::Relaxed), cold_before);
    assert_value(&store, &other, 7);
    assert_eq!(store.sync_wal().unwrap(), 0);
}
