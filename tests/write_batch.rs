//! Public write batch contracts across validation, pending reads, concurrent
//! publication, checkpoints and the sidecar WAL.

use rasterkv::prelude::*;
use rasterkv::{DeleteOptions, Guid, RmwOptions};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

type Store = FasterKv<SpanByteKey, SpanByte>;

const EXISTING: RmwOptions = RmwOptions {
    create_if_not_exists: false,
};
const FORCE: DeleteOptions = DeleteOptions {
    force_tombstone: true,
};

struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("rasterkv-write-batch-{}", Guid::new()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn config(&self) -> StoreConfig {
        StoreConfig {
            filepath: Some(self.0.clone()),
            checkpoint_dir: Some(self.0.clone()),
            ..config()
        }
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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

fn wal_config() -> WalConfig {
    WalConfig {
        pre_allocate: false,
        segment_bytes: 65536,
        ..WalConfig::default()
    }
}

fn options(mode: WalWriteMode) -> WriteOptions {
    WriteOptions::new().with_wal_mode(mode)
}

fn get(s: &mut Session<'_, SpanByteKey, SpanByte>, key: &[u8]) -> Option<Vec<u8>> {
    let mut read = BytesRead::<SpanByte>::new(key);
    match s.read(&mut read, s.serial() + 1) {
        Status::Ok => read.bytes().map(ToOwned::to_owned),
        Status::NotFound => None,
        Status::Pending => {
            assert!(s.complete_pending_wait(Some(Duration::from_secs(5))));
            let (status, bytes) = read.take_result().unwrap();
            assert!(matches!(status, Status::Ok | Status::NotFound));
            bytes
        }
        error => panic!("read failed with {error:?}"),
    }
}

fn increment(previous: &[u8]) -> Vec<u8> {
    vec![previous[0].wrapping_add(1)]
}

#[test]
fn folds_only_the_suffix_after_the_last_overwrite_and_keeps_the_input() {
    let store = Store::new(config());
    let mut s = store.start_session();
    let mut batch = WriteBatch::new();
    batch.put("removed", [1]);
    batch.put("reset", [2]);
    batch.put("existing", [3]);
    assert_eq!(s.write(&mut batch, 1).unwrap().status(), Status::Ok);
    batch.clear();
    batch.rmw("kept", [], |_| panic!("overwritten RMW ran"));
    batch.put("kept", [6]);
    batch.rmw("kept", [], increment);
    batch.rmw("kept", [], increment);
    batch.rmw("existing", [], increment);
    batch.rmw("existing", [], increment);
    batch.delete("removed");
    batch.rmw_with_options("removed", [99], increment, EXISTING);
    batch.delete("reset");
    batch.rmw("reset", [11], increment);
    batch.rmw_with_options("absent", [7], increment, EXISTING);
    batch.rmw("absent", [8], increment);
    batch.delete("missing");
    batch.delete_with_options("forced", FORCE);
    batch.rmw_with_options("skipped", [7], increment, EXISTING);
    batch.put([], []);
    let before = batch.data_size();
    let outcome = s.write(&mut batch, 2).unwrap();
    assert!(matches!(outcome, BatchSubmit::Done(Status::Ok)));
    assert_eq!((batch.data_size(), s.serial()), (before, 2));
    assert_eq!(get(&mut s, b"kept"), Some(vec![8]));
    assert_eq!(get(&mut s, b"existing"), Some(vec![5]));
    assert_eq!(get(&mut s, b"reset"), Some(vec![11]));
    assert_eq!(get(&mut s, b"absent"), Some(vec![8]));
    assert_eq!(get(&mut s, b""), Some(vec![]));
    for key in [b"removed".as_slice(), b"missing", b"forced", b"skipped"] {
        assert_eq!(get(&mut s, key), None);
    }
    assert_eq!(store.sync_wal().unwrap(), 0);
}

#[test]
fn rejects_unavailable_sync_and_oversized_static_or_computed_outputs_before_publication() {
    let store = Store::new(config());
    let mut s = store.start_session();
    let mut batch = WriteBatch::new();
    let before = store.tail_address();
    assert_eq!(
        s.write_with_options(&mut batch, 1, options(WalWriteMode::ForceSync))
            .unwrap_err(),
        WriteBatchError::WalSyncUnavailable
    );
    batch.put("valid", "ok");
    batch.put("oversized", [0; 4096]);
    assert!(matches!(
        s.write(&mut batch, 2),
        Err(WriteBatchError::RecordTooLarge {
            op_index: 1,
            page_bytes: 4096,
            ..
        })
    ));
    batch.clear();
    for key in 0..3u8 {
        batch.put([key], [0; 3000]);
    }
    assert!(matches!(
        s.write(&mut batch, 3),
        Err(WriteBatchError::BatchTooLarge {
            limit_bytes: 8192,
            ..
        })
    ));
    batch.clear();
    batch.put("valid", "ok");
    batch.put("grow", "start");
    batch.rmw("grow", [], |_| vec![1; 4096]);
    assert!(matches!(
        s.write(&mut batch, 4),
        Err(WriteBatchError::RecordTooLarge { op_index: 2, .. })
    ));
    batch.clear();
    for key in 0..3u8 {
        batch.put([key], [0]);
        batch.rmw([key], [], |_| vec![2; 3000]);
    }
    assert!(matches!(
        s.write(&mut batch, 5),
        Err(WriteBatchError::BatchTooLarge { .. })
    ));
    assert_eq!(s.serial(), 0);
    assert_eq!(store.tail_address(), before);
    assert!(get(&mut s, b"valid").is_none());
}

#[test]
fn all_no_ops_skip_wal_and_each_effective_batch_uses_one_lsn() {
    let root = Dir::new();
    {
        let (store, _) = Store::open_with_wal(root.config(), wal_config()).unwrap();
        let mut s = store.start_session();
        let mut batch = WriteBatch::new();
        let before = store.tail_address();
        assert_eq!(s.write(&mut batch, 1).unwrap().status(), Status::Ok);
        batch.delete("missing");
        batch.rmw_with_options("missing2", [1], increment, EXISTING);
        assert_eq!(s.write(&mut batch, 2).unwrap().status(), Status::Ok);
        assert_eq!(store.sync_wal().unwrap(), 0);
        assert_eq!(store.tail_address(), before);
        batch.put("a", [10]);
        batch.put("b", [20]);
        batch.rmw("a", [], increment);
        assert_eq!(
            s.write_with_options(&mut batch, 3, options(WalWriteMode::ForceSync))
                .unwrap()
                .status(),
            Status::Ok
        );
        assert_eq!(store.wal_durable_lsn(), Some(1));
        batch.clear();
        batch.rmw("a", [], increment);
        batch.delete("b");
        batch.put("c", [30]);
        assert_eq!(
            s.write_with_options(&mut batch, 4, options(WalWriteMode::Buffered))
                .unwrap()
                .status(),
            Status::Ok
        );
        assert_eq!(store.wal_durable_lsn(), Some(1));
        assert_eq!(store.sync_wal().unwrap(), 2);
        batch.clear();
        batch.put("unlogged", [40]);
        assert_eq!(
            s.write_with_options(&mut batch, 5, options(WalWriteMode::Disabled))
                .unwrap()
                .status(),
            Status::Ok
        );
        assert_eq!(get(&mut s, b"unlogged"), Some(vec![40]));
        assert_eq!(store.sync_wal().unwrap(), 2);
        batch.clear();
        batch.put("at-drop", [50]);
        assert_eq!(
            s.write_with_options(&mut batch, 7, options(WalWriteMode::Buffered))
                .unwrap()
                .status(),
            Status::Ok
        );
        assert_eq!(store.wal_durable_lsn(), Some(2));
    }
    let (store, replay) = Store::open_with_wal(root.config(), wal_config()).unwrap();
    assert_eq!((replay.durable_lsn, replay.replayed_records), (3, 6));
    let mut s = store.start_session();
    assert_eq!(get(&mut s, b"a"), Some(vec![12]));
    assert_eq!(get(&mut s, b"b"), None);
    assert_eq!(get(&mut s, b"c"), Some(vec![30]));
    assert_eq!(get(&mut s, b"unlogged"), None);
    assert_eq!(get(&mut s, b"at-drop"), Some(vec![50]));
}

#[test]
fn full_page_records_wrap_the_frame_ring_and_pending_batches_own_their_input() {
    let root = Dir::new();
    let store = Store::open(root.config()).unwrap();
    let mut s = store.start_session();
    let mut batch = WriteBatch::new();
    for n in 0..8u8 {
        batch.clear();
        for key in [n * 2, n * 2 + 1] {
            // Eight bytes of header, two four-byte lengths and a four-byte key.
            batch.put([key; 4], vec![key; 4076]);
        }
        assert_eq!(
            s.write(&mut batch, n as u64 + 1).unwrap().status(),
            Status::Ok
        );
    }
    batch.clear();
    batch.rmw([0; 4], [], increment);
    batch.rmw([1; 4], [], increment);
    batch.put("last", [22]);
    let submit = s.write(&mut batch, 9).unwrap();
    assert!(submit.is_pending());
    assert_eq!(s.pending_count(), 1);
    batch.clear();
    batch.put("current", [33]);
    assert_eq!(s.write(&mut batch, 10).unwrap().status(), Status::Ok);
    assert!(get(&mut s, b"last").is_none());
    let handle = match &submit {
        BatchSubmit::Pending(h) => h.clone(),
        _ => unreachable!(),
    };
    assert!(s.complete_pending_wait(Some(Duration::from_secs(10))));
    assert_eq!(handle.status(), Status::Ok);
    assert_eq!(submit.status(), Status::Ok);
    assert!(!submit.is_pending());
    assert_eq!(get(&mut s, &[0; 4]), Some(vec![1]));
    assert_eq!(get(&mut s, &[1; 4]), Some(vec![2]));
    assert_eq!(get(&mut s, b"last"), Some(vec![22]));
    assert_eq!(get(&mut s, b"current"), Some(vec![33]));
}
#[path = "write_batch/atomic.rs"]
mod atomic;
#[path = "write_batch/recovery.rs"]
mod recovery;
#[path = "write_batch/typed.rs"]
mod typed;

#[test]
fn future_drains_independent_batches_and_keeps_late_validation_errors_on_the_right_handle() {
    use std::task::{Context, Waker};
    let root = Dir::new();
    let store = Store::open(root.config()).unwrap();
    let mut s = store.start_session();
    let mut b = WriteBatch::new();
    for i in 1u64..=100 {
        let mut put = BytesUpsert::<SpanByte>::new(i.to_le_bytes(), [i as u8; 320]);
        assert_eq!(s.upsert(&mut put, i), Status::Ok);
    }
    b.put("never", [5]);
    b.rmw(1u64.to_le_bytes(), [], |_| vec![8; 4096]);
    let invalid = s.write(&mut b, 101).unwrap();
    b.clear();
    b.put("marker", [6]);
    for key in [2u64, 3] {
        b.rmw(key.to_le_bytes(), [], increment);
    }
    let valid = s.write(&mut b, 102).unwrap();
    b.clear();
    assert!(invalid.is_pending() && valid.is_pending());
    assert_eq!(s.pending_count(), 2);
    {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut future = std::pin::pin!(s.complete_pending_future());
        let mut ctx = Context::from_waker(Waker::noop());
        while future.as_mut().poll(&mut ctx).is_pending() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
    }
    assert_eq!(s.serial(), 102);
    assert_eq!(s.pending_count(), 0);
    assert_eq!(invalid.status(), Status::InvalidArgument);
    assert_eq!(valid.status(), Status::Ok);
    assert_eq!(get(&mut s, b"never"), None);
    assert_eq!(get(&mut s, b"marker"), Some(vec![6]));
    assert_eq!(get(&mut s, &1u64.to_le_bytes()), Some(vec![1; 320]));
    assert_eq!(get(&mut s, &2u64.to_le_bytes()), Some(vec![3]));
    assert_eq!(get(&mut s, &3u64.to_le_bytes()), Some(vec![4]));
    b.rmw(4u64.to_le_bytes(), [], increment);
    let on_drop = s.write(&mut b, 110).unwrap();
    assert!(on_drop.is_pending());
    drop(s);
    assert_eq!(on_drop.status(), Status::Ok);
    assert_eq!(
        get(&mut store.start_session(), &4u64.to_le_bytes()),
        Some(vec![5])
    );
}

#[test]
fn evicted_tombstones_make_unforced_deletes_no_ops_without_advancing_the_wal() {
    let root = Dir::new();
    let (store, _) = Store::open_with_wal(root.config(), wal_config()).unwrap();
    let mut s = store.start_session();
    let key = [42; 620];
    let mut b = WriteBatch::new();
    b.delete_with_options(key, FORCE);
    b.put("live", [90; 1024]);
    b.put("replace", [17; 128]);
    assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
    let evict = store.tail_address();
    for i in 2u64..=14 {
        b.clear();
        b.put(i.to_le_bytes(), [1; 2010]);
        assert_eq!(s.write(&mut b, i).unwrap().status(), Status::Ok);
    }
    assert!(store.head_address() > evict);
    let before = store.tail_address();
    assert_eq!(store.sync_wal().unwrap(), 14);
    b.clear();
    b.delete(key);
    b.rmw_with_options(key, [9], increment, EXISTING);
    b.delete("missing");
    let pending = s.write(&mut b, 15).unwrap();
    assert!(pending.is_pending());
    b.clear();
    assert!(s.complete_pending_wait(Some(Duration::from_secs(10))));
    assert_eq!(pending.status(), Status::Ok);
    assert_eq!(store.sync_wal().unwrap(), 14);
    assert_eq!(store.tail_address(), before);

    b.delete("live");
    let pending = s.write(&mut b, 16).unwrap();
    assert!(pending.is_pending());
    assert!(s.complete_pending(true));
    assert_eq!(pending.status(), Status::Ok);
    assert_eq!(store.sync_wal().unwrap(), 15);
    assert_eq!(get(&mut s, b"live"), None);

    // A creating RMW following a delete is an unconditional replacement.
    // The old value on disk cannot affect either the result or admission.
    b.clear();
    b.delete("replace");
    b.rmw("replace", [7], |_| panic!("read a superseded value"));
    assert!(matches!(
        s.write(&mut b, 18),
        Ok(BatchSubmit::Done(Status::Ok))
    ));
    assert_eq!(store.sync_wal().unwrap(), 16);
    assert_eq!(get(&mut s, b"replace"), Some(vec![7]));
}
