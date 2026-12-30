use super::*;
use rasterkv::{F2Config, F2Kv, F2Session, ReadCacheConfig};

type F2 = F2Kv<SpanByteKey, SpanByte>;

fn f2_config(root: &Dir) -> F2Config {
    let log = config().log;
    F2Config {
        hot_index_buckets: 256,
        cold_index_buckets: 256,
        hot_log: log,
        cold_log: log,
        cold_index_log: LogConfig {
            memory_pages: 32,
            ..log
        },
        hot_read_cache: Some(ReadCacheConfig {
            log,
            pre_allocate: false,
        }),
        ..F2Config::new(&root.0)
    }
}

fn get_f2(s: &mut F2Session<'_, SpanByteKey, SpanByte>, key: &[u8]) -> Option<Vec<u8>> {
    let mut read = BytesRead::<SpanByte>::new(key);
    match s.read(&mut read, s.serial() + 1) {
        Status::Ok => read.bytes().map(ToOwned::to_owned),
        Status::NotFound => None,
        Status::Pending => {
            assert!(s.complete_pending_wait(Some(Duration::from_secs(10))));
            let (status, value) = read.take_result().unwrap();
            assert!(matches!(status, Status::Ok | Status::NotFound));
            value
        }
        other => panic!("unexpected read {other:?}"),
    }
}

#[test]
fn a_torn_final_batch_never_replays_a_prefix_over_a_durable_frame() {
    let root = Dir::new();
    let segment = root.0.join("wal/wal.0000000000000000.log");
    let boundary = {
        let (store, _) = Store::open_with_wal(root.config(), wal_config()).unwrap();
        let mut s = store.start_session();
        let mut b = WriteBatch::new();
        b.put("old", [7]);
        b.put("stay", [8]);
        assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
        let boundary = fs::metadata(&segment).unwrap().len() as usize;
        b.clear();
        b.put("new", [1; 512]);
        b.delete("old");
        b.rmw("stay", [], increment);
        assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::Ok);
        boundary
    };
    let image = fs::read(&segment).unwrap();
    assert_eq!(image[boundary + 3], 4);
    for cut in [
        boundary + 1,
        boundary + 24,
        boundary + 28,
        boundary + 550,
        image.len() - 8,
        image.len() - 1,
        image.len(),
    ] {
        fs::write(&segment, &image[..cut]).unwrap();
        let (store, report) = Store::open_with_wal(root.config(), wal_config()).unwrap();
        let mut s = store.start_session();
        if cut < image.len() {
            assert_eq!((report.durable_lsn, report.replayed_records), (1, 2));
            assert_eq!(get(&mut s, b"old"), Some(vec![7]));
            assert_eq!(get(&mut s, b"stay"), Some(vec![8]));
            assert_eq!(get(&mut s, b"new"), None);
            assert_eq!(fs::metadata(&segment).unwrap().len(), boundary as u64);
        } else {
            assert_eq!((report.durable_lsn, report.replayed_records), (2, 5));
            assert_eq!(get(&mut s, b"old"), None);
            assert_eq!(get(&mut s, b"stay"), Some(vec![9]));
            assert_eq!(get(&mut s, b"new"), Some(vec![1; 512]));
        }
    }
}

#[test]
fn rotation_failure_poisons_every_mode_including_disabled_and_empty_submissions() {
    let root = Dir::new();
    let mut cfg = root.config();
    cfg.log.memory_pages = 32;
    let (store, _) = Store::open_with_wal(cfg.clone(), wal_config()).unwrap();
    let mut s = store.start_session();
    let mut b = WriteBatch::new();
    for n in 0u8..16 {
        b.put([n], vec![n; 3950]);
    }
    assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
    assert_eq!(store.wal_durable_lsn(), Some(1));
    let blocker = root.0.join("wal/wal.0000000000000001.log");
    fs::create_dir(&blocker).unwrap();
    b.clear();
    b.put("lost", [1; 3000]);
    b.put("other", [2]);
    assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::IoError);
    fs::remove_dir(&blocker).unwrap();
    let before = store.tail_address();
    assert!(store.sync_wal().is_err());
    b.clear();
    for _ in 0..2 {
        for mode in [
            WalWriteMode::StoreDefault,
            WalWriteMode::ForceSync,
            WalWriteMode::Buffered,
            WalWriteMode::Disabled,
        ] {
            assert_eq!(
                s.write_with_options(&mut b, 3, options(mode)).unwrap_err(),
                WriteBatchError::Engine(Status::IoError)
            );
        }
        b.put("rejected", [1]);
    }
    assert_eq!(store.tail_address(), before);
    assert_eq!(get(&mut s, b"rejected"), None);
    drop(s);
    drop(store);
    let (store, report) = Store::open_with_wal(cfg, wal_config()).unwrap();
    assert_eq!((report.durable_lsn, report.replayed_records), (1, 16));
    let mut s = store.start_session();
    for key in [b"other".as_slice(), b"lost", b"rejected"] {
        assert_eq!(get(&mut s, key), None);
    }
}

#[test]
fn buffered_batch_crosses_a_joint_checkpoint_and_cold_rmw_replays_with_forced_delete() {
    let root = Dir::new();
    let cfg = f2_config(&root);
    let (mut store, _) = F2::open_with_wal(cfg.clone(), wal_config()).unwrap();
    let mut b = WriteBatch::new();
    {
        let mut s = store.start_session();
        for serial in 1..=8u64 {
            b.clear();
            for n in 0..16 {
                let key = ((serial - 1) * 16 + n) as u8;
                b.put([key], [key; 256]);
            }
            assert_eq!(
                s.write_with_options(&mut b, serial, options(WalWriteMode::Buffered))
                    .unwrap()
                    .status(),
                Status::Ok
            );
        }
    }
    store.wait_for_flushes().unwrap();
    let until = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
    let token = store.checkpoint().unwrap();
    assert_eq!(store.wal_durable_lsn(), Some(8));
    {
        let mut s = store.start_session();
        b.clear();
        b.rmw([1], [0], increment);
        b.rmw([2], [0], increment);
        b.delete([3]);
        b.put("marker", [7]);
        let submit = s
            .write_with_options(&mut b, 1, options(WalWriteMode::Buffered))
            .unwrap();
        assert!(submit.is_pending());
        b.clear();
        assert!(s.complete_pending_wait(Some(Duration::from_secs(10))));
        assert_eq!(submit.status(), Status::Ok);
        assert_eq!(store.wal_durable_lsn(), Some(8));
        assert_eq!(store.sync_wal().unwrap(), 9);
    }
    drop(store);
    let (store, report) = F2::open_with_wal(cfg, wal_config()).unwrap();
    assert_eq!(report.checkpoint_log_token, Some(token));
    assert_eq!((report.durable_lsn, report.replayed_records), (9, 4));
    let mut s = store.start_session();
    assert_eq!(get_f2(&mut s, &[1]), Some(vec![2]));
    assert_eq!(get_f2(&mut s, &[2]), Some(vec![3]));
    assert_eq!(get_f2(&mut s, &[3]), None);
    assert_eq!(get_f2(&mut s, b"marker"), Some(vec![7]));
    assert_eq!(get_f2(&mut s, &[4]), Some(vec![4; 256]));
}

#[test]
fn one_large_frame_spills_between_subrecords_during_memory_hot_f2_replay() {
    let root = Dir::new();
    let mut cfg = f2_config(&root);
    cfg.hot_dir = PathBuf::new();
    cfg.hot_log.memory_pages = 32;
    cfg.max_completed_sessions = 1;
    {
        let (store, _) = F2::open_with_wal(cfg.clone(), wal_config()).unwrap();
        let mut s = store.start_session();
        let mut b = WriteBatch::with_capacity(65536);
        for n in 0..100u8 {
            b.put([n], [n; 640]);
        }
        assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
        assert_eq!(store.sync_wal().unwrap(), 1);
    }
    cfg.hot_log.memory_pages = 4;
    let (store, report) = F2::open_with_wal(cfg, wal_config()).unwrap();
    assert_eq!((report.durable_lsn, report.replayed_records), (1, 100));
    assert!(store.hot_store().begin_address().page() > 0);
    assert!(store.hot_store().head_address() <= store.hot_store().begin_address());
    assert_eq!(store.session_history_evictions(), 0);
    assert_eq!(store.num_active_sessions(), 0);
    let mut s = store.start_session();
    for n in 0..100u8 {
        assert_eq!(get_f2(&mut s, &[n]), Some(vec![n; 640]));
    }
}

#[test]
fn joint_checkpoint_keeps_pending_cold_reads_and_their_hot_siblings_on_the_old_side() {
    use rasterkv::Phase;
    use std::time::Instant;
    let root = Dir::new();
    let cfg = f2_config(&root);
    let store = F2::open(cfg.clone()).unwrap();
    {
        let mut seed = store.start_session();
        for i in 1u8..=128 {
            let mut put = BytesUpsert::<SpanByte>::new([i], [i; 256]);
            assert_eq!(seed.upsert(&mut put, u64::from(i)), Status::Ok);
        }
    }
    store.wait_for_flushes().unwrap();
    let until = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
    assert!(store.cold_compaction_limit().page() > 0);

    let mut old = store.start_session();
    let mut new = store.start_session();
    let old_guid = old.guid();
    let new_guid = new.guid();
    let deadline = Instant::now() + Duration::from_secs(30);
    let token = store.checkpoint_async(false, None).unwrap();
    let phase = || store.hot_store().system_state().phase;
    while phase() != Phase::PrepIndexCheckpoint {
        assert!(Instant::now() < deadline, "{:?}", phase());
        std::thread::yield_now();
    }
    new.refresh();
    while phase() != Phase::Prepare {
        old.refresh();
        assert!(Instant::now() < deadline, "{:?}", phase());
        std::thread::yield_now();
    }
    old.refresh();
    let mut b = WriteBatch::new();
    b.rmw([1], [0], increment);
    b.rmw([2], [0], increment);
    b.put("old", [9]);
    b.delete([3]);
    let early = old.write(&mut b, 7).unwrap();
    assert!(early.is_pending());
    b.clear();
    while phase() == Phase::Prepare {
        new.refresh();
        assert!(Instant::now() < deadline);
    }
    new.refresh();
    b.put("new", [4]);
    b.put([1], [90]);
    let late = new.write(&mut b, 1).unwrap();
    assert!(late.is_pending());
    b.clear();
    assert!(!new.complete_pending(false));
    assert!(late.is_pending());
    while !old.complete_pending(false) | !new.complete_pending(false) {
        assert!(Instant::now() < deadline, "{:?}", phase());
        std::thread::yield_now();
    }
    assert_eq!(early.status(), Status::Ok);
    assert_eq!(late.status(), Status::Ok);
    assert_eq!(get_f2(&mut new, &[1]), Some(vec![90]));
    assert_eq!(get_f2(&mut new, b"new"), Some(vec![4]));
    drop((old, new));
    store.wait_for_checkpoint().unwrap();
    drop(store);
    let mut reopened = F2::open(cfg).unwrap();
    reopened.recover(token).unwrap();
    let (mut recovered, serial) = reopened.continue_session(old_guid).unwrap();
    assert_eq!(serial, 7);
    assert_eq!(reopened.continue_session(new_guid).unwrap().1, 0);
    for (key, value) in [(1, 2), (2, 3)] {
        assert_eq!(get_f2(&mut recovered, &[key]), Some(vec![value]));
    }
    assert_eq!(get_f2(&mut recovered, b"old"), Some(vec![9]));
    assert_eq!(get_f2(&mut recovered, &[3]), None);
    assert_eq!(get_f2(&mut recovered, b"new"), None);
}

#[test]
fn force_sync_survives_process_exit_while_an_unflushed_later_batch_does_not() {
    const WORKER_DIR: &str = "RASTERKV_BATCH_EXIT_DIR";
    const EXIT: i32 = 53;
    if let Some(path) = std::env::var_os(WORKER_DIR) {
        let dir = Dir(PathBuf::from(path));
        let (store, _) = Store::open_with_wal(dir.config(), wal_config()).unwrap();
        let mut s = store.start_session();
        let mut b = WriteBatch::new();
        b.put("debit", [100]);
        b.put("credit", [0]);
        assert_eq!(
            s.write_with_options(&mut b, 1, options(WalWriteMode::Buffered))
                .unwrap()
                .status(),
            Status::Ok
        );
        b.clear();
        b.rmw("debit", [], |v| vec![v[0] - 10]);
        b.rmw("credit", [], |v| vec![v[0] + 10]);
        assert_eq!(
            s.write_with_options(&mut b, 2, options(WalWriteMode::ForceSync))
                .unwrap()
                .status(),
            Status::Ok
        );
        b.clear();
        b.put("debit", [0]);
        b.delete("credit");
        assert_eq!(
            s.write_with_options(&mut b, 3, options(WalWriteMode::Buffered))
                .unwrap()
                .status(),
            Status::Ok
        );
        assert_eq!(store.wal_durable_lsn(), Some(2));
        // Exit from the writer without running session or engine destructors.
        std::process::exit(EXIT);
    }
    let dir = Dir::new();
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "recovery::force_sync_survives_process_exit_while_an_unflushed_later_batch_does_not",
        ])
        .env(WORKER_DIR, &dir.0)
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(EXIT), "{child:?}");
    let (store, report) = Store::open_with_wal(dir.config(), wal_config()).unwrap();
    assert_eq!((report.durable_lsn, report.replayed_records), (2, 4));
    let mut s = store.start_session();
    assert_eq!(get(&mut s, b"debit"), Some(vec![90]));
    assert_eq!(get(&mut s, b"credit"), Some(vec![10]));
}
