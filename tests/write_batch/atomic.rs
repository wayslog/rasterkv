use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

type AtomicStore = FasterKv<SpanByteKey, AtomicSpanByte>;
type AtomicBatch = WriteBatch<SpanByteKey, AtomicSpanByte>;

fn get_atomic(s: &mut Session<'_, SpanByteKey, AtomicSpanByte>, key: &[u8]) -> Vec<u8> {
    let mut read = BytesRead::<AtomicSpanByte>::new(key);
    assert_eq!(s.read(&mut read, s.serial() + 1), Status::Ok);
    read.bytes().unwrap().to_vec()
}

#[test]
fn one_key_reuses_capacity_but_two_distinct_keys_always_append() {
    let root = Dir::new();
    {
        let (store, _) = AtomicStore::open_with_wal(root.config(), wal_config()).unwrap();
        let mut s = store.start_session();
        let mut b = AtomicBatch::new();
        b.put_with_min_capacity("a", [1], 8);
        b.put_with_min_capacity("b", [2], 8);
        assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
        let initial = store.tail_address();
        b.clear();
        b.put("a", [4, 0]);
        assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::Ok);
        b.clear();
        b.rmw_with_min_capacity("a", [0], increment, 8);
        assert_eq!(s.write(&mut b, 3).unwrap().status(), Status::Ok);
        assert_eq!(store.tail_address(), initial);
        b.rmw_with_min_capacity("b", [0], increment, 16);
        assert_eq!(s.write(&mut b, 4).unwrap().status(), Status::Ok);
        let after = store.tail_address();
        assert!(after > initial);
        assert_eq!(get_atomic(&mut s, b"a"), [6]);
        assert_eq!(get_atomic(&mut s, b"b"), [3]);
        b.clear();
        b.rmw("b", [], |_| vec![9; 16]);
        assert_eq!(s.write(&mut b, 7).unwrap().status(), Status::Ok);
        assert_eq!(store.tail_address(), after);
        b.clear();
        b.rmw("a", [], |_| vec![7; 33]);
        assert_eq!(s.write(&mut b, 8).unwrap().status(), Status::Ok);
        assert!(store.tail_address() > after);
        let after = store.tail_address();
        b.clear();
        b.put_with_min_capacity("a", [1], 80);
        assert_eq!(s.write(&mut b, 9).unwrap().status(), Status::Ok);
        assert!(store.tail_address() > after);
        b.clear();
        b.rmw_with_min_capacity("b", [], increment, 120);
        assert_eq!(s.write(&mut b, 10).unwrap().status(), Status::Ok);
        b.clear();
        b.rmw("a", [], increment);
        b.rmw_with_options("not-there", [], increment, EXISTING);
        let after = store.tail_address();
        assert_eq!(s.write(&mut b, 11).unwrap().status(), Status::Ok);
        assert!(
            store.tail_address() > after,
            "a second no-op key still forbids in-place writes"
        );
        assert_eq!(store.sync_wal().unwrap(), 9);
    }
    let (store, replay) = AtomicStore::open_with_wal(root.config(), wal_config()).unwrap();
    assert_eq!(replay.durable_lsn, 9);
    let mut s = store.start_session();
    assert_eq!(get_atomic(&mut s, b"a"), [2]);
    assert_eq!(get_atomic(&mut s, b"b"), [10]);
}

#[test]
fn in_place_race_recomputes_only_the_stale_rmw_and_never_loses_an_increment() {
    for wal_enabled in [false, true] {
        let root = Dir::new();
        let store = if wal_enabled {
            AtomicStore::open_with_wal(root.config(), wal_config())
                .unwrap()
                .0
        } else {
            AtomicStore::new(config())
        };
        let mut s = store.start_session();
        let mut b = AtomicBatch::new();
        b.put_with_min_capacity("first", [1], 8);
        b.put_with_min_capacity("second", [10], 8);
        assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
        let common = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(Barrier::new(2));
        let once = AtomicBool::new(true);
        b.clear();
        let count = common.clone();
        b.rmw("first", [], move |v| {
            count.fetch_add(1, Ordering::Relaxed);
            increment(v)
        });
        let sync = gate.clone();
        b.rmw("second", [], move |v| {
            if once.swap(false, Ordering::SeqCst) {
                sync.wait();
                sync.wait();
            }
            increment(v)
        });
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut other = store.start_session();
                gate.wait();
                let mut rmw = BytesRmw::<AtomicSpanByte>::new(b"second", [], increment);
                let status = other.rmw(&mut rmw, 1);
                gate.wait();
                assert_eq!(status, Status::Ok);
            });
            assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::Ok);
        });
        assert_eq!(common.load(Ordering::Relaxed), 1);
        assert_eq!(get_atomic(&mut s, b"first"), [2]);
        assert_eq!(get_atomic(&mut s, b"second"), [12]);
        if wal_enabled {
            assert_eq!(store.sync_wal().unwrap(), 3);
            drop(s);
            drop(store);
            let (recovered, _) = AtomicStore::open_with_wal(root.config(), wal_config()).unwrap();
            let mut s = recovered.start_session();
            assert_eq!(get_atomic(&mut s, b"first"), [2]);
            assert_eq!(get_atomic(&mut s, b"second"), [12]);
        }
    }
}

fn add64(value: &[u8]) -> Vec<u8> {
    (u64::from_le_bytes(value.try_into().unwrap()) + 1)
        .to_le_bytes()
        .to_vec()
}

#[test]
fn opposite_order_batches_and_unlogged_writes_serialize_on_a_wal_store() {
    let root = Dir::new();
    let mut cfg = root.config();
    cfg.log.memory_pages = 32;
    let (store, _) = AtomicStore::open_with_wal(cfg.clone(), wal_config()).unwrap();
    let mut b = AtomicBatch::new();
    for key in [b"a", b"b"] {
        b.put(key, 0u64.to_le_bytes());
    }
    assert_eq!(
        store.start_session().write(&mut b, 1).unwrap().status(),
        Status::Ok
    );
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        for n in 0..4 {
            let store = &store;
            let start = &start;
            scope.spawn(move || {
                let mut s = store.start_session();
                let mut b = AtomicBatch::new();
                let keys = if n % 2 == 0 {
                    [b"a", b"b"]
                } else {
                    [b"b", b"a"]
                };
                for key in keys {
                    b.rmw(key, [], add64);
                }
                let mode = if n < 2 {
                    WalWriteMode::Buffered
                } else {
                    WalWriteMode::Disabled
                };
                start.wait();
                for serial in 1..=50 {
                    let status = s.write_with_options(&mut b, serial, options(mode)).unwrap();
                    if status.is_pending() {
                        assert!(s.complete_pending(true));
                    }
                    assert_eq!(status.status(), Status::Ok);
                    s.refresh();
                }
            });
        }
    });
    assert_eq!(store.sync_wal().unwrap(), 101);
    let mut s = store.start_session();
    for key in [b"a", b"b"] {
        assert_eq!(get_atomic(&mut s, key), 200u64.to_le_bytes());
    }
    b.clear();
    b.rmw("a", [], add64);
    b.rmw("b", [], add64);
    assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::Ok);
    drop(s);
    drop(store);
    let (store, replay) = AtomicStore::open_with_wal(cfg, wal_config()).unwrap();
    assert_eq!(replay.durable_lsn, 102);
    let mut s = store.start_session();
    for key in [b"a", b"b"] {
        assert_eq!(get_atomic(&mut s, key), 201u64.to_le_bytes());
    }
}

#[test]
fn folded_capacity_is_retained_and_growth_transforms_once_even_on_rejection() {
    for logged in [false, true] {
        let root = Dir::new();
        let store = if logged {
            AtomicStore::open_with_wal(root.config(), wal_config())
                .unwrap()
                .0
        } else {
            AtomicStore::new(config())
        };
        let mut s = store.start_session();
        let mut batch = AtomicBatch::new();
        batch.put_with_min_capacity("key", [0], 32);
        batch.rmw("key", [], increment);
        batch.rmw_with_min_capacity("key", [], increment, 8);
        assert_eq!(s.write(&mut batch, 1).unwrap().status(), Status::Ok);
        let initial = store.tail_address();
        batch.clear();
        batch.rmw("key", [], |v| vec![v[0] + 1; 32]);
        assert_eq!(s.write(&mut batch, 2).unwrap().status(), Status::Ok);
        assert_eq!(store.tail_address(), initial);
        let count = Arc::new(AtomicUsize::new(0));
        for (i, n) in [4096, 8, 33].into_iter().enumerate() {
            batch.clear();
            let calls = count.clone();
            batch.rmw("key", [], move |v| {
                calls.fetch_add(1, Ordering::Relaxed);
                vec![v[0] + 1; n]
            });
            let result = s.write(&mut batch, 3 + i as u64);
            assert_eq!(count.load(Ordering::Relaxed), i + 1);
            if n == 4096 {
                assert!(matches!(
                    result,
                    Err(WriteBatchError::RecordTooLarge { op_index: 0, .. })
                ));
                assert_eq!(s.serial(), 2);
                assert_eq!(get_atomic(&mut s, b"key"), [3; 32]);
            } else {
                assert_eq!(result.unwrap().status(), Status::Ok);
            }
            assert_eq!(store.tail_address() == initial, n <= 32 || n == 4096);
        }
        assert_eq!(get_atomic(&mut s, b"key"), [5; 33]);
        assert_eq!(store.sync_wal().unwrap(), if logged { 4 } else { 0 });
    }
}

#[test]
fn a_stale_single_byte_rmw_cannot_overwrite_an_intervening_atomic_update() {
    let store = AtomicStore::new(config());
    let mut s = store.start_session();
    let mut b = AtomicBatch::new();
    b.put("n", [1]);
    assert_eq!(s.write(&mut b, 1).unwrap().status(), Status::Ok);
    let gate = Arc::new(Barrier::new(2));
    let side = gate.clone();
    let once = AtomicBool::new(true);
    b.clear();
    b.rmw("n", [], move |v| {
        if once.swap(false, Ordering::SeqCst) {
            side.wait();
            side.wait();
        }
        increment(v)
    });
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut s = store.start_session();
            gate.wait();
            let result = s.rmw(&mut BytesRmw::<AtomicSpanByte>::new("n", [], increment), 1);
            gate.wait();
            assert_eq!(result, Status::Ok);
        });
        assert_eq!(s.write(&mut b, 2).unwrap().status(), Status::Ok);
    });
    assert_eq!(get_atomic(&mut s, b"n"), [3]);
}

#[test]
fn unlogged_multi_key_appends_compete_with_lock_free_single_key_updates() {
    let mut cfg = config();
    cfg.log.memory_pages = 128;
    let store = AtomicStore::new(cfg);
    let mut seed = AtomicBatch::new();
    for key in [b"a", b"b"] {
        seed.put(key, 0u64.to_le_bytes());
    }
    assert_eq!(
        store.start_session().write(&mut seed, 1).unwrap().status(),
        Status::Ok
    );
    let start = Barrier::new(3);
    std::thread::scope(|scope| {
        for worker in 0..3 {
            let store = &store;
            let start = &start;
            scope.spawn(move || {
                let mut s = store.start_session();
                let keys = if worker == 0 {
                    [b"a", b"b"]
                } else {
                    [b"b", b"a"]
                };
                let mut b = AtomicBatch::new();
                for key in keys {
                    b.rmw(key, [], add64);
                }
                start.wait();
                for serial in 1..=100 {
                    if worker == 2 {
                        for (i, key) in keys.into_iter().enumerate() {
                            let mut update = BytesRmw::<AtomicSpanByte>::new(key, [], add64);
                            assert_eq!(s.rmw(&mut update, serial * 2 + i as u64), Status::Ok);
                        }
                    } else {
                        let result = s.write(&mut b, serial).unwrap();
                        if result.is_pending() {
                            assert!(s.complete_pending(true));
                        }
                        assert_eq!(result.status(), Status::Ok);
                    }
                    s.refresh();
                }
            });
        }
    });
    let mut s = store.start_session();
    for key in [b"a", b"b"] {
        assert_eq!(get_atomic(&mut s, key), 300u64.to_le_bytes());
    }
}
