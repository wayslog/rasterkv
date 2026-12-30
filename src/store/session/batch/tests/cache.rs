//! Force a real cache CAS after the first publication, while the second
//! key is comparing a cached key. No production scheduling hooks are needed.

use super::*;
use crate::log::read_cache::ReadCacheConfig;
use crate::types::{KeyContext, ReadContext, RmwContext, UpsertContext, ValueSlot, WalCodec};
use crate::wal::WalConfig;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

thread_local! {
    static COMPARE: Cell<Option<Arc<Gate>>> = const { Cell::new(None) };
}

struct Gate {
    start: mpsc::Sender<()>,
    finish: Mutex<mpsc::Receiver<()>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
struct Number(u64);

// SAFETY: a fixed, immutable integer key. The comparison gate only changes
// the interleaving of the test threads, never the key or equality result.
unsafe impl Key for Number {
    fn hash(&self) -> u64 {
        self.0
    }
    unsafe fn eq_ptr(lhs: *const Self, rhs: *const Self) -> bool {
        // SAFETY: both fixed headers are protected by the calling engine.
        let (a, b) = unsafe { (*lhs, *rhs) };
        if a.0 == 2
            && let Some(gate) = COMPARE.take()
        {
            gate.start.send(()).unwrap();
            gate.finish
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .unwrap();
        }
        a == b
    }
}

impl WalCodec for Number {
    fn encode_wal(&self, out: &mut Vec<u8>) {
        self.0.encode_wal(out);
    }
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        u64::decode_wal(bytes).map(Self)
    }
}

#[derive(Clone)]
struct Op {
    key: Number,
    value: u64,
    copies: Arc<AtomicUsize>,
    gate: Option<Arc<Gate>>,
}

impl Op {
    fn new(key: u64, value: u64) -> Self {
        Self {
            key: Number(key),
            value,
            copies: Arc::default(),
            gate: None,
        }
    }
}

// SAFETY: the referenced field is the complete stable inline key.
unsafe impl KeyContext<Number> for Op {
    fn key(&self) -> &Number {
        &self.key
    }
}

impl ReadContext<Number, u64> for Op {
    fn get(&mut self, value: &u64) {
        self.value = *value;
    }
}

// SAFETY: each update initializes one fresh integer and never edits a shared value.
unsafe impl UpsertContext<Number, u64> for Op {
    fn put(&mut self, slot: ValueSlot<'_, u64>) {
        slot.write(self.value)
    }
    fn put_atomic(&mut self, _: &u64) -> bool {
        false
    }
}

// SAFETY: both creation and copy initialize one fresh integer.
unsafe impl RmwContext<Number, u64> for Op {
    fn rmw_initial(&mut self, slot: ValueSlot<'_, u64>) {
        self.put(slot)
    }
    fn rmw_copy(&mut self, old: &u64, slot: ValueSlot<'_, u64>) {
        if self.copies.fetch_add(1, Ordering::SeqCst) == 0
            && let Some(gate) = &self.gate
        {
            COMPARE.set(Some(gate.clone()));
        }
        slot.write(*old + self.value);
    }
    fn rmw_atomic(&mut self, _: &u64) -> bool {
        false
    }
}

#[test]
fn cache_replacement_retries_under_stripes_and_a_new_log_head_recomputes_one_key() {
    for wal in [true, false] {
        let root = std::env::temp_dir().join(format!("batch-cache-{}", Guid::new()));
        let cfg = StoreConfig {
            filepath: Some(root.clone()),
            read_cache: Some(ReadCacheConfig {
                log: config().log,
                pre_allocate: false,
            }),
            ..config()
        };
        let store = if wal {
            FasterKv::<Number, u64>::open_with_wal(cfg.clone(), WalConfig::default())
                .unwrap()
                .0
        } else {
            FasterKv::new(cfg.clone())
        };
        let mut s = store.start_session();
        assert_eq!(s.upsert(&mut Op::new(1, 10), 1), Status::Ok);
        assert_eq!(s.upsert(&mut Op::new(2, 20), 2), Status::Ok);
        let core = store.core();
        core.hlog.shift_read_only_to(store.tail_address());
        s.refresh();
        let head = core.index.find(2).unwrap().entry.address();
        assert!(core.insert_cached(head, &core.record(head), false));
        let cached = core.index.find(2).unwrap().entry.address();
        assert!(cached.in_read_cache());
        let (start, rx) = mpsc::channel();
        let (finish, done) = mpsc::channel();
        let first = Op::new(1, 1);
        let mut second = Op::new(2, 1);
        second.gate = Some(Arc::new(Gate {
            start,
            finish: Mutex::new(done),
        }));
        let mut batch = WriteBatch::new();
        batch.rmw_context(first.clone());
        batch.rmw_context(second.clone());
        std::thread::scope(|scope| {
            let shared = &store;
            scope.spawn(move || {
                rx.recv_timeout(Duration::from_secs(10)).unwrap();
                let mut worker = shared.start_session();
                let mut read = Op::new(1, 0);
                assert_eq!(worker.read(&mut read, 1), Status::Ok);
                assert_eq!(read.value, 11);
                if wal {
                    assert!(core.insert_cached(cached, &core.record(head), false));
                } else {
                    assert_eq!(worker.upsert(&mut Op::new(2, 90), 2), Status::Ok);
                }
                drop(worker);
                finish.send(()).unwrap();
            });
            let result = s.write(&mut batch, 3).unwrap();
            if result.is_pending() {
                assert!(s.complete_pending(true));
            }
            assert_eq!(result.status(), Status::Ok);
        });
        assert_eq!(first.copies.load(Ordering::Acquire), 1);
        assert_eq!(
            second.copies.load(Ordering::Acquire),
            if wal { 1 } else { 2 }
        );
        let mut read = Op::new(2, 0);
        assert_eq!(s.read(&mut read, 4), Status::Ok);
        assert_eq!(read.value, if wal { 21 } else { 91 });
        drop(s);
        drop(store);
        if wal {
            let (store, replay) =
                FasterKv::<Number, u64>::open_with_wal(cfg, WalConfig::default()).unwrap();
            assert_eq!((replay.durable_lsn, replay.replayed_records), (3, 4));
            let mut s = store.start_session();
            for (k, v) in [(1, 11), (2, 21)] {
                let mut read = Op::new(k, 0);
                assert_eq!(s.read(&mut read, k), Status::Ok);
                assert_eq!(read.value, v);
            }
        }
        if root.exists() {
            std::fs::remove_dir_all(root).unwrap();
        }
    }
}
