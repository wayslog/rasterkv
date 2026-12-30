//! End-to-end crash-durability (`RPO = 0`) tests for `WalCodec`,
//! `FasterKv::open_with_wal`, `FasterKv::with_device_and_wal`, and
//! `F2Kv::open_with_wal`.

#[path = "wal_durability/anchors.rs"]
mod anchors;
#[path = "wal_durability/recovery.rs"]
mod recovery;

use rasterkv::prelude::*;
use rasterkv::{
    AutoCompactionConfig, DeleteOptions, DeviceOptions, F2Config, F2Kv, F2Session, FileDevice,
    Guid, Key, NullDevice, ReadCacheConfig, Value, faster_hash, inspect_path,
};
use std::cell::Cell;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("raster-wal-{prefix}-{}", Guid::new()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ============================================================================
// 1. Custom Key & Value WITHOUT `WalCodec` must work normally when WAL is off
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NonWalKey(u64);

// SAFETY: plain `u64` accepts all bit patterns, owns no resources, and is relocatable.
unsafe impl Key for NonWalKey {
    fn hash(&self) -> u64 {
        faster_hash(&self.0.to_le_bytes())
    }
}

#[repr(C)]
struct NonWalVal(AtomicU64);

// SAFETY: `AtomicU64` accepts all bit patterns, owns no resources, and has fixed size.
unsafe impl Value for NonWalVal {
    fn initialize_empty(slot: ValueSlot<'_, Self>) {
        slot.write(Self(AtomicU64::new(0)));
    }
}

#[derive(Clone)]
struct NonWalOp {
    key: NonWalKey,
    val: u64,
    out: Rc<Cell<Option<(Status, u64)>>>,
}

// SAFETY: `self.key` is fixed-size and stable across clones.
unsafe impl KeyContext<NonWalKey> for NonWalOp {
    fn key(&self) -> &NonWalKey {
        &self.key
    }
}

impl ReadContext<NonWalKey, NonWalVal> for NonWalOp {
    fn get(&mut self, value: &NonWalVal) {
        self.val = value.0.load(Ordering::Acquire);
    }
    fn on_complete(&mut self, status: Status) {
        self.out.set(Some((status, self.val)));
    }
}

// SAFETY: initializes all 8 bytes of `NonWalVal` and updates atomically in place.
unsafe impl UpsertContext<NonWalKey, NonWalVal> for NonWalOp {
    fn put(&mut self, slot: ValueSlot<'_, NonWalVal>) {
        slot.write(NonWalVal(AtomicU64::new(self.val)));
    }
    fn put_atomic(&mut self, value: &NonWalVal) -> bool {
        value.0.store(self.val, Ordering::Release);
        true
    }
}

#[test]
fn non_wal_codec_types_work_unchanged_without_wal_on_faster_kv_and_f2() {
    let dir = TempDir::new("no-wal-codec");
    let store = FasterKv::<NonWalKey, NonWalVal>::open(StoreConfig {
        index_buckets: 64,
        filepath: Some(dir.0.join("single")),
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    })
    .unwrap();
    assert!(!store.wal_enabled());
    assert_eq!(store.wal_durable_lsn(), None);
    {
        let mut s = store.start_session();
        let mut put = NonWalOp {
            key: NonWalKey(7),
            val: 42,
            out: Rc::default(),
        };
        assert_eq!(s.upsert(&mut put, 1), Status::Ok);
        let mut get = NonWalOp {
            key: NonWalKey(7),
            val: 0,
            out: Rc::default(),
        };
        assert_eq!(s.read(&mut get, 2), Status::Ok);
        assert_eq!(get.val, 42);
    }
    drop(store);

    let mut f2_cfg = F2Config::new(dir.0.join("f2"));
    f2_cfg.hot_index_buckets = 64;
    f2_cfg.cold_index_buckets = 64;
    f2_cfg.hot_log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };
    f2_cfg.cold_log = f2_cfg.hot_log;
    f2_cfg.cold_index_log = f2_cfg.hot_log;
    let f2 = F2Kv::<NonWalKey, NonWalVal>::open(f2_cfg).unwrap();
    assert!(!f2.wal_enabled());
    assert_eq!(f2.wal_durable_lsn(), None);
    let mut fsess = f2.start_session();
    let mut put = NonWalOp {
        key: NonWalKey(9),
        val: 99,
        out: Rc::default(),
    };
    assert_eq!(fsess.upsert(&mut put, 1), Status::Ok);
    let mut get = NonWalOp {
        key: NonWalKey(9),
        val: 0,
        out: Rc::default(),
    };
    assert_eq!(fsess.read(&mut get, 2), Status::Ok);
    assert_eq!(get.val, 99);
}

// ============================================================================
// 2. Custom Key & Value WITH safe `WalCodec` + `SpanByte` / `AtomicSpanByte`
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CustomKey(u64);

// SAFETY: plain `u64` layout.
unsafe impl Key for CustomKey {
    fn hash(&self) -> u64 {
        faster_hash(&self.0.to_le_bytes())
    }
}

impl WalCodec for CustomKey {
    fn encode_wal(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.0.to_le_bytes());
    }
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        let raw: [u8; 8] = bytes.try_into().ok()?;
        Some(Self(u64::from_le_bytes(raw)))
    }
}

#[repr(C)]
struct CustomAccount {
    balance: AtomicU64,
    tag: u64,
}

// SAFETY: 16-byte no-padding POD header with atomic `balance`.
unsafe impl Value for CustomAccount {
    fn initialize_empty(slot: ValueSlot<'_, Self>) {
        slot.write(Self {
            balance: AtomicU64::new(0),
            tag: 0,
        });
    }
}

impl WalCodec for CustomAccount {
    fn encode_wal(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.balance.load(Ordering::Acquire).to_le_bytes());
        out.extend_from_slice(&self.tag.to_le_bytes());
    }
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 16 {
            return None;
        }
        let bal = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
        let tag = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        Some(Self {
            balance: AtomicU64::new(bal),
            tag,
        })
    }
}

#[derive(Clone)]
struct AccountOp {
    key: CustomKey,
    delta_or_val: u64,
    tag: u64,
    out: Rc<Cell<Option<(Status, u64, u64)>>>,
}

impl AccountOp {
    fn new(k: u64, v: u64, tag: u64) -> Self {
        Self {
            key: CustomKey(k),
            delta_or_val: v,
            tag,
            out: Rc::default(),
        }
    }
}

// SAFETY: fixed-size inline key owned by context.
unsafe impl KeyContext<CustomKey> for AccountOp {
    fn key(&self) -> &CustomKey {
        &self.key
    }
}

impl ReadContext<CustomKey, CustomAccount> for AccountOp {
    fn get(&mut self, value: &CustomAccount) {
        self.delta_or_val = value.balance.load(Ordering::Acquire);
        self.tag = value.tag;
    }
    fn on_complete(&mut self, status: Status) {
        self.out.set(Some((status, self.delta_or_val, self.tag)));
    }
}

// SAFETY: initializes all 16 bytes; in-place updates only when `tag` matches.
unsafe impl UpsertContext<CustomKey, CustomAccount> for AccountOp {
    fn put(&mut self, slot: ValueSlot<'_, CustomAccount>) {
        slot.write(CustomAccount {
            balance: AtomicU64::new(self.delta_or_val),
            tag: self.tag,
        });
    }
    fn put_atomic(&mut self, value: &CustomAccount) -> bool {
        if value.tag == self.tag {
            value.balance.store(self.delta_or_val, Ordering::Release);
            true
        } else {
            false
        }
    }
}

// SAFETY: initializes all 16 bytes and atomically adds `delta_or_val` in place.
unsafe impl RmwContext<CustomKey, CustomAccount> for AccountOp {
    fn rmw_initial(&mut self, slot: ValueSlot<'_, CustomAccount>) {
        slot.write(CustomAccount {
            balance: AtomicU64::new(self.delta_or_val),
            tag: self.tag,
        });
    }
    fn rmw_copy(&mut self, old: &CustomAccount, slot: ValueSlot<'_, CustomAccount>) {
        let next = old.balance.load(Ordering::Acquire) + self.delta_or_val;
        slot.write(CustomAccount {
            balance: AtomicU64::new(next),
            tag: old.tag,
        });
    }
    fn rmw_atomic(&mut self, value: &CustomAccount) -> bool {
        value.balance.fetch_add(self.delta_or_val, Ordering::AcqRel);
        true
    }
    fn on_complete(&mut self, status: Status) {
        self.out.set(Some((status, 0, 0)));
    }
}

// SAFETY: default fixed-size tombstone.
unsafe impl DeleteContext<CustomKey> for AccountOp {}

#[test]
fn custom_wal_codec_and_atomic_span_byte_survive_uncheckpointed_crash_with_zero_loss() {
    let dir = TempDir::new("custom-and-span");

    // Part A: Custom `WalCodec` with in-place upsert, RCU upsert, disk-pending RMW, and deletes.
    let cfg = StoreConfig {
        index_buckets: 64,
        filepath: Some(dir.0.join("custom-log")),
        checkpoint_dir: Some(dir.0.join("custom-ckpt")),
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    };
    {
        let (store, summary) =
            FasterKv::<CustomKey, CustomAccount>::open_with_wal(cfg.clone(), WalConfig::default())
                .unwrap();
        assert!(store.wal_enabled());
        assert_eq!(summary.replayed_records, 0);
        assert_eq!(summary.checkpoint_log_token, None);

        let mut s = store.start_session();
        // Insert 200 keys so early keys evict to disk (`< head`).
        for k in 0..200u64 {
            assert_eq!(
                s.upsert(&mut AccountOp::new(k, k * 10, 1), k + 1),
                Status::Ok
            );
        }
        // In-place update on recent key 199 (same tag 1 -> `put_atomic` = true)
        // and RCU append on key 198 (different tag 2 -> `put_atomic` = false).
        assert_eq!(s.upsert(&mut AccountOp::new(199, 7777, 1), 300), Status::Ok);
        assert_eq!(s.upsert(&mut AccountOp::new(198, 8888, 2), 301), Status::Ok);
        // In-place RMW on recent key 199 (+23 -> 7800) and disk-pending RMW on evicted key 0 (+5 -> 5).
        assert_eq!(s.rmw(&mut AccountOp::new(199, 23, 1), 302), Status::Ok);
        let mut disk_rmw = AccountOp::new(0, 5, 1);
        let st = s.rmw(&mut disk_rmw, 303);
        if st == Status::Pending {
            assert!(s.complete_pending(true));
            assert_eq!(disk_rmw.out.get().unwrap().0, Status::Ok);
        } else {
            assert_eq!(st, Status::Ok);
        }
        // Delete in-place key 197 and evicted key 1 (both standard and force_tombstone).
        assert_eq!(s.delete(&AccountOp::new(197, 0, 0), 304), Status::Ok);
        assert_eq!(
            s.delete_with_options(
                &AccountOp::new(1, 0, 0),
                305,
                rasterkv::DeleteOptions {
                    force_tombstone: true,
                },
            ),
            Status::Ok
        );
        assert!(store.wal_durable_lsn().unwrap() >= 206);
        // Drop WITHOUT taking any checkpoint!
    }

    {
        let (store, summary) =
            FasterKv::<CustomKey, CustomAccount>::open_with_wal(cfg, WalConfig::default()).unwrap();
        assert_eq!(summary.checkpoint_log_token, None);
        assert_eq!(summary.replayed_records, 206);
        let mut s = store.start_session();
        let read_acc = |s: &mut Session<'_, CustomKey, CustomAccount>, k: u64| {
            let mut op = AccountOp::new(k, 0, 0);
            match s.read(&mut op, k + 1) {
                Status::Ok => Some((op.delta_or_val, op.tag)),
                Status::NotFound => None,
                Status::Pending => {
                    s.complete_pending(true);
                    let (st, bal, tag) = op.out.get().unwrap();
                    (st == Status::Ok).then_some((bal, tag))
                }
                other => panic!("unexpected status {other:?}"),
            }
        };
        assert_eq!(read_acc(&mut s, 0), Some((5, 1)));
        assert_eq!(read_acc(&mut s, 1), None);
        assert_eq!(read_acc(&mut s, 197), None);
        assert_eq!(read_acc(&mut s, 198), Some((8888, 2)));
        assert_eq!(read_acc(&mut s, 199), Some((7800, 1)));
        for k in 2..197u64 {
            assert_eq!(read_acc(&mut s, k), Some((k * 10, 1)));
        }
    }

    // Part B: `with_device_and_wal` + `SpanByteKey` + `AtomicSpanByte` (verifying capacity preservation)
    // and `SpanByteKey` + `SpanByte`.
    let span_dir = dir.0.join("atomic-span");
    let wal_dir = dir.0.join("atomic-span-wal");
    let make_span_cfg = || StoreConfig {
        index_buckets: 64,
        checkpoint_dir: Some(span_dir.clone()),
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.75,
        },
        ..StoreConfig::default()
    };
    {
        let dev = Arc::new(FileDevice::open(&span_dir, 16, 2).unwrap());
        let (store, _) = FasterKv::<SpanByteKey, AtomicSpanByte>::with_device_and_wal(
            make_span_cfg(),
            dev,
            WalConfig {
                dir: Some(wal_dir.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
                ..WalConfig::default()
            },
        )
        .unwrap();
        let mut s = store.start_session();
        let mut put = BytesUpsert::<AtomicSpanByte>::new(b"alpha", b"init").with_min_capacity(96);
        assert_eq!(s.upsert(&mut put, 1), Status::Ok);
        let mut rmw = BytesRmw::<AtomicSpanByte>::new(b"alpha", b"", |old| {
            let mut next = old.to_vec();
            next.extend_from_slice(b"-extended-in-place");
            next
        });
        assert_eq!(s.rmw(&mut rmw, 2), Status::Ok);
        let mut put2 = BytesUpsert::<AtomicSpanByte>::new(b"beta", b"gone");
        assert_eq!(s.upsert(&mut put2, 3), Status::Ok);
        assert_eq!(s.delete(&BytesDelete::new(b"beta"), 4), Status::Ok);
    }

    {
        let dev = Arc::new(FileDevice::open(&span_dir, 16, 2).unwrap());
        let (store, summary) = FasterKv::<SpanByteKey, AtomicSpanByte>::with_device_and_wal(
            make_span_cfg(),
            dev,
            WalConfig {
                dir: Some(wal_dir),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
                ..WalConfig::default()
            },
        )
        .unwrap();
        assert_eq!(summary.replayed_records, 4);
        let mut s = store.start_session();
        let mut get = BytesRead::<AtomicSpanByte>::new(b"alpha");
        assert_eq!(s.read(&mut get, 1), Status::Ok);
        assert_eq!(get.bytes(), Some(b"init-extended-in-place".as_slice()));

        // Verify the 96-byte pre-allocated capacity was preserved across WAL replay:
        // an in-place update to 80 bytes does not advance `tail_address`!
        let tail_before = store.tail_address();
        let payload_80 = vec![b'Z'; 80];
        let mut put_inplace = BytesUpsert::<AtomicSpanByte>::new(b"alpha", payload_80.clone());
        assert_eq!(s.upsert(&mut put_inplace, 2), Status::Ok);
        assert_eq!(
            store.tail_address(),
            tail_before,
            "AtomicSpanByte capacity must be preserved across WAL replay"
        );
        let mut get_beta = BytesRead::<AtomicSpanByte>::new(b"beta");
        assert_eq!(s.read(&mut get_beta, 3), Status::NotFound);
    }
}

// ============================================================================
// 3. Multi-threaded Group-Commit + Same-Key RMW + Concurrent CPR Checkpoint Cut
// ============================================================================

#[derive(Clone)]
struct CounterOp {
    key: u64,
    val: u64,
    out: Rc<Cell<Option<(Status, u64)>>>,
}

impl CounterOp {
    fn new(key: u64, val: u64) -> Self {
        Self {
            key,
            val,
            out: Rc::default(),
        }
    }
}

// SAFETY: `u64` inline key.
unsafe impl KeyContext<u64> for CounterOp {
    fn key(&self) -> &u64 {
        &self.key
    }
}

impl ReadContext<u64, AtomicU64> for CounterOp {
    fn get(&mut self, value: &AtomicU64) {
        self.val = value.load(Ordering::Acquire);
    }
    fn on_complete(&mut self, status: Status) {
        self.out.set(Some((status, self.val)));
    }
}

// SAFETY: atomic `u64` slot initialization and in-place store.
unsafe impl UpsertContext<u64, AtomicU64> for CounterOp {
    fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(self.val));
    }
    fn put_atomic(&mut self, value: &AtomicU64) -> bool {
        value.store(self.val, Ordering::Release);
        true
    }
}

// SAFETY: atomic `u64` fetch_add in place and copy on append.
unsafe impl RmwContext<u64, AtomicU64> for CounterOp {
    fn rmw_initial(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(self.val));
    }
    fn rmw_copy(&mut self, old: &AtomicU64, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(old.load(Ordering::Acquire) + self.val));
    }
    fn rmw_atomic(&mut self, value: &AtomicU64) -> bool {
        value.fetch_add(self.val, Ordering::AcqRel);
        true
    }
    fn on_complete(&mut self, status: Status) {
        self.out.set(Some((status, 0)));
    }
}

// SAFETY: default tombstone.
unsafe impl DeleteContext<u64> for CounterOp {}

#[test]
fn concurrent_group_commit_same_key_rmw_and_cpr_cut_recover_exact_counts() {
    let dir = TempDir::new("concurrent-cpr-wal");
    let log_dir = dir.0.join("store");
    let wal_cfg = WalConfig {
        segment_bytes: 64 * 1024,
        ..WalConfig::default()
    };
    let make_cfg = || StoreConfig {
        index_buckets: 1 << 10,
        filepath: Some(log_dir.clone()),
        checkpoint_dir: Some(log_dir.clone()),
        device: DeviceOptions {
            segment_bits: 16,
            ..DeviceOptions::default()
        },
        log: LogConfig {
            page_bits: 12,
            memory_pages: 6,
            mutable_fraction: 0.5,
        },
        auto_compaction: Some(AutoCompactionConfig {
            log_size_budget: 64 * 1024,
            check_interval: Duration::from_millis(15),
            trigger_fraction: 0.6,
            compact_fraction: 0.3,
            max_compacted_bytes: 64 * 1024,
            threads: 1,
        }),
        ..StoreConfig::default()
    };

    const THREADS: u64 = 6;
    const OPS_PER_THREAD: u64 = 120;

    let ckpt_tok = {
        let (store, _) =
            FasterKv::<u64, AtomicU64>::open_with_wal(make_cfg(), wal_cfg.clone()).unwrap();
        let store = Arc::new(store);
        let done = Arc::new(AtomicBool::new(false));

        let ckpt_store = store.clone();
        let ckpt_done = done.clone();
        // Admission requires REST. Start the checkpoint race only after
        // every writer has obtained its own session.
        let writers_ready = Arc::new(std::sync::Barrier::new(THREADS as usize + 1));
        let checkpoint_ready = writers_ready.clone();
        let checkpointer = std::thread::spawn(move || {
            checkpoint_ready.wait();
            let mut last_tok = None;
            while !ckpt_done.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(10));
                if let Ok(mut driver) =
                    ckpt_store.try_start_session_timeout(Duration::from_millis(20))
                    && let Some(tok) = ckpt_store.checkpoint(None, None)
                {
                    driver.complete_pending(true);
                    last_tok = Some(tok);
                }
            }
            last_tok
        });

        std::thread::scope(|scope| {
            for tid in 0..THREADS {
                let st = store.clone();
                let ready = writers_ready.clone();
                scope.spawn(move || {
                    let mut s = st.start_session();
                    ready.wait();
                    for i in 0..OPS_PER_THREAD {
                        let serial = i * 2 + 1;
                        // Shared hot key `0` incremented by +1 on every iteration across all threads!
                        let mut inc = CounterOp::new(0, 1);
                        let res = s.rmw(&mut inc, serial);
                        if res == Status::Pending {
                            assert!(s.complete_pending(true));
                            assert_eq!(inc.out.get().unwrap().0, Status::Ok);
                        } else {
                            assert_eq!(res, Status::Ok);
                        }
                        // Per-thread distinct key `1 + tid * 1000 + i`
                        let dk = 1 + tid * 1000 + i;
                        assert_eq!(
                            s.upsert(&mut CounterOp::new(dk, dk * 7), serial + 1),
                            Status::Ok
                        );
                        if i % 8 == 0 {
                            s.refresh();
                        }
                    }
                    s.complete_pending(true);
                });
            }
        });
        done.store(true, Ordering::Release);
        let mut tok = checkpointer.join().unwrap();
        if tok.is_none() {
            let mut driver = store.start_session();
            let t = store.checkpoint(None, None).unwrap();
            driver.complete_pending(true);
            tok = Some(t);
        }
        // Write extra post-checkpoint increments WITHOUT taking another checkpoint, then crash!
        {
            let mut s = store.start_session();
            for extra in 0..25u64 {
                let mut inc = CounterOp::new(0, 1);
                let st = s.rmw(&mut inc, 10_000 + extra);
                if st == Status::Pending {
                    assert!(s.complete_pending(true));
                } else {
                    assert_eq!(st, Status::Ok);
                }
            }
            let mut pre = CounterOp::new(0, 0);
            let pre_val = match s.read(&mut pre, 20_000) {
                Status::Ok => pre.val,
                Status::Pending => {
                    s.complete_pending(true);
                    pre.out.get().unwrap().1
                }
                other => panic!("pre-crash read failed: {other:?}"),
            };
            assert_eq!(
                pre_val,
                THREADS * OPS_PER_THREAD + 25,
                "PRE-CRASH in-memory key 0 mismatch (durable_lsn={:?}, state={:?})",
                store.wal_durable_lsn(),
                store.system_state()
            );
        }
        tok.unwrap()
    };

    // Offline inspector & C++ compatible single-store directory remains 100% valid.
    assert!(inspect_path(&log_dir).unwrap().valid);

    let (recovered, summary) =
        FasterKv::<u64, AtomicU64>::open_with_wal(make_cfg(), wal_cfg).unwrap();
    assert_eq!(summary.checkpoint_log_token, Some(ckpt_tok));
    assert!(summary.replayed_records >= 25);

    let mut s = recovered.start_session();
    let read_u64 = |s: &mut Session<'_, u64, AtomicU64>, k: u64| {
        let mut op = CounterOp::new(k, 0);
        match s.read(&mut op, k + 1) {
            Status::Ok => op.val,
            Status::Pending => {
                s.complete_pending(true);
                let (st, v) = op.out.get().unwrap();
                assert_eq!(st, Status::Ok);
                v
            }
            other => panic!("missing key {k}: {other:?}"),
        }
    };
    assert_eq!(
        read_u64(&mut s, 0),
        THREADS * OPS_PER_THREAD + 25,
        "every acknowledged RMW increment on shared key 0 must survive without loss or duplication"
    );
    for tid in 0..THREADS {
        for i in 0..OPS_PER_THREAD {
            let dk = 1 + tid * 1000 + i;
            assert_eq!(read_u64(&mut s, dk), dk * 7);
        }
    }
}

// ============================================================================
// 4. Two-Tier `F2Kv::open_with_wal` Pre-Checkpoint Hot->Cold Compaction &
//    Mid-Joint-Checkpoint Crash Zero-Loss Verification
// ============================================================================

#[test]
fn f2_open_with_wal_recovers_pre_checkpoint_compaction_and_aborted_phase2_checkpoint() {
    let dir = TempDir::new("f2-wal");
    let root = dir.0.join("f2-root");
    let wal_cfg = WalConfig {
        segment_bytes: 64 * 1024,
        ..WalConfig::default()
    };
    let make_f2_cfg = || {
        let mut cfg = F2Config::new(&root);
        cfg.hot_index_buckets = 256;
        cfg.cold_index_buckets = 256;
        cfg.device.segment_bits = 15; // 32 KiB segments
        cfg.hot_log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        };
        cfg.cold_log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.0,
        };
        cfg.cold_index_log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        };
        cfg
    };

    // Stage 1: Write `SpanByte` keys, compact hot -> cold (truncating hot segments!),
    // run cross-tier RMW + delete, and crash BEFORE taking ANY F2 checkpoint!
    {
        let (f2, summary) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2_cfg(), wal_cfg.clone()).unwrap();
        assert!(f2.wal_enabled());
        assert_eq!(summary.checkpoint_log_token, None);
        assert_eq!(summary.replayed_records, 0);

        {
            let mut s = f2.start_session();
            for k in 0..400u32 {
                let key = format!("key-{k:04}");
                let val = format!("val-{k:04}-v1-padding-for-page-eviction");
                assert_eq!(
                    s.upsert(&mut BytesUpsert::<SpanByte>::new(key, val), k as u64 + 1),
                    Status::Ok
                );
            }
        }
        f2.wait_for_flushes().unwrap();
        let until = f2.hot_compaction_limit();
        assert!(until > f2.hot_store().begin_address());
        assert_eq!(f2.compact_hot(until, 2).unwrap().begin_address, until);

        // Cross-tier RMW on cold-migrated `key-0000` + delete on `key-0001`.
        {
            let mut s = f2.start_session();
            let mut rmw = BytesRmw::<SpanByte>::new(b"key-0000", b"", |old| {
                let mut v = old.to_vec();
                v.extend_from_slice(b"+cold-rmw");
                v
            });
            let st = s.rmw(&mut rmw, 500);
            if st == Status::Pending {
                assert!(s.complete_pending(true));
            } else {
                assert_eq!(st, Status::Ok);
            }
            assert_eq!(s.delete(&BytesDelete::new(b"key-0001"), 501), Status::Ok);
        }
        assert!(f2.wal_durable_lsn().unwrap() >= 402);
        // Crash before any F2 checkpoint!
    }

    // Stage 2: Reopen via `open_with_wal`, verify 100% recovery from WAL, take quiescent
    // checkpoint `t1`, then concurrent `checkpoint_async` `t2`, write post-`t2` updates,
    // and simulate an aborted Phase-2 checkpoint `t3` (removing `f2-checkpoints` update / cold info.dat).
    let t2 = {
        let (mut f2, summary) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2_cfg(), wal_cfg.clone()).unwrap();
        assert_eq!(summary.checkpoint_log_token, None);
        assert_eq!(summary.replayed_records, 402);

        let read_str = |s: &mut rasterkv::F2Session<'_, SpanByteKey, SpanByte>, key: &str| {
            let mut rd = BytesRead::<SpanByte>::new(key.as_bytes());
            match s.read(&mut rd, 1) {
                Status::Ok => rd.bytes().map(|b| String::from_utf8(b.to_vec()).unwrap()),
                Status::NotFound => None,
                Status::Pending => {
                    s.complete_pending(true);
                    let (st, bytes) = rd.take_result().unwrap();
                    (st == Status::Ok).then(|| String::from_utf8(bytes.unwrap()).unwrap())
                }
                other => panic!("unexpected {other:?}"),
            }
        };

        {
            let mut s = f2.start_session();
            assert_eq!(
                read_str(&mut s, "key-0000").as_deref(),
                Some("val-0000-v1-padding-for-page-eviction+cold-rmw")
            );
            assert_eq!(read_str(&mut s, "key-0001"), None);
            for k in 2..400u32 {
                let key = format!("key-{k:04}");
                let expected = format!("val-{k:04}-v1-padding-for-page-eviction");
                assert_eq!(read_str(&mut s, &key), Some(expected));
            }
        }

        let _t1 = f2.checkpoint().unwrap();
        {
            let mut s = f2.start_session();
            assert_eq!(
                s.upsert(&mut BytesUpsert::<SpanByte>::new(b"post-t1", b"in-t2"), 1),
                Status::Ok
            );
        }
        let t2 = f2.checkpoint_async(true, None).unwrap();
        f2.wait_for_checkpoint().unwrap();

        // Post-t2 uncheckpointed write that MUST survive!
        {
            let mut s = f2.start_session();
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(b"post-t2-uncheckpointed", b"must-survive"),
                    2
                ),
                Status::Ok
            );
        }
        t2
    };

    assert!(inspect_path(&root).unwrap().valid);

    // Stage 3: Reopen via `open_with_wal` and verify `t2` + `post-t2-uncheckpointed` both survived!
    {
        let (f2, summary) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2_cfg(), wal_cfg).unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(t2));
        assert_eq!(summary.replayed_records, 1);

        let mut s = f2.start_session();
        for (k, expected) in [
            ("post-t1", "in-t2"),
            ("post-t2-uncheckpointed", "must-survive"),
            ("key-0000", "val-0000-v1-padding-for-page-eviction+cold-rmw"),
        ] {
            let mut rd = BytesRead::<SpanByte>::new(k.as_bytes());
            match s.read(&mut rd, 1) {
                Status::Ok => assert_eq!(rd.bytes(), Some(expected.as_bytes())),
                Status::Pending => {
                    s.complete_pending(true);
                    let (st, bytes) = rd.take_result().unwrap();
                    assert_eq!(st, Status::Ok);
                    assert_eq!(bytes.as_deref(), Some(expected.as_bytes()));
                }
                other => panic!("unexpected {other:?} for {k}"),
            }
        }
    }
}

#[test]
fn split_checkpoint_wal_cut_memory_hot_f2_and_config_validation() {
    let dir = TempDir::new("split-and-validation");

    // 1. Validation error paths when WAL has no target directory or invalid StoreConfig.
    assert!(
        FasterKv::<u64, u64>::open_with_wal(StoreConfig::default(), WalConfig::default()).is_err()
    );
    assert!(
        FasterKv::<u64, u64>::open_with_wal(
            StoreConfig {
                index_buckets: 3,
                filepath: Some(dir.0.join("bad")),
                ..StoreConfig::default()
            },
            WalConfig::default(),
        )
        .is_err()
    );

    // 2. Split `checkpoint_index` + `checkpoint_hybrid_log` advances WAL manifest, plus
    //    crash right after `info.dat` before `wal/manifest` update discovers newer disk pair.
    let single_dir = dir.0.join("split-single");
    let single_cfg = || StoreConfig {
        index_buckets: 64,
        filepath: Some(single_dir.clone()),
        checkpoint_dir: Some(single_dir.clone()),
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    };
    let (idx_tok, log_tok) = {
        let (store, _) =
            FasterKv::<[u8; 8], [u8; 16]>::open_with_wal(single_cfg(), WalConfig::default())
                .unwrap();
        let mut s = store.start_session();
        assert_eq!(
            s.upsert(&mut ArrayPut(*b"key-0001", [1u8; 16]), 1),
            Status::Ok
        );
        let idx = store.checkpoint_index(None).unwrap();
        s.complete_pending(true);
        assert_eq!(
            s.upsert(&mut ArrayPut(*b"key-0002", [2u8; 16]), 2),
            Status::Ok
        );
        let log = store.checkpoint_hybrid_log(None).unwrap();
        s.complete_pending(true);
        assert_eq!(
            s.upsert(&mut ArrayPut(*b"key-0003", [3u8; 16]), 3),
            Status::Ok
        );
        (idx, log)
    };
    // Remove `wal/manifest` to simulate a crash 1us after `cpr-checkpoints/<log_tok>/info.dat`
    // committed and before `wal/manifest` was written.
    fs::remove_file(single_dir.join("wal").join("manifest")).unwrap();
    {
        let (store, summary) =
            FasterKv::<[u8; 8], [u8; 16]>::open_with_wal(single_cfg(), WalConfig::default())
                .unwrap();
        assert_eq!(summary.checkpoint_index_token, Some(idx_tok));
        assert_eq!(summary.checkpoint_log_token, Some(log_tok));
        assert_eq!(summary.replayed_records, 1);
        let mut s = store.start_session();
        for (k, v) in [
            (*b"key-0001", [1u8; 16]),
            (*b"key-0002", [2u8; 16]),
            (*b"key-0003", [3u8; 16]),
        ] {
            let mut rd = ArrayGet(k, [0u8; 16]);
            assert_eq!(s.read(&mut rd, 1), Status::Ok);
            assert_eq!(rd.1, v);
        }
    }

    // 3. Memory-only hot tier (`hot_dir = ""`) in `F2Kv::open_with_wal` migrates full hot pages
    //    to persistent cold storage during WAL replay instead of evicting live records to NullDevice!
    let f2_mem_root = dir.0.join("f2-mem-hot");
    let make_mem_f2 = || {
        let mut cfg = F2Config::new(&f2_mem_root);
        cfg.hot_dir = PathBuf::new();
        cfg.hot_index_buckets = 64;
        cfg.cold_index_buckets = 64;
        cfg.hot_log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        };
        cfg.cold_log = cfg.hot_log;
        cfg.cold_index_log = cfg.hot_log;
        cfg
    };
    {
        let (f2, _) =
            F2Kv::<u64, AtomicU64>::open_with_wal(make_mem_f2(), WalConfig::default()).unwrap();
        let mut s = f2.start_session();
        // Write key A (1) and key B (2), then perform 600 in-place atomic updates on B.
        // At runtime only 2 records exist on page 0; on replay, appending 600+ records exceeds
        // the 4 x 4 KiB memory-only hot window and must migrate A into cold rather than losing it.
        assert_eq!(s.upsert(&mut CounterOp::new(1, 0xCAFE_BABE), 1), Status::Ok);
        assert_eq!(s.upsert(&mut CounterOp::new(2, 0), 2), Status::Ok);
        for i in 1..=600u64 {
            assert_eq!(s.rmw(&mut CounterOp::new(2, 1), 2 + i), Status::Ok);
        }
    }
    {
        let (f2, summary) =
            F2Kv::<u64, AtomicU64>::open_with_wal(make_mem_f2(), WalConfig::default()).unwrap();
        assert_eq!(summary.replayed_records, 602);
        assert!(f2.hot_store().begin_address().page() > 0);
        assert_eq!(f2.session_history_evictions(), 0);
        assert_eq!(f2.num_active_sessions(), 0);
        assert!(
            f2.hot_store().head_address() <= f2.hot_store().begin_address(),
            "replay must never evict live memory-only hot pages to NullDevice"
        );
        let mut s = f2.start_session();
        let read_val = |s: &mut F2Session<'_, u64, AtomicU64>, k: u64| {
            let mut op = CounterOp::new(k, 0);
            match s.read(&mut op, k + 10) {
                Status::Ok => op.val,
                Status::Pending => {
                    s.complete_pending(true);
                    let (st, v) = op.out.get().unwrap();
                    assert_eq!(st, Status::Ok);
                    v
                }
                other => panic!("missing key {k}: {other:?}"),
            }
        };
        assert_eq!(read_val(&mut s, 1), 0xCAFE_BABE);
        assert_eq!(read_val(&mut s, 2), 600);
    }
}

#[test]
fn pending_disk_delete_replay_stale_manifest_and_config_options() {
    let dir = TempDir::new("pending-replay-and-stale-manifest");

    // 1. Validate additional `open_with_wal` config checks and optional features (`filepath: None` +
    //    `read_cache` + `auto_compaction`).
    assert!(
        FasterKv::<u64, u64>::open_with_wal(
            StoreConfig {
                max_sessions: 5000,
                filepath: Some(dir.0.join("bad-sessions")),
                ..StoreConfig::default()
            },
            WalConfig::default(),
        )
        .is_err()
    );
    assert!(
        FasterKv::<u64, u64>::open_with_wal(
            StoreConfig {
                filepath: Some(dir.0.join("bad-rc")),
                read_cache: Some(ReadCacheConfig {
                    log: LogConfig {
                        page_bits: 5,
                        memory_pages: 4,
                        mutable_fraction: 0.5,
                    },
                    ..ReadCacheConfig::default()
                }),
                ..StoreConfig::default()
            },
            WalConfig::default(),
        )
        .is_err()
    );
    assert!(
        FasterKv::<u64, u64>::open_with_wal(
            StoreConfig {
                filepath: Some(dir.0.join("bad-ac")),
                auto_compaction: Some(AutoCompactionConfig::with_budget(0)),
                ..StoreConfig::default()
            },
            WalConfig::default(),
        )
        .is_err()
    );

    // `open_with_wal` must reject `filepath: None` (NullDevice cannot retain evicted pages).
    let mem_wal_dir = dir.0.join("mem-store-wal");
    assert_eq!(
        FasterKv::<[u8; 8], [u8; 16]>::open_with_wal(
            StoreConfig {
                index_buckets: 64,
                filepath: None,
                checkpoint_dir: None,
                ..StoreConfig::default()
            },
            WalConfig {
                dir: Some(mem_wal_dir.clone()),
                ..WalConfig::default()
            },
        )
        .err()
        .map(|e| e.kind()),
        Some(std::io::ErrorKind::InvalidInput)
    );
    let rc_ac_dir = dir.0.join("rc-ac-store");
    {
        let (store, _) = FasterKv::<[u8; 8], [u8; 16]>::open_with_wal(
            StoreConfig {
                index_buckets: 64,
                filepath: Some(rc_ac_dir),
                checkpoint_dir: None,
                read_cache: Some(ReadCacheConfig::default()),
                auto_compaction: Some(AutoCompactionConfig::with_budget(64 << 20)),
                ..StoreConfig::default()
            },
            WalConfig {
                dir: Some(mem_wal_dir),
                ..WalConfig::default()
            },
        )
        .unwrap();
        let mut s = store.start_session();
        assert_eq!(
            s.upsert(&mut ArrayPut(*b"mem-0001", [7u8; 16]), 1),
            Status::Ok
        );
    }

    // 2. Checkpoint `c1` (`v1`) -> save `wal/manifest` -> flush older pages + checkpoint `c2` (`v2`) ->
    //    restore stale `v1` `wal/manifest` -> issue non-forced `delete` against an evicted on-disk key
    //    so post-`c2` WAL replay discovers newer disk checkpoint `c2` AND exercises async `Status::Pending`
    //    during `WalReplayDelete`!
    let store_dir = dir.0.join("stale-manifest-pending-del");
    let make_cfg = || StoreConfig {
        index_buckets: 64,
        filepath: Some(store_dir.clone()),
        checkpoint_dir: Some(store_dir.clone()),
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    };
    let c2_tok = {
        let (store, _) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_cfg(), WalConfig::default())
                .unwrap();
        let mut s = store.start_session();
        for i in 0..60u64 {
            let k = format!("disk-key-{i:04}");
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(k.as_bytes(), [0x11; 512]),
                    i + 1
                ),
                Status::Ok
            );
        }
        store.wait_for_flushes().unwrap();
        let _c1 = store.checkpoint(None, None).unwrap();
        s.complete_pending(true);
        let stale_manifest = fs::read(store_dir.join("wal").join("manifest")).unwrap();

        for i in 60..120u64 {
            let k = format!("disk-key-{i:04}");
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(k.as_bytes(), [0x22; 512]),
                    i + 1
                ),
                Status::Ok
            );
        }
        store.wait_for_flushes().unwrap();
        let c2 = store.checkpoint(None, None).unwrap();
        s.complete_pending(true);

        // `disk-key-0000` is strictly on disk below `head_address` (> 60 KiB written across 16 KiB RAM)!
        // Issue a post-`c2` non-forced delete so WAL replay exercises async `Status::Pending` disk delete!
        let del_st = s.delete(&BytesDelete::new(b"disk-key-0000"), 500);
        if del_st == Status::Pending {
            s.complete_pending(true);
        } else {
            assert_eq!(del_st, Status::Ok);
        }
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"post-c2-key", [0x99; 64]),
                501
            ),
            Status::Ok
        );

        // Overwrite `wal/manifest` with the older `c1` manifest to simulate crashing between
        // `cpr-checkpoints/<c2>/info.dat` commit and `wal/manifest` update.
        fs::write(store_dir.join("wal").join("manifest"), stale_manifest).unwrap();
        c2
    };

    {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_cfg(), WalConfig::default())
                .unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(c2_tok));
        assert_eq!(summary.replayed_records, 2);
        let mut s = store.start_session();
        let mut rd0 = BytesRead::<SpanByte>::new(b"disk-key-0000");
        match s.read(&mut rd0, 1) {
            Status::NotFound => {}
            Status::Pending => {
                s.complete_pending(true);
                assert_eq!(rd0.take_result().unwrap().0, Status::NotFound);
            }
            other => panic!("expected NotFound for deleted disk key, got {other:?}"),
        }
        let mut rd999 = BytesRead::<SpanByte>::new(b"post-c2-key");
        assert_eq!(s.read(&mut rd999, 2), Status::Ok);
        assert_eq!(rd999.bytes(), Some([0x99; 64].as_slice()));
    }

    // 3. Reopening with a mismatched `Key` codec width (`[u8; 16]` on `SpanByteKey` WAL frames) rejects
    //    the malformed payload cleanly during replay with `InvalidData` instead of panicking!
    let err = match FasterKv::<[u8; 16], [u8; 16]>::open_with_wal(make_cfg(), WalConfig::default())
    {
        Ok(_) => panic!("expected mismatched WAL key payload error"),
        Err(err) => err,
    };
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // 4. End-to-end WAL write failure latches fatal error on `FasterKv` and `F2Kv` so transient
    //    I/O recovery can never acknowledge higher-LSN writes across an LSN gap.
    let fail_dir = dir.0.join("wal-io-fail");
    let fail_wal = fail_dir.join("nested").join("wal");
    let fail_wal_cfg = WalConfig {
        dir: Some(fail_wal.clone()),
        segment_bytes: 64 * 1024,
        pre_allocate: false,
        ..WalConfig::default()
    };
    let fail_store_cfg = || StoreConfig {
        index_buckets: 64,
        filepath: Some(fail_dir.clone()),
        checkpoint_dir: Some(fail_dir.clone()),
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    };
    {
        let (store, _) = FasterKv::<SpanByteKey, SpanByte>::open_with_wal(
            fail_store_cfg(),
            fail_wal_cfg.clone(),
        )
        .unwrap();
        let mut s = store.start_session();
        // Fill segment 0 close to 64 KiB so the next write rotates to segment 1.
        for i in 0..31u64 {
            let k = format!("ok-{i:02}");
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(k.as_bytes(), [0xAB; 2048]),
                    i + 1
                ),
                Status::Ok
            );
        }
        let durable_before = store.wal_durable_lsn().unwrap();
        // Pre-create `wal.0000000000000001.log` as a directory to force rotation failure.
        let blocker = fail_wal.join("wal.0000000000000001.log");
        fs::create_dir_all(&blocker).unwrap();
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"fails-rotation", [0xCD; 2048]),
                100
            ),
            Status::IoError
        );
        // Even after removing the directory (simulated transient I/O recovery), subsequent writes
        // must remain rejected BEFORE mutating RAM, and checkpoints must also be rejected!
        fs::remove_dir(&blocker).unwrap();
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"must-still-fail", [0xEF; 16]),
                101
            ),
            Status::IoError
        );
        let mut probe_unmutated = BytesRead::<SpanByte>::new(b"must-still-fail");
        assert_eq!(s.read(&mut probe_unmutated, 102), Status::NotFound);
        assert_eq!(store.checkpoint(None, None), None);
        assert_eq!(store.checkpoint_index(None), None);
        assert_eq!(store.checkpoint_hybrid_log(None), None);
        assert_eq!(store.wal_durable_lsn(), Some(durable_before));
    }
    // Reopening recovers all 31 acknowledged writes with zero loss and no LSN gap.
    {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(fail_store_cfg(), fail_wal_cfg)
                .unwrap();
        assert_eq!(summary.replayed_records, 31);
        let mut s = store.start_session();
        let mut rd = BytesRead::<SpanByte>::new(b"ok-29");
        assert_eq!(s.read(&mut rd, 1), Status::Ok);
        assert_eq!(rd.bytes(), Some([0xAB; 2048].as_slice()));
        let mut rd_missing = BytesRead::<SpanByte>::new(b"must-still-fail");
        assert_eq!(s.read(&mut rd_missing, 2), Status::NotFound);

        // Exercise WAL in-place fallback (`SpanByte` upsert over existing mutable record)
        // and WAL in-place mutable tombstone delete (`wal_in_place_delete`).
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"ok-29", b"overwritten"),
                3
            ),
            Status::Ok
        );
        assert_eq!(s.delete(&BytesDelete::new(b"ok-29"), 4), Status::Ok);
    }

    // 5. Exercise `F2Kv::open_with_wal` root-less `hot_dir`/`cold_dir` WAL resolution,
    //    background compaction startup, and corrupt catalog discovery error propagation.
    {
        let mut f2_hot_wal = F2Config::new(dir.0.join("f2-hot-wal"));
        f2_hot_wal.root = PathBuf::new();
        f2_hot_wal.hot_dir = dir.0.join("f2-hot-wal-hot");
        f2_hot_wal.cold_dir = dir.0.join("f2-hot-wal-cold");
        f2_hot_wal.hot_index_buckets = 64;
        f2_hot_wal.cold_index_buckets = 64;
        f2_hot_wal.hot_compaction = Some(AutoCompactionConfig::with_budget(64 << 20));
        let (f2, _) =
            F2Kv::<u64, u64>::open_with_wal(f2_hot_wal.clone(), WalConfig::default()).unwrap();
        assert!(f2.wal_enabled());
        drop(f2);

        let mut f2_cold_wal = F2Config::new(dir.0.join("f2-cold-wal"));
        f2_cold_wal.root = PathBuf::new();
        f2_cold_wal.hot_dir = PathBuf::new();
        f2_cold_wal.cold_dir = dir.0.join("f2-cold-wal-cold");
        f2_cold_wal.hot_index_buckets = 64;
        f2_cold_wal.cold_index_buckets = 64;
        let (f2, _) = F2Kv::<u64, u64>::open_with_wal(f2_cold_wal, WalConfig::default()).unwrap();
        assert!(f2.wal_enabled());
        drop(f2);

        // Corrupt `f2-checkpoints` catalog triggers `Err(Status::Corruption)` in `open_with_wal`.
        let bad_f2_root = dir.0.join("f2-corrupt-catalog");
        fs::create_dir_all(bad_f2_root.join("f2-checkpoints")).unwrap();
        fs::write(
            bad_f2_root.join("f2-checkpoints").join("catalog-a.dat"),
            b"corrupt",
        )
        .unwrap();
        let mut bad_f2_cfg = F2Config::new(&bad_f2_root);
        bad_f2_cfg.hot_index_buckets = 64;
        bad_f2_cfg.cold_index_buckets = 64;
        assert!(F2Kv::<u64, u64>::open_with_wal(bad_f2_cfg, WalConfig::default()).is_err());

        let tiny_log = LogConfig {
            page_bits: 12,
            memory_pages: 8,
            mutable_fraction: 0.5,
        };
        // `with_device_and_wal` with no WAL dir / filepath / checkpoint_dir returns InvalidInput.
        let err = FasterKv::<u64, u64>::with_device_and_wal(
            StoreConfig {
                index_buckets: 64,
                log: tiny_log,
                ..StoreConfig::default()
            },
            Arc::new(NullDevice),
            WalConfig::default(),
        )
        .err()
        .unwrap();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        // Mismatched/corrupt WAL upsert & delete payload lengths are rejected by both
        // `FasterKv::open_with_wal` and `F2Kv::open_with_wal` (with explicit `WalConfig::dir`).
        for is_delete in [false, true] {
            let tag = if is_delete { "del" } else { "ups" };
            let mismatch_wal = dir.0.join(format!("mismatch-wal-{tag}"));
            let mismatch_store = dir.0.join(format!("mismatch-store-{tag}"));
            {
                let (kv32, _) = FasterKv::<u32, u32>::open_with_wal(
                    StoreConfig {
                        filepath: Some(mismatch_store.clone()),
                        index_buckets: 64,
                        log: tiny_log,
                        ..StoreConfig::default()
                    },
                    WalConfig {
                        dir: Some(mismatch_wal.clone()),
                        ..WalConfig::default()
                    },
                )
                .unwrap();
                let mut s = kv32.start_session();
                if is_delete {
                    assert_eq!(
                        s.delete_with_options(
                            &SimpleDel32(1),
                            1,
                            DeleteOptions {
                                force_tombstone: true
                            },
                        ),
                        Status::Ok
                    );
                } else {
                    assert_eq!(s.upsert(&mut SimplePut32(1, 2), 1), Status::Ok);
                }
            }
            let single_err = FasterKv::<u64, u64>::open_with_wal(
                StoreConfig {
                    filepath: Some(dir.0.join(format!("mismatch-u64-{tag}"))),
                    index_buckets: 64,
                    log: tiny_log,
                    ..StoreConfig::default()
                },
                WalConfig {
                    dir: Some(mismatch_wal.clone()),
                    ..WalConfig::default()
                },
            )
            .err()
            .unwrap();
            assert_eq!(single_err.kind(), std::io::ErrorKind::InvalidData);

            let mut f2_cfg = F2Config::new(dir.0.join(format!("mismatch-f2-{tag}")));
            f2_cfg.hot_index_buckets = 64;
            f2_cfg.cold_index_buckets = 64;
            let f2_err = F2Kv::<u64, u64>::open_with_wal(
                f2_cfg,
                WalConfig {
                    dir: Some(mismatch_wal),
                    ..WalConfig::default()
                },
            )
            .err()
            .unwrap();
            assert_eq!(f2_err.kind(), std::io::ErrorKind::InvalidData);
        }
    }
}

#[derive(Clone)]
struct SimplePut32(u32, u32);
// SAFETY: fixed `u32` key.
unsafe impl KeyContext<u32> for SimplePut32 {
    fn key(&self) -> &u32 {
        &self.0
    }
}
// SAFETY: initializes complete `u32` slot.
unsafe impl UpsertContext<u32, u32> for SimplePut32 {
    fn put(&mut self, slot: ValueSlot<'_, u32>) {
        slot.write(self.1);
    }
    fn put_atomic(&mut self, _: &u32) -> bool {
        false
    }
}

#[derive(Clone)]
struct SimpleDel32(u32);
// SAFETY: fixed `u32` key.
unsafe impl KeyContext<u32> for SimpleDel32 {
    fn key(&self) -> &u32 {
        &self.0
    }
}
// SAFETY: standard fixed-key delete context with no custom cleanup invariants.
unsafe impl DeleteContext<u32> for SimpleDel32 {}

#[derive(Clone)]
struct ArrayPut([u8; 8], [u8; 16]);

// SAFETY: fixed `[u8; 8]` key owned by context.
unsafe impl KeyContext<[u8; 8]> for ArrayPut {
    fn key(&self) -> &[u8; 8] {
        &self.0
    }
}

// SAFETY: writes complete `[u8; 16]` slot.
unsafe impl UpsertContext<[u8; 8], [u8; 16]> for ArrayPut {
    fn put(&mut self, slot: ValueSlot<'_, [u8; 16]>) {
        slot.write(self.1);
    }
    fn put_atomic(&mut self, _: &[u8; 16]) -> bool {
        false
    }
}

#[derive(Clone)]
struct ArrayGet([u8; 8], [u8; 16]);

// SAFETY: fixed `[u8; 8]` key owned by context.
unsafe impl KeyContext<[u8; 8]> for ArrayGet {
    fn key(&self) -> &[u8; 8] {
        &self.0
    }
}

impl ReadContext<[u8; 8], [u8; 16]> for ArrayGet {
    fn get(&mut self, value: &[u8; 16]) {
        self.1 = *value;
    }
}

// ============================================================================
// 6. Regression tests: aborted-checkpoint `op_version` monotonicity, C++
//    version-0 checkpoint discovery, F2 poisoned-WAL checkpoint rejection, and
//    deeply nested brand-new `filepath` creation
// ============================================================================

#[test]
fn aborted_checkpoint_version_bump_and_cpp_version_zero_checkpoint_never_revert_data() {
    let dir = TempDir::new("version-monotonicity-and-cpp");

    // Part A: Single-tier `FasterKv` — deeply nested brand-new `filepath` + uncommitted
    // `checkpoint_hybrid_log` (without paired index checkpoint) bumps `op_version` to 1,
    // crashes, reopens, overwrites the same key, commits a full checkpoint, and crashes
    // before `wal/manifest` updates: must NOT replay the older `op_version = 1` value!
    let nested_single = dir.0.join("fresh-a").join("fresh-b").join("single-store");
    let make_single = || StoreConfig {
        index_buckets: 64,
        filepath: Some(nested_single.clone()),
        checkpoint_dir: None,
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    };
    {
        let (store, _) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single(), WalConfig::default())
                .unwrap();
        let mut s = store.start_session();
        // Unpaired `checkpoint_hybrid_log` advances runtime CPR version `0 -> 1` without
        // forming a recoverable `(IndexMetadata, LogMetadata)` pair or advancing `wal/manifest`.
        let orphan_log = store.checkpoint_hybrid_log(None).unwrap();
        s.complete_pending(true);
        // Write `"stale-v1"` at `op_version = 1`, then remove the unpaired log dir to simulate
        // crashing mid-checkpoint after `Phase::InProgress` bumped `version` to `1`.
        assert_eq!(
            s.upsert(&mut BytesUpsert::<SpanByte>::new(b"acct", b"stale-v1"), 1),
            Status::Ok
        );
        fs::remove_dir_all(
            nested_single
                .join("cpr-checkpoints")
                .join(orphan_log.to_string()),
        )
        .unwrap();
    }
    // Reboot #1: no committed checkpoint pair exists; replays `"stale-v1"` and MUST advance
    // resting `SystemState::version` to `>= 1` so new writes do not rewind to `op_version = 0`.
    let committed_tok = {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single(), WalConfig::default())
                .unwrap();
        assert_eq!(summary.checkpoint_log_token, None);
        assert_eq!(summary.replayed_records, 1);
        let mut s = store.start_session();
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"acct", b"fresh-after-reboot"),
                10
            ),
            Status::Ok
        );
        let tok = store.checkpoint(None, None).unwrap();
        s.complete_pending(true);
        tok
    };
    // Simulate crash right after `cpr-checkpoints/<tok>/info.dat` committed and before
    // `wal/manifest` was written.
    fs::remove_file(nested_single.join("wal").join("manifest")).unwrap();
    {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single(), WalConfig::default())
                .unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(committed_tok));
        let mut s = store.start_session();
        let mut rd = BytesRead::<SpanByte>::new(b"acct");
        assert_eq!(s.read(&mut rd, 1), Status::Ok);
        assert_eq!(
            rd.bytes(),
            Some(b"fresh-after-reboot".as_slice()),
            "older pre-crash higher-op_version frame must never overwrite newer committed value"
        );

        // Advance `committed_version >= 2` in `wal/manifest` while logging a `Phase::Prepare`
        // write on `"cpp-key"` (`lsn > cut_lsn`, `op_version >= 2`) before `s` shifts, so the
        // active WAL segment retains a pre-fold frame with `lsn > m.cut_lsn` and `op_version > 0`.
        let tok_v2 = store.checkpoint(None, None).unwrap();
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"cpp-key", b"stale-prepare-v2"),
                2
            ),
            Status::Ok
        );
        s.complete_pending(true);
        assert_ne!(tok_v2, committed_tok);
    }

    // Part B: Simulate upstream C++ FASTER opening the folded single-tier store, resetting
    // `version` to `0` on `Recover`, writing `"from-cpp-v0"`, and taking a new checkpoint whose
    // `IndexMetadata.version == 0` and `LogMetadata.version == 0` (`ADR-0009` / `ADR-0010` §3).
    let cpp_tok = {
        let idx_tok = {
            let (_, s) = FasterKv::<SpanByteKey, SpanByte>::open_with_wal(
                make_single(),
                WalConfig::default(),
            )
            .unwrap();
            (
                s.checkpoint_index_token.unwrap(),
                s.checkpoint_log_token.unwrap(),
            )
        };
        let mut plain = FasterKv::<SpanByteKey, SpanByte>::open(make_single()).unwrap();
        plain.recover(idx_tok.0, idx_tok.1).unwrap();
        let mut s = plain.start_session();
        let sess_guid = s.guid();
        let sess_serial = 1u64;
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"cpp-key", b"from-cpp-v0"),
                sess_serial
            ),
            Status::Ok
        );
        let tok = plain.checkpoint(None, None).unwrap();
        s.complete_pending(true);
        drop(s);
        drop(plain);

        // Rewrite `version = 0` across `IndexMetadata`, `LogMetadata`, and `<guid>.dat`
        // `SessionRecord` to match C++ `FasterKv::Recover` resetting `version` to `0`.
        let idx_dir = nested_single
            .join("index-checkpoints")
            .join(tok.to_string());
        let mut idx_meta = rasterkv::inspect::IndexMetadata::read(&idx_dir).unwrap();
        idx_meta.version = 0;
        idx_meta.write(&idx_dir).unwrap();

        let log_dir = nested_single.join("cpr-checkpoints").join(tok.to_string());
        let mut log_meta = rasterkv::inspect::LogMetadata::read(&log_dir).unwrap();
        log_meta.version = 0;
        log_meta.write(&log_dir).unwrap();
        let sess_path = log_dir.join(format!("{sess_guid}.dat"));
        let mut sess_raw = fs::read(&sess_path).unwrap();
        sess_raw[8..12].copy_from_slice(&0u32.to_le_bytes());
        fs::write(&sess_path, sess_raw).unwrap();
        tok
    };
    {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single(), WalConfig::default())
                .unwrap();
        assert_eq!(
            summary.checkpoint_log_token,
            Some(cpp_tok),
            "open_with_wal must select newer C++ version-0 checkpoint over stale manifest token"
        );
        assert_eq!(summary.replayed_records, 0);
        anchors::assert_manifest(
            &nested_single.join("wal"),
            cpp_tok,
            cpp_tok,
            0,
            summary.durable_lsn,
        );
        let mut s = store.start_session();
        let mut rd_cpp = BytesRead::<SpanByte>::new(b"cpp-key");
        assert_eq!(s.read(&mut rd_cpp, 1), Status::Ok);
        assert_eq!(rd_cpp.bytes(), Some(b"from-cpp-v0".as_slice()));
        let mut rd_acct = BytesRead::<SpanByte>::new(b"acct");
        assert_eq!(s.read(&mut rd_acct, 2), Status::Ok);
        assert_eq!(rd_acct.bytes(), Some(b"fresh-after-reboot".as_slice()));
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"post-cpp-single", b"must-survive-crash"),
                3
            ),
            Status::Ok
        );
    }
    // Crash before taking a Rust checkpoint after adopting C++'s version-0 checkpoint:
    // the persisted fixed `cut_lsn` in `wal/manifest` must keep post-adoption writes durable.
    {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single(), WalConfig::default())
                .unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(cpp_tok));
        assert_eq!(summary.replayed_records, 1);
        let mut s = store.start_session();
        let mut rd_cpp = BytesRead::<SpanByte>::new(b"cpp-key");
        assert_eq!(s.read(&mut rd_cpp, 1), Status::Ok);
        assert_eq!(rd_cpp.bytes(), Some(b"from-cpp-v0".as_slice()));
        let mut rd_acct = BytesRead::<SpanByte>::new(b"acct");
        assert_eq!(s.read(&mut rd_acct, 2), Status::Ok);
        assert_eq!(rd_acct.bytes(), Some(b"fresh-after-reboot".as_slice()));
        let mut rd_post = BytesRead::<SpanByte>::new(b"post-cpp-single");
        assert_eq!(s.read(&mut rd_post, 3), Status::Ok);
        assert_eq!(rd_post.bytes(), Some(b"must-survive-crash".as_slice()));
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"post-cpp-single-2", b"second-crash"),
                4
            ),
            Status::Ok
        );
    }
    {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single(), WalConfig::default())
                .unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(cpp_tok));
        assert_eq!(summary.replayed_records, 2);
        let mut s = store.start_session();
        for (k, expected) in [
            (b"cpp-key".as_slice(), b"from-cpp-v0".as_slice()),
            (b"acct".as_slice(), b"fresh-after-reboot".as_slice()),
            (
                b"post-cpp-single".as_slice(),
                b"must-survive-crash".as_slice(),
            ),
            (b"post-cpp-single-2".as_slice(), b"second-crash".as_slice()),
        ] {
            let mut rd = BytesRead::<SpanByte>::new(k);
            assert_eq!(s.read(&mut rd, 1), Status::Ok);
            assert_eq!(rd.bytes(), Some(expected));
        }
    }

    // Part C: Two-tier `F2Kv` — aborting a concurrent `checkpoint_async(true, None)` during
    // its 2s lazy window AFTER Phase 1 hot CPR bumped `hot.version` and logged a WAL write,
    // followed by reopen -> overwrite -> checkpoint + simulated crash before `wal/manifest`
    // update, plus F2 poisoned-WAL checkpoint rejection!
    let f2_root = dir.0.join("f2-abort-and-poison");
    let f2_wal_dir = f2_root.join("wal");
    let make_f2 = || {
        let mut cfg = F2Config::new(&f2_root);
        cfg.hot_index_buckets = 64;
        cfg.cold_index_buckets = 64;
        cfg.hot_log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        };
        cfg.cold_log = cfg.hot_log;
        cfg.cold_index_log = cfg.hot_log;
        cfg
    };
    let make_f2_wal = || WalConfig {
        dir: Some(f2_wal_dir.clone()),
        segment_bytes: 64 * 1024,
        pre_allocate: false,
        ..WalConfig::default()
    };
    let stale_f2_manifest = {
        let (mut f2, _) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2(), make_f2_wal()).unwrap();
        {
            let mut s = f2.start_session();
            assert_eq!(
                s.upsert(&mut BytesUpsert::<SpanByte>::new(b"f2-k", b"v0"), 1),
                Status::Ok
            );
        }
        let anchor = f2.checkpoint().unwrap();
        let saved_manifest = fs::read(f2_wal_dir.join("manifest")).unwrap();

        // A session drop drains outstanding callbacks and can finish Phase 2.
        // Block catalog publication explicitly so the anchor remains on disk.
        let obstruction = f2_root.join("f2-checkpoints.tmp");
        fs::create_dir(&obstruction).unwrap();
        let mut s = f2.start_session();
        let aborted = f2.checkpoint_async(true, None).unwrap();
        while f2.checkpoint_phase() == rasterkv::F2CheckpointPhase::HotStoreCheckpoint {
            s.refresh();
            std::thread::yield_now();
        }
        assert_eq!(
            s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"f2-k", b"stale-lazy-v2"),
                2
            ),
            Status::Ok
        );
        assert!(s.complete_pending(true));
        drop(s);
        assert_eq!(f2.wait_for_checkpoint(), Err(Status::IoError));
        fs::remove_dir(obstruction).unwrap();
        assert_eq!(f2.latest_checkpoint(), Ok(anchor));
        assert!(
            !f2_root
                .join("hot/cpr-checkpoints")
                .join(aborted.to_string())
                .exists()
        );
        assert_eq!(
            fs::read(f2_wal_dir.join("manifest")).unwrap(),
            saved_manifest
        );
        saved_manifest
    };
    // Reboot #1 after aborted Phase-2 checkpoint: overwrite `"f2-k"` with `"fresh-f2"`, commit
    // `t_good`, then restore `stale_f2_manifest` (simulating crash right after `f2-checkpoints`
    // catalog commit before `wal/manifest` updated).
    let t_good = {
        let (mut f2, _) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2(), make_f2_wal()).unwrap();
        {
            let mut s = f2.start_session();
            assert_eq!(
                s.upsert(&mut BytesUpsert::<SpanByte>::new(b"f2-k", b"fresh-f2"), 10),
                Status::Ok
            );
        }
        let tok = f2.checkpoint().unwrap();
        fs::write(f2_wal_dir.join("manifest"), &stale_f2_manifest).unwrap();
        tok
    };
    // Reboot #2: must recover `t_good` with `"fresh-f2"` (not `"stale-lazy-v2"`), then verify
    // poisoning F2's WAL rejects subsequent RAM mutations AND both `checkpoint` & `checkpoint_async`!
    {
        let (f2, summary) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2(), make_f2_wal()).unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(t_good));
        {
            let mut s = f2.start_session();
            let mut rd = BytesRead::<SpanByte>::new(b"f2-k");
            assert_eq!(s.read(&mut rd, 1), Status::Ok);
            assert_eq!(rd.bytes(), Some(b"fresh-f2".as_slice()));

            // Fold a `Phase::Prepare` write `"f2-cpp" -> "stale-f2-prepare"` (`lsn > cut_lsn`,
            // `op_version >= 2`) into a new F2 joint checkpoint so `wal/manifest` lags that LSN.
            let _ = f2.checkpoint_async(false, None).unwrap();
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(b"f2-cpp", b"stale-f2-prepare"),
                    2
                ),
                Status::Ok
            );
            while f2.checkpoint_phase() != rasterkv::F2CheckpointPhase::Rest {
                s.complete_pending(false);
                std::thread::yield_now();
            }
        }
        drop(f2);
    }
    // Simulate C++ `F2Kv::Recover` opening the folded F2 store (leaving `f2-checkpoints` untouched
    // at the pre-C++ catalog generation and resetting `version = 0`), overwriting
    // `"f2-cpp" -> "from-f2-cpp-v0"`, and taking a new C++ joint checkpoint.
    let f2_cpp_tok = {
        let catalog_path = f2_root.join("f2-checkpoints");
        let pre_cpp_catalog = fs::read(&catalog_path).unwrap();
        let mut plain_f2 = F2Kv::<SpanByteKey, SpanByte>::open(make_f2()).unwrap();
        let prev_tok = plain_f2.latest_checkpoint().unwrap();
        plain_f2.recover(prev_tok).unwrap();
        {
            let mut s = plain_f2.start_session();
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(b"f2-cpp", b"from-f2-cpp-v0"),
                    1
                ),
                Status::Ok
            );
        }
        let tok = plain_f2.checkpoint().unwrap();
        drop(plain_f2);
        // Restore pre-C++ `f2-checkpoints` (since C++ FASTER never writes `f2-checkpoints`).
        fs::write(&catalog_path, pre_cpp_catalog).unwrap();

        for sub in ["hot", "cold", "cold/cold-index"] {
            let idx_dir = f2_root
                .join(sub)
                .join("index-checkpoints")
                .join(tok.to_string());
            let mut im = rasterkv::inspect::IndexMetadata::read(&idx_dir).unwrap();
            im.version = 0;
            im.write(&idx_dir).unwrap();
            let log_dir = f2_root
                .join(sub)
                .join("cpr-checkpoints")
                .join(tok.to_string());
            let mut lm = rasterkv::inspect::LogMetadata::read(&log_dir).unwrap();
            lm.version = 0;
            lm.write(&log_dir).unwrap();
            for entry in fs::read_dir(&log_dir).unwrap() {
                let path = entry.unwrap().path();
                if path.file_name().and_then(|n| n.to_str()) != Some("info.dat")
                    && path.extension().and_then(|e| e.to_str()) == Some("dat")
                    && fs::metadata(&path).unwrap().len() == 32
                {
                    let mut raw = fs::read(&path).unwrap();
                    raw[8..12].copy_from_slice(&0u32.to_le_bytes());
                    fs::write(&path, raw).unwrap();
                }
            }
        }
        tok
    };
    {
        let (f2, summary) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2(), make_f2_wal()).unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(f2_cpp_tok));
        assert_eq!(summary.replayed_records, 0);
        anchors::assert_manifest(&f2_wal_dir, f2_cpp_tok, f2_cpp_tok, 0, summary.durable_lsn);
        {
            let mut s = f2.start_session();
            let mut rd_cpp = BytesRead::<SpanByte>::new(b"f2-cpp");
            assert_eq!(s.read(&mut rd_cpp, 1), Status::Ok);
            assert_eq!(rd_cpp.bytes(), Some(b"from-f2-cpp-v0".as_slice()));
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(b"post-cpp-f2", b"must-survive-f2-crash"),
                    2
                ),
                Status::Ok
            );
        }
        drop(f2);
    }
    // Crash before taking a Rust F2 checkpoint after adopting C++'s version-0 checkpoint:
    // the persisted fixed `cut_lsn` in `wal/manifest` must keep post-adoption writes durable.
    {
        let (mut f2, summary) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2(), make_f2_wal()).unwrap();
        assert_eq!(summary.checkpoint_log_token, Some(f2_cpp_tok));
        assert_eq!(summary.replayed_records, 1);
        {
            let mut s = f2.start_session();
            let mut rd_cpp = BytesRead::<SpanByte>::new(b"f2-cpp");
            assert_eq!(s.read(&mut rd_cpp, 1), Status::Ok);
            assert_eq!(rd_cpp.bytes(), Some(b"from-f2-cpp-v0".as_slice()));
            let mut rd_post = BytesRead::<SpanByte>::new(b"post-cpp-f2");
            assert_eq!(s.read(&mut rd_post, 2), Status::Ok);
            assert_eq!(rd_post.bytes(), Some(b"must-survive-f2-crash".as_slice()));

            // Poison WAL by blocking segment 1 rotation.
            fs::create_dir_all(f2_wal_dir.join("wal.0000000000000001.log")).unwrap();
            let mut poisoned = false;
            for i in 0..40u64 {
                let st = s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(b"fill", [0x55; 2048]),
                    100 + i,
                );
                if st == Status::IoError {
                    poisoned = true;
                    break;
                }
            }
            assert!(poisoned);
            assert_eq!(
                s.upsert(
                    &mut BytesUpsert::<SpanByte>::new(b"after-poison", b"blocked"),
                    999
                ),
                Status::IoError
            );
            let mut check_unmutated = BytesRead::<SpanByte>::new(b"after-poison");
            assert_eq!(s.read(&mut check_unmutated, 1000), Status::NotFound);
            assert_eq!(f2.checkpoint_async(false, None), Err(Status::IoError));
        }
        assert_eq!(f2.checkpoint(), Err(Status::IoError));
    }

    // Part D: `F2Kv::open_with_wal` must fail closed when `wal/manifest` references a
    // committed checkpoint and the store is opened in memory-hot mode or missing on disk.
    let f2_guard_root = dir.0.join("f2-manifest-fail-closed");
    let f2_guard_wal = f2_guard_root.join("wal");
    let make_guard_f2 = || {
        let mut cfg = F2Config::new(&f2_guard_root);
        cfg.hot_index_buckets = 64;
        cfg.cold_index_buckets = 64;
        cfg.hot_log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        };
        cfg.cold_log = cfg.hot_log;
        cfg.cold_index_log = cfg.hot_log;
        cfg
    };
    let make_guard_wal = || WalConfig {
        dir: Some(f2_guard_wal.clone()),
        segment_bytes: 64 * 1024,
        pre_allocate: false,
        ..WalConfig::default()
    };
    {
        let (mut f2, _) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_guard_f2(), make_guard_wal())
                .unwrap();
        {
            let mut s = f2.start_session();
            assert_eq!(
                s.upsert(&mut BytesUpsert::<SpanByte>::new(b"k", b"v"), 1),
                Status::Ok
            );
        }
        f2.checkpoint().unwrap();
    }
    // 1) Opening in memory-hot mode with a checkpointed WAL manifest must fail with InvalidInput.
    let mut mem_hot_cfg = make_guard_f2();
    mem_hot_cfg.hot_dir = PathBuf::new();
    let mem_err = match F2Kv::<SpanByteKey, SpanByte>::open_with_wal(mem_hot_cfg, make_guard_wal())
    {
        Ok(_) => panic!("expected InvalidInput when opening checkpointed WAL in memory-hot mode"),
        Err(err) => err,
    };
    assert_eq!(mem_err.kind(), std::io::ErrorKind::InvalidInput);

    // 2) Removing all F2 checkpoint metadata while `wal/manifest` still references one must fail with NotFound.
    fs::remove_file(f2_guard_root.join("f2-checkpoints")).unwrap();
    for rel in [
        "hot/cpr-checkpoints",
        "hot/index-checkpoints",
        "cold/cpr-checkpoints",
        "cold/index-checkpoints",
    ] {
        let _ = fs::remove_dir_all(f2_guard_root.join(rel));
    }
    let missing_err =
        match F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_guard_f2(), make_guard_wal()) {
            Ok(_) => panic!("expected NotFound when F2 manifest checkpoint is missing on disk"),
            Err(err) => err,
        };
    assert_eq!(missing_err.kind(), std::io::ErrorKind::NotFound);
}

// ============================================================================
// 8. Disk-resident pending RMW, F2 cross-tier cold->hot routed RMW, and poison guards
// ============================================================================

#[test]
fn single_store_disk_pending_rmw_and_f2_cross_tier_routed_rmw_with_wal() {
    let tmp = TempDir::new("disk-and-routed-rmw");
    let small_log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };

    // --- Part A: Single-store `FasterKv::open_with_wal` disk-resident pending RMW + read cache + poison guards ---
    let single_dir = tmp.0.join("single/nested/store");
    let single_wal = tmp.0.join("single_wal/nested/wal");
    let make_single_cfg = || StoreConfig {
        index_buckets: 64,
        filepath: Some(single_dir.clone()),
        checkpoint_dir: Some(single_dir.clone()),
        log: small_log,
        read_cache: Some(ReadCacheConfig {
            log: LogConfig {
                page_bits: 12,
                memory_pages: 4,
                mutable_fraction: 0.5,
            },
            pre_allocate: false,
        }),
        ..StoreConfig::default()
    };
    let make_single_wal = || WalConfig {
        dir: Some(single_wal.clone()),
        segment_bytes: 64 * 1024,
        pre_allocate: false,
        ..WalConfig::default()
    };

    {
        let (store, _) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single_cfg(), make_single_wal())
                .unwrap();
        assert!(store.wal_enabled());
        {
            let mut s = store.start_session();
            // Insert >16 KiB (`4 * 4 KiB` memory window) so early pages are evicted past `head` to disk.
            for i in 0..48u32 {
                let key = format!("sk-{i:03}");
                let mut val = vec![b'a'; 600];
                val[0..4].copy_from_slice(&i.to_le_bytes());
                assert_eq!(
                    s.upsert(
                        &mut BytesUpsert::<SpanByte>::new(key.into_bytes(), val),
                        i as u64 + 1
                    ),
                    Status::Ok
                );
            }
        }
        store.shift_read_only_to(store.tail_address());
        assert_eq!(store.wait_for_flushes(), Ok(()));

        // Execute pending disk RMW (`rmw_from_disk` -> `wait_wal_lsn_releasing_old`).
        let mut s = store.start_session();
        let mut rmw_ctx = BytesRmw::<SpanByte>::new(b"sk-000", b"init", |old| {
            let mut next = old.to_vec();
            next.extend_from_slice(b"-disk-rmw");
            next
        });
        let st = s.rmw(&mut rmw_ctx, 100);
        assert_eq!(st, Status::Pending);
        s.complete_pending(true);
        assert_eq!(rmw_ctx.status(), Some(Status::Ok));
        assert!(store.wal_durable_lsn().unwrap() > 0);
        drop(s);
        // Simulate uncheckpointed crash right after disk-resident RMW.
        drop(store);
    }

    // Reopen and verify the disk-resident RMW post-image survived (`RPO = 0`), then test
    // poisoned-WAL rejection across `rmw`, `delete`, `checkpoint_index`, `checkpoint_hybrid_log`,
    // and `checkpoint`.
    {
        let (store, summary) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(make_single_cfg(), make_single_wal())
                .unwrap();
        assert!(summary.replayed_records >= 25);
        let mut s = store.start_session();
        let mut rd = BytesRead::<SpanByte>::new(b"sk-000");
        let rst = s.read(&mut rd, 1);
        if rst == Status::Pending {
            s.complete_pending(true);
            let (st, bytes) = rd.take_result().unwrap();
            assert_eq!(st, Status::Ok);
            assert!(bytes.unwrap().ends_with(b"-disk-rmw"));
        } else {
            assert_eq!(rst, Status::Ok);
            assert!(rd.bytes().unwrap().ends_with(b"-disk-rmw"));
        }

        // Poison WAL by obstructing segment 1 rotation.
        fs::create_dir_all(single_wal.join("wal.0000000000000001.log")).unwrap();
        let mut poisoned = false;
        for i in 0..40u64 {
            if s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"poison-fill", [0x77; 2048]),
                200 + i,
            ) == Status::IoError
            {
                poisoned = true;
                break;
            }
        }
        assert!(poisoned);

        // Both `rmw` and `delete` must fail closed before mutating RAM.
        let mut blocked_rmw = BytesRmw::<SpanByte>::new(b"sk-000", b"x", |_| b"corrupted".to_vec());
        assert_eq!(s.rmw(&mut blocked_rmw, 300), Status::IoError);
        assert_eq!(s.delete(&BytesDelete::new(b"sk-000"), 301), Status::IoError);
        drop(s);

        assert_eq!(store.checkpoint(None, None), None);
        assert_eq!(store.checkpoint_index(None), None);
        assert_eq!(store.checkpoint_hybrid_log(None), None);
    }

    // Also verify non-read-cache `rmw` fast-path rejects poisoned WAL cleanly.
    {
        let fast_dir = tmp.0.join("fast_rmw/store");
        let fast_wal = tmp.0.join("fast_rmw/wal");
        let (store, _) = FasterKv::<SpanByteKey, SpanByte>::open_with_wal(
            StoreConfig {
                index_buckets: 64,
                filepath: Some(fast_dir),
                log: small_log,
                ..StoreConfig::default()
            },
            WalConfig {
                dir: Some(fast_wal.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
                ..WalConfig::default()
            },
        )
        .unwrap();
        let mut s = store.start_session();
        fs::create_dir_all(fast_wal.join("wal.0000000000000001.log")).unwrap();
        let mut fast_poisoned = false;
        for i in 0..64u64 {
            if s.upsert(&mut BytesUpsert::<SpanByte>::new(b"p", [0x33; 2048]), 1 + i)
                == Status::IoError
            {
                fast_poisoned = true;
                break;
            }
        }
        assert!(fast_poisoned);
        let mut fast_rmw = BytesRmw::<SpanByte>::new(b"new-k", b"init", |_| b"upd".to_vec());
        assert_eq!(s.rmw(&mut fast_rmw, 2), Status::IoError);
    }

    // --- Part B: Two-tier `F2Kv::open_with_wal` cross-tier cold -> hot routed RMW + recovery + poison ---
    let f2_dir = tmp.0.join("f2_anc_a/f2_anc_b/store");
    let f2_wal = tmp.0.join("f2_wal_a/f2_wal_b/wal");
    let make_f2_cfg = || {
        let mut cfg = F2Config::new(&f2_dir);
        cfg.hot_index_buckets = 64;
        cfg.cold_index_buckets = 64;
        cfg.hot_log = small_log;
        cfg.cold_log = small_log;
        cfg.cold_index_log = small_log;
        cfg
    };
    let make_f2_wal = || WalConfig {
        dir: Some(f2_wal.clone()),
        segment_bytes: 64 * 1024,
        pre_allocate: false,
        ..WalConfig::default()
    };

    {
        let plain_f2 = F2Kv::<u64, u64>::open({
            let mut c = F2Config::new("");
            c.cold_dir = tmp.0.join("plain_cold");
            c.hot_dir = PathBuf::new();
            c.hot_index_buckets = 64;
            c.cold_index_buckets = 64;
            c.hot_log = small_log;
            c.cold_log = small_log;
            c.cold_index_log = small_log;
            c
        })
        .unwrap();
        assert!(!plain_f2.wal_enabled());
        assert_eq!(plain_f2.wal_durable_lsn(), None);
        drop(plain_f2);

        let (mut f2, _) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2_cfg(), make_f2_wal()).unwrap();
        assert!(f2.wal_enabled());
        {
            let mut s = f2.start_session();
            for i in 0..20u32 {
                let k = format!("ck-{i:03}");
                let v = format!("cold-base-{i:03}-{}", "x".repeat(320));
                assert_eq!(
                    s.upsert(
                        &mut BytesUpsert::<SpanByte>::new(k.into_bytes(), v.into_bytes()),
                        i as u64 + 1
                    ),
                    Status::Ok
                );
            }
        }
        // Compact hot -> cold so early keys reside exclusively in the cold store, then checkpoint.
        let hot_tail = f2.hot_store().tail_address();
        f2.hot_store().shift_read_only_to(hot_tail);
        assert_eq!(f2.hot_store().wait_for_flushes(), Ok(()));
        let safe = f2.hot_store().safe_read_only_address();
        let _ = f2.compact_hot(safe, 1).unwrap();
        let _ckpt = f2.checkpoint().unwrap();

        // Execute cross-tier cold -> hot routed RMWs (both sync/cached and disk-pending, plus
        // while `checkpoint_async` is active), then crash without committing a second checkpoint!
        {
            let mut s = f2.start_session();
            let no_create = rasterkv::RmwOptions {
                create_if_not_exists: false,
            };
            let before = (f2.hot_store().tail_address(), f2.wal_durable_lsn());
            let mut absent = BytesRmw::<SpanByte>::new(b"missing", b"unused", |_| unreachable!());
            let status = s.rmw_with_options(&mut absent, 49, no_create);
            if status == Status::Pending {
                assert!(s.complete_pending(true));
                assert_eq!(absent.status(), Some(Status::NotFound));
            } else {
                assert_eq!(status, Status::NotFound);
            }
            assert_eq!(
                (f2.hot_store().tail_address(), f2.wal_durable_lsn()),
                before
            );
            for idx in [0u32, 1, 2] {
                let key = format!("ck-{idx:03}");
                let mut rctx = BytesRmw::<SpanByte>::new(key.into_bytes(), b"unused", |old| {
                    let mut out = old.to_vec();
                    out.extend_from_slice(b"|promoted");
                    out
                });
                let st = s.rmw_with_options(&mut rctx, 50 + idx as u64, no_create);
                if st == Status::Pending {
                    s.complete_pending(true);
                    assert_eq!(rctx.status(), Some(Status::Ok));
                } else {
                    assert_eq!(st, Status::Ok);
                }
            }
            assert!(f2.wal_durable_lsn().unwrap() > 0);
        }
        drop(f2);
    }

    // Reopen `F2Kv::open_with_wal`: cold keys promoted via cross-tier RMW must have their
    // `|promoted` post-image recovered from WAL, and poisoning WAL must block cold->hot RMW!
    {
        let (f2, summary) =
            F2Kv::<SpanByteKey, SpanByte>::open_with_wal(make_f2_cfg(), make_f2_wal()).unwrap();
        assert_eq!(summary.replayed_records, 3);
        let mut s = f2.start_session();
        for idx in [0u32, 1, 2] {
            let key = format!("ck-{idx:03}");
            let mut rd = BytesRead::<SpanByte>::new(key.into_bytes());
            let st = s.read(&mut rd, 10 + idx as u64);
            if st == Status::Pending {
                s.complete_pending(true);
                let (rst, val) = rd.take_result().unwrap();
                assert_eq!(rst, Status::Ok);
                assert!(val.unwrap().ends_with(b"|promoted"));
            } else {
                assert_eq!(st, Status::Ok);
                assert!(rd.bytes().unwrap().ends_with(b"|promoted"));
            }
        }

        // Poison F2's WAL and verify cross-tier cold -> hot RMW on an unmigrated cold key (`ck-005`)
        // fails closed with `Status::IoError` without inserting into hot RAM.
        fs::create_dir_all(f2_wal.join("wal.0000000000000001.log")).unwrap();
        let mut f2_poisoned = false;
        for i in 0..64u64 {
            if s.upsert(
                &mut BytesUpsert::<SpanByte>::new(b"f2-poison", [0x44; 2048]),
                900 + i,
            ) == Status::IoError
            {
                f2_poisoned = true;
                break;
            }
        }
        assert!(f2_poisoned);
        let mut cold_rmw =
            BytesRmw::<SpanByte>::new(b"ck-005", b"unused", |_| b"should-not-publish".to_vec());
        let cst = s.rmw(&mut cold_rmw, 950);
        if cst == Status::Pending {
            s.complete_pending(true);
            assert_eq!(cold_rmw.status(), Some(Status::IoError));
        } else {
            assert_eq!(cst, Status::IoError);
        }
        let mut check_cold = BytesRead::<SpanByte>::new(b"ck-005");
        let rst = s.read(&mut check_cold, 951);
        let val = if rst == Status::Pending {
            s.complete_pending(true);
            check_cold.take_result().unwrap().1.unwrap()
        } else {
            check_cold.bytes().unwrap().to_vec()
        };
        assert!(val.starts_with(b"cold-base-005-"));
    }
}
