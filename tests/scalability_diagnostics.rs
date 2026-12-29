//! Integration tests for Issue #43:
//! - Configurable `max_sessions` (>128) and disjoint internal helper slots
//! - Non-panicking bounded-wait session admission (`try_start_session_timeout`)
//! - RAII idle session pause/resume (`Session::pause` / `F2Session::pause`)
//! - Stalled-session & epoch-lag diagnostics (`epoch_diagnostics`, `checkpoint_pending_sessions`)

use rasterkv::{
    Address, DeleteContext, F2CheckpointPhase, F2Config, F2Kv, FasterKv, Guid, KeyContext,
    LogConfig, MAX_CONFIGURABLE_SLOTS, MAX_SESSIONS, ReadContext, RmwContext, Status, StoreConfig,
    UpsertContext, ValueSlot,
};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "raster_scalability_{name}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
struct KvOp {
    key: u64,
    value: u64,
    out: Option<u64>,
}

impl KvOp {
    fn new(key: u64, value: u64) -> Self {
        Self {
            key,
            value,
            out: None,
        }
    }
}

// SAFETY: `u64` is a fixed-size key with stable bytes.
unsafe impl KeyContext<u64> for KvOp {
    fn key(&self) -> &u64 {
        &self.key
    }
}

impl ReadContext<u64, AtomicU64> for KvOp {
    fn get(&mut self, value: &AtomicU64) {
        self.out = Some(value.load(Ordering::Relaxed));
    }
}

// SAFETY: writes a complete `AtomicU64`.
unsafe impl UpsertContext<u64, AtomicU64> for KvOp {
    fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(self.value));
    }

    fn put_atomic(&mut self, value: &AtomicU64) -> bool {
        value.store(self.value, Ordering::Relaxed);
        true
    }
}

// SAFETY: writes a complete `AtomicU64`.
unsafe impl RmwContext<u64, AtomicU64> for KvOp {
    fn rmw_initial(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(self.value));
    }

    fn rmw_copy(&mut self, old: &AtomicU64, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(old.load(Ordering::Relaxed) + self.value));
    }

    fn rmw_atomic(&mut self, value: &AtomicU64) -> bool {
        value.fetch_add(self.value, Ordering::Relaxed);
        true
    }
}

// SAFETY: `KvOp` owns a complete `u64` key.
unsafe impl DeleteContext<u64> for KvOp {}

fn small_log() -> LogConfig {
    LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    }
}

fn small_f2_config(root: &Path, max_sessions: usize) -> F2Config {
    let mut cfg = F2Config::new(root);
    cfg.hot_index_buckets = 256;
    cfg.cold_index_buckets = 256;
    cfg.hot_log = small_log();
    cfg.cold_log = small_log();
    cfg.cold_index_log = small_log();
    cfg.device.segment_bits = 14;
    cfg.device.io_threads = 2;
    cfg.max_sessions = max_sessions;
    cfg
}

#[test]
fn configurable_max_sessions_above_128_and_helper_isolation() {
    // TOML parsing & validation.
    let base_store_toml = r#"
filepath = ""
[hlog]
in_mem_size_mb = 128
[index]
table_size = 1024
"#;
    let default_cfg = StoreConfig::from_toml_str(base_store_toml).unwrap();
    assert_eq!(default_cfg.max_sessions, MAX_SESSIONS);
    let custom_cfg =
        StoreConfig::from_toml_str(&format!("max_sessions = 256\n{base_store_toml}")).unwrap();
    assert_eq!(custom_cfg.max_sessions, 256);
    assert!(
        StoreConfig::from_toml_str(&format!(
            "max_sessions = {}\n{base_store_toml}",
            MAX_CONFIGURABLE_SLOTS + 1
        ))
        .is_err()
    );

    let base_f2_toml = r#"
[f2]
filepath = "/tmp/f2_sessions_toml"
[f2.hot]
filepath = "hot"
[f2.hot.hlog]
in_mem_size_mb = 128
[f2.hot.index]
table_size = 1024
[f2.cold]
filepath = "cold"
[f2.cold.hlog]
in_mem_size_mb = 128
[f2.cold.index]
table_size = 1024
in_mem_size_mb = 128
"#;
    let default_f2_toml = F2Config::from_toml_str(base_f2_toml).unwrap();
    assert_eq!(default_f2_toml.max_sessions, MAX_SESSIONS);
    let custom_f2_toml =
        F2Config::from_toml_str(&base_f2_toml.replace("[f2]\n", "[f2]\nmax_sessions = 256\n"))
            .unwrap();
    assert_eq!(custom_f2_toml.max_sessions, 256);
    assert!(
        F2Config::from_toml_str(&base_f2_toml.replace(
            "[f2]\n",
            &format!("[f2]\nmax_sessions = {}\n", MAX_CONFIGURABLE_SLOTS + 1)
        ))
        .is_err()
    );

    // `max_sessions = 0` resolves to default MAX_SESSIONS (128).
    let zero_store = FasterKv::<u64, AtomicU64>::open(StoreConfig {
        index_buckets: 64,
        max_sessions: 0,
        log: small_log(),
        ..StoreConfig::default()
    })
    .unwrap();
    assert_eq!(
        zero_store.epoch_diagnostics(0).user_slot_capacity,
        MAX_SESSIONS
    );
    drop(zero_store);

    // `max_completed_sessions = 0` scales to at least `max_sessions` (> 1024).
    let scale_dir = TempDir::new("f2_scale_completed");
    let mut scale_cfg = small_f2_config(scale_dir.path(), 1100);
    scale_cfg.max_completed_sessions = 0;
    let mut scale_f2 = F2Kv::<u64, AtomicU64>::open(scale_cfg).unwrap();
    for i in 0..1080u64 {
        let mut s = scale_f2.try_start_session().unwrap();
        let mut op = KvOp::new(i + 1, i);
        assert_eq!(s.upsert(&mut op, i + 1), Status::Ok);
    }
    assert_eq!(
        scale_f2.session_history_evictions(),
        0,
        "max_completed_sessions = 0 must scale to at least max_sessions (1100)"
    );
    let tok_scale = scale_f2.checkpoint().unwrap();
    drop(scale_f2);
    let mut scale_reopen =
        F2Kv::<u64, AtomicU64>::open(small_f2_config(scale_dir.path(), 1100)).unwrap();
    assert_eq!(scale_reopen.recover(tok_scale).unwrap().len(), 1080);
    drop(scale_reopen);

    let bad_dir = TempDir::new("bad_max_sessions");
    let bad_res =
        F2Kv::<u64, AtomicU64>::open(small_f2_config(bad_dir.path(), MAX_CONFIGURABLE_SLOTS + 1));
    assert_eq!(
        bad_res.err().map(|e| e.kind()),
        Some(io::ErrorKind::InvalidInput)
    );
    assert!(
        !bad_dir.path().exists(),
        "invalid max_sessions must fail before creating directories"
    );

    // Single-store FasterKv with 256 user sessions.
    let store = FasterKv::<u64, AtomicU64>::open(StoreConfig {
        index_buckets: 256,
        max_sessions: 256,
        log: small_log(),
        ..StoreConfig::default()
    })
    .unwrap();
    let mut sessions = Vec::with_capacity(256);
    for i in 0..256usize {
        let mut s = store.try_start_session().expect("session slot available");
        let mut op = KvOp::new(i as u64 + 1, i as u64 * 2);
        assert_eq!(s.upsert(&mut op, 1), Status::Ok);
        sessions.push(s);
    }
    assert!(store.try_start_session().is_none());
    // Dedicated helper slots keep diagnostics and scanning operational at 100% user saturation!
    assert!(store.index_stats().is_ok());
    assert!(store.index_distribution().is_ok());
    let tail = store.tail_address();
    store.shift_read_only_to(tail);
    for s in &mut sessions {
        s.refresh();
    }
    let mut scanner = store.scan(Address::new(0, 0), tail);
    assert!(scanner.next_page().unwrap().is_some());
    drop(scanner);
    drop(sessions);

    // F2Kv with 192 user sessions (>128).
    let f2_dir = TempDir::new("f2_192_sessions");
    let f2 = F2Kv::<u64, AtomicU64>::open(small_f2_config(f2_dir.path(), 192)).unwrap();
    let mut f2_sessions = Vec::with_capacity(192);
    for i in 0..192usize {
        let mut s = f2.try_start_session().expect("F2 session slot available");
        let mut op = KvOp::new(i as u64 + 1, i as u64 + 10);
        assert_eq!(s.upsert(&mut op, 1), Status::Ok);
        f2_sessions.push(s);
    }
    assert!(f2.try_start_session().is_none());
    assert!(f2.hot_index_stats().is_ok());
    assert!(f2.index_distribution().is_ok());
    let diag = f2.epoch_diagnostics(0);
    assert_eq!(diag.hot.user_slot_capacity, 192);
    assert_eq!(diag.hot.active_user_sessions, 192);
    assert_eq!(diag.cold_data.user_slot_capacity, 192);
    assert_eq!(diag.cold_index.user_slot_capacity, 192);
    drop(f2_sessions);
}

#[test]
fn single_store_bounded_wait_admission_pause_resume_and_diagnostics() {
    let dir = TempDir::new("single_pause_wait");
    let store = Arc::new(
        FasterKv::<u64, AtomicU64>::open(StoreConfig {
            index_buckets: 256,
            filepath: Some(dir.path().join("log")),
            checkpoint_dir: Some(dir.path().join("checkpoints")),
            max_sessions: 2,
            log: small_log(),
            ..StoreConfig::default()
        })
        .unwrap(),
    );

    let g1 = Guid::new();
    let g2 = Guid::new();
    let mut s1 = store.start_session_with_guid(g1);
    let mut s2 = store.start_session_with_guid(g2);

    // Duplicate GUID returns Aborted immediately without waiting the timeout.
    let start = std::time::Instant::now();
    assert_eq!(
        store
            .try_start_session_with_guid_timeout(g1, Duration::from_secs(10))
            .err(),
        Some(Status::Aborted)
    );
    assert!(start.elapsed() < Duration::from_secs(3));

    // Slots full (2/2) -> short timeout returns OutOfMemory cleanly (no panic).
    assert_eq!(
        store
            .try_start_session_timeout(Duration::from_millis(20))
            .err(),
        Some(Status::OutOfMemory)
    );

    // Pause s2: frees slot immediately, preserves (g2, serial = 42), and does NOT
    // block subsequent checkpoints or epoch reclamation.
    let mut op2 = KvOp::new(2, 200);
    assert_eq!(s2.upsert(&mut op2, 42), Status::Ok);
    let paused = s2.pause().ok().expect("idle session pauses cleanly");
    assert_eq!(paused.guid(), g2);
    assert_eq!(paused.serial(), 42);
    assert_eq!(
        format!("{paused:?}"),
        format!("PausedSession {{ guid: {g2:?}, serial: 42 }}")
    );

    // Write keys on s1 and advance read_only (bumping epoch) while s3 sits
    // unrefreshed -> epoch_diagnostics identifies s3!
    let g3 = Guid::new();
    let s3 = store.start_session_with_guid(g3);
    let (paused, status) = paused.resume_timeout(Duration::ZERO).err().unwrap();
    assert_eq!(status, Status::OutOfMemory);
    assert_eq!((paused.guid(), paused.serial()), (g2, 42));
    for k in 1..=50u64 {
        let mut op = KvOp::new(1000 + k, k);
        assert_eq!(s1.upsert(&mut op, k), Status::Ok);
    }
    store.shift_read_only_to(store.tail_address());
    s1.refresh();
    let diag = store.epoch_diagnostics(1);
    assert_eq!(diag.active_user_sessions, 2);
    assert!(
        diag.lagging_sessions
            .iter()
            .any(|l| l.guid == g3 && l.epoch_lag >= 1),
        "expected unrefreshed session g3 in lagging_sessions: {diag:?}"
    );
    drop(s3);

    // Start a checkpoint while s1 is active, verify pending_phase_sessions identifies g1,
    // and verify paused.resume_timeout waits cleanly across the checkpoint!
    let done = Arc::new(Mutex::new(None));
    let done_cb = done.clone();
    let _tok = store
        .checkpoint(
            None,
            Some(Arc::new(move |status, _| {
                *done_cb.lock().unwrap() = Some(status);
            })),
        )
        .unwrap();
    let pending = store.pending_phase_sessions();
    assert!(
        pending.contains(&g1),
        "expected g1 in pending_phase_sessions: {pending:?}"
    );
    let (paused, status) = paused.resume_timeout(Duration::ZERO).err().unwrap();
    assert_eq!(status, Status::Aborted);

    let store_bg = store.clone();
    let waiter = std::thread::spawn(move || {
        let s = store_bg
            .try_start_session_timeout(Duration::from_secs(60))
            .expect("admission must succeed once checkpoint returns to Rest");
        s.guid()
    });
    while done.lock().unwrap().is_none() {
        s1.complete_pending(false);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(*done.lock().unwrap(), Some(Status::Ok));
    let _admitted_guid = waiter.join().unwrap();

    // Resume paused s2 and verify serial 42 is preserved.
    let s2_resumed = paused.resume().expect("paused session resumes cleanly");
    assert_eq!(s2_resumed.guid(), g2);
    assert_eq!(s2_resumed.serial(), 42);
    drop(s2_resumed);
    drop(s1);
}

#[test]
fn f2_paused_session_avoids_checkpoint_stall_and_timeout_admission_waits_cleanly() {
    let dir = TempDir::new("f2_pause_wait_diag");
    let store = Arc::new(F2Kv::<u64, AtomicU64>::open(small_f2_config(dir.path(), 4)).unwrap());

    let g_active = Guid::new();
    let g_paused = Guid::new();
    let mut s_active = store.try_start_session_with_guid(g_active).unwrap();
    let mut s_paused = store.try_start_session_with_guid(g_paused).unwrap();

    let mut op1 = KvOp::new(1, 100);
    assert_eq!(s_active.upsert(&mut op1, 11), Status::Ok);
    let mut op2 = KvOp::new(2, 200);
    assert_eq!(s_paused.upsert(&mut op2, 22), Status::Ok);

    // Pause idle session g_paused so it cannot wedge checkpoint_async!
    let paused = s_paused
        .pause()
        .ok()
        .expect("idle F2Session pauses cleanly");
    assert_eq!(paused.guid(), g_paused);
    assert_eq!(paused.serial(), 22);
    assert_eq!(
        format!("{paused:?}"),
        format!("PausedF2Session {{ guid: {g_paused:?}, serial: 22 }}")
    );

    // Start concurrent checkpoint with a 150ms lazy window.
    let cb_done = Arc::new(Mutex::new(None));
    let cb_clone = cb_done.clone();
    let tok = store
        .checkpoint_async_with_wait(
            Duration::from_millis(150),
            Some(Arc::new(move |status, serial| {
                *cb_clone.lock().unwrap() = Some((status, serial));
            })),
        )
        .unwrap();

    // Before s_active refreshes, checkpoint_pending_sessions reports g_active (and NOT g_paused!).
    // Give the asynchronously spawned checkpoint thread a generous startup budget under CI load.
    let mut saw_active_stalling = false;
    let poll_deadline = std::time::Instant::now() + Duration::from_secs(30);
    while std::time::Instant::now() < poll_deadline {
        let pending = store.checkpoint_pending_sessions();
        if pending.contains(&g_active) {
            assert!(!pending.contains(&g_paused));
            saw_active_stalling = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        saw_active_stalling,
        "checkpoint_pending_sessions must report unrefreshed active session g_active (phase={:?}, pending={:?})",
        store.checkpoint_phase(),
        store.checkpoint_pending_sessions()
    );

    // Short-timeout admission during checkpoint returns Err(Status::Aborted) without panicking.
    assert_eq!(
        store
            .try_start_session_timeout(Duration::from_millis(10))
            .err(),
        Some(Status::Aborted)
    );

    // Spawn a thread waiting on `try_start_session_timeout` across the rest of the checkpoint.
    let store_bg = store.clone();
    let waiter = std::thread::spawn(move || {
        let s = store_bg
            .try_start_session_timeout(Duration::from_secs(60))
            .expect("F2 bounded-wait admission must succeed once checkpoint completes");
        s.guid()
    });

    // Only s_active refreshes; g_paused stays paused and does NOT stall checkpoint_async!
    while cb_done.lock().unwrap().is_none() {
        s_active.complete_pending(false);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(*cb_done.lock().unwrap(), Some((Status::Ok, 11)));
    assert_eq!(store.wait_for_checkpoint(), Ok(()));
    assert_eq!(store.checkpoint_phase(), F2CheckpointPhase::Rest);
    assert!(store.checkpoint_pending_sessions().is_empty());

    let _admitted_guid = waiter.join().unwrap();

    // Resume paused session cleanly and verify its GUID & serial 22 are preserved.
    let s_resumed = paused
        .resume_timeout(Duration::from_secs(10))
        .expect("paused F2Session resumes cleanly after checkpoint");
    assert_eq!(s_resumed.guid(), g_paused);
    assert_eq!(s_resumed.serial(), 22);
    drop(s_resumed);
    drop(s_active);
    drop(store);

    // Recover from `tok` and verify BOTH g_active (11) AND g_paused (22) survived in f2-checkpoints!
    let mut reopened = F2Kv::<u64, AtomicU64>::open(small_f2_config(dir.path(), 4)).unwrap();
    let recovered = reopened.recover(tok).unwrap();
    assert!(recovered.contains(&g_active));
    assert!(recovered.contains(&g_paused));
    let (sa, ser_a) = reopened.continue_session(g_active).unwrap();
    assert_eq!(ser_a, 11);
    drop(sa);
    let (sp, ser_p) = reopened.continue_session(g_paused).unwrap();
    assert_eq!(ser_p, 22);
    drop(sp);
}
