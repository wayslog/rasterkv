//! CPR checkpoint orchestration (FASTER `Checkpoint*`, `GlobalMoveToNextState`).
//!
//! Sessions drive the state machine from `refresh`; the session that finishes
//! a phase last moves the global state, and only the thread whose CAS
//! succeeds performs that transition's global work.
use super::checkpoint_locks::CheckpointLocks;
use super::state::{Action, Phase, SystemState};
use super::wal_hook::WalCheckpointCut;
use super::{FasterKv, FasterKvCore};
use crate::codec::{IndexMetadata, LogMetadata, SessionRecord};
use crate::common::epoch::MAX_CONFIGURABLE_SLOTS;
use crate::common::observe::{trace_debug, trace_info, trace_warn};
#[cfg(all(target_os = "linux", feature = "io_uring", not(miri)))]
use crate::index::AsyncDirectIndexCheckpoint;
use crate::index::IndexCheckpointSummary;
use crate::types::address::Address;
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use crate::types::status::Status;
use std::io;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

#[derive(Default)]
pub(crate) struct ExtraSessions {
    pub(crate) entries: Vec<(Guid, u64)>,
    pub(crate) max_total: usize,
}

impl ExtraSessions {
    /// Appends priority-ordered `(guid, serial)` entries not already present in
    /// `meta.sessions` up to `max_total`, persisting each newly added [`SessionRecord`].
    pub(crate) fn append_to(
        self,
        meta: &mut LogMetadata,
        mut write_record: impl FnMut(SessionRecord) -> io::Result<()>,
    ) -> bool {
        if meta.sessions.len() > MAX_CONFIGURABLE_SLOTS {
            return false;
        }
        let limit = self.max_total.min(MAX_CONFIGURABLE_SLOTS);
        for (guid, serial) in self.entries {
            if meta.sessions.len() >= limit {
                break;
            }
            if meta.sessions.contains(&guid) {
                continue;
            }
            let rec = SessionRecord {
                guid,
                serial,
                version: meta.version,
            };
            if write_record(rec).is_err() {
                return false;
            }
            meta.sessions.push(guid);
        }
        true
    }
}

pub type IndexCallback = Box<dyn FnOnce(Status) + Send>;
/// Called once per participating session with its persisted serial number.
pub type LogCallback = Arc<dyn Fn(Status, u64) + Send + Sync>;
/// Called once per participating session with its GUID, status, and persisted serial number.
pub(crate) type SessionLogCallback = Arc<dyn Fn(Guid, Status, u64) + Send + Sync>;
/// Called once after the store state machine finishes returning to `Phase::Rest`.
pub(crate) type OnRestCallback = Box<dyn FnOnce(Status) + Send>;

/// State of the checkpoint in progress. Touched only at phase changes.
#[derive(Default)]
pub(super) struct CprRun {
    wal_cut: WalCheckpointCut,
    /// Once info.dat is published the manifest may reference this pair even
    /// if syncing its parent directory subsequently reports an error.
    log_published: bool,
    pub token: Guid,
    pub index_meta: IndexMetadata,
    pub log_meta: LogMetadata,
    pub index_callback: Option<IndexCallback>,
    pub log_callback: Option<LogCallback>,
    pub session_log_callback: Option<SessionLogCallback>,
    pub on_rest: Option<OnRestCallback>,
    /// Internal helper driver session excluded from persisted `LogMetadata` and `<guid>.dat`.
    pub excluded_driver_guid: Option<Guid>,
    /// Additional completed/paused user sessions persisted into `LogMetadata` and `<guid>.dat`.
    pub extra_sessions: ExtraSessions,
    /// Outcome of the fuzzy index write (byte sizes and overflow bucket count).
    pub index_result: Option<io::Result<IndexCheckpointSummary>>,
    /// In-flight cooperative async `O_DIRECT` + `io_uring` index checkpoint.
    #[cfg(all(target_os = "linux", feature = "io_uring", not(miri)))]
    pub async_index: Option<AsyncDirectIndexCheckpoint>,
    /// Set if writing any artifact failed; callbacks then report `IoError`.
    pub failed: bool,
    pub started: Option<std::time::Instant>,
}

/// Prints phase transition times when `RASTER_CPR_TRACE` is set.
fn trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RASTER_CPR_TRACE").is_some())
}

struct LocksPtr(*mut CheckpointLocks);
// SAFETY: ownership moves into the epoch action that frees the table.
unsafe impl Send for LocksPtr {}
impl LocksPtr {
    /// # Safety
    /// Must be the unique owner of a table from `Box::into_raw`.
    unsafe fn free(self) {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

impl<K: Key, V: Value> FasterKv<K, V> {
    /// Takes a full (index + hybrid log) fold-over checkpoint. Returns its
    /// token, or `None` if another state-machine action is running or no
    /// checkpoint directory is configured. Sessions must keep refreshing.
    pub fn checkpoint(
        &self,
        index: Option<IndexCallback>,
        log: Option<LogCallback>,
    ) -> Option<Guid> {
        self.inner.checkpoint(index, log)
    }

    pub fn checkpoint_index(&self, index: Option<IndexCallback>) -> Option<Guid> {
        self.inner.checkpoint_index(index)
    }

    pub fn checkpoint_hybrid_log(&self, log: Option<LogCallback>) -> Option<Guid> {
        self.inner.checkpoint_hybrid_log(log)
    }

    /// Current `{action, phase, version}`.
    pub fn system_state(&self) -> SystemState {
        self.inner.system_state()
    }
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    pub(crate) fn checkpoint(
        &self,
        index: Option<IndexCallback>,
        log: Option<LogCallback>,
    ) -> Option<Guid> {
        self.start_checkpoint(
            Action::CheckpointFull,
            None,
            None,
            ExtraSessions::default(),
            index,
            log,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_checkpoint_full_options(
        &self,
        explicit_token: Option<Guid>,
        excluded_driver_guid: Option<Guid>,
        extra_sessions: Vec<(Guid, u64)>,
        index: Option<IndexCallback>,
        log: Option<LogCallback>,
        session_log: Option<SessionLogCallback>,
        on_rest: Option<OnRestCallback>,
    ) -> Option<Guid> {
        self.start_checkpoint(
            Action::CheckpointFull,
            explicit_token,
            excluded_driver_guid,
            ExtraSessions {
                entries: extra_sessions,
                max_total: MAX_CONFIGURABLE_SLOTS,
            },
            index,
            log,
            session_log,
            on_rest,
        )
    }

    /// Drives a full CPR checkpoint on this store to completion, returning its
    /// token on success or removing any partial checkpoint directory on failure.
    ///
    /// Uses a temporary helper session to drive phases when an epoch slot is
    /// available, falling back to a 1 ms condvar wait + `advance_abandoned_if_empty`
    /// loop when all user session slots are occupied.
    pub(crate) fn run_cpr_checkpoint_blocking_with_token(
        &self,
        explicit_token: Option<Guid>,
        extra_sessions: ExtraSessions,
        make_session_log: impl FnOnce(Option<Guid>) -> Option<SessionLogCallback>,
        start_hook: impl FnOnce(Option<Guid>, &mut dyn FnMut() -> Option<Guid>) -> Option<Guid>,
    ) -> Result<Guid, Status> {
        let done = Arc::new((Mutex::new(None::<Status>), Condvar::new()));
        let done_cb = done.clone();
        let driver = self.try_start_session();
        let driver_guid = driver.as_ref().map(|s| s.guid());
        let mut session_log = make_session_log(driver_guid);
        let mut extra = Some(extra_sessions);
        let mut on_rest: Option<OnRestCallback> = Some(Box::new(move |status| {
            let mut guard = done_cb.0.lock().unwrap_or_else(PoisonError::into_inner);
            *guard = Some(status);
            done_cb.1.notify_all();
        }));
        let mut start = || {
            self.start_checkpoint(
                Action::CheckpointFull,
                explicit_token,
                driver_guid,
                extra.take().unwrap_or_default(),
                None,
                None,
                session_log.take(),
                on_rest.take(),
            )
        };
        let Some(token) = start_hook(driver_guid, &mut start) else {
            drop(driver);
            return Err(Status::IoError);
        };
        let status = if let Some(mut driver) = driver {
            let status = loop {
                driver.complete_pending(false);
                if let Some(status) = *done.0.lock().unwrap_or_else(PoisonError::into_inner) {
                    break status;
                }
                std::thread::yield_now();
            };
            drop(driver);
            status
        } else {
            loop {
                let guard = done.0.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(status) = *guard {
                    break status;
                }
                let (guard, _) = done
                    .1
                    .wait_timeout(guard, Duration::from_millis(1))
                    .unwrap_or_else(PoisonError::into_inner);
                if let Some(status) = *guard {
                    break status;
                }
                drop(guard);
                self.advance_abandoned_if_empty();
            }
        };
        // REST teardown removes partial files before it wakes this driver.
        // A manifest error after publication must retain the complete pair.
        if status != Status::Ok {
            return Err(status);
        }
        Ok(token)
    }

    pub(crate) fn checkpoint_index(&self, index: Option<IndexCallback>) -> Option<Guid> {
        self.start_checkpoint(
            Action::CheckpointIndex,
            None,
            None,
            ExtraSessions::default(),
            index,
            None,
            None,
            None,
        )
    }

    pub(crate) fn checkpoint_hybrid_log(&self, log: Option<LogCallback>) -> Option<Guid> {
        self.start_checkpoint(
            Action::CheckpointHybridLog,
            None,
            None,
            ExtraSessions::default(),
            None,
            log,
            None,
            None,
        )
    }

    pub(crate) fn system_state(&self) -> SystemState {
        self.state.load()
    }

    #[allow(clippy::too_many_arguments)]
    fn start_checkpoint(
        &self,
        action: Action,
        explicit_token: Option<Guid>,
        excluded_driver_guid: Option<Guid>,
        extra_sessions: ExtraSessions,
        index_callback: Option<IndexCallback>,
        log_callback: Option<LogCallback>,
        session_log_callback: Option<SessionLogCallback>,
        on_rest: Option<OnRestCallback>,
    ) -> Option<Guid> {
        let dirs = self.dirs.as_ref()?;
        let rest = self.state.load();
        if rest.phase != Phase::Rest || rest.action != Action::None {
            return None;
        }
        let need_index = matches!(action, Action::CheckpointFull | Action::CheckpointIndex);
        let need_log = matches!(action, Action::CheckpointFull | Action::CheckpointHybridLog);
        // Serialize directory creation + `cpr.token` installation against
        // `prune_checkpoints_except` (lock order: `checkpoint_dir_gate -> cpr`).
        let _dir_gate = self
            .checkpoint_dir_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let wal_cut = self.begin_auto_cpr_cut(action).ok()?;
        let rest = self.state.load();
        if rest.phase != Phase::Rest || rest.action != Action::None {
            return None;
        }
        let started = rest.start(action);
        if !self.state.compare_exchange(rest, started) {
            return None;
        }
        let token = match explicit_token.filter(|t| !t.is_null()) {
            Some(tok) => tok,
            None => Guid::new(),
        };
        if dirs.create_for(token, need_index, need_log).is_err() {
            dirs.remove_for(token, need_index, need_log);
            self.state.store(rest);
            drop(_dir_gate);
            self.notify_admission_waiters();
            return None;
        }
        let start_tail = self.hlog.tail();
        if action != Action::CheckpointIndex {
            self.cpr_start_tail
                .store(start_tail.max(self.hlog.head.load()));
        }
        self.cpr_log_committed.store(false, Ordering::Release);
        self.epoch.reset_phase_finished();
        {
            let table_size = self
                .external_index_buckets
                .unwrap_or_else(|| self.index.buckets());
            let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
            *run = CprRun {
                token,
                wal_cut,
                index_meta: IndexMetadata {
                    version: rest.version,
                    table_size,
                    num_ht_bytes: 0,
                    num_ofb_bytes: 0,
                    ofb_count: 0,
                    log_begin_address: self.hlog.begin.load(),
                    checkpoint_start_address: start_tail,
                },
                log_meta: LogMetadata {
                    version: rest.version,
                    ..Default::default()
                },
                index_callback,
                log_callback,
                session_log_callback,
                on_rest,
                excluded_driver_guid,
                extra_sessions,
                started: Some(std::time::Instant::now()),
                ..Default::default()
            };
        }
        drop(_dir_gate);
        if action != Action::CheckpointIndex {
            let locks = Box::into_raw(Box::new(CheckpointLocks::new(self.index.buckets())));
            self.checkpoint_locks.store(locks, Ordering::Release);
        }
        #[cfg(feature = "stats")]
        if self.stats.enabled() {
            self.stats.maintenance.record_checkpoint_start();
        }
        trace_info!(
            action = ?action,
            token = %token,
            version = rest.version,
            "checkpoint started"
        );
        self.state.store(started.next());
        Some(token)
    }

    /// Moves the global state from `current`; returns false if another
    /// thread already did. The winner performs the transition's global work.
    pub(super) fn global_move_to_next_state(&self, current: SystemState) -> bool {
        let next = current.next();
        if next.phase == Phase::Rest {
            // Keep `action != Action::None` during teardown so no new checkpoint,
            // GC, Grow, or session creation can race with metadata/lock cleanup.
            let rest_teardown = SystemState {
                action: current.action,
                phase: Phase::Rest,
                version: next.version,
                generation: next.generation,
            };
            if !self.state.compare_exchange(current, rest_teardown) {
                return false;
            }
            trace_debug!(
                from = ?current.phase,
                to = ?next.phase,
                action = ?current.action,
                "cpr phase transition"
            );
            if trace_enabled() {
                let elapsed = self
                    .cpr
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .started
                    .map(|t| t.elapsed())
                    .unwrap_or_default();
                eprintln!("cpr {:?} -> {:?} at {elapsed:?}", current.phase, next.phase);
            }
            match current.action {
                Action::Gc => {
                    let callback = self.take_gc_complete_callback();
                    self.state.store(next);
                    self.notify_admission_waiters();
                    if let Some(callback) = callback {
                        callback();
                    }
                }
                Action::GrowIndex => {
                    let (buckets, callback) = self.grow_retire_and_take_callback();
                    trace_info!(buckets = buckets, "hash index growth completed");
                    self.state.store(next);
                    self.notify_admission_waiters();
                    if let Some(callback) = callback {
                        callback(buckets);
                    }
                }
                Action::CheckpointIndex => {
                    let (token, status, elapsed_us, index_callback, on_rest) = {
                        let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
                        let token = run.token;
                        let elapsed_us = run
                            .started
                            .map(|t| t.elapsed().as_micros().min(u64::MAX as u128) as u64)
                            .unwrap_or(0);
                        let (status, index_callback) =
                            self.finish_index_checkpoint_locked(&mut run);
                        run.log_callback = None;
                        run.session_log_callback = None;
                        let on_rest = run.on_rest.take();
                        (token, status, elapsed_us, index_callback, on_rest)
                    };
                    #[cfg(feature = "stats")]
                    if self.stats.enabled() {
                        self.stats
                            .maintenance
                            .record_checkpoint_finish(status == Status::Ok, elapsed_us);
                    }
                    if status == Status::Ok {
                        trace_info!(
                            token = %token,
                            elapsed_us = elapsed_us,
                            "index checkpoint completed"
                        );
                    } else {
                        trace_warn!(
                            token = %token,
                            status = ?status,
                            elapsed_us = elapsed_us,
                            "index checkpoint failed"
                        );
                    }
                    if status != Status::Ok
                        && let Some(dirs) = self.dirs.as_ref()
                    {
                        let _dir_gate = self
                            .checkpoint_dir_gate
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        dirs.remove_for(token, true, false);
                    }
                    self.state.store(next);
                    self.notify_admission_waiters();
                    if let Some(callback) = index_callback {
                        callback(status);
                    }
                    if let Some(on_rest) = on_rest {
                        on_rest(status);
                    }
                }
                _ => {
                    let (token, status, elapsed_us, on_rest, log_published) = {
                        let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
                        let token = run.token;
                        let elapsed_us = run
                            .started
                            .map(|t| t.elapsed().as_micros().min(u64::MAX as u128) as u64)
                            .unwrap_or(0);
                        let locks = self
                            .checkpoint_locks
                            .swap(std::ptr::null_mut(), Ordering::AcqRel);
                        if !locks.is_null() {
                            let locks = LocksPtr(locks);
                            // SAFETY: no session can still use the table once every
                            // session has moved past this epoch.
                            self.epoch.bump_with_action(move || unsafe { locks.free() });
                        }
                        run.log_callback = None;
                        run.session_log_callback = None;
                        let status = if run.failed {
                            Status::IoError
                        } else {
                            Status::Ok
                        };
                        let on_rest = run.on_rest.take();
                        (token, status, elapsed_us, on_rest, run.log_published)
                    };
                    #[cfg(feature = "stats")]
                    if self.stats.enabled() {
                        self.stats
                            .maintenance
                            .record_checkpoint_finish(status == Status::Ok, elapsed_us);
                    }
                    if status == Status::Ok {
                        trace_info!(
                            action = ?current.action,
                            token = %token,
                            elapsed_us = elapsed_us,
                            "checkpoint completed"
                        );
                    } else {
                        trace_warn!(
                            action = ?current.action,
                            token = %token,
                            status = ?status,
                            elapsed_us = elapsed_us,
                            "checkpoint failed"
                        );
                    }
                    if status != Status::Ok
                        && !log_published
                        && let Some(dirs) = self.dirs.as_ref()
                    {
                        let _dir_gate = self
                            .checkpoint_dir_gate
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        dirs.remove_for(token, current.action == Action::CheckpointFull, true);
                    }
                    self.state.store(next);
                    self.notify_admission_waiters();
                    if let Some(on_rest) = on_rest {
                        on_rest(status);
                    }
                }
            }
            return true;
        }
        // Transitions whose phase-entry work establishes invariants required
        // before any session (or demoted helper) may advance past `next` MUST
        // complete that work before publishing `next` into `self.state`.
        match next.phase {
            Phase::Prepare if current.action == Action::CheckpointFull => {
                let (status, index_callback) = {
                    let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
                    if self.state.load() != current {
                        return false;
                    }
                    trace_debug!(
                        from = ?current.phase,
                        to = ?next.phase,
                        action = ?current.action,
                        "cpr phase transition"
                    );
                    if trace_enabled() {
                        let elapsed = run.started.map(|t| t.elapsed()).unwrap_or_default();
                        eprintln!("cpr {:?} -> {:?} at {elapsed:?}", current.phase, next.phase);
                    }
                    let result = self.finish_index_checkpoint_locked(&mut run);
                    let swapped = self.state.compare_exchange(current, next);
                    debug_assert!(swapped);
                    result
                };
                if let Some(callback) = index_callback {
                    callback(status);
                }
                return true;
            }
            Phase::GcInProgress => {
                let _run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
                if self.state.load() != current {
                    return false;
                }
                trace_debug!(
                    from = ?current.phase,
                    to = ?next.phase,
                    action = ?current.action,
                    "cpr phase transition"
                );
                self.gc_truncate();
                let swapped = self.state.compare_exchange(current, next);
                debug_assert!(swapped);
                return true;
            }
            Phase::GrowInProgress => {
                let run = self.grow.lock().unwrap_or_else(PoisonError::into_inner);
                if self.state.load() != current {
                    return false;
                }
                trace_debug!(
                    from = ?current.phase,
                    to = ?next.phase,
                    action = ?current.action,
                    "cpr phase transition"
                );
                if let Some(growth) = run.growth.as_ref() {
                    self.index.install(growth);
                }
                let swapped = self.state.compare_exchange(current, next);
                debug_assert!(swapped);
                return true;
            }
            Phase::WaitFlush => {
                let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
                if self.state.load() != current {
                    return false;
                }
                trace_debug!(
                    from = ?current.phase,
                    to = ?next.phase,
                    action = ?current.action,
                    "cpr phase transition"
                );
                if trace_enabled() {
                    let elapsed = run.started.map(|t| t.elapsed()).unwrap_or_default();
                    eprintln!("cpr {:?} -> {:?} at {elapsed:?}", current.phase, next.phase);
                }
                let final_address = self.hlog.tail();
                self.hlog.shift_read_only_to(final_address);
                run.log_meta.final_address = final_address;
                // Match C++ FASTER `fold_over_snapshot == true` (`faster.h:3373, 3427`).
                run.log_meta.flushed_address = Address::INVALID;
                let swapped = self.state.compare_exchange(current, next);
                debug_assert!(swapped);
                return true;
            }
            _ => {}
        }

        if !self.state.compare_exchange(current, next) {
            return false;
        }
        let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
        trace_debug!(
            from = ?current.phase,
            to = ?next.phase,
            action = ?current.action,
            "cpr phase transition"
        );
        if trace_enabled() {
            let elapsed = run.started.map(|t| t.elapsed()).unwrap_or_default();
            eprintln!("cpr {:?} -> {:?} at {elapsed:?}", current.phase, next.phase);
        }
        if next.phase == Phase::IndexCheckpoint {
            if self.external_index_buckets.is_some() {
                drop(run);
                self.cpr
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .index_result = Some(Ok(IndexCheckpointSummary {
                    num_ht_bytes: 0,
                    num_ofb_bytes: 0,
                    ofb_count: 0,
                }));
                return true;
            }
            let dir = self.dirs.as_ref().expect("checkpoint dir").index(run.token);
            drop(run);
            // Ensure a panic during index checkpoint initiation/write still
            // populates `index_result` so waiting sessions never spin forever.
            struct IndexCommitGuard<'a, K: Key, V: Value> {
                core: &'a FasterKvCore<K, V>,
                armed: bool,
            }
            impl<K: Key, V: Value> Drop for IndexCommitGuard<'_, K, V> {
                fn drop(&mut self) {
                    if self.armed {
                        let mut run = self.core.cpr.lock().unwrap_or_else(PoisonError::into_inner);
                        if run.index_result.is_none() {
                            #[cfg(all(target_os = "linux", feature = "io_uring", not(miri)))]
                            if run.async_index.is_some() {
                                return;
                            }
                            run.index_result =
                                Some(Err(std::io::Error::other("index checkpoint panicked")));
                        }
                    }
                }
            }
            let mut index_guard = IndexCommitGuard {
                core: self,
                armed: true,
            };
            // This session stays protected, so cache records stay readable.
            let resolve = |entry| self.skip_read_cache(entry);
            let resolve_opt = self.read_cache.is_some().then_some(&resolve as _);
            let ht = dir.join("ht.dat");
            let ofb = dir.join("ofb.dat");
            #[cfg(all(target_os = "linux", feature = "io_uring", not(miri)))]
            if self.hlog.is_direct_device() {
                match self
                    .index
                    .start_async_direct_checkpoint(&ht, &ofb, resolve_opt)
                {
                    Ok(Some(state)) => {
                        self.cpr
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .async_index = Some(state);
                        index_guard.armed = false;
                        return true;
                    }
                    Err(err) => {
                        self.cpr
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .index_result = Some(Err(err));
                        index_guard.armed = false;
                        return true;
                    }
                    Ok(None) => {
                        trace_warn!(
                            "io_uring async index checkpoint unavailable; falling back to synchronous write"
                        );
                    }
                }
            }
            // Write the fuzzy index on this session thread, as FASTER's
            // buffered I/O does, without holding the run lock.
            let result = self.index.write_checkpoint_with_direct(
                &ht,
                &ofb,
                resolve_opt,
                self.hlog.is_direct_device(),
            );
            self.cpr
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .index_result = Some(result);
            index_guard.armed = false;
            return true;
        }
        if next.phase == Phase::PersistenceCallback {
            let dirs = self.dirs.as_ref().expect("checkpoint dir").clone();
            let action = next.action;
            let token = run.token;
            let index_begin = run.index_meta.log_begin_address;
            let log_version = run.log_meta.version;
            let failed = run.failed || self.hlog.flush_failed();
            let log_meta = (!failed).then(|| run.log_meta.clone());
            let extra_sessions = std::mem::take(&mut run.extra_sessions);
            let wal_cut = std::mem::take(&mut run.wal_cut);
            drop(run);
            // Ensure a panic during `sync_device()` / metadata write still
            // marks the checkpoint failed and unblocks waiting sessions.
            struct CommitGuard<'a, K: Key, V: Value> {
                core: &'a FasterKvCore<K, V>,
                armed: bool,
            }
            impl<K: Key, V: Value> Drop for CommitGuard<'_, K, V> {
                fn drop(&mut self) {
                    if self.armed {
                        self.core.fail_checkpoint();
                        self.core.cpr_log_committed.store(true, Ordering::Release);
                    }
                }
            }
            let mut guard = CommitGuard {
                core: self,
                armed: true,
            };
            let prepared = log_meta.and_then(|mut meta| {
                let log_dir = dirs.log(token);
                let prepared = wal_cut.prepare().ok()?;
                (extra_sessions.append_to(&mut meta, |rec| rec.write_file_synced(&log_dir))
                    && self.hlog.sync_device().is_ok()
                    && dirs.sync_parents().is_ok()
                    && !self.has_poisoned_wal()
                    && meta.write(&log_dir).is_ok())
                .then_some(prepared)
            });
            if let Some(prepared) = prepared {
                self.cpr
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .log_published = true;
                if self.external_index_buckets.is_none() {
                    // Serialize against concurrent `prune_checkpoints_except` (`checkpoint_dir_gate`
                    // -> `last_index_checkpoint`; `cpr` lock was already released above) so a paired
                    // `checkpoint_hybrid_log` never releases deferred truncation or advances the WAL
                    // manifest after its paired index checkpoint has been pruned.
                    let _dir_gate = self
                        .checkpoint_dir_gate
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let committed_pair = match action {
                        Action::CheckpointFull => Some((token, index_begin)),
                        Action::CheckpointHybridLog => self
                            .last_index_checkpoint
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .and_then(|idx| {
                                (idx.version == log_version
                                    && dirs.index(idx.token).join("info.dat").exists())
                                .then_some((idx.token, idx.log_begin_address))
                            }),
                        _ => None,
                    };
                    if let Some((idx_tok, new_floor)) = committed_pair {
                        if prepared.commit(idx_tok, token, log_version).is_ok() {
                            self.release_deferred_truncation(new_floor);
                        } else {
                            self.fail_checkpoint();
                        }
                    }
                }
            } else {
                self.fail_checkpoint();
            }
            guard.armed = false;
            self.cpr_log_committed.store(true, Ordering::Release);
            return true;
        }
        true
    }

    fn finish_index_checkpoint_locked(&self, run: &mut CprRun) -> (Status, Option<IndexCallback>) {
        match run.index_result.take() {
            Some(Ok(summary)) => {
                run.index_meta.num_ht_bytes = summary.num_ht_bytes;
                run.index_meta.num_ofb_bytes = summary.num_ofb_bytes;
                run.index_meta.ofb_count = summary.ofb_count;
            }
            _ => run.failed = true,
        }
        if self.has_poisoned_wal() {
            run.failed = true;
        }
        if !run.failed {
            let dirs = self.dirs.as_ref().expect("checkpoint dir");
            let dir = dirs.index(run.token);
            run.failed |= dirs.sync_parents().is_err()
                || self.has_poisoned_wal()
                || run.index_meta.write(&dir).is_err();
        }
        if !run.failed && self.external_index_buckets.is_none() {
            *self
                .last_index_checkpoint
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                Some(super::checkpoint_dirs::IndexCheckpointInfo {
                    token: run.token,
                    version: run.index_meta.version,
                    log_begin_address: run.index_meta.log_begin_address,
                });
        }
        let status = if run.failed {
            Status::IoError
        } else {
            Status::Ok
        };
        (status, run.index_callback.take())
    }

    /// Prunes retired checkpoint directories under `self.dirs`, keeping `keep`
    /// plus any in-flight checkpoint token (protected via `checkpoint_dir_gate`).
    pub(crate) fn prune_checkpoints_except(&self, keep: &[Guid]) -> std::io::Result<usize> {
        let Some(dirs) = self.dirs.as_ref() else {
            return Ok(0);
        };
        let _dir_gate = self
            .checkpoint_dir_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let state = self.state.load();
        let active_token = if matches!(
            state.action,
            Action::CheckpointFull | Action::CheckpointIndex | Action::CheckpointHybridLog
        ) {
            Some(
                self.cpr
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .token,
            )
        } else {
            None
        };
        let removed = if let Some(token) = active_token {
            let mut effective = Vec::with_capacity(keep.len() + 1);
            effective.extend_from_slice(keep);
            effective.push(token);
            dirs.prune_except(&effective)?
        } else {
            dirs.prune_except(keep)?
        };
        if self.external_index_buckets.is_none() {
            let (pair, last_idx) = dirs.scan_committed_checkpoints();
            *self
                .last_index_checkpoint
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = last_idx;
            if active_token.is_none() {
                self.release_deferred_truncation(
                    pair.map_or(Address::MAX, |p| p.log_begin_address),
                );
            }
        }
        Ok(removed)
    }

    pub(super) fn log_checkpoint_committed(&self) -> bool {
        self.cpr_log_committed.load(Ordering::Acquire)
    }

    pub(super) fn index_checkpoint_complete(&self) -> bool {
        #[allow(unused_mut)]
        let mut run = match self.cpr.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(err)) => err.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        if run.index_result.is_some() {
            return true;
        }
        #[cfg(all(target_os = "linux", feature = "io_uring", not(miri)))]
        if let Some(mut async_ckpt) = run.async_index.take() {
            let resolve = |entry| self.skip_read_cache(entry);
            let resolve_opt = self.read_cache.is_some().then_some(&resolve as _);
            match async_ckpt.poll_step(self.index.table(), resolve_opt) {
                Ok(Some(summary)) => {
                    run.index_result = Some(Ok(summary));
                    return true;
                }
                Ok(None) => {
                    run.async_index = Some(async_ckpt);
                    return false;
                }
                Err(err) => {
                    drop(async_ckpt);
                    run.index_result = Some(Err(err));
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn register_session(&self, guid: Guid) {
        let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
        if run.excluded_driver_guid == Some(guid) {
            return;
        }
        run.log_meta.sessions.push(guid);
    }

    /// Whether WAIT_FLUSH may finish: the log is durable up to the final
    /// address, or a flush failed and the checkpoint reports an I/O error.
    pub(super) fn log_flushed(&self) -> bool {
        let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
        if self.hlog.flushed_until() >= run.log_meta.final_address {
            return true;
        }
        if self.hlog.flush_failed() {
            run.failed = true;
            return true;
        }
        false
    }

    pub(super) fn fail_checkpoint(&self) {
        self.cpr
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .failed = true;
    }

    pub(super) fn persist_session(&self, record: SessionRecord) {
        let dir = {
            let run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
            if run.failed || run.excluded_driver_guid == Some(record.guid) {
                return;
            }
            self.dirs.as_ref().expect("checkpoint dir").log(run.token)
        };
        if record.write(&dir).is_err() {
            self.fail_checkpoint();
        }
    }

    pub(super) fn persistence_callback(&self, guid: Guid, serial: u64) {
        let (callback, session_callback, status) = {
            let run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
            let status = if run.failed {
                Status::IoError
            } else {
                Status::Ok
            };
            (
                run.log_callback.clone(),
                run.session_log_callback.clone(),
                status,
            )
        };
        if let Some(callback) = callback {
            callback(status, serial);
        }
        if let Some(callback) = session_callback {
            callback(guid, status, serial);
        }
    }

    /// Advances any active state-machine barrier unblocked after a dropping or
    /// unwinding session demotes its epoch slot out of the session set.
    ///
    /// `helper_slot` must already be demoted (`session == false`) and unprotected.
    /// When zero active sessions remain, drives the in-flight action all the way
    /// to `Phase::Rest` (catching any user callback panic to avoid `SIGABRT`
    /// while unwinding) so callers such as F2's checkpoint worker never hang.
    #[cold]
    #[inline(never)]
    pub(super) fn advance_abandoned_barriers(&self, helper_slot: &crate::common::epoch::SlotId) {
        let mut spins = 0u32;
        loop {
            let current = self.state.load();
            if current.phase == Phase::Rest {
                return;
            }
            let phase_id = current.phase as u8;
            if !self.epoch.all_sessions_finished(phase_id) {
                return;
            }
            let move_next = || {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _guard = self.epoch.scoped_protection(helper_slot);
                    self.global_move_to_next_state(current);
                }));
            };
            match current.phase {
                Phase::IndexCheckpoint => {
                    let ready = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _guard = self.epoch.scoped_protection(helper_slot);
                        self.index_checkpoint_complete()
                    }))
                    .unwrap_or_else(|_| {
                        let mut run = self.cpr.lock().unwrap_or_else(PoisonError::into_inner);
                        if self.state.load() == current {
                            run.index_result =
                                Some(Err(std::io::Error::other("index checkpoint poll panicked")));
                            true
                        } else {
                            false
                        }
                    });
                    if ready {
                        move_next();
                        spins = 0;
                        continue;
                    }
                }
                Phase::WaitFlush => {
                    if self.log_flushed() {
                        move_next();
                        spins = 0;
                        continue;
                    }
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        self.hlog.try_complete_device();
                    }));
                }
                Phase::PersistenceCallback => {
                    if self.log_checkpoint_committed() {
                        move_next();
                        spins = 0;
                        continue;
                    }
                }
                Phase::GcInProgress => {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _guard = self.epoch.scoped_protection(helper_slot);
                        self.gc_collect_all_for(Some(current));
                    }));
                    move_next();
                    spins = 0;
                    continue;
                }
                Phase::GrowInProgress => {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _guard = self.epoch.scoped_protection(helper_slot);
                        self.grow_split_all_for(Some(current));
                    }));
                    move_next();
                    spins = 0;
                    continue;
                }
                Phase::PrepIndexCheckpoint
                | Phase::Prepare
                | Phase::InProgress
                | Phase::WaitPending
                | Phase::GcIoPending
                | Phase::GrowPrepare => {
                    move_next();
                    spins = 0;
                    continue;
                }
                Phase::Rest => return,
            }
            if self.epoch.num_active_sessions() != 0 {
                return;
            }
            // Zero active sessions remain; bump epoch while unprotected so
            // deferred actions (such as flush shift triggers) can complete.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.epoch.bump_current_epoch();
            }));
            if spins < 32 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Advances any in-flight state-machine barrier when zero user sessions are
    /// active, using a temporary helper epoch slot. Prevents TOCTOU deadlocks
    /// when all user sessions release their slots right before a concurrent
    /// checkpoint begins.
    #[cold]
    #[inline(never)]
    pub(crate) fn advance_abandoned_if_empty(&self) {
        if self.state.load().phase != Phase::Rest
            && self.epoch.num_active_sessions() == 0
            && let Some(helper) = self.epoch.reserve_helper()
        {
            self.advance_abandoned_barriers(&helper);
            self.epoch.release(helper);
        }
    }

    #[inline]
    pub(crate) fn locks(&self) -> Option<&CheckpointLocks> {
        // SAFETY: the table is freed only by an epoch action after every
        // session has left the checkpoint; callers are epoch-protected.
        unsafe { self.checkpoint_locks.load(Ordering::Acquire).as_ref() }
    }
}

impl<K: Key, V: Value> Drop for FasterKvCore<K, V> {
    fn drop(&mut self) {
        while self.has_background_reads() {
            if !self.hlog.try_complete_device() {
                std::thread::yield_now();
            }
        }
        // No sessions remain (they borrow the store); run deferred actions
        // such as freeing the lock table while the log is still alive.
        self.epoch.drain_all();
        let locks = *self.checkpoint_locks.get_mut();
        if !locks.is_null() {
            // SAFETY: no sessions remain; the table is uniquely owned here.
            unsafe { LocksPtr(locks).free() };
        }
    }
}
