//! Quiescent and concurrent non-blocking checkpoints of the hot log, cold data log, and cold index.

pub(crate) mod floors;
pub(crate) mod session_history;
pub(crate) mod state;

pub use session_history::DEFAULT_MAX_COMPLETED_SESSIONS;
pub use state::{DEFAULT_LAZY_COMPACTION_WAIT, F2CheckpointPhase};

use super::config::F2Config;
use super::{F2Kv, F2KvCore};
use crate::codec::{
    F2Catalog as Catalog, F2Component as Component, F2Generation as Generation, IndexMetadata,
    LogMetadata,
};
use crate::common::epoch::MAX_SLOTS;
use crate::device::{Device, segment_cache};
use crate::log::HybridLog;
use crate::store::auto_compact::AutoCompaction;
use crate::store::checkpoint_dirs::CheckpointDirs;
use crate::store::compact::CompactionResult;
use crate::store::cpr::{ExtraSessions, LogCallback, SessionLogCallback};
use crate::store::{FasterKv, Status, StoreConfig};
use crate::tier::cold_store::{ColdStore, ColdStoreConfig};
use crate::types::address::Address;
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use floors::{FloorState, RetainedFloor};
use session_history::{SessionHistory, SessionSnapshot};
use state::{F2CheckpointState, StoreCheckpointStatus};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

pub(super) struct Persistence {
    catalog_root: Option<PathBuf>,
    #[cfg(test)]
    sync_catalog_dir: fn(&Path) -> io::Result<()>,
    in_mem_catalog: Mutex<Option<Catalog>>,
    pub(super) sessions: Mutex<SessionHistory>,
    floors: RwLock<FloorState>,
    recovering: bool,
}

impl Persistence {
    fn new(catalog_root: Option<PathBuf>, max_completed: usize) -> Self {
        Self {
            catalog_root,
            #[cfg(test)]
            sync_catalog_dir: segment_cache::sync_dir,
            in_mem_catalog: Mutex::new(None),
            sessions: Mutex::new(SessionHistory::with_max_completed(max_completed)),
            floors: RwLock::default(),
            recovering: false,
        }
    }

    #[cfg(test)]
    pub(super) fn catalog(&self) -> PathBuf {
        self.catalog_root
            .as_deref()
            .expect("catalog root")
            .join("f2-checkpoints")
    }

    pub(super) fn catalog_opt(&self) -> Option<PathBuf> {
        self.catalog_root
            .as_ref()
            .map(|root| root.join("f2-checkpoints"))
    }

    fn read_catalog(&self) -> Result<Option<Catalog>, Status> {
        match self.catalog_opt() {
            Some(path) => Catalog::read(&path),
            None => Ok(self
                .in_mem_catalog
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()),
        }
    }

    fn replace_catalog(&self, catalog: &Catalog) -> Result<(), Status> {
        if let Some(path) = self.catalog_opt() {
            catalog.replace(&path).map_err(|_| Status::IoError)?;
        } else {
            *self
                .in_mem_catalog
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(catalog.clone());
        }
        Ok(())
    }

    fn sync_catalog(&self) -> Result<(), Status> {
        if let Some(root) = &self.catalog_root {
            #[cfg(test)]
            let sync_dir = self.sync_catalog_dir;
            #[cfg(not(test))]
            let sync_dir = segment_cache::sync_dir;
            sync_dir(root).map_err(|_| Status::IoError)?;
        }
        Ok(())
    }

    fn publish_checkpoint(
        &self,
        catalog: &Catalog,
        mut rollback: CheckpointRollback<'_>,
    ) -> Result<(), Status> {
        self.replace_catalog(catalog)?;
        rollback.published = true;

        // After rename, either catalog may survive a crash until the directory is synced.
        let sync = self.sync_catalog();
        let mut floors = self.floors.write().unwrap_or_else(PoisonError::into_inner);
        let mut retained = RetainedFloor::from_catalog(catalog);
        if sync.is_err()
            && let Some(old) = floors.retained
        {
            retained = retained.min(old);
        }
        floors.retained = Some(retained);
        floors.in_flight = [Address::MAX; 3];
        sync
    }
}

impl<K: Key, V: Value> F2Kv<K, V> {
    /// Opens F2 storage. When `config.hot_dir` is empty, the hot tier runs
    /// memory-only (`NullDevice`, `ready = true` unconditionally, joint
    /// checkpoint/recovery disabled). Otherwise an existing published generation
    /// must be recovered before this instance accepts sessions.
    ///
    /// When `hot_compaction` or `cold_compaction` is configured, background
    /// compaction starts automatically once the store is ready (immediately on
    /// fresh/memory-hot stores, or after `recover()` succeeds) and stops cleanly
    /// on `Drop`.
    pub fn open(config: F2Config) -> io::Result<Self> {
        let store = Self::open_without_bg(config)?;
        if store.inner.ready
            && (store.inner.hot_compaction.is_some() || store.inner.cold_compaction.is_some())
        {
            store.start_background_compaction();
        }
        Ok(store)
    }

    fn open_without_bg(config: F2Config) -> io::Result<Self> {
        config.validate()?;
        let dirs = open_directories(&config, false)?;
        Self::open_without_bg_resolved(config, dirs)
    }

    fn open_without_bg_resolved(config: F2Config, dirs: ResolvedF2Dirs) -> io::Result<Self> {
        let effective_max_sessions = if config.max_sessions == 0 {
            MAX_SLOTS
        } else {
            config.max_sessions
        };
        let effective_max_completed = if config.max_completed_sessions == 0 {
            DEFAULT_MAX_COMPLETED_SESSIONS.max(effective_max_sessions)
        } else {
            config.max_completed_sessions
        };
        let ResolvedF2Dirs {
            catalog_root,
            hot_dir: hot_path,
            cold_dir: cold,
        } = dirs;
        let hot_memory_only = hot_path.is_none();
        let (persistence, ready, hot) = match hot_path {
            Some(hot_dir) => {
                let persistence = Persistence::new(catalog_root, effective_max_completed);
                cleanup_aborted_initial_checkpoints(
                    persistence.catalog_opt().as_deref(),
                    &hot_dir,
                    &cold,
                )?;
                let ready =
                    !has_existing_f2_checkpoint(persistence.catalog_opt().as_deref(), &hot_dir)?;
                let hot = FasterKv::open(StoreConfig {
                    filepath: Some(hot_dir.clone()),
                    checkpoint_dir: Some(hot_dir),
                    index_buckets: config.hot_index_buckets,
                    device: config.layer_device_options(config.hot_pre_allocate),
                    max_sessions: effective_max_sessions,
                    log: config.hot_log,
                    read_cache: config.hot_read_cache,
                    ..StoreConfig::default()
                })?;
                (Some(persistence), ready, hot)
            }
            None => {
                let hot = FasterKv::open(StoreConfig {
                    filepath: None,
                    checkpoint_dir: None,
                    index_buckets: config.hot_index_buckets,
                    device: config.layer_device_options(config.hot_pre_allocate),
                    max_sessions: effective_max_sessions,
                    log: config.hot_log,
                    read_cache: config.hot_read_cache,
                    ..StoreConfig::default()
                })?;
                // Memory-only hot tier cannot recover a fold-over hot log, so it
                // starts ready unconditionally even if `root` contains a prior catalog.
                (None, true, hot)
            }
        };
        let cold = ColdStore::open(
            &cold,
            ColdStoreConfig {
                index_buckets: config.cold_index_buckets,
                index_log: config.cold_index_log,
                index_device: config.layer_device_options(config.cold_index_pre_allocate),
                data_log: config.cold_log,
                data_device: config.layer_device_options(config.cold_pre_allocate),
                max_sessions: effective_max_sessions,
            },
        )?;
        Ok(Self::finish_open_with_bg(
            hot,
            cold,
            persistence,
            ready,
            hot_memory_only,
            &config,
            false,
        ))
    }

    /// Crate-internal test and fault-injection seam allowing custom [`Device`]
    /// implementations for the hot, cold-index, and cold-data logs without
    /// exposing custom devices on the public API.
    ///
    /// When `config.root` is empty (`""`), runs purely in memory without
    /// creating any filesystem directories (`persistence = None`, `ready = true`).
    /// When `config.root` is non-empty, creates checkpoint directories beneath
    /// `config.root` while backing all three logs with the injected devices.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn open_with_devices(
        config: F2Config,
        hot_device: Arc<dyn Device>,
        cold_index_device: Arc<dyn Device>,
        cold_data_device: Arc<dyn Device>,
    ) -> io::Result<Self> {
        config.validate()?;
        let effective_max_sessions = if config.max_sessions == 0 {
            MAX_SLOTS
        } else {
            config.max_sessions
        };
        let effective_max_completed = if config.max_completed_sessions == 0 {
            DEFAULT_MAX_COMPLETED_SESSIONS.max(effective_max_sessions)
        } else {
            config.max_completed_sessions
        };
        let (persistence, ready, hot_memory_only, hot_ckpt, cold_root) =
            if config.root.as_os_str().is_empty() {
                (None, true, true, None, None)
            } else {
                let ResolvedF2Dirs {
                    catalog_root,
                    hot_dir: hot_path,
                    cold_dir: cold,
                } = open_directories(&config, false)?;
                match hot_path {
                    Some(hot_dir) => {
                        let persistence = Persistence::new(catalog_root, effective_max_completed);
                        cleanup_aborted_initial_checkpoints(
                            persistence.catalog_opt().as_deref(),
                            &hot_dir,
                            &cold,
                        )?;
                        let ready = !has_existing_f2_checkpoint(
                            persistence.catalog_opt().as_deref(),
                            &hot_dir,
                        )?;
                        (Some(persistence), ready, false, Some(hot_dir), Some(cold))
                    }
                    None => (None, true, true, None, Some(cold)),
                }
            };
        let hot = FasterKv::with_device(
            StoreConfig {
                filepath: None,
                checkpoint_dir: hot_ckpt,
                index_buckets: config.hot_index_buckets,
                device: config.layer_device_options(config.hot_pre_allocate),
                max_sessions: effective_max_sessions,
                log: config.hot_log,
                read_cache: config.hot_read_cache,
                ..StoreConfig::default()
            },
            hot_device,
        );
        let cold = ColdStore::with_devices(
            ColdStoreConfig {
                index_buckets: config.cold_index_buckets,
                index_log: config.cold_index_log,
                index_device: config.layer_device_options(config.cold_index_pre_allocate),
                data_log: config.cold_log,
                data_device: config.layer_device_options(config.cold_pre_allocate),
                max_sessions: effective_max_sessions,
            },
            cold_root,
            cold_index_device,
            cold_data_device,
        )?;
        Ok(Self::finish_open(
            hot,
            cold,
            persistence,
            ready,
            hot_memory_only,
            &config,
        ))
    }

    fn finish_open(
        hot: FasterKv<K, V>,
        cold: ColdStore<K, V>,
        persistence: Option<Persistence>,
        ready: bool,
        hot_memory_only: bool,
        config: &F2Config,
    ) -> Self {
        Self::finish_open_with_bg(hot, cold, persistence, ready, hot_memory_only, config, true)
    }

    fn finish_open_with_bg(
        hot: FasterKv<K, V>,
        cold: ColdStore<K, V>,
        persistence: Option<Persistence>,
        ready: bool,
        hot_memory_only: bool,
        config: &F2Config,
        start_bg: bool,
    ) -> Self {
        let mut store = Self::new(hot, cold);
        {
            let core = store.core_mut();
            core.ready = ready;
            core.persistent = persistence;
            core.hot_compaction = config.hot_compaction;
            core.cold_compaction = config.cold_compaction;
            core.hot_memory_only = hot_memory_only;
            if let Some(c) = config.hot_compaction {
                core.hot_budget.store(c.log_size_budget, Ordering::Relaxed);
            }
            if let Some(c) = config.cold_compaction {
                core.cold_budget.store(c.log_size_budget, Ordering::Relaxed);
            }
        }
        if start_bg
            && ready
            && (config.hot_compaction.is_some() || config.cold_compaction.is_some())
        {
            store.start_background_compaction();
        }
        store
    }

    /// Starts a caller-owned background compaction handle using the configured
    /// F2 compaction policies. Stops any store-owned background worker first so
    /// there are never duplicate compaction threads.
    ///
    /// Must not be called while holding an active un-refreshed session on the
    /// current thread if a store-owned background compaction worker is active.
    pub fn spawn_configured_compaction(self: &Arc<Self>) -> Option<AutoCompaction> {
        let hot = self.inner.hot_compaction;
        let cold = self.inner.cold_compaction;
        if hot.is_none() && cold.is_none() {
            return None;
        }
        self.stop_background_compaction();
        Some(self.spawn_auto_compaction(hot, cold))
    }

    /// Starts a non-blocking concurrent two-phase F2 joint checkpoint while
    /// active `F2Session`s and background `AutoCompaction` continue operating.
    ///
    /// When `lazy` is `true`, waits up to [`DEFAULT_LAZY_COMPACTION_WAIT`]
    /// between the hot and cold checkpoints so an in-progress or pending
    /// compaction can finish first.
    ///
    /// Active sessions must continue calling `refresh()` or `complete_pending()`
    /// so the hot and cold CPR phases advance and `callback` is delivered on
    /// each participating session thread.
    pub fn checkpoint_async(
        &self,
        lazy: bool,
        callback: Option<LogCallback>,
    ) -> Result<Guid, Status> {
        let wait = if lazy {
            DEFAULT_LAZY_COMPACTION_WAIT
        } else {
            Duration::ZERO
        };
        self.checkpoint_async_with_wait(wait, callback)
    }

    /// Starts a non-blocking concurrent F2 joint checkpoint with an explicit
    /// lazy compaction wait window (`Duration::ZERO` for immediate cold checkpoint).
    pub fn checkpoint_async_with_wait(
        &self,
        lazy_wait: Duration,
        callback: Option<LogCallback>,
    ) -> Result<Guid, Status> {
        if self.inner.persistent.is_none() {
            return Err(Status::InvalidArgument);
        }
        if !self.inner.ready || self.inner.checkpoint.phase() != F2CheckpointPhase::Rest {
            return Err(Status::Aborted);
        }
        let mut worker_guard = self
            .checkpoint_worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (joint_token, session_snapshot) = {
            let _gate = self
                .inner
                .session_gate
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let p = self
                .inner
                .persistent
                .as_ref()
                .ok_or(Status::InvalidArgument)?;
            if self.inner.hot.has_poisoned_wal() {
                return Err(Status::IoError);
            }
            if !self.inner.ready || self.inner.checkpoint.phase() != F2CheckpointPhase::Rest {
                return Err(Status::Aborted);
            }
            let session_snapshot = p
                .sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .snapshot_for_checkpoint();
            let joint_token = Guid::new();
            {
                let mut rt = self
                    .inner
                    .checkpoint
                    .runtime
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                rt.joint_token = joint_token;
                rt.callback = callback;
                rt.hot_driver_guid = None;
                rt.hot_checkpoint_ceiling = None;
                rt.cold_status = StoreCheckpointStatus::Idle;
                rt.joint_result = Status::Ok;
                rt.pending_callbacks.clear();
                rt.abandoned_guids.clear();
                rt.callbacks_remaining = 0;
                rt.started_at = Some(Instant::now());
            }
            #[cfg(feature = "stats")]
            if self.inner.hot.stats_collection_enabled() {
                self.inner.maintenance_stats.record_checkpoint_start();
            }
            crate::common::observe::trace_info!(
                token = %joint_token,
                "f2 concurrent checkpoint started"
            );
            {
                let mut lazy = self
                    .inner
                    .checkpoint
                    .lazy_lock
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                lazy.compaction_completed = false;
                lazy.skip_wait = false;
                lazy.abort_wait = false;
            }
            self.inner.checkpoint.phase.store(
                F2CheckpointPhase::HotStoreCheckpoint as u8,
                Ordering::Release,
            );
            (joint_token, session_snapshot)
        };

        // Join any already-finished worker handle from a prior concurrent checkpoint
        // while holding `worker_guard` (with `session_gate` already released) so no
        // concurrent caller can race on or detach a live `JoinHandle`.
        if let Some(prev) = worker_guard.take() {
            let _ = prev.join();
        }

        let core = self.inner.clone();
        match std::thread::Builder::new()
            .name("raster-f2-ckpt".into())
            .spawn(move || {
                core.run_concurrent_checkpoint(joint_token, session_snapshot, lazy_wait);
            }) {
            Ok(handle) => {
                *worker_guard = Some(handle);
                Ok(joint_token)
            }
            Err(_) => {
                if let Some(p) = self.inner.persistent.as_ref() {
                    self.inner.clear_in_flight_floors(p);
                }
                self.inner.finish_run(Status::IoError, None);
                Err(Status::IoError)
            }
        }
    }

    /// Current global phase of the F2 joint checkpoint / recovery state machine.
    pub fn checkpoint_phase(&self) -> F2CheckpointPhase {
        self.inner.checkpoint.phase()
    }

    /// Blocks until any in-progress concurrent F2 checkpoint returns to
    /// [`F2CheckpointPhase::Rest`] and returns its terminal status (or `Ok(())`
    /// if already at `Rest` with no error).
    ///
    /// **Must NOT be called on a thread holding an active [`super::F2Session`]**:
    /// active sessions must drive CPR phases via `F2Session::refresh()` /
    /// `F2Session::complete_pending()` instead.
    pub fn wait_for_checkpoint(&self) -> Result<(), Status> {
        let mut rt = self
            .inner
            .checkpoint
            .runtime
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while self.inner.checkpoint.phase() != F2CheckpointPhase::Rest {
            rt = self
                .inner
                .checkpoint
                .done_cv
                .wait(rt)
                .unwrap_or_else(PoisonError::into_inner);
        }
        match rt.last_result {
            Status::Ok => Ok(()),
            status => Err(status),
        }
    }

    /// Persists all three logs at a drained boundary. The exclusive borrow
    /// excludes active user sessions and pauses store-owned background compaction.
    pub fn checkpoint(&mut self) -> Result<Guid, Status> {
        let was_running = self.stop_background_compaction();
        let result = self.core_mut().checkpoint_inner();
        if was_running {
            self.start_background_compaction();
        }
        result
    }

    /// Migrates the hot prefix and reports the joint checkpoint separately.
    /// Pauses store-owned background compaction for the entire operation so no
    /// background migration races with the explicit compaction or checkpoint.
    pub fn compact_hot_with_checkpoint(
        &mut self,
        until: Address,
        threads: usize,
    ) -> Result<CompactionResult, Status> {
        let was_running = self.stop_background_compaction();
        let result = (|| {
            let mut result = self.compact_hot(until, threads)?;
            result.checkpoint = Some(self.core_mut().checkpoint_inner());
            Ok(result)
        })();
        if was_running {
            self.start_background_compaction();
        }
        result
    }

    /// Compacts the cold prefix and reports the joint checkpoint separately.
    /// Pauses store-owned background compaction for the entire operation so no
    /// background compaction races with the explicit compaction or checkpoint.
    pub fn compact_cold_with_checkpoint(
        &mut self,
        until: Address,
        threads: usize,
    ) -> Result<CompactionResult, Status> {
        let was_running = self.stop_background_compaction();
        let result = (|| {
            let mut result = self.compact_cold(until, threads)?;
            result.checkpoint = Some(self.core_mut().checkpoint_inner());
            Ok(result)
        })();
        if was_running {
            self.start_background_compaction();
        }
        result
    }

    /// Returns the currently published checkpoint token (discovering shared
    /// C++ FASTER checkpoint tokens across `hot`, `cold`, and `cold/cold-index`
    /// even when no `f2-checkpoints` catalog exists or when C++ wrote a newer
    /// checkpoint directly).
    pub fn latest_checkpoint(&self) -> Result<Guid, Status> {
        let p = self
            .inner
            .persistent
            .as_ref()
            .ok_or(Status::InvalidArgument)?;
        let hot_dirs = self
            .inner
            .hot
            .checkpoint_dirs()
            .ok_or(Status::InvalidArgument)?;
        let cold_dirs = self
            .inner
            .cold
            .data_store()
            .checkpoint_dirs()
            .ok_or(Status::InvalidArgument)?;
        let index_dirs = self.inner.cold.cold_index().checkpoint_dirs();
        let mut disk_tokens = hot_checkpoint_tokens(&hot_dirs.root).map_err(|_| Status::IoError)?;
        if self.checkpoint_phase() != F2CheckpointPhase::Rest {
            let pending = self
                .inner
                .checkpoint
                .runtime
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joint_token;
            disk_tokens.retain(|&token| token != pending);
        }
        let catalog = p.read_catalog()?;

        // Rank checkpoints by monotonic fold-over HLog progress BEFORE `version`
        // because upstream C++ `FasterKv::Recover` (`cc/src/core/faster.h:3483-3485`)
        // calls `checkpoint_.RecoverDone()` (`log_metadata.version = UINT32_MAX`)
        // prior to `version + 1`, resetting C++ post-recovery checkpoint versions to 0.
        let rank = |hot: Component, cold: Component| {
            (hot.end, hot.begin, cold.end, cold.begin, hot.version)
        };
        let current = catalog.as_ref().map(|catalog| {
            let current = &catalog.current;
            (current.token, rank(current.hot, current.cold))
        });
        if disk_tokens.is_empty() {
            return current.map(|(token, _)| token).ok_or(Status::NotFound);
        }
        let read_candidate = |tok: Guid| -> Result<_, Status> {
            let (hot, _, hot_log) = read_component_metadata(hot_dirs, self.inner.hot.hlog(), tok)?;
            let (cold, _, cold_log) =
                read_component_metadata(cold_dirs, self.inner.cold.data_store().hlog(), tok)?;
            let paired_idx = self.inner.cold.paired_index_token(tok)?;
            let (_, _, index_log) = read_component_metadata(
                index_dirs,
                self.inner.cold.cold_index().log(),
                paired_idx,
            )?;
            let logs = [
                (hot_dirs, tok, hot_log),
                (cold_dirs, tok, cold_log),
                (index_dirs, paired_idx, index_log),
            ];
            Ok((rank(hot, cold), tok, logs))
        };
        let mut candidates = Vec::new();
        for tok in disk_tokens {
            if catalog.as_ref().is_some_and(|cat| {
                cat.current.token == tok
                    || cat.previous.as_ref().is_some_and(|prev| prev.token == tok)
            }) {
                continue;
            }
            let candidate = match read_candidate(tok) {
                Ok(candidate) => candidate,
                Err(Status::Corruption | Status::NotFound) => continue,
                Err(err) => return Err(err),
            };
            if current.is_none_or(|(_, rank)| candidate.0 > rank) {
                candidates.push(candidate);
            }
        }
        candidates.sort_by_key(|(rank, ..)| std::cmp::Reverse(*rank));
        'candidate: for (_, token, logs) in candidates {
            for (dirs, layer_token, log) in logs {
                for session in log.session_serials(&dirs.log(layer_token)) {
                    match session.map_err(read_error) {
                        Ok(_) => {}
                        Err(Status::Corruption) => continue 'candidate,
                        Err(err) => return Err(err),
                    }
                }
            }
            return Ok(token);
        }
        current.map(|(token, _)| token).ok_or(Status::Corruption)
    }

    /// Restores the selected retained generation into a fresh instance.
    /// Resuming an older generation makes it current before allowing writes.
    pub fn recover(&mut self, token: Guid) -> Result<Vec<Guid>, Status> {
        let was_running = self.stop_background_compaction();
        let result = self.core_mut().recover_inner(token);
        if (result.is_ok() || (was_running && self.inner.ready))
            && (self.inner.hot_compaction.is_some() || self.inner.cold_compaction.is_some())
        {
            self.start_background_compaction();
        }
        result
    }
}

impl<K: Key + crate::types::WalCodec, V: Value + crate::types::WalCodec> F2Kv<K, V> {
    /// Opens a two-tier `F2Kv` store with the sidecar Group-Commit WAL enabled,
    /// automatically discovering and recovering the latest joint checkpoint (if
    /// any) and replaying all post-checkpoint committed WAL records into the hot
    /// tier so zero acknowledged writes are lost across crashes or power loss (`RPO = 0`).
    ///
    /// Custom `Key` and `Value` types used without WAL do **not** need to
    /// implement [`crate::types::WalCodec`].
    pub fn open_with_wal(
        config: F2Config,
        wal_config: crate::wal::WalConfig,
    ) -> io::Result<(Self, crate::wal::WalRecoverySummary)> {
        use crate::store::wal_hook::{
            check_wal_replay_delete, check_wal_replay_upsert, decode_wal_replay_delete,
            decode_wal_replay_upsert, map_status, status_to_io_error,
        };
        use crate::wal::{WalCheckpointRef, WalEngine, WalOpKind, WalRecoverySummary};

        config.validate()?;
        wal_config.validate()?;
        let wal_dir = if let Some(dir) = &wal_config.dir {
            dir.clone()
        } else if !config.root.as_os_str().is_empty() {
            config.root.join("wal")
        } else if !config.hot_dir.as_os_str().is_empty() {
            config.hot_dir.join("wal")
        } else {
            config.cold_dir.join("wal")
        };

        // Durably create and sync all F2 storage directories (`root`, `cold`,
        // `cold-index`, `hot`, and every missing ancestor up to their existing
        // filesystem parents) BEFORE opening any `FileDevice` (which runs plain
        // `fs::create_dir_all`) or `WalEngine::open`, so joint checkpoints and
        // WAL pruning cannot lose newly created ancestor directory entries on
        // power loss even when `WalConfig::dir` lives outside `F2Config::root`.
        let dirs = open_directories(&config, true)?;
        let mut wal_state = WalEngine::open(wal_dir, &wal_config)?;
        let durable_at_open = wal_state.engine.durable_lsn();
        let mut store = Self::open_without_bg_resolved(config, dirs)?;

        let (recovered_tok, committed_hot_ver, skip_lsn, adopt_manifest_ckpt) =
            if store.inner.hot_memory_only {
                if wal_state.manifest_checkpoint.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "F2Kv memory-hot mode cannot open a WAL manifest referencing a checkpoint",
                    ));
                }
                (None, None, 0, None)
            } else {
                match store.latest_checkpoint() {
                    Ok(tok) => {
                        map_status(
                            store.core_mut().recover_inner(tok),
                            "F2Kv checkpoint recovery failed",
                        )?;
                        let hot_ver = store.inner.hot.system_state().version.wrapping_sub(1);
                        // Preserve `manifest_checkpoint.cut_lsn` when a newer Rust joint
                        // checkpoint superseded `manifest_checkpoint` (`hot_ver > m.committed_version`),
                        // or skip up to `durable_at_open` when an external C++ FASTER
                        // `Recover` reset CPR `version` backwards (`hot_ver <= m.committed_version`)
                        // and published a newer joint checkpoint `tok != m.log_token`, so stale
                        // pre-C++ `Phase::Prepare` frames (`lsn > m.cut_lsn`) never overwrite C++.
                        let (cut_lsn, adopt) = match wal_state.manifest_checkpoint {
                            Some(m) if tok == m.log_token => (m.cut_lsn, None),
                            Some(m) if (hot_ver.wrapping_sub(m.committed_version) as i32) <= 0 => {
                                let ckpt = WalCheckpointRef {
                                    index_token: tok,
                                    log_token: tok,
                                    committed_version: hot_ver,
                                    cut_lsn: durable_at_open,
                                };
                                (durable_at_open, Some(ckpt))
                            }
                            Some(m) => {
                                let ckpt = WalCheckpointRef {
                                    index_token: tok,
                                    log_token: tok,
                                    committed_version: hot_ver,
                                    cut_lsn: m.cut_lsn,
                                };
                                (m.cut_lsn, Some(ckpt))
                            }
                            None => {
                                let ckpt = WalCheckpointRef {
                                    index_token: tok,
                                    log_token: tok,
                                    committed_version: hot_ver,
                                    cut_lsn: 0,
                                };
                                (0, Some(ckpt))
                            }
                        };
                        (Some(tok), Some(hot_ver), cut_lsn, adopt)
                    }
                    Err(Status::NotFound) => {
                        if wal_state.manifest_checkpoint.is_some() {
                            return Err(status_to_io_error(
                                Status::NotFound,
                                "F2Kv manifest checkpoint is missing on disk",
                            ));
                        }
                        (None, None, 0, None)
                    }
                    Err(status) => {
                        return Err(status_to_io_error(
                            status,
                            "F2Kv latest checkpoint discovery failed",
                        ));
                    }
                }
            };

        let replay_outcome = {
            let hot_mem_only = store.inner.hot_memory_only;
            let hot_compact_span = store.inner.hot.hlog().frames().saturating_sub(3).max(1);
            let mut session = Some(store.start_session());
            let outcome = wal_state.replay(committed_hot_ver, skip_lsn, &mut |rec| {
                // When the hot tier is backed by `NullDevice` (`hot_dir` empty),
                // migrate full hot pages to the persistent cold store before
                // `HybridLog::head` can evict live replayed records into `NullDevice`.
                if hot_mem_only {
                    let hot = &store.inner.hot;
                    let begin_page = hot.begin_address().page();
                    let tail_page = hot.tail_address().page();
                    if tail_page.saturating_sub(begin_page) >= hot_compact_span {
                        session.take();
                        let cutoff = crate::types::address::Address::new(tail_page, 0);
                        hot.shift_read_only_to(cutoff);
                        map_status(hot.wait_for_flushes(), "F2 hot WAL replay flush failed")?;
                        let safe = hot.safe_read_only_address().min(cutoff);
                        if safe > hot.begin_address() {
                            let _ = map_status(
                                store.compact_hot(safe, 1),
                                "F2 hot WAL replay compaction failed",
                            )?;
                        }
                        session = Some(store.start_session());
                    }
                }
                let s = session.as_mut().expect("active F2 WAL replay session");
                match rec.kind {
                    WalOpKind::Upsert => {
                        let mut ctx = decode_wal_replay_upsert::<K, V>(rec.key, rec.value)?;
                        check_wal_replay_upsert(
                            s.upsert(&mut ctx, rec.lsn),
                            "F2 WAL upsert replay failed",
                        )
                    }
                    WalOpKind::Delete { .. } => {
                        let ctx = decode_wal_replay_delete::<K>(rec.key)?;
                        check_wal_replay_delete(
                            s.delete(&ctx, rec.lsn),
                            "F2 WAL delete replay failed",
                        )
                    }
                }
            })?;
            if let Some(mut s) = session {
                s.complete_pending(true);
            }
            outcome
        };
        store
            .inner
            .hot
            .advance_rest_version_at_least(replay_outcome.min_next_version);

        if let Some(adopted) = adopt_manifest_ckpt {
            wal_state.engine.commit_checkpoint(adopted)?;
        }

        let engine = Arc::new(wal_state.engine);
        let durable_lsn = engine.durable_lsn();
        store.inner.hot.install_wal_engine(engine, false);
        if store.inner.hot_compaction.is_some() || store.inner.cold_compaction.is_some() {
            store.start_background_compaction();
        }
        Ok((
            store,
            WalRecoverySummary {
                checkpoint_index_token: recovered_tok,
                checkpoint_log_token: recovered_tok,
                replayed_records: replay_outcome.replayed_records,
                durable_lsn,
            },
        ))
    }
}

impl<K: Key, V: Value> F2KvCore<K, V> {
    fn checkpoint_inner(&mut self) -> Result<Guid, Status> {
        if !self.ready {
            return Err(Status::Aborted);
        }
        if self.persistent.is_none() {
            return Err(Status::InvalidArgument);
        }
        if self.hot.has_poisoned_wal() {
            return Err(Status::IoError);
        }
        let started_at = Instant::now();
        #[cfg(feature = "stats")]
        let track_stats = self.hot.stats_collection_enabled();
        #[cfg(feature = "stats")]
        if track_stats {
            self.maintenance_stats.record_checkpoint_start();
        }
        crate::common::observe::trace_info!("f2 quiescent checkpoint started");
        let result = self.checkpoint_inner_body();
        let elapsed_us = started_at.elapsed().as_micros().min(u64::MAX as u128) as u64;
        #[cfg(feature = "stats")]
        if track_stats {
            self.maintenance_stats
                .record_checkpoint_finish(result.is_ok(), elapsed_us);
        }
        match &result {
            Ok(token) => crate::common::observe::trace_info!(
                token = %token,
                elapsed_us = elapsed_us,
                "f2 quiescent checkpoint completed"
            ),
            Err(status) => crate::common::observe::trace_warn!(
                status = ?status,
                elapsed_us = elapsed_us,
                "f2 quiescent checkpoint failed"
            ),
        }
        result
    }

    fn checkpoint_inner_body(&mut self) -> Result<Guid, Status> {
        let p = self.persistent.as_mut().ok_or(Status::InvalidArgument)?;
        let old = p.read_catalog()?;
        let snapshot = p
            .sessions
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .snapshot_for_checkpoint();
        let merged = snapshot.merge(std::iter::empty());
        let extra_sessions = merged.priority_ordered.clone();
        let token = Guid::new();

        let hot_dirs = self
            .hot
            .checkpoint_dirs()
            .expect("persistent hot directories");
        let cold_dirs = self
            .cold
            .data_store()
            .checkpoint_dirs()
            .expect("persistent cold directories");
        let cold_index = self.cold.cold_index();
        let index_dirs = cold_index.checkpoint_dirs();
        let rollback = CheckpointRollback {
            token,
            dirs: [hot_dirs, cold_dirs, index_dirs],
            published: false,
        };
        let wal_cut_lsn = self.hot.wal_assigned_lsn().unwrap_or(0);
        let hot_token = checkpoint_hot(&self.hot, token, extra_sessions.clone())?;
        let cold_token = self
            .cold
            .checkpoint_with_token(Some(token), extra_sessions)?;
        if self.cold.paired_index_token(cold_token)? != cold_token {
            return Err(Status::Corruption);
        }
        let hot = Component::read(hot_dirs, self.hot.hlog(), hot_token)?;
        let cold = Component::read(cold_dirs, self.cold.data_store().hlog(), cold_token)?;
        let index = Component::read(index_dirs, cold_index.log(), cold_token)?;
        for (component, dirs, log) in [
            (hot, hot_dirs, self.hot.hlog()),
            (cold, cold_dirs, self.cold.data_store().hlog()),
            (index, index_dirs, cold_index.log()),
        ] {
            if component.begin != log.begin.load() || component.end != log.tail() {
                return Err(Status::Corruption);
            }
            if log.sync_device().is_err()
                || sync_checkpoint_dirs(dirs, p.catalog_root.as_deref()).is_err()
            {
                return Err(Status::IoError);
            }
        }
        let catalog = Catalog {
            current: Generation {
                token,
                hot,
                cold,
                index,
                sessions: merged.sessions.clone(),
            },
            previous: old.map(|catalog| catalog.current),
        };
        self.hot.prepare_wal_checkpoint_commit(wal_cut_lsn)?;
        p.publish_checkpoint(&catalog, rollback)?;
        let _ = self
            .hot
            .commit_wal_checkpoint(token, token, hot.version as u32, wal_cut_lsn);
        p.sessions
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .commit_checkpoint(snapshot.snapshot_seq, &merged, true);
        self.reclaim_retired_checkpoints(&catalog);
        self.try_truncate_logs();
        Ok(token)
    }

    fn clear_in_flight_floors(&self, p: &Persistence) {
        p.floors
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .in_flight = [Address::MAX; 3];
        self.try_truncate_logs();
    }

    fn finish_run(&self, final_status: Status, fallback_guids: Option<Vec<Guid>>) {
        let mut rt = self
            .checkpoint
            .runtime
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(guids) = fallback_guids {
            for guid in guids {
                if !rt.abandoned_guids.contains(&guid) {
                    rt.pending_callbacks.entry(guid).or_insert(0);
                }
            }
        }
        rt.joint_result = final_status;
        rt.last_result = final_status;
        rt.hot_checkpoint_ceiling = None;
        let joint_token = rt.joint_token;
        let elapsed_us = rt
            .started_at
            .take()
            .map_or(0, |t| t.elapsed().as_micros().min(u64::MAX as u128) as u64);
        #[cfg(feature = "stats")]
        if self.hot.stats_collection_enabled() {
            self.maintenance_stats
                .record_checkpoint_finish(final_status == Status::Ok, elapsed_us);
        }
        if final_status == Status::Ok {
            crate::common::observe::trace_info!(
                token = %joint_token,
                elapsed_us = elapsed_us,
                "f2 concurrent checkpoint completed"
            );
        } else {
            crate::common::observe::trace_warn!(
                token = %joint_token,
                status = ?final_status,
                elapsed_us = elapsed_us,
                "f2 concurrent checkpoint failed"
            );
        }
        rt.cold_status = if final_status == Status::Ok {
            StoreCheckpointStatus::Finished
        } else {
            StoreCheckpointStatus::Failed
        };
        if rt.pending_callbacks.is_empty() {
            rt.callbacks_remaining = 0;
            rt.callback = None;
            rt.hot_driver_guid = None;
            rt.cold_status = StoreCheckpointStatus::Idle;
            self.checkpoint
                .phase
                .store(F2CheckpointPhase::Rest as u8, Ordering::Release);
            self.checkpoint.done_cv.notify_all();
            drop(rt);
            self.checkpoint.notify_admission_waiters();
        } else {
            rt.callbacks_remaining = rt.pending_callbacks.len();
            if self.checkpoint.phase() == F2CheckpointPhase::HotStoreCheckpoint {
                self.checkpoint.phase.store(
                    F2CheckpointPhase::ColdStoreCheckpoint as u8,
                    Ordering::Release,
                );
            }
        }
    }

    fn run_concurrent_checkpoint(
        self: Arc<Self>,
        joint_token: Guid,
        session_snapshot: SessionSnapshot,
        lazy_wait: Duration,
    ) {
        // Ensure any unexpected panic inside the background worker resets the
        // F2 checkpoint state machine back to `Rest` and wakes waiters.
        struct WorkerPanicGuard<'a, K: Key, V: Value> {
            core: &'a F2KvCore<K, V>,
            completed: bool,
        }
        impl<K: Key, V: Value> Drop for WorkerPanicGuard<'_, K, V> {
            fn drop(&mut self) {
                if !self.completed {
                    if let Some(p) = self.core.persistent.as_ref() {
                        self.core.clear_in_flight_floors(p);
                    }
                    let guids: Vec<Guid> = self
                        .core
                        .active_user_guids
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .iter()
                        .copied()
                        .collect();
                    self.core.finish_run(Status::IoError, Some(guids));
                }
            }
        }
        let mut panic_guard = WorkerPanicGuard {
            core: &self,
            completed: false,
        };
        let mut hot_started = false;
        let result = self.run_concurrent_checkpoint_body(
            joint_token,
            session_snapshot,
            lazy_wait,
            &mut hot_started,
        );
        if result.is_err()
            && let Some(p) = self.persistent.as_ref()
        {
            self.clear_in_flight_floors(p);
        }
        let fallback_guids = (!hot_started).then(|| {
            self.active_user_guids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .copied()
                .collect()
        });
        self.finish_run(result.err().unwrap_or(Status::Ok), fallback_guids);
        panic_guard.completed = true;
    }

    fn run_concurrent_checkpoint_body(
        self: &Arc<Self>,
        joint_token: Guid,
        session_snapshot: SessionSnapshot,
        lazy_wait: Duration,
        hot_started: &mut bool,
    ) -> Result<(), Status> {
        let p = self
            .persistent
            .as_ref()
            .expect("concurrent checkpoint requires persistent F2");
        if self.hot.has_poisoned_wal() {
            return Err(Status::IoError);
        }
        let hot_dirs = self
            .hot
            .checkpoint_dirs()
            .expect("persistent hot directories");
        let cold_dirs = self
            .cold
            .data_store()
            .checkpoint_dirs()
            .expect("persistent cold directories");
        let index_dirs = self.cold.cold_index().checkpoint_dirs();

        let rollback = CheckpointRollback {
            token: joint_token,
            dirs: [hot_dirs, cold_dirs, index_dirs],
            published: false,
        };

        // Drain any already-running `compact_hot` and pin `hot.begin` before
        // starting the hot CPR checkpoint.
        let in_flight_hot_begin = {
            let _maint = self
                .maintenance
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let begin = self.hot.begin_address();
            p.floors
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .in_flight[0] = begin;
            begin
        };

        let carried_extra = ExtraSessions {
            entries: session_snapshot.merge(std::iter::empty()).priority_ordered,
            max_total: session_snapshot.max_completed,
        };
        let wal_cut_lsn = self.hot.wal_assigned_lsn().unwrap_or(0);
        let core_cb = self.clone();
        let hot_token = self.hot.run_cpr_checkpoint_blocking_with_token(
            Some(joint_token),
            carried_extra,
            |driver_guid| {
                let session_log: SessionLogCallback = Arc::new(move |guid, _status, serial| {
                    if driver_guid == Some(guid) {
                        return;
                    }
                    let mut rt = core_cb
                        .checkpoint
                        .runtime
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if rt.joint_token == joint_token
                        && rt.cold_status == StoreCheckpointStatus::Idle
                        && !rt.abandoned_guids.contains(&guid)
                    {
                        rt.pending_callbacks.insert(guid, serial);
                    }
                });
                Some(session_log)
            },
            |driver_guid, start| {
                self.checkpoint
                    .runtime
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .hot_driver_guid = driver_guid;
                let token = start()?;
                *hot_started = true;
                Some(token)
            },
        )?;

        let (hot_component, hot_start, _) =
            read_component_metadata(hot_dirs, self.hot.hlog(), hot_token)?;
        if hot_component.begin != in_flight_hot_begin || hot_component.end > self.hot.tail_address()
        {
            return Err(Status::Corruption);
        }

        // Reset `compaction_completed` before publishing `ColdStoreCheckpoint`
        // so no compaction notification in the lazy window can be missed.
        self.checkpoint
            .lazy_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .compaction_completed = false;
        let participating_sessions: BTreeMap<Guid, u64> = {
            let mut rt = self
                .checkpoint
                .runtime
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            rt.hot_checkpoint_ceiling = Some(hot_start);
            rt.cold_status = StoreCheckpointStatus::Requested;
            self.checkpoint.phase.store(
                F2CheckpointPhase::ColdStoreCheckpoint as u8,
                Ordering::Release,
            );
            rt.pending_callbacks.iter().map(|(&g, &s)| (g, s)).collect()
        };

        // Optional lazy compaction window before checkpointing the cold store.
        {
            let mut lazy = self
                .checkpoint
                .lazy_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let waiting = |s: &mut state::LazyWaitState| {
                !s.abort_wait && !s.compaction_completed && !s.skip_wait
            };
            if !lazy_wait.is_zero() {
                lazy = if Instant::now().checked_add(lazy_wait).is_some() {
                    self.checkpoint
                        .lazy_cv
                        .wait_timeout_while(lazy, lazy_wait, waiting)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                } else {
                    self.checkpoint
                        .lazy_cv
                        .wait_while(lazy, waiting)
                        .unwrap_or_else(PoisonError::into_inner)
                };
            }
            if lazy.abort_wait {
                return Err(Status::Aborted);
            }
        }

        let _maint = self
            .maintenance
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        {
            let mut rt = self
                .checkpoint
                .runtime
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            rt.cold_status = StoreCheckpointStatus::Active;
            rt.hot_checkpoint_ceiling = None;
        }
        let in_flight_cold_begin = self.cold.data_store().begin_address();
        let in_flight_index_begin = self.cold.cold_index().log().begin.load();
        {
            let mut floors = p.floors.write().unwrap_or_else(PoisonError::into_inner);
            floors.in_flight[1] = in_flight_cold_begin;
            floors.in_flight[2] = in_flight_index_begin;
        }
        let merged = session_snapshot.merge(participating_sessions);
        let merged_extra = merged.priority_ordered.clone();
        let (cold_token, index_token) = self
            .cold
            .checkpoint_concurrent_with_token(Some(joint_token), merged_extra)?;
        let cold_component = Component::read(cold_dirs, self.cold.data_store().hlog(), cold_token)?;
        let index_component =
            Component::read(index_dirs, self.cold.cold_index().log(), index_token)?;
        if cold_component.begin != in_flight_cold_begin
            || cold_component.end > self.cold.data_store().tail_address()
            || index_component.begin != in_flight_index_begin
            || index_component.end > self.cold.cold_index().log().tail()
            || self.cold.paired_index_token(cold_token)? != index_token
        {
            return Err(Status::Corruption);
        }
        for (dirs, log) in [
            (hot_dirs, self.hot.hlog()),
            (cold_dirs, self.cold.data_store().hlog()),
            (index_dirs, self.cold.cold_index().log()),
        ] {
            if log.sync_device().is_err()
                || sync_checkpoint_dirs(dirs, p.catalog_root.as_deref()).is_err()
            {
                return Err(Status::IoError);
            }
        }
        let old = p.read_catalog()?;
        let catalog = Catalog {
            current: Generation {
                token: joint_token,
                hot: hot_component,
                cold: cold_component,
                index: index_component,
                sessions: merged.sessions.clone(),
            },
            previous: old.map(|catalog| catalog.current),
        };
        self.hot.prepare_wal_checkpoint_commit(wal_cut_lsn)?;
        p.publish_checkpoint(&catalog, rollback)?;
        let _ = self.hot.commit_wal_checkpoint(
            joint_token,
            joint_token,
            hot_component.version as u32,
            wal_cut_lsn,
        );
        p.sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .commit_checkpoint(session_snapshot.snapshot_seq, &merged, false);
        self.reclaim_retired_checkpoints(&catalog);
        self.try_truncate_logs();
        Ok(())
    }

    fn recover_inner(&mut self, token: Guid) -> Result<Vec<Guid>, Status> {
        let p = self.persistent.as_mut().ok_or(Status::InvalidArgument)?;
        if p.recovering || self.ready || !self.hot.recovery_ready() {
            return Err(Status::Aborted);
        }
        let catalog_opt = p.read_catalog()?;

        let hot_dirs = self
            .hot
            .checkpoint_dirs()
            .expect("persistent hot directories");
        let cold_dirs = self
            .cold
            .data_store()
            .checkpoint_dirs()
            .expect("persistent cold directories");
        let index_dirs = self.cold.cold_index().checkpoint_dirs();

        let (generation, active_catalog, persist_before_recover) = match catalog_opt {
            Some(catalog) if catalog.current.token == token => {
                let generation = catalog.current.clone();
                generation.hot.verify(hot_dirs, self.hot.hlog())?;
                generation
                    .cold
                    .verify(cold_dirs, self.cold.data_store().hlog())?;
                generation
                    .index
                    .verify(index_dirs, self.cold.cold_index().log())?;
                if self.cold.paired_index_token(generation.cold.token)? != generation.index.token {
                    return Err(Status::Corruption);
                }
                (generation, catalog, false)
            }
            Some(catalog)
                if catalog
                    .previous
                    .as_ref()
                    .is_some_and(|previous| previous.token == token) =>
            {
                let generation = catalog.previous.expect("checked Some");
                generation.hot.verify(hot_dirs, self.hot.hlog())?;
                generation
                    .cold
                    .verify(cold_dirs, self.cold.data_store().hlog())?;
                generation
                    .index
                    .verify(index_dirs, self.cold.cold_index().log())?;
                if self.cold.paired_index_token(generation.cold.token)? != generation.index.token {
                    return Err(Status::Corruption);
                }
                let updated = Catalog {
                    current: generation.clone(),
                    previous: None,
                };
                (generation, updated, true)
            }
            other_catalog => {
                // Direct recovery from shared C++ FASTER checkpoint directories
                // (`hot`, `cold`, and `cold/cold-index` sharing `token`).
                let any_exists = hot_dirs.index(token).exists()
                    || hot_dirs.log(token).exists()
                    || cold_dirs.index(token).exists()
                    || cold_dirs.log(token).exists()
                    || index_dirs.index(token).exists()
                    || index_dirs.log(token).exists();
                if !any_exists {
                    return Err(Status::NotFound);
                }
                let paired_idx = self.cold.paired_index_token(token)?;
                let (hot_comp, _, hot_log_meta) =
                    read_component_metadata(hot_dirs, self.hot.hlog(), token)?;
                let cold_comp = Component::read(cold_dirs, self.cold.data_store().hlog(), token)?;
                let index_comp =
                    Component::read(index_dirs, self.cold.cold_index().log(), paired_idx)?;
                let sessions = hot_log_meta
                    .session_serials(&hot_dirs.log(token))
                    .collect::<io::Result<_>>()
                    .map_err(read_error)?;
                let generation = Generation {
                    token,
                    hot: hot_comp,
                    cold: cold_comp,
                    index: index_comp,
                    sessions,
                };
                let updated = Catalog {
                    current: generation.clone(),
                    previous: other_catalog.map(|c| c.current),
                };
                (generation, updated, true)
            }
        };

        struct RecoverPhaseGuard<'a>(&'a F2CheckpointState);
        impl Drop for RecoverPhaseGuard<'_> {
            fn drop(&mut self) {
                self.0
                    .phase
                    .store(F2CheckpointPhase::Rest as u8, Ordering::Release);
                self.0.notify_admission_waiters();
            }
        }
        self.checkpoint
            .phase
            .store(F2CheckpointPhase::Recover as u8, Ordering::Release);
        let _recover_guard = RecoverPhaseGuard(&self.checkpoint);

        p.recovering = true;
        if persist_before_recover {
            p.replace_catalog(&active_catalog)?;
        }
        // A previous writer may have failed to sync the visible catalog before reopening.
        p.sync_catalog()?;
        self.hot
            .recover(generation.hot.token, generation.hot.token)?;
        self.cold.recover(generation.cold.token)?;
        {
            let floors = p.floors.get_mut().unwrap_or_else(PoisonError::into_inner);
            floors.retained = Some(RetainedFloor::from_catalog(&active_catalog));
            floors.in_flight = [Address::MAX; 3];
        }
        let has_catalog_root = p.catalog_root.is_some();
        let sessions = generation.sessions.keys().copied().collect();
        let history = p.sessions.get_mut().unwrap_or_else(PoisonError::into_inner);
        history.resumable = generation.sessions;
        history.clear_completed();
        self.checkpoint
            .runtime
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last_result = Status::Ok;
        self.ready = true;
        drop(_recover_guard);
        if has_catalog_root {
            self.reclaim_retired_checkpoints(&active_catalog);
        }
        self.try_truncate_logs();
        Ok(sessions)
    }

    pub(super) fn checkpoint_pending_sessions(&self) -> Vec<Guid> {
        let phase = self.checkpoint.phase();
        if phase == F2CheckpointPhase::Rest {
            return Vec::new();
        }
        let (hot_driver, cold_status, pending_cbs) = {
            let rt = self
                .checkpoint
                .runtime
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            (
                rt.hot_driver_guid,
                rt.cold_status,
                rt.pending_callbacks.keys().copied().collect::<Vec<_>>(),
            )
        };
        let mut out = Vec::new();
        match phase {
            F2CheckpointPhase::HotStoreCheckpoint => {
                for g in self.hot.pending_phase_sessions() {
                    if hot_driver != Some(g) && !out.contains(&g) {
                        out.push(g);
                    }
                }
            }
            F2CheckpointPhase::ColdStoreCheckpoint => {
                for g in pending_cbs {
                    if !out.contains(&g) {
                        out.push(g);
                    }
                }
                if cold_status == StoreCheckpointStatus::Active {
                    for g in self.cold.pending_phase_sessions() {
                        if !out.contains(&g) {
                            out.push(g);
                        }
                    }
                }
            }
            F2CheckpointPhase::Recover | F2CheckpointPhase::Rest => {}
        }
        out
    }

    pub(super) fn checkpoint_floor(&self) -> [Address; 3] {
        self.persistent.as_ref().map_or([Address::MAX; 3], |p| {
            p.floors
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .effective()
        })
    }

    /// Prunes retired checkpoint token directories across all three underlying
    /// stores via [`FasterKv::prune_checkpoints_except`], preserving the
    /// `checkpoint_dir_gate -> cpr` lock order on each store.
    fn reclaim_retired_checkpoints(&self, catalog: &Catalog) {
        let current = &catalog.current;
        let previous = catalog.previous.as_ref();
        let mut hot_keep = Vec::with_capacity(2);
        hot_keep.push(current.hot.token);
        if let Some(prev) = previous {
            hot_keep.push(prev.hot.token);
        }
        let mut cold_keep = Vec::with_capacity(2);
        cold_keep.push(current.cold.token);
        if let Some(prev) = previous {
            cold_keep.push(prev.cold.token);
        }
        let mut index_keep = Vec::with_capacity(2);
        index_keep.push(current.index.token);
        if let Some(prev) = previous {
            index_keep.push(prev.index.token);
        }
        let _ = self.hot.prune_checkpoints_except(&hot_keep);
        let _ = self.cold.data_store().prune_checkpoints_except(&cold_keep);
        let _ = self.cold.cold_index().prune_checkpoints_except(&index_keep);
    }
}

struct CheckpointRollback<'a> {
    token: Guid,
    dirs: [&'a CheckpointDirs; 3],
    published: bool,
}

impl Drop for CheckpointRollback<'_> {
    fn drop(&mut self) {
        if !self.published {
            for dirs in self.dirs {
                dirs.remove(self.token);
            }
        }
    }
}

struct ResolvedF2Dirs {
    catalog_root: Option<PathBuf>,
    hot_dir: Option<PathBuf>,
    cold_dir: PathBuf,
}

fn open_directories(config: &F2Config, durable: bool) -> io::Result<ResolvedF2Dirs> {
    let directory = |path: &Path| -> io::Result<PathBuf> {
        if durable {
            crate::wal::create_dir_all_durable(path)?;
        } else {
            fs::create_dir_all(path)?;
        }
        path.canonicalize()
    };
    fn validate_relative(requested: &Path) -> io::Result<()> {
        let reserved = ["f2-checkpoints", "f2-checkpoints.tmp"];
        if requested.as_os_str().is_empty()
            || requested
                .components()
                .any(|component| !matches!(component, std::path::Component::Normal(_)))
            || reserved.iter().any(|name| requested.starts_with(name))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "F2 storage paths must be relative and outside the catalog",
            ));
        }
        Ok(())
    }

    if config.root.as_os_str().is_empty() {
        // Standalone C++ FASTER `[f2.hot]` / `[f2.cold]` directory mode without a parent `f2.filepath`.
        if config.cold_dir.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "F2 cold_dir must not be empty",
            ));
        }
        let cold = directory(&config.cold_dir)?;
        let _index = directory(&cold.join("cold-index"))?;
        let hot = if config.hot_dir.as_os_str().is_empty() {
            None
        } else {
            Some(directory(&config.hot_dir)?)
        };
        if let Some(hot_dir) = hot.as_ref()
            && (hot_dir.starts_with(&cold) || cold.starts_with(hot_dir))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "F2 hot and cold storage directories must not overlap",
            ));
        }
        return Ok(ResolvedF2Dirs {
            catalog_root: None,
            hot_dir: hot,
            cold_dir: cold,
        });
    }

    validate_relative(&config.cold_dir)?;
    if !config.hot_dir.as_os_str().is_empty() {
        validate_relative(&config.hot_dir)?;
    }
    let root = directory(&config.root)?;
    let cold = directory(&root.join(&config.cold_dir))?;
    let _index = directory(&cold.join("cold-index"))?;

    let hot = if config.hot_dir.as_os_str().is_empty() {
        None
    } else {
        Some(directory(&root.join(&config.hot_dir))?)
    };

    let independent = hot
        .as_ref()
        .is_none_or(|hot_dir| !hot_dir.starts_with(&cold) && !cold.starts_with(hot_dir));
    let mut children = vec![&cold];
    if let Some(hot_dir) = hot.as_ref() {
        children.push(hot_dir);
    }
    if !independent
        || children
            .iter()
            .any(|path| path.as_path() == root || !path.starts_with(&root))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "F2 storage directories must be separate children of the root",
        ));
    }
    Ok(ResolvedF2Dirs {
        catalog_root: Some(root),
        hot_dir: hot,
        cold_dir: cold,
    })
}

fn hot_checkpoint_tokens(hot_dir: &Path) -> io::Result<Vec<Guid>> {
    let cpr_parent = hot_dir.join("cpr-checkpoints");
    let entries = match fs::read_dir(&cpr_parent) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound && !cpr_parent.try_exists()? => {
            return Ok(Vec::new());
        }
        Err(err) => return Err(err),
    };
    let mut tokens = Vec::new();
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(token) = Guid::parse(name_str) else {
            continue;
        };
        if name_str.eq_ignore_ascii_case(&token.to_string()) {
            tokens.push(token);
        }
    }
    Ok(tokens)
}

fn has_existing_f2_checkpoint(catalog_path: Option<&Path>, hot_dir: &Path) -> io::Result<bool> {
    if let Some(cat) = catalog_path
        && cat.try_exists()?
    {
        return Ok(true);
    }
    Ok(!hot_checkpoint_tokens(hot_dir)?.is_empty())
}

/// Removes orphaned `<Guid>` checkpoint subdirectories left behind when the
/// very first F2 checkpoint crashed before completing Phase 2 (`cold` CPR).
///
/// Never removes anything if:
/// - `f2-checkpoints` already exists,
/// - any token already reached Phase-2 `cold/cpr-checkpoints/<tok>/info.dat`, or
/// - any `info.dat` file contains corrupt bytes (`InvalidData`), preserving
///   fail-closed `Status::Corruption` detection on damaged committed stores.
fn cleanup_aborted_initial_checkpoints(
    catalog_path: Option<&Path>,
    hot_dir: &Path,
    cold_dir: &Path,
) -> io::Result<()> {
    if let Some(cat) = catalog_path
        && cat.try_exists()?
    {
        return Ok(());
    }
    let cold_index_dir = cold_dir.join("cold-index");
    let roots = [hot_dir, cold_dir, cold_index_dir.as_path()];
    let mut tokens = std::collections::BTreeSet::new();
    for root in roots {
        for sub in ["index-checkpoints", "cpr-checkpoints"] {
            let parent = root.join(sub);
            let entries = match fs::read_dir(&parent) {
                Ok(entries) => entries,
                Err(err) if err.kind() == io::ErrorKind::NotFound && !parent.try_exists()? => {
                    continue;
                }
                Err(err) => return Err(err),
            };
            for entry in entries {
                let entry = entry?;
                if !entry.file_type()?.is_dir() {
                    continue;
                }
                let name = entry.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                if let Some(tok) = Guid::parse(name_str)
                    && name_str.eq_ignore_ascii_case(&tok.to_string())
                {
                    tokens.insert(tok);
                }
            }
        }
    }
    if tokens.is_empty() {
        return Ok(());
    }
    let cold_dirs = CheckpointDirs {
        root: cold_dir.to_path_buf(),
    };
    for &tok in &tokens {
        if cold_dirs.log(tok).join("info.dat").try_exists()? {
            return Ok(());
        }
        for root in roots {
            let dirs = CheckpointDirs {
                root: root.to_path_buf(),
            };
            match crate::codec::IndexMetadata::read(&dirs.index(tok)) {
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) if err.kind() == io::ErrorKind::InvalidData => return Ok(()),
                Err(err) => return Err(err),
            }
            match crate::codec::LogMetadata::read(&dirs.log(tok)) {
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) if err.kind() == io::ErrorKind::InvalidData => return Ok(()),
                Err(err) => return Err(err),
            }
        }
    }
    for root in roots {
        let dirs = CheckpointDirs {
            root: root.to_path_buf(),
        };
        for &tok in &tokens {
            dirs.remove(tok);
        }
        let _ = dirs.sync_parents();
    }
    Ok(())
}

fn checkpoint_hot<K: Key, V: Value>(
    store: &FasterKv<K, V>,
    token: Guid,
    extra_sessions: Vec<(Guid, u64)>,
) -> Result<Guid, Status> {
    let mut session = store.try_start_session().ok_or(Status::Aborted)?;
    let driver_guid = session.guid();
    let result = Arc::new(Mutex::new(Status::Pending));
    let completed = result.clone();
    let token = store
        .start_checkpoint_with_token(
            Some(token),
            Some(driver_guid),
            extra_sessions,
            None,
            Some(Arc::new(move |status, _| {
                *completed.lock().unwrap_or_else(PoisonError::into_inner) = status;
            })),
        )
        .ok_or(Status::IoError)?;
    session.complete_pending(true);
    let status = *result.lock().unwrap_or_else(PoisonError::into_inner);
    if status == Status::Ok {
        Ok(token)
    } else {
        Err(status)
    }
}

fn sync_checkpoint_dirs(dirs: &CheckpointDirs, root: Option<&Path>) -> io::Result<()> {
    for child in ["index-checkpoints", "cpr-checkpoints"] {
        segment_cache::sync_dir(&dirs.root.join(child))?;
    }
    if let Some(root) = root {
        for dir in dirs
            .root
            .ancestors()
            .take_while(|dir| dir.starts_with(root))
        {
            segment_cache::sync_dir(dir)?;
        }
        if root.parent().is_some() {
            segment_cache::sync_dir(segment_cache::parent_dir(root))?;
        }
    } else {
        segment_cache::sync_dir(&dirs.root)?;
    }
    Ok(())
}

fn read_component_metadata(
    dirs: &CheckpointDirs,
    hlog: &HybridLog,
    token: Guid,
) -> Result<(Component, Address, LogMetadata), Status> {
    let index = IndexMetadata::read(&dirs.index(token)).map_err(read_error)?;
    let log = LogMetadata::read(&dirs.log(token)).map_err(read_error)?;
    let begin = index.log_begin_address;
    let start = index.checkpoint_start_address;
    let end = log.final_address;
    if log.use_snapshot_file
        || index.version != log.version
        || begin > start
        || start > end
        || ![begin, start, end]
            .into_iter()
            .all(|a| hlog.valid_record_boundary(a))
    {
        return Err(Status::Corruption);
    }
    let component = Component {
        token,
        version: index.version.into(),
        page_bits: hlog.page_size().trailing_zeros().into(),
        begin,
        end,
    };
    Ok((component, start, log))
}

trait ComponentExt: Sized {
    fn read(dirs: &CheckpointDirs, hlog: &HybridLog, token: Guid) -> Result<Self, Status>;
    fn verify(self, dirs: &CheckpointDirs, log: &HybridLog) -> Result<(), Status>;
}

impl ComponentExt for Component {
    fn read(dirs: &CheckpointDirs, hlog: &HybridLog, token: Guid) -> Result<Self, Status> {
        read_component_metadata(dirs, hlog, token).map(|(component, ..)| component)
    }

    fn verify(self, dirs: &CheckpointDirs, log: &HybridLog) -> Result<(), Status> {
        if self != Self::read(dirs, log, self.token)? {
            return Err(Status::Corruption);
        }
        Ok(())
    }
}

trait CatalogExt: Sized {
    fn read(path: &Path) -> Result<Option<Self>, Status>;
}

impl CatalogExt for Catalog {
    fn read(path: &Path) -> Result<Option<Self>, Status> {
        Self::read_optional(path).map_err(read_error)
    }
}

fn read_error(error: io::Error) -> Status {
    match error.kind() {
        io::ErrorKind::InvalidData
        | io::ErrorKind::UnexpectedEof
        | io::ErrorKind::NotADirectory
        | io::ErrorKind::IsADirectory
        | io::ErrorKind::NotFound => Status::Corruption,
        _ => Status::IoError,
    }
}

#[cfg(test)]
mod tests;
