//! Single-tier hybrid-log key-value store (`FasterKv`) and internal engine modules.
//!
//! `FasterKvCore` fields are sealed to `pub(in crate::store)` so cross-layer
//! consumers (`tier::*`) interact exclusively through narrow
//! invariant-preserving internal contracts.

pub mod auto_compact;
pub mod checkpoint_dirs;
pub(crate) mod checkpoint_locks;
mod cold_blocks;
pub mod compact;
pub mod config;
pub mod cpr;
pub(crate) mod cpr_gate;
pub mod gc;
pub mod grow_driver;
pub(crate) mod maintenance;
pub(crate) mod ops;
pub(crate) mod read_cache_ops;
pub mod recovery;
pub mod scan;
pub mod session;
pub mod state;
pub(crate) mod tier_seam;
pub mod toml_config;
pub(crate) mod wal_hook;

pub use crate::common::epoch::{
    EpochDiagnostics, LaggingSession, MAX_CONFIGURABLE_SLOTS, MAX_SLOTS,
};
pub use crate::wal::{WalConfig, WalRecoverySummary};
pub use auto_compact::{AutoCompaction, AutoCompactionConfig};
pub use checkpoint_dirs::CheckpointDirs;
pub use compact::CompactionResult;
pub use config::StoreConfig;
pub use cpr::{IndexCallback, LogCallback};
pub use gc::{GcCompleteCallback, TruncateCallback};
pub use grow_driver::GrowCallback;
pub use recovery::RecoveryInfo;
pub use session::{PausedSession, Session};
pub use state::{Action, Phase, SystemState};
pub use toml_config::ConfigError;

use self::checkpoint_locks::CheckpointLocks;
use self::cpr::CprRun;
use self::gc::GcRun;
use self::grow_driver::GrowRun;
use self::maintenance::Maintenance;
use self::state::AtomicSystemState;
use crate::common::epoch::LightEpoch;
use crate::device::{Device, IoBackend, NullDevice, open_device};
use crate::index::{HashIndex, IndexBucketFormat, IndexStats};
use crate::log::read_cache::{ReadCache, ReadCacheConfig};
use crate::log::{FIRST_VALID_OFFSET, HybridLog};
use crate::types::address::{Address, AtomicAddress};
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use crate::types::record::Layout;
pub use crate::types::status::Status;
use std::marker::PhantomData;
use std::sync::atomic::AtomicPtr;
use std::sync::{Arc, PoisonError};

/// Callback invoked at the end of [`Session::refresh`] (FASTER `SetRefreshCallback`).
///
/// The callback runs outside internal store locks. Callers must not start and
/// refresh another session on the same store inside this callback.
pub type RefreshCallback = Arc<dyn Fn() + Send + Sync>;

/// Keeps the store `Send + Sync` regardless of `K` and `V` auto traits.
type Types<K, V> = fn(K, V) -> (K, V);

/// Shared core state of a `FasterKv` store, held in an `Arc` so store-owned
/// background compaction can reference it via `Weak` without `Arc` cycles or
/// pinning the outer handle.
///
/// All fields are strictly private to the `store` module tree.
pub(crate) struct FasterKvCore<K: Key, V: Value> {
    // Declared before `epoch` so the log drops while pending actions are inert.
    pub(in crate::store) hlog: HybridLog,
    /// Boxed so that a store without a read cache keeps its hot fields packed.
    pub(in crate::store) read_cache: Option<Box<ReadCache>>,
    pub(in crate::store) cold_blocks: Option<Arc<cold_blocks::ColdBlocks>>,
    pub(in crate::store) index: HashIndex,
    pub(in crate::store) epoch: Arc<LightEpoch>,
    pub(in crate::store) state: AtomicSystemState,
    /// Allocated while a checkpoint runs; freed by an epoch action at REST.
    pub(in crate::store) checkpoint_locks: AtomicPtr<CheckpointLocks>,
    pub(in crate::store) cpr: std::sync::Mutex<CprRun>,
    pub(in crate::store) gc: std::sync::Mutex<GcRun>,
    pub(in crate::store) grow: std::sync::Mutex<GrowRun>,
    /// Number of begin-address shifts; pending reads retry if it changes.
    pub(in crate::store) truncations: std::sync::atomic::AtomicU64,
    pub(in crate::store) dirs: Option<CheckpointDirs>,
    /// Serializes checkpoint directory creation, failure cleanup, and pruning
    /// (lock order: `checkpoint_dir_gate -> cpr`; never touched on hot path).
    pub(in crate::store) checkpoint_dir_gate: std::sync::Mutex<()>,
    /// Persisted serial numbers of recovered sessions, by session GUID.
    pub(in crate::store) continue_tokens: std::sync::Mutex<std::collections::HashMap<Guid, u64>>,
    pub(in crate::store) maintenance: Box<Maintenance>,
    /// Active session GUIDs; touched only on session start and drop (never hot path).
    pub(in crate::store) active_guids: std::sync::Mutex<std::collections::HashSet<Guid>>,
    /// Strict leaf `(seq, Condvar)` woken when the store returns to `Phase::Rest`
    /// or releases a session slot/GUID. Never held across any other lock.
    pub(in crate::store) admission_wait: (std::sync::Mutex<u64>, std::sync::Condvar),
    /// Count of active automatic background compaction cycles in progress.
    pub(in crate::store) compaction_scheduled: std::sync::atomic::AtomicUsize,
    /// Highest configured auto-compaction budget (for `hlog_max_size_reached` without
    /// altering `maintenance.budget` or `Session::plain`).
    pub(in crate::store) auto_compaction_budget: std::sync::atomic::AtomicU64,
    /// Current number of in-flight async read operations across all sessions.
    pub(in crate::store) pending_ios: Arc<std::sync::atomic::AtomicUsize>,
    /// Maximum allowed concurrent pending async reads (`0` disables throttling).
    pub(in crate::store) max_pending_ios: usize,
    /// Log tail captured when the active CPR log checkpoint started (`Rest(v)`).
    /// Records below this address are guaranteed `<= v`; records at or above it
    /// can only carry version `v` or `v + 1`.
    pub(in crate::store) cpr_start_tail: AtomicAddress,
    /// Set once `WaitFlush -> PersistenceCallback` finishes syncing the hybrid
    /// log device and writing `cpr-checkpoints/<token>/info.dat`.
    pub(in crate::store) cpr_log_committed: std::sync::atomic::AtomicBool,
    /// Minimum `log_begin_address` pinned by the latest committed checkpoint on
    /// disk (`Address::MAX` when no committed checkpoint exists). Physical HLog
    /// segment deletion in `shift_begin_address` is deferred above this floor
    /// until a newer checkpoint commits or checkpoints are pruned.
    pub(in crate::store) checkpoint_floor: AtomicAddress,
    /// Highest `begin` requested by `shift_begin_address` on this store
    /// (`Address::ZERO` if never called, keeping F2/ColdStore sub-stores under
    /// tier-owned truncation).
    pub(in crate::store) pending_truncate_begin: AtomicAddress,
    /// `(index_token, version, log_begin_address)` of the latest completed index
    /// checkpoint, used to advance `checkpoint_floor` and WAL manifest when a
    /// paired `checkpoint_hybrid_log` commits.
    pub(in crate::store) last_index_checkpoint: std::sync::Mutex<Option<(Guid, u32, Address)>>,
    /// Optional Group-Commit Write-Ahead Log attached at `open_with_wal` time.
    pub(in crate::store) wal: std::sync::OnceLock<Arc<wal_hook::StoreWal<K, V>>>,
    /// Fast-path flag indicating whether `refresh_callback` is installed.
    pub(in crate::store) has_refresh_callback: std::sync::atomic::AtomicBool,
    /// When `Some(table_size)`, this store's index is managed externally (i.e.
    /// `ColdStore::data` backed by `ColdIndex`), so index checkpoints write only
    /// outer `IndexMetadata` (`num_ht_bytes = 0, num_ofb_bytes = 0, ofb_count = 0`)
    /// without `ht.dat` or `ofb.dat`, matching C++ `ColdIndex::WriteCheckpointMetadata`.
    pub(in crate::store) external_index_buckets: Option<u64>,
    /// Optional callback invoked at the end of `Session::refresh()`.
    refresh_callback: std::sync::Mutex<Option<RefreshCallback>>,
    #[cfg(feature = "stats")]
    pub(in crate::store) stats: Box<crate::stats::StoreStatsCounters>,
    _types: PhantomData<Types<K, V>>,
}

/// Concurrent hybrid-log key-value store.
///
/// Internal hybrid-log boundary atomics and low-level allocation/truncation
/// primitives are sealed from external safe code:
///
/// ```compile_fail
/// use rasterkv::{Address, FasterKv, StoreConfig};
/// let store = FasterKv::<u64, u64>::new(StoreConfig::default());
/// store.hlog.head.store(Address::new(0, 0));
/// ```
///
/// ```compile_fail
/// use rasterkv::{Address, FasterKv, StoreConfig};
/// let store = FasterKv::<u64, u64>::new(StoreConfig::default());
/// store.hlog.safe_head.store(Address::MAX);
/// ```
///
/// ```compile_fail
/// use rasterkv::{Address, FasterKv, StoreConfig};
/// let store = FasterKv::<u64, u64>::new(StoreConfig::default());
/// store.hlog.read_only.store(Address::new(0, 64));
/// ```
///
/// ```compile_fail
/// use rasterkv::{Address, FasterKv, StoreConfig};
/// let store = FasterKv::<u64, u64>::new(StoreConfig::default());
/// store.hlog.flushed_until.store(Address::MAX);
/// ```
///
/// ```compile_fail
/// use rasterkv::{Address, FasterKv, StoreConfig};
/// let store = FasterKv::<u64, u64>::new(StoreConfig::default());
/// store.hlog.truncate(Address::new(1, 0), Box::new(|_| {}));
/// ```
pub struct FasterKv<K: Key, V: Value> {
    pub(in crate::store) inner: Arc<FasterKvCore<K, V>>,
    background: std::sync::Mutex<Option<AutoCompaction>>,
    pub(in crate::store) auto_compaction_config: Option<AutoCompactionConfig>,
}

impl<K: Key, V: Value> Drop for FasterKv<K, V> {
    fn drop(&mut self) {
        // Stop and join any store-owned background compaction thread before
        // `self.inner` drops so the worker never outlives the store or device.
        self.stop_background_compaction();
    }
}

impl<K: Key, V: Value> FasterKv<K, V> {
    /// Installs or clears a callback invoked at the end of [`Session::refresh`]
    /// (FASTER `SetRefreshCallback`).
    ///
    /// Passing `None` clears the callback and restores the single-atomic-load
    /// skip path. The callback is invoked outside internal store locks, so it
    /// may safely clear itself via `store.set_refresh_callback(None)`, but it
    /// must not start and refresh another session on the same store.
    pub fn set_refresh_callback(&self, callback: Option<RefreshCallback>) {
        let prev = {
            let mut guard = self
                .inner
                .refresh_callback
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let is_some = callback.is_some();
            let prev = std::mem::replace(&mut *guard, callback);
            self.inner
                .has_refresh_callback
                .store(is_some, std::sync::atomic::Ordering::Release);
            prev
        };
        drop(prev);
    }

    /// Current logical begin address of the hybrid log.
    #[inline]
    pub fn begin_address(&self) -> Address {
        self.inner.hlog.begin.load()
    }

    /// Current logical head address (start of the in-memory region).
    #[inline]
    pub fn head_address(&self) -> Address {
        self.inner.hlog.head.load()
    }

    /// Epoch-safe head address below which all frames have been reclaimed.
    #[inline]
    pub fn safe_head_address(&self) -> Address {
        self.inner.hlog.safe_head()
    }

    /// Current read-only boundary address (start of the mutable region).
    #[inline]
    pub fn read_only_address(&self) -> Address {
        self.inner.hlog.read_only.load()
    }

    /// Epoch-safe read-only boundary address (immutable for all sessions).
    #[inline]
    pub fn safe_read_only_address(&self) -> Address {
        self.inner.hlog.safe_read_only()
    }

    /// Highest address flushed durably to the backing device.
    #[inline]
    pub fn flushed_until_address(&self) -> Address {
        self.inner.hlog.flushed_until()
    }

    /// Current logical tail address of the hybrid log.
    #[inline]
    pub fn tail_address(&self) -> Address {
        self.inner.hlog.tail()
    }

    /// Configured hybrid-log page size in bytes.
    #[inline]
    pub fn log_page_size(&self) -> u64 {
        self.inner.hlog.page_size()
    }

    /// Total number of in-memory hybrid-log page frame slots.
    #[inline]
    pub fn log_frames(&self) -> u64 {
        self.inner.hlog.frames()
    }

    /// Number of hybrid-log frames currently backed by allocated memory.
    #[inline]
    pub fn log_allocated_frames(&self) -> u64 {
        self.inner.hlog.allocated_frames()
    }

    /// Byte offset of `address` on the backing log device.
    #[inline]
    pub fn log_device_offset(&self, address: Address) -> u64 {
        self.inner.hlog.device_offset(address)
    }

    /// Whether a hybrid-log flush write has failed.
    #[inline]
    pub fn flush_failed(&self) -> bool {
        self.inner.hlog.flush_failed()
    }

    /// Monotonically advances the read-only boundary to `address` and schedules
    /// an epoch-safe flush of the newly read-only range.
    ///
    /// Pass a valid record boundary (such as [`Self::tail_address`] or a page
    /// boundary) when pairing this call with compaction, GC, or log scanning.
    ///
    /// # Panics
    /// Panics if `address` is outside the configured page geometry, carries a
    /// read-cache tag, or exceeds [`Self::tail_address`].
    pub fn shift_read_only_to(&self, address: Address) {
        self.inner.hlog.shift_read_only_to(address);
    }

    /// Active user sessions; internal scanner helpers are excluded.
    pub fn num_active_sessions(&self) -> usize {
        self.inner.num_active_sessions()
    }

    /// Number of asynchronous read I/Os currently in flight on this store.
    pub fn pending_ios(&self) -> usize {
        self.inner.pending_ios()
    }

    /// Waits for all already-initiated read-only page flushes to reach the
    /// backing device.
    ///
    /// Callers must not hold an unrefreshed session that blocks epoch
    /// advancement, or `safe_read_only` will not advance past newly marked
    /// read-only pages.
    pub fn wait_for_flushes(&self) -> Result<(), Status> {
        let target = self.inner.hlog.read_only.load();
        loop {
            if self.inner.hlog.flush_failed() {
                return Err(Status::IoError);
            }
            if self.inner.hlog.safe_read_only() < target {
                self.inner.epoch.bump_current_epoch();
            }
            if self.inner.hlog.flushed_until() >= target {
                return Ok(());
            }
            self.inner.hlog.try_complete_device();
            std::thread::yield_now();
        }
    }

    /// Histogram: chain-head entries per primary bucket, including overflow.
    /// This is a concurrent snapshot of entries, not a count of live keys.
    /// Returns OutOfMemory when no helper epoch slot is available.
    pub fn index_distribution(&self) -> Result<std::collections::BTreeMap<usize, usize>, Status> {
        self.inner.index_distribution()
    }

    /// Number of overflow buckets currently linked into the hash index.
    /// Returns OutOfMemory when no helper epoch slot is available.
    pub fn index_overflow_buckets(&self) -> Result<u64, Status> {
        self.inner.index_overflow_buckets()
    }

    /// Point-in-time structural and reclamation counters for the hash index.
    /// Returns OutOfMemory when no helper epoch slot is available.
    pub fn index_stats(&self) -> Result<IndexStats, Status> {
        self.inner.index_stats()
    }

    #[cfg(feature = "stats")]
    pub fn enable_stats_collection(&self) {
        self.inner.enable_stats_collection();
    }

    #[cfg(feature = "stats")]
    pub fn disable_stats_collection(&self) {
        self.inner.disable_stats_collection();
    }

    #[cfg(feature = "stats")]
    pub fn stats_collection_enabled(&self) -> bool {
        self.inner.stats_collection_enabled()
    }

    #[cfg(feature = "stats")]
    pub fn stats(&self) -> crate::stats::StoreStats {
        self.inner.store_stats()
    }

    #[cfg(feature = "stats")]
    pub fn reset_stats(&self) {
        self.inner.reset_stats();
    }

    #[cfg(feature = "stats")]
    pub fn print_stats(&self) {
        let _ = self.write_stats(&mut std::io::stderr().lock());
    }

    #[cfg(feature = "stats")]
    pub fn write_stats(&self, w: &mut (impl std::io::Write + ?Sized)) -> std::io::Result<()> {
        write!(w, "{}", self.stats())
    }

    #[cfg(feature = "stats")]
    pub fn read_cache_stats(&self) -> Option<crate::stats::ReadCacheStats> {
        self.inner.read_cache_stats()
    }

    #[cfg(feature = "stats")]
    pub fn hash_index_op_stats(&self) -> crate::stats::HashIndexOpStats {
        self.inner.hash_index_op_stats()
    }

    #[cfg(feature = "stats")]
    pub fn io_stats(&self) -> Option<crate::stats::IoStats> {
        self.inner.io_stats()
    }

    pub(in crate::store) fn validate_store_config(config: &StoreConfig) -> std::io::Result<()> {
        if !config.index_buckets.is_power_of_two() || config.index_buckets > i32::MAX as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "index_buckets must be a power of two in 1..=i32::MAX",
            ));
        }
        if config.max_sessions > MAX_CONFIGURABLE_SLOTS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "max_sessions ({}) exceeds maximum {}",
                    config.max_sessions, MAX_CONFIGURABLE_SLOTS
                ),
            ));
        }
        config.log.validate()?;
        if let Some(ref cache) = config.read_cache {
            cache.log.validate()?;
        }
        config.device.validate()?;
        if let Some(compaction) = config.auto_compaction {
            compaction.validate()?;
        }
        Ok(())
    }

    /// Opens local storage for a configured filepath, or a memory-only store
    /// for an empty path. When `config.auto_compaction` is `Some`, starts
    /// background compaction automatically and stops it cleanly on `Drop`.
    pub fn open(mut config: StoreConfig) -> std::io::Result<Self> {
        Self::validate_store_config(&config)?;
        if config.checkpoint_dir.is_none() {
            config.checkpoint_dir = config.filepath.clone();
        }
        let device: Arc<dyn Device> = match config.filepath.as_ref() {
            Some(path) => open_device(path, config.device)?,
            None => Arc::new(NullDevice),
        };
        Ok(Self::with_device(config, device))
    }

    /// Prunes retired checkpoint directories under `checkpoint_dir`, keeping
    /// every token listed in `keep` as well as any currently in-flight
    /// checkpoint. Returns the number of unique checkpoint tokens removed, or
    /// `Ok(0)` for memory-only stores without a `checkpoint_dir`.
    pub fn prune_checkpoints_except(&self, keep: &[Guid]) -> std::io::Result<usize> {
        self.inner.prune_checkpoints_except(keep)
    }

    /// Captures a read-only diagnostic snapshot of epoch lag and slot usage.
    /// Protected slots with `current_epoch - local_epoch >= min_lag` appear in
    /// `lagging_sessions`.
    pub fn epoch_diagnostics(&self, min_lag: u64) -> EpochDiagnostics {
        self.inner.epoch.diagnostics(min_lag)
    }

    /// Returns GUIDs of active user sessions that have not yet finished the
    /// current non-`Rest` state-machine phase (empty when in `Phase::Rest`).
    pub fn pending_phase_sessions(&self) -> Vec<Guid> {
        let state = self.inner.state.load();
        if state.phase == Phase::Rest {
            return Vec::new();
        }
        self.inner.epoch.pending_phase_guids(state.phase as u8)
    }

    /// Non-panicking session admission that waits up to `timeout` for transient
    /// checkpoints, GC, index growth, or full user slots to clear.
    ///
    /// Returns `Err(Status::Aborted)` if recovery is active or a state-machine
    /// action remains active at timeout, or `Err(Status::OutOfMemory)` if user
    /// session slots remain full at timeout.
    pub fn try_start_session_timeout(
        &self,
        timeout: std::time::Duration,
    ) -> Result<Session<'_, K, V>, Status> {
        self.try_start_session_with_guid_timeout(Guid::new(), timeout)
    }

    /// Non-panicking session admission for an explicit `guid`, waiting up to
    /// `timeout` for transient checkpoints/GC/Grow or full slots. Immediately
    /// returns `Err(Status::Aborted)` if `guid` is already active or recovery is
    /// in progress.
    pub fn try_start_session_with_guid_timeout(
        &self,
        guid: Guid,
        timeout: std::time::Duration,
    ) -> Result<Session<'_, K, V>, Status> {
        Session::try_new_timeout(&self.inner, guid, 0, timeout)
    }

    pub fn new(config: StoreConfig) -> Self {
        Self::with_device(config, Arc::new(NullDevice))
    }

    pub fn with_device(config: StoreConfig, device: Arc<dyn Device>) -> Self {
        let read_cache = config.read_cache;
        Self::with_options(
            config,
            device,
            read_cache,
            IndexBucketFormat::Hot7PlusOverflow,
            None,
        )
    }

    /// A store that caches records read from the device in memory.
    pub fn with_read_cache(
        config: StoreConfig,
        device: Arc<dyn Device>,
        read_cache: ReadCacheConfig,
    ) -> Self {
        Self::with_options(
            config,
            device,
            Some(read_cache),
            IndexBucketFormat::Hot7PlusOverflow,
            None,
        )
    }

    pub(in crate::store) fn with_options(
        config: StoreConfig,
        device: Arc<dyn Device>,
        read_cache: Option<ReadCacheConfig>,
        bucket_format: IndexBucketFormat,
        external_index_buckets: Option<u64>,
    ) -> Self {
        Self::with_options_and_bg(
            config,
            device,
            read_cache,
            bucket_format,
            external_index_buckets,
            true,
        )
    }

    pub(in crate::store) fn with_options_and_bg(
        config: StoreConfig,
        device: Arc<dyn Device>,
        read_cache: Option<ReadCacheConfig>,
        bucket_format: IndexBucketFormat,
        external_index_buckets: Option<u64>,
        start_bg: bool,
    ) -> Self {
        let () = Layout::<K, V>::ALIGN_OK;
        if let Some(policy) = config.auto_compaction {
            policy
                .validate()
                .expect("invalid auto compaction configuration");
        }
        let epoch = Arc::new(LightEpoch::with_user_slots(config.max_sessions));
        let auto_compaction_config = config.auto_compaction;
        let auto_budget = auto_compaction_config.map_or(0, |c| c.log_size_budget);
        let record_align = Layout::<K, V>::RECORD_ALIGN as u64;
        let cold =
            bucket_format == IndexBucketFormat::Cold8NoOverflow || external_index_buckets.is_some();
        let cold_blocks = (cold
            && (device.is_direct() || config.device.io_backend == IoBackend::IoUring))
            .then(|| {
                let mut cache =
                    cold_blocks::ColdBlocks::new(config.log, config.device.segment_bits);
                if bucket_format == IndexBucketFormat::Cold8NoOverflow
                    && device.is_direct()
                    && Layout::<K, V>::min_io_size() == cold_blocks::CHUNK_BYTES
                {
                    cache.enable_index(config.log.page_bits);
                    cache.set_index_device(device.clone());
                } else if external_index_buckets.is_some() && device.is_direct() {
                    cache.enable_columns(Layout::<K, V>::min_io_size());
                }
                Arc::new(cache)
            });
        let dirs = config.checkpoint_dir.map(|root| CheckpointDirs { root });
        let (initial_floor, initial_index_ckpt) = match (&dirs, external_index_buckets) {
            (Some(d), None) => {
                let (pair, idx) = d.scan_committed_checkpoints();
                (pair.map_or(Address::MAX, |p| p.log_begin_address), idx)
            }
            _ => (Address::MAX, None),
        };
        let inner = Arc::new(FasterKvCore {
            cold_blocks,
            hlog: HybridLog::with_alignment(
                config.log,
                config.device.pre_allocate,
                record_align,
                epoch.clone(),
                device,
            ),
            read_cache: read_cache
                .map(|config| Box::new(ReadCache::new(config, record_align, epoch.clone()))),
            index: HashIndex::with_format(config.index_buckets, bucket_format),
            epoch,
            state: AtomicSystemState::new(SystemState::rest(1)),
            checkpoint_locks: AtomicPtr::new(std::ptr::null_mut()),
            cpr: Default::default(),
            gc: Default::default(),
            grow: Default::default(),
            truncations: Default::default(),
            dirs,
            checkpoint_dir_gate: std::sync::Mutex::new(()),
            continue_tokens: Default::default(),
            maintenance: Box::new(Maintenance::new(config.log_size_budget)),
            active_guids: Default::default(),
            admission_wait: (std::sync::Mutex::new(0), std::sync::Condvar::new()),
            compaction_scheduled: Default::default(),
            auto_compaction_budget: std::sync::atomic::AtomicU64::new(auto_budget),
            pending_ios: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            max_pending_ios: config.device.max_pending_ios,
            cpr_start_tail: AtomicAddress::new(Address::new(0, FIRST_VALID_OFFSET)),
            cpr_log_committed: std::sync::atomic::AtomicBool::new(false),
            checkpoint_floor: AtomicAddress::new(initial_floor),
            pending_truncate_begin: AtomicAddress::new(Address::new(0, 0)),
            last_index_checkpoint: std::sync::Mutex::new(initial_index_ckpt),
            wal: std::sync::OnceLock::new(),
            has_refresh_callback: std::sync::atomic::AtomicBool::new(false),
            external_index_buckets,
            refresh_callback: std::sync::Mutex::new(None),
            #[cfg(feature = "stats")]
            stats: Box::default(),
            _types: PhantomData,
        });
        let store = Self {
            inner,
            background: std::sync::Mutex::new(None),
            auto_compaction_config,
        };
        if start_bg && auto_compaction_config.is_some() {
            store.start_background_compaction();
        }
        store
    }

    pub(crate) fn start_background_compaction(&self) {
        let Some(policy) = self.auto_compaction_config else {
            return;
        };
        let mut guard = self
            .background
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.is_some() {
            return;
        }
        let weak = Arc::downgrade(&self.inner);
        *guard = Some(AutoCompaction::spawn(policy.check_interval, move || {
            if let Some(core) = weak.upgrade() {
                core.auto_compact_once(&policy);
            }
        }));
    }

    /// Stops and joins any store-owned background compaction worker, releasing
    /// the `background` mutex before blocking on `join()`.
    pub(crate) fn stop_background_compaction(&self) -> bool {
        let worker = self
            .background
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let was_running = worker.is_some();
        drop(worker);
        was_running
    }

    pub(crate) fn core_mut(&mut self) -> &mut FasterKvCore<K, V> {
        self.stop_background_compaction();
        Arc::get_mut(&mut self.inner)
            .expect("exclusive FasterKvCore after stopping background compaction")
    }

    pub(crate) fn recovery_ready(&mut self) -> bool {
        self.core_mut().hlog.recovery_ready()
    }

    /// Starts a session; panics if not in REST or all epoch slots are in use.
    pub fn start_session(&self) -> Session<'_, K, V> {
        self.inner.start_session()
    }

    /// Starts a session with a caller-supplied GUID; panics if not in REST,
    /// all epoch slots are in use, or `guid` is already active.
    pub fn start_session_with_guid(&self, guid: Guid) -> Session<'_, K, V> {
        self.inner.start_session_with_guid(guid)
    }

    /// Starts a session unless an action is running or all epoch slots are used.
    pub fn try_start_session(&self) -> Option<Session<'_, K, V>> {
        self.inner.try_start_session()
    }

    /// Starts a session with a caller-supplied GUID, returning `None` if an
    /// action is running, all epoch slots are used, or `guid` is already active.
    pub fn try_start_session_with_guid(&self, guid: Guid) -> Option<Session<'_, K, V>> {
        self.inner.try_start_session_with_guid(guid)
    }
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    pub(crate) fn num_active_sessions(&self) -> usize {
        self.epoch.num_active_sessions()
    }

    pub(crate) fn pending_ios(&self) -> usize {
        self.pending_ios.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn index_distribution(
        &self,
    ) -> Result<std::collections::BTreeMap<usize, usize>, Status> {
        let slot = self.epoch.reserve_helper().ok_or(Status::OutOfMemory)?;
        self.epoch.protect_and_drain(&slot);
        let distribution = self.index.table().distribution();
        self.epoch.release(slot);
        Ok(distribution)
    }

    pub(crate) fn index_overflow_buckets(&self) -> Result<u64, Status> {
        let slot = self.epoch.reserve_helper().ok_or(Status::OutOfMemory)?;
        self.epoch.protect_and_drain(&slot);
        let count = self.index.overflow_bucket_count();
        self.epoch.release(slot);
        Ok(count)
    }

    pub(crate) fn index_stats(&self) -> Result<IndexStats, Status> {
        let slot = self.epoch.reserve_helper().ok_or(Status::OutOfMemory)?;
        self.epoch.protect_and_drain(&slot);
        let stats = self.index.stats();
        self.epoch.release(slot);
        Ok(stats)
    }

    #[cfg(feature = "stats")]
    pub(crate) fn enable_stats_collection(&self) {
        self.stats.set_enabled(true);
        self.index.enable_stats_collection();
        if let Some(rc) = &self.read_cache {
            rc.enable_stats_collection();
        }
    }

    #[cfg(feature = "stats")]
    pub(crate) fn disable_stats_collection(&self) {
        self.stats.set_enabled(false);
        self.index.disable_stats_collection();
        if let Some(rc) = &self.read_cache {
            rc.disable_stats_collection();
        }
    }

    #[cfg(feature = "stats")]
    pub(crate) fn stats_collection_enabled(&self) -> bool {
        self.stats.enabled()
    }

    #[cfg(feature = "stats")]
    pub(crate) fn store_stats(&self) -> crate::stats::StoreStats {
        self.stats.snapshot(
            self.index.op_stats(),
            self.read_cache.as_ref().map(|rc| rc.stats()),
            self.hlog.device_io_stats(),
        )
    }

    #[cfg(feature = "stats")]
    pub(crate) fn reset_stats(&self) {
        self.stats.reset();
        self.index.reset_op_stats();
        if let Some(rc) = &self.read_cache {
            rc.reset_stats();
        }
        self.hlog.reset_device_io_stats();
    }

    #[cfg(feature = "stats")]
    pub(crate) fn read_cache_stats(&self) -> Option<crate::stats::ReadCacheStats> {
        self.read_cache.as_ref().map(|rc| rc.stats())
    }

    #[cfg(feature = "stats")]
    pub(crate) fn hash_index_op_stats(&self) -> crate::stats::HashIndexOpStats {
        self.index.op_stats()
    }

    #[cfg(feature = "stats")]
    pub(crate) fn io_stats(&self) -> Option<crate::stats::IoStats> {
        self.hlog.device_io_stats()
    }

    pub(crate) fn start_session(&self) -> Session<'_, K, V> {
        Session::new(self, Guid::new(), 0)
    }

    pub(crate) fn start_session_with_guid(&self, guid: Guid) -> Session<'_, K, V> {
        Session::new(self, guid, 0)
    }

    pub(crate) fn try_start_session(&self) -> Option<Session<'_, K, V>> {
        Session::try_new(self, Guid::new(), 0)
    }

    pub(crate) fn try_start_session_with_guid(&self, guid: Guid) -> Option<Session<'_, K, V>> {
        Session::try_new(self, guid, 0)
    }

    /// Invokes any installed refresh callback outside internal store locks.
    #[cold]
    #[inline(never)]
    pub(super) fn invoke_refresh_callback(&self) {
        let cb = {
            let guard = self
                .refresh_callback
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        if let Some(cb) = cb {
            cb();
        }
    }

    /// Wakes any threads blocked in `try_start_session_timeout`.
    /// Acquires only the strict leaf `admission_wait` mutex.
    pub(super) fn notify_admission_waiters(&self) {
        let mut seq = self
            .admission_wait
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *seq = seq.wrapping_add(1);
        self.admission_wait.1.notify_all();
    }

    #[inline]
    pub(in crate::store) fn has_background_reads(&self) -> bool {
        self.cold_blocks
            .as_ref()
            .is_some_and(|cache| cache.has_active_reservations())
    }
}

#[cfg(test)]
mod tests {
    use super::cpr_gate::{EntryVersion, Gate, OpMode};
    use super::ops::Outcome;
    use super::*;
    use crate::log::LogConfig;
    use crate::types::kv::{KeyContext, RmwContext, ValueSlot};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone)]
    struct Increment(u64);
    // SAFETY: The complete fixed-size key is owned and stable.
    unsafe impl KeyContext<u64> for Increment {
        fn key(&self) -> &u64 {
            &self.0
        }
    }
    // SAFETY: Every destination is fully initialized and shared updates are atomic.
    // Copying an immutable source follows the engine's CPR old/new-side exclusion.
    unsafe impl RmwContext<u64, AtomicU64> for Increment {
        fn rmw_initial(&mut self, slot: ValueSlot<'_, AtomicU64>) {
            slot.write(AtomicU64::new(1));
        }
        fn rmw_copy(&mut self, old: &AtomicU64, slot: ValueSlot<'_, AtomicU64>) {
            slot.write(AtomicU64::new(old.load(Ordering::Relaxed) + 1));
        }
        fn rmw_atomic(&mut self, value: &AtomicU64) -> bool {
            value.fetch_add(1, Ordering::Relaxed);
            true
        }
    }

    #[test]
    fn growth_splits_a_resident_tag_collision_without_losing_atomic_updates() {
        let store = FasterKv::<u64, AtomicU64>::new(StoreConfig {
            index_buckets: 16,
            log: LogConfig {
                page_bits: 12,
                memory_pages: 4,
                mutable_fraction: 0.5,
            },
            ..Default::default()
        });
        let mut session = store.start_session();
        let first = 1u64;
        let mask = (0x3fff << 48) | 31;
        let other = (2u64..)
            .find(|key| (key.hash() ^ first.hash()) & mask == 16)
            .unwrap();
        let mut initial = Increment(first);
        assert_eq!(session.rmw(&mut initial, 1), Status::Ok);
        let first_address = store.find_index_address(first.hash()).unwrap();
        let tail = store.tail_address();
        assert_eq!(session.rmw(&mut initial, 2), Status::Ok);
        assert_eq!(store.tail_address(), tail);
        assert_eq!(session.rmw(&mut Increment(other), 3), Status::Ok);
        assert_eq!(store.find_index_address(first.hash()), Some(tail));
        assert!(store.grow_index(None));
        assert!(!store.grow_index(None));
        assert!(session.complete_pending(true));
        assert_eq!(store.index_buckets(), 32);
        assert_eq!(store.find_index_address(first.hash()), Some(first_address));
        assert_eq!(store.find_index_address(other.hash()), Some(tail));
        let end = store.tail_address();
        store.shift_read_only_to(end);
        let epoch = store.epoch().current_epoch();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| store.wait_for_flushes());
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while store.epoch().current_epoch() == epoch && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            let blocked = !waiter.is_finished() && store.epoch().current_epoch() > epoch;
            drop(session);
            assert!(blocked);
            assert_eq!(waiter.join().unwrap(), Ok(()));
        });
        assert!(store.flushed_until_address() >= end);
        let mut records = store.scan_records(
            first_address,
            end,
            crate::store::scan::LogBuffering::UnBuffered,
        );
        for (key, count) in [(first, 2), (other, 1)] {
            let record = records.next_record().unwrap().unwrap();
            assert_eq!(*record.key, key);
            assert_eq!(record.value.unwrap().load(Ordering::Relaxed), count);
        }
        assert!(records.next_record().unwrap().is_none());
    }

    #[test]
    fn prepare_rejects_new_version_published_after_index_snapshot() {
        let store = FasterKv::<u64, AtomicU64>::new(StoreConfig {
            index_buckets: 64,
            log: LogConfig {
                page_bits: 16,
                memory_pages: 16,
                mutable_fraction: 0.5,
            },
            ..StoreConfig::default()
        });
        let slot = store.inner.epoch.reserve_helper().unwrap();
        store.inner.epoch.protect_and_drain(&slot);
        let mut op = Increment(0);
        let hash = op.key_hash();
        let rest = OpMode {
            phase: Phase::Rest,
            plain: true,
            version: 1,
            holds_old: false,
        };
        assert!(matches!(
            store.inner.internal_rmw::<true, false, _>(
                &slot,
                &mut op,
                rest,
                #[cfg(feature = "stats")]
                &mut 0
            ),
            Outcome::Done(Status::Ok)
        ));
        let locks = Box::into_raw(Box::new(CheckpointLocks::new(64)));
        store.inner.checkpoint_locks.store(locks, Ordering::Release);

        // Pause the old request after its index/version snapshot. The new
        // request then publishes under the new-side lock and releases it.
        let observed = store.inner.index.find(hash).unwrap().entry.address();
        let snapshot_version = store
            .inner
            .latest_version(observed, store.inner.hlog.head.load());
        assert_eq!(snapshot_version, EntryVersion::Resident(1));
        let new = OpMode {
            phase: Phase::InProgress,
            plain: false,
            version: 2,
            holds_old: false,
        };
        let prepare = OpMode {
            phase: Phase::Prepare,
            plain: false,
            version: 1,
            holds_old: false,
        };
        let disk_value = AtomicU64::new(1);
        let mut completions = |mode| {
            // SAFETY: `disk_value` stays live for both operations.
            unsafe {
                [
                    store.inner.rmw_from_disk::<true, false, _>(
                        &slot,
                        &mut op,
                        mode,
                        observed,
                        Some((&disk_value, false)),
                        None,
                        #[cfg(feature = "stats")]
                        &mut 0,
                    ),
                    store
                        .inner
                        .insert_rmw_if_head(
                            &slot,
                            &mut op,
                            mode,
                            observed,
                            Some(&disk_value),
                            #[cfg(feature = "stats")]
                            &mut 0,
                        )
                        .0,
                ]
            }
        };
        let (gate, guard) = store.inner.cpr_gate(prepare, hash, snapshot_version);
        assert_eq!(gate, Gate::Normal);
        assert_eq!(store.inner.mark_pending(prepare, hash, guard), Some(true));
        for outcome in completions(new) {
            assert!(matches!(outcome, Outcome::RetryLater { marked: false }));
        }
        store.inner.locks().unwrap().unlock_old(hash);
        let (gate, guard) = store.inner.cpr_gate(new, hash, snapshot_version);
        assert_eq!(gate, Gate::ForceRcu);
        for outcome in completions(prepare) {
            assert!(matches!(outcome, Outcome::Shift));
        }
        drop(guard);
        assert_eq!(
            store.inner.index.find(hash).unwrap().entry.address(),
            observed
        );
        assert!(matches!(
            store.inner.internal_rmw::<true, false, _>(
                &slot,
                &mut op,
                new,
                #[cfg(feature = "stats")]
                &mut 0
            ),
            Outcome::Done(Status::Ok)
        ));
        let newest = store.inner.index.find(hash).unwrap().entry.address();
        assert_eq!(
            store
                .inner
                .latest_version(newest, store.inner.hlog.head.load()),
            EntryVersion::Resident(2)
        );
        let (gate, guard) = store.inner.cpr_gate(prepare, hash, snapshot_version);
        drop(guard);
        // SAFETY: Both initialized records remain protected by the helper slot.
        let old_value = unsafe { store.inner.record(observed).value().load(Ordering::Relaxed) };
        // SAFETY: The new initialized record has the same epoch protection.
        let new_value = unsafe { store.inner.record(newest).value().load(Ordering::Relaxed) };
        store
            .inner
            .checkpoint_locks
            .store(std::ptr::null_mut(), Ordering::Release);
        // SAFETY: No operation retains a lock and this test owns the allocation.
        unsafe { drop(Box::from_raw(locks)) };
        store.inner.epoch.release(slot);
        assert_eq!(
            gate,
            Gate::Shift,
            "stale PREPARE must shift; old value={old_value}, new value={new_value}"
        );
        assert_eq!(old_value, 1);
        assert_eq!(new_value, 2);
    }

    #[test]
    fn try_update_after_refresh_handles_reclaimed_overflow_bucket() {
        let store = FasterKv::<u64, AtomicU64>::new(StoreConfig {
            index_buckets: 1,
            log: LogConfig {
                page_bits: 12,
                memory_pages: 4,
                mutable_fraction: 0.5,
            },
            ..StoreConfig::default()
        });
        let slot_id = store.inner.epoch.reserve_helper().unwrap();
        store.inner.epoch.protect_and_drain(&slot_id);

        // 14 distinct tags in 1 primary bucket => primary (tags 0..7) + 1 overflow bucket (tags 7..14).
        // Tags 0..7 live at page 5; tags 7..14 expire below page 3.
        for tag in 0..14u64 {
            let hash = tag << 48;
            let addr = if tag < 7 {
                Address::new(5, 64 + tag * 8)
            } else {
                Address::new(1, 64 + tag * 8)
            };
            assert!(store.inner.index.find_or_create(hash).try_update(addr));
        }
        assert_eq!(store.inner.index.overflow_bucket_count(), 1);

        let hash_live = 0u64 << 48;
        let hash_expired = 10u64 << 48;
        let slot_live = store.inner.index.find(hash_live).unwrap();
        let slot_expired = store.inner.index.find(hash_expired).unwrap();

        // Reclaim the overflow bucket containing `slot_expired` and drain the epoch
        // so the underlying `Bucket` allocation is physically freed.
        let mut retired = crate::index::RetiredBuckets::default();
        store
            .inner
            .index
            .garbage_collect_chunk(0, Address::new(3, 0), &|a| a, &mut retired);
        assert_eq!(retired.len(), 1);
        store
            .inner
            .index
            .retire_buckets(&store.inner.epoch, retired);
        store.inner.epoch.protect_and_drain(&slot_id);
        let stats = store.inner.index.stats();
        assert_eq!(stats.overflow_buckets, 0);
        assert_eq!(stats.pending_reclaim_overflow_buckets, 0);
        assert_eq!(stats.reclaimed_overflow_buckets, 1);

        // `slot_expired` points into the freed overflow bucket; with `refreshed = true`,
        // `try_update_after_alloc` must not dereference it and must return `false`.
        assert!(!store.inner.try_update_after_alloc(
            slot_expired,
            Address::new(6, 64),
            true,
            || hash_expired,
        ));
        assert!(store.inner.index.find(hash_expired).is_none());

        // `slot_live` is still present with its expected entry; re-resolving succeeds.
        assert!(
            store
                .inner
                .try_update_after_alloc(slot_live, Address::new(6, 128), true, || hash_live)
        );
        assert_eq!(
            store.inner.index.find(hash_live).unwrap().entry.address(),
            Address::new(6, 128)
        );

        store.inner.epoch.release(slot_id);
    }

    #[test]
    fn cpr_gate_and_routed_locks_survive_4096_8192_and_u32_max_versions() {
        let store = FasterKv::<u64, AtomicU64>::new(StoreConfig {
            index_buckets: 64,
            log: LogConfig {
                page_bits: 16,
                memory_pages: 16,
                mutable_fraction: 0.5,
            },
            ..StoreConfig::default()
        });
        let slot = store.inner.epoch.reserve_helper().unwrap();
        store.inner.epoch.protect_and_drain(&slot);

        // Write a resident key at version 1 (older than 4096 and 8191 checkpoints later).
        let mut old_key_op = Increment(11);
        let old_hash = old_key_op.key_hash();
        let rest_v1 = OpMode {
            phase: Phase::Rest,
            plain: true,
            version: 1,
            holds_old: false,
        };
        assert!(matches!(
            store.inner.internal_rmw::<true, false, _>(
                &slot,
                &mut old_key_op,
                rest_v1,
                #[cfg(feature = "stats")]
                &mut 0
            ),
            Outcome::Done(Status::Ok)
        ));
        let old_addr = store.inner.index.find(old_hash).unwrap().entry.address();

        // Advance `cpr_start_tail` past the old record, simulating a later checkpoint start.
        let prepare_tail = store.inner.hlog.tail();
        store.inner.cpr_start_tail.store(prepare_tail);

        let locks = Box::into_raw(Box::new(CheckpointLocks::new(64)));
        store.inner.checkpoint_locks.store(locks, Ordering::Release);

        let missing_hash = Increment(99).key_hash();
        for v in [4095u32, 4096, 4097, 4098, 8191, 8192, 8193, u32::MAX] {
            let v_next = v.wrapping_add(1);
            let prepare = OpMode {
                phase: Phase::Prepare,
                plain: false,
                version: v,
                holds_old: false,
            };
            let in_progress = OpMode {
                phase: Phase::InProgress,
                plain: false,
                version: v_next,
                holds_old: false,
            };
            let wait_pending = OpMode {
                phase: Phase::WaitPending,
                plain: false,
                version: v_next,
                holds_old: false,
            };

            // Both the absent key (`Address::INVALID`) and the ancient v1 resident key
            // must classify as `EntryVersion::Prior`, never trigger spurious `Shift` in
            // PREPARE, and always enforce `CheckpointLocks` + `ForceRcu` in IN_PROGRESS / WAIT_PENDING.
            for (hash, entry) in [(missing_hash, Address::INVALID), (old_hash, old_addr)] {
                let latest = store
                    .inner
                    .latest_version(entry, store.inner.hlog.head.load());
                assert_eq!(latest, EntryVersion::Prior, "v={v}");

                let (gate, old_guard) = store.inner.cpr_gate(prepare, hash, latest);
                assert_eq!(gate, Gate::Normal, "PREPARE must not shift at v={v}");

                // While old_lock is held by `old_guard`, v+1 writers must RetryLater.
                let (ip_gate, _) = store.inner.cpr_gate(in_progress, hash, latest);
                assert_eq!(
                    ip_gate,
                    Gate::RetryLater,
                    "IN_PROGRESS must respect old_lock at v={v}"
                );
                let (wp_gate, _) = store.inner.cpr_gate(wait_pending, hash, latest);
                assert_eq!(
                    wp_gate,
                    Gate::RetryLater,
                    "WAIT_PENDING must respect old_lock at v={v}"
                );

                // Releasing old_guard lets v+1 proceed with ForceRcu (never in-place).
                drop(old_guard);
                let (ip_gate, new_guard) = store.inner.cpr_gate(in_progress, hash, latest);
                assert_eq!(
                    ip_gate,
                    Gate::ForceRcu,
                    "IN_PROGRESS must ForceRcu at v={v}"
                );
                drop(new_guard);
                let (wp_gate, _) = store.inner.cpr_gate(wait_pending, hash, latest);
                assert_eq!(
                    wp_gate,
                    Gate::ForceRcu,
                    "WAIT_PENDING must ForceRcu at v={v}"
                );
            }

            // Evicted in-checkpoint entry does NOT shift while global state is still in
            // PREPARE (no v+1 writer can exist yet), and shifts once global state reaches IN_PROGRESS.
            store.inner.state.store(SystemState {
                action: Action::CheckpointFull,
                phase: Phase::Prepare,
                version: v,
                generation: 1,
            });
            assert!(!store.inner.entry_requires_shift(EntryVersion::Evicted, v));
            store.inner.state.store(SystemState {
                action: Action::CheckpointFull,
                phase: Phase::InProgress,
                version: v_next,
                generation: 1,
            });
            assert!(store.inner.entry_requires_shift(EntryVersion::Evicted, v));
            assert!(EntryVersion::Evicted.is_older_than(v_next));
            // In-checkpoint entry stamped with v vs v+1 matches exact dual-version semantics.
            assert!(
                !store
                    .inner
                    .entry_requires_shift(EntryVersion::Resident(v & 0x1FFF), v)
            );
            assert!(
                store
                    .inner
                    .entry_requires_shift(EntryVersion::Resident(v_next & 0x1FFF), v)
            );
            assert!(EntryVersion::Resident(v & 0x1FFF).is_older_than(v_next));
            assert!(!EntryVersion::Resident(v_next & 0x1FFF).is_older_than(v_next));
        }
        store.inner.state.store(SystemState::rest(1));

        store
            .inner
            .checkpoint_locks
            .store(std::ptr::null_mut(), Ordering::Release);
        // SAFETY: No operation retains a lock and this test owns the allocation.
        unsafe { drop(Box::from_raw(locks)) };
        store.inner.epoch.release(slot);
    }
}
