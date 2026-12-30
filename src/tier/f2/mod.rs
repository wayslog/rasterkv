//! Two-tier hot/cold F2 key-value engine coordinating hot-to-cold migration,
//! routed cross-tier reads/RMWs, and joint two-phase checkpoints.

mod batch;
pub(crate) mod checkpoint;
pub mod compact;
pub mod config;
mod migrate;
mod routed_rmw;
pub mod session;
#[cfg(test)]
mod test_device;

pub use checkpoint::{
    DEFAULT_LAZY_COMPACTION_WAIT, DEFAULT_MAX_COMPLETED_SESSIONS, F2CheckpointPhase,
};
pub use compact::F2CompactionOptions;
pub use config::F2Config;
pub use session::{F2Session, PausedF2Session};

use crate::common::epoch::EpochDiagnostics;
use crate::common::notify::{ContinuationQueue, PendingNotifier};
use crate::common::reclaim::ReclaimTracker;
use crate::index::IndexStats;
use crate::store::auto_compact::{AutoCompaction, AutoCompactionConfig};
use crate::store::session::admit::AdmitErr;
use crate::store::{FasterKv, RefreshCallback, Status};
use crate::tier::cold_store::ColdStore;
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

/// Index chain-head bucket histograms for both layers of an [`F2Kv`] store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F2IndexDistribution {
    pub hot: BTreeMap<usize, usize>,
    pub cold: BTreeMap<usize, usize>,
}

/// Epoch diagnostics across all three underlying [`F2Kv`] stores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct F2EpochDiagnostics {
    pub hot: EpochDiagnostics,
    pub cold_data: EpochDiagnostics,
    pub cold_index: EpochDiagnostics,
}

/// Shared core state of an [`F2Kv`] store, held in an `Arc` so store-owned
/// background compaction and concurrent checkpoint workers can reference it
/// without `Arc` cycles.
pub(crate) struct F2KvCore<K: Key, V: Value> {
    pub(in crate::tier::f2) hot: FasterKv<K, V>,
    pub(in crate::tier::f2) cold: ColdStore<K, V>,
    pub(in crate::tier::f2) maintenance: Mutex<()>,
    pub(in crate::tier::f2) hot_cut: RwLock<()>,
    pub(in crate::tier::f2) reclaim: ReclaimTracker,
    pub(in crate::tier::f2) persistent: Option<checkpoint::Persistence>,
    pub(in crate::tier::f2) checkpoint: checkpoint::state::F2CheckpointState,
    pub(in crate::tier::f2) session_gate: RwLock<()>,
    pub(in crate::tier::f2) active_user_guids: Mutex<HashSet<Guid>>,
    pub(in crate::tier::f2) hot_compaction: Option<AutoCompactionConfig>,
    pub(in crate::tier::f2) cold_compaction: Option<AutoCompactionConfig>,
    pub(in crate::tier::f2) hot_memory_only: bool,
    pub(in crate::tier::f2) ready: bool,
    pub(in crate::tier::f2) compaction_scheduled: AtomicUsize,
    pub(in crate::tier::f2) hot_budget: AtomicU64,
    pub(in crate::tier::f2) cold_budget: AtomicU64,
    #[cfg(feature = "stats")]
    pub(in crate::tier::f2) maintenance_stats: crate::stats::MaintenanceStatsCounters,
}

pub struct F2Kv<K: Key, V: Value> {
    pub(in crate::tier::f2) inner: Arc<F2KvCore<K, V>>,
    pub(in crate::tier::f2) background: Mutex<Option<AutoCompaction>>,
    pub(in crate::tier::f2) checkpoint_worker: Mutex<Option<JoinHandle<()>>>,
}

impl<K: Key, V: Value> Drop for F2Kv<K, V> {
    fn drop(&mut self) {
        self.stop_background_compaction();
        self.inner.checkpoint.abort_lazy_for_drop();
        if let Some(handle) = self
            .checkpoint_worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = handle.join();
        }
    }
}

impl<K: Key, V: Value> F2Kv<K, V> {
    /// Combines a hot store with a cold data store.
    ///
    /// Stops any standalone background compaction worker on `hot` so F2
    /// coordinates hot-to-cold migration and joint checkpoints exclusively.
    pub fn new(hot: FasterKv<K, V>, cold: ColdStore<K, V>) -> Self {
        hot.stop_background_compaction();
        let hot_budget = hot.maintenance_budget();
        let slot_capacity = hot
            .user_slot_capacity()
            .min(cold.data_store().user_slot_capacity())
            .min(cold.cold_index().epoch_user_capacity());
        Self {
            inner: Arc::new(F2KvCore {
                hot,
                cold,
                maintenance: Mutex::new(()),
                hot_cut: RwLock::new(()),
                reclaim: ReclaimTracker::new(slot_capacity),
                persistent: None,
                checkpoint: checkpoint::state::F2CheckpointState::default(),
                session_gate: RwLock::new(()),
                active_user_guids: Mutex::default(),
                hot_compaction: None,
                cold_compaction: None,
                hot_memory_only: false,
                ready: true,
                compaction_scheduled: AtomicUsize::new(0),
                hot_budget: AtomicU64::new(hot_budget),
                cold_budget: AtomicU64::new(0),
                #[cfg(feature = "stats")]
                maintenance_stats: crate::stats::MaintenanceStatsCounters::default(),
            }),
            background: Mutex::new(None),
            checkpoint_worker: Mutex::new(None),
        }
    }

    pub(super) fn start_background_compaction(&self) {
        let hot = self.inner.hot_compaction;
        let cold = self.inner.cold_compaction;
        if hot.is_none() && cold.is_none() {
            return;
        }
        let mut guard = self
            .background
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.is_some() {
            return;
        }
        let interval = hot
            .iter()
            .chain(cold.iter())
            .map(|config| config.check_interval)
            .min()
            .expect("at least one compaction policy");
        let weak = Arc::downgrade(&self.inner);
        let now = std::time::Instant::now();
        let mut hot_due = now;
        let mut cold_due = now;
        *guard = Some(AutoCompaction::spawn(interval, move || {
            let Some(core) = weak.upgrade() else {
                return;
            };
            let now = std::time::Instant::now();
            if let Some(config) = hot
                && now >= hot_due
            {
                core.auto_compact_layer(&config, true);
                hot_due = now + config.check_interval;
            }
            if let Some(config) = cold
                && now >= cold_due
            {
                core.auto_compact_layer(&config, false);
                cold_due = now + config.check_interval;
            }
        }));
    }

    /// Stops and joins any store-owned background compaction worker, dropping
    /// the mutex guard before blocking on `join()`.
    pub(super) fn stop_background_compaction(&self) -> bool {
        let worker = self
            .background
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let was_running = worker.is_some();
        drop(worker);
        was_running
    }

    pub(crate) fn core_mut(&mut self) -> &mut F2KvCore<K, V> {
        self.stop_background_compaction();
        // Let any acknowledged concurrent checkpoint finish cleanly without
        // waiting out the remaining lazy compaction window.
        self.inner.checkpoint.wake_lazy_for_core_mut();
        if let Some(handle) = self
            .checkpoint_worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = handle.join();
        }
        self.inner.checkpoint.clear_core_mut_wake();
        Arc::get_mut(&mut self.inner)
            .expect("exclusive F2KvCore after stopping background compaction and checkpoint worker")
    }

    /// Combined hot and cold data log size in bytes (matching C++ `F2Kv::Size`).
    pub fn log_size(&self) -> u64 {
        self.inner.log_size()
    }

    /// Hot log size in bytes between begin and tail.
    pub fn hot_log_size(&self) -> u64 {
        self.inner.hot_log_size()
    }

    /// Cold data log size in bytes between begin and tail.
    pub fn cold_log_size(&self) -> u64 {
        self.inner.cold_log_size()
    }

    /// Active sessions across the hot and cold stores (matching C++ `F2Kv::NumActiveSessions`).
    pub fn num_active_sessions(&self) -> usize {
        self.inner.num_active_sessions()
    }

    /// Number of asynchronous read I/Os currently in flight across the hot and cold stores.
    pub fn pending_ios(&self) -> usize {
        self.inner.pending_ios()
    }

    /// Waits for all already-initiated read-only page flushes across both hot
    /// and cold stores to reach their backing devices.
    pub fn wait_for_flushes(&self) -> Result<(), Status> {
        self.inner.hot.wait_for_flushes()?;
        self.inner.cold.wait_for_flushes()
    }

    /// Bucket chain-head histograms for both hot and cold indexes (matching C++ `DumpDistribution`).
    pub fn index_distribution(&self) -> Result<F2IndexDistribution, Status> {
        self.inner.index_distribution()
    }

    /// Point-in-time structural and reclamation counters for the hot hash index.
    pub fn hot_index_stats(&self) -> Result<IndexStats, Status> {
        self.inner.hot.index_stats()
    }

    /// Returns `true` if this two-tier store was opened with the Group-Commit WAL enabled.
    #[inline]
    pub fn wal_enabled(&self) -> bool {
        self.inner.hot.wal_enabled()
    }

    /// Returns the highest durably `fdatasync`'d WAL LSN, or `None` when WAL is disabled.
    #[inline]
    pub fn wal_durable_lsn(&self) -> Option<u64> {
        self.inner.hot.wal_durable_lsn()
    }

    /// Flush all frames assigned before this call, including buffered write
    /// batches. Returns zero when this store has no WAL.
    pub fn sync_wal(&self) -> std::io::Result<u64> {
        self.inner.hot.sync_wal()
    }

    #[cfg(feature = "stats")]
    pub fn enable_stats_collection(&self) {
        self.inner.hot.enable_stats_collection();
        self.inner.cold.enable_stats_collection();
    }

    #[cfg(feature = "stats")]
    pub fn disable_stats_collection(&self) {
        self.inner.hot.disable_stats_collection();
        self.inner.cold.disable_stats_collection();
    }

    #[cfg(feature = "stats")]
    pub fn stats_collection_enabled(&self) -> bool {
        self.inner.hot.stats_collection_enabled()
    }

    /// Cumulative number of completed or un-resumed session serial entries
    /// evicted from `SessionHistory` due to `F2Config::max_completed_sessions`.
    /// Always available (independent of `--features stats` and not cleared by
    /// `reset_stats()`).
    pub fn session_history_evictions(&self) -> u64 {
        self.inner.persistent.as_ref().map_or(0, |p| {
            p.sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .evicted_count()
        })
    }

    #[cfg(feature = "stats")]
    pub fn stats(&self) -> crate::stats::F2Stats {
        crate::stats::F2Stats {
            hot: self.inner.hot.stats(),
            cold: self.inner.cold.stats(),
            maintenance: self.inner.maintenance_stats.snapshot(),
            session_history_evictions: self.session_history_evictions(),
        }
    }

    #[cfg(feature = "stats")]
    pub fn reset_stats(&self) {
        self.inner.hot.reset_stats();
        self.inner.cold.reset_stats();
        self.inner.maintenance_stats.reset();
    }

    #[cfg(feature = "stats")]
    pub fn print_stats(&self) {
        let _ = self.write_stats(&mut std::io::stderr().lock());
    }

    #[cfg(feature = "stats")]
    pub fn write_stats(&self, w: &mut (impl std::io::Write + ?Sized)) -> std::io::Result<()> {
        write!(w, "{}", self.stats())
    }

    /// True if either the hot or cold layer has a configured size budget (`> 0`)
    /// and its current log size has reached or exceeded it.
    pub fn hlog_max_size_reached(&self) -> bool {
        self.inner.hlog_max_size_reached()
    }

    /// True while an automatic background F2 compaction cycle is in progress.
    pub fn auto_compaction_scheduled(&self) -> bool {
        self.inner.auto_compaction_scheduled()
    }

    /// Waits until any in-progress automatic background F2 compaction finishes.
    ///
    /// Callers holding an active `F2Session` with pending disk reads should use
    /// `F2Session::complete_pending_compactions()` to drain pending I/O while waiting.
    pub fn complete_pending_compactions(&self) {
        self.inner.complete_pending_compactions()
    }

    /// Installs or clears a callback invoked at the end of hot-tier `Session::refresh`
    /// (forwarding to [`FasterKv::set_refresh_callback`]).
    pub fn set_refresh_callback(&self, callback: Option<RefreshCallback>) {
        self.inner.hot.set_refresh_callback(callback);
    }

    /// Read-only accessor for the underlying hot [`FasterKv`] store.
    ///
    /// Mutating the hot store directly bypasses F2 invariants (forced-tombstone
    /// deletes, cross-tier RMW promotion, hot-read-cache cold caching, and
    /// joint-checkpoint session tracking). Prefer [`F2Session`] for normal
    /// operations and use this accessor for inspection, scanning, or diagnostics.
    pub fn hot_store(&self) -> &FasterKv<K, V> {
        &self.inner.hot
    }

    /// Read-only accessor for the underlying [`ColdStore`].
    ///
    /// Mutating the cold store directly bypasses F2 routing, hot tombstone
    /// shadowing, hot read-cache invalidation, and joint-checkpoint coordination.
    /// Prefer [`F2Session`] for normal operations and use this accessor for
    /// inspection or diagnostics.
    pub fn cold_store(&self) -> &ColdStore<K, V> {
        &self.inner.cold
    }

    /// Starts an F2 user session; panics if unrecovered, not in REST, or slots exhausted.
    pub fn start_session(&self) -> F2Session<'_, K, V> {
        self.try_start_session()
            .expect("F2 sessions start only when ready in REST with available slots")
    }

    /// Starts an F2 user session with a caller-supplied GUID; panics if unrecovered,
    /// not in REST, slots exhausted, or `guid` is already active.
    pub fn start_session_with_guid(&self, guid: Guid) -> F2Session<'_, K, V> {
        self.try_start_session_with_guid(guid).expect(
            "F2 sessions start only when ready in REST with a unique GUID and available slots",
        )
    }

    pub fn try_start_session(&self) -> Option<F2Session<'_, K, V>> {
        self.inner.start_session_inner(Guid::new(), 0, true)
    }

    /// Starts an F2 user session with a caller-supplied GUID, returning `None` if
    /// unrecovered, not in REST, slots exhausted, or `guid` is already active.
    pub fn try_start_session_with_guid(&self, guid: Guid) -> Option<F2Session<'_, K, V>> {
        self.inner.start_session_inner(guid, 0, true)
    }

    /// Non-panicking F2 user session admission waiting up to `timeout` for any
    /// in-flight `checkpoint_async` (including lazy compaction window) or full
    /// session slots to clear.
    pub fn try_start_session_timeout(
        &self,
        timeout: Duration,
    ) -> Result<F2Session<'_, K, V>, Status> {
        self.inner.start_session_timeout(Guid::new(), 0, timeout)
    }

    /// Non-panicking F2 user session admission for an explicit `guid`, waiting up
    /// to `timeout` for transient checkpoints or full slots. Immediately returns
    /// `Err(Status::Aborted)` if the store is unrecovered or `guid` is already active.
    pub fn try_start_session_with_guid_timeout(
        &self,
        guid: Guid,
        timeout: Duration,
    ) -> Result<F2Session<'_, K, V>, Status> {
        self.inner.start_session_timeout(guid, 0, timeout)
    }

    /// Captures read-only epoch diagnostics across hot, cold data, and cold index stores.
    pub fn epoch_diagnostics(&self, min_lag: u64) -> F2EpochDiagnostics {
        F2EpochDiagnostics {
            hot: self.inner.hot.epoch_diagnostics(min_lag),
            cold_data: self.inner.cold.data_store().epoch_diagnostics(min_lag),
            cold_index: self.inner.cold.cold_index().epoch_diagnostics(min_lag),
        }
    }

    /// Returns user session GUIDs currently stalling an in-flight `checkpoint_async`
    /// (covering hot CPR barriers, cold CPR barriers, and pending `LogCallback`
    /// delivery). Returns empty when `checkpoint_phase() == F2CheckpointPhase::Rest`.
    pub fn checkpoint_pending_sessions(&self) -> Vec<Guid> {
        self.inner.checkpoint_pending_sessions()
    }

    /// Resumes a user session from the recovered checkpoint prefix.
    pub fn continue_session(&self, guid: Guid) -> Option<(F2Session<'_, K, V>, u64)> {
        self.inner.continue_session(guid)
    }
}

impl<K: Key, V: Value> F2KvCore<K, V> {
    pub(super) fn log_size(&self) -> u64 {
        self.hot_log_size() + self.cold_log_size()
    }

    pub(super) fn hot_log_size(&self) -> u64 {
        self.hot.log_size()
    }

    pub(super) fn cold_log_size(&self) -> u64 {
        self.cold.log_size()
    }

    pub(super) fn num_active_sessions(&self) -> usize {
        self.hot
            .num_active_sessions()
            .max(self.cold.num_active_sessions())
    }

    pub(super) fn pending_ios(&self) -> usize {
        self.hot.pending_ios() + self.cold.pending_ios()
    }

    pub(super) fn index_distribution(&self) -> Result<F2IndexDistribution, Status> {
        Ok(F2IndexDistribution {
            hot: self.hot.index_distribution()?,
            cold: self.cold.index_distribution()?,
        })
    }

    pub(super) fn hlog_max_size_reached(&self) -> bool {
        let hot_budget = self
            .hot_budget
            .load(Ordering::Relaxed)
            .max(self.hot_compaction.map_or(0, |c| c.log_size_budget));
        let cold_budget = self
            .cold_budget
            .load(Ordering::Relaxed)
            .max(self.cold_compaction.map_or(0, |c| c.log_size_budget));
        (hot_budget > 0 && self.hot_log_size() >= hot_budget)
            || (cold_budget > 0 && self.cold_log_size() >= cold_budget)
            || self.hot.hlog_max_size_reached()
    }

    pub(super) fn auto_compaction_scheduled(&self) -> bool {
        self.compaction_scheduled.load(Ordering::Acquire) > 0
    }

    pub(super) fn complete_pending_compactions(&self) {
        while self.auto_compaction_scheduled() {
            std::thread::yield_now();
        }
    }

    pub(super) fn start_session_inner(
        &self,
        guid: Guid,
        serial: u64,
        user: bool,
    ) -> Option<F2Session<'_, K, V>> {
        self.start_session_result(guid, serial, user).ok()
    }

    pub(super) fn start_session_timeout(
        &self,
        guid: Guid,
        serial: u64,
        timeout: Duration,
    ) -> Result<F2Session<'_, K, V>, Status> {
        let deadline = std::time::Instant::now().checked_add(timeout);
        loop {
            let seq = self.checkpoint.admission_seq();
            let err = match self.start_session_result(guid, serial, true) {
                Ok(session) => return Ok(session),
                Err(AdmitErr::Permanent(status)) => {
                    return Err(status);
                }
                Err(AdmitErr::Busy) => Status::Aborted,
                Err(AdmitErr::SlotsFull) => Status::OutOfMemory,
            };
            let wait = match deadline {
                Some(dl) => {
                    let Some(rem) = dl.checked_duration_since(std::time::Instant::now()) else {
                        return Err(err);
                    };
                    if rem.is_zero() {
                        return Err(err);
                    }
                    rem.min(Duration::from_millis(5))
                }
                None => Duration::from_millis(5),
            };
            self.checkpoint.wait_admission_change(seq, wait);
        }
    }

    fn start_session_result(
        &self,
        guid: Guid,
        serial: u64,
        user: bool,
    ) -> Result<F2Session<'_, K, V>, AdmitErr> {
        if user {
            let _gate = self
                .session_gate
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            if !self.ready {
                return Err(AdmitErr::Permanent(Status::Aborted));
            }
            if self.checkpoint.phase() != F2CheckpointPhase::Rest {
                return Err(AdmitErr::Busy);
            }
            if self
                .active_user_guids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&guid)
            {
                return Err(AdmitErr::Permanent(Status::Aborted));
            }
            self.start_session_unlocked_result(guid, serial, true)
        } else {
            if !self.ready {
                return Err(AdmitErr::Permanent(Status::Aborted));
            }
            self.start_session_unlocked_result(guid, serial, false)
        }
    }

    fn start_session_unlocked(
        &self,
        guid: Guid,
        serial: u64,
        user: bool,
    ) -> Option<F2Session<'_, K, V>> {
        self.start_session_unlocked_result(guid, serial, user).ok()
    }

    fn start_session_unlocked_result(
        &self,
        guid: Guid,
        serial: u64,
        user: bool,
    ) -> Result<F2Session<'_, K, V>, AdmitErr> {
        let pin_slot = if user {
            let Some(idx) = self.reclaim.reserve() else {
                return Err(AdmitErr::SlotsFull);
            };
            Some(idx)
        } else {
            None
        };
        let mut hot = match self
            .hot
            .try_start_session_with_guid_serial_result(guid, serial)
        {
            Ok(session) => session,
            Err(err) => {
                if let Some(idx) = pin_slot {
                    self.reclaim.release(idx);
                }
                return Err(err);
            }
        };
        let buckets = hot.bucket_hint();
        hot.park_epoch();
        let mut cold = match self.cold.try_start_session_with_guid_result(guid) {
            Ok(session) => session,
            Err(err) => {
                if let Some(idx) = pin_slot {
                    self.reclaim.release(idx);
                }
                return Err(err);
            }
        };
        if let Some(idx) = pin_slot {
            let slot = self.reclaim.slot(idx);
            hot.set_disk_pin(slot.hot_pin());
            cold.set_disk_pins(slot.cold_data_pin(), slot.cold_index_pin());
        }
        let notifier = Arc::new(PendingNotifier::default());
        hot.set_notifier(notifier.clone());
        cold.set_notifier(notifier.clone());
        if user {
            self.active_user_guids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(guid);
        }
        Ok(F2Session {
            buckets,
            store: self,
            guid,
            user,
            hot: Some(hot),
            cold: Some(cold),
            hot_cut: &self.hot_cut,
            pin_slot,
            in_complete_pending: false,
            history: self
                .persistent
                .as_ref()
                .filter(|_| user)
                .map(|p| &p.sessions),
            ready: ContinuationQueue::default(),
            notifier,
        })
    }

    pub(super) fn try_truncate_logs(&self) {
        let mut last_truncated = self
            .reclaim
            .truncate_state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.reclaim
            .deferred_truncate
            .store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        let min_pins = self.reclaim.min_pins();
        let floor = self.checkpoint_floor();
        let logs = [
            self.hot.hlog(),
            self.cold.data_store().hlog(),
            self.cold.cold_index().log(),
        ];
        let mut all_caught_up = true;
        for (i, log) in logs.into_iter().enumerate() {
            let desired_before_flush = log.begin.load().min(floor[i]);
            let desired = desired_before_flush.min(log.flushed_until());
            let unconstrained = desired.min(min_pins[i]);
            let mut safe_target = unconstrained;
            if i == 2 && safe_target > last_truncated[i] {
                let read_floor = self.cold.cold_index().pending_read_floor();
                if read_floor < safe_target {
                    self.cold.cold_index().defer_truncate_to(unconstrained);
                    safe_target = read_floor;
                }
            }
            if safe_target > last_truncated[i] {
                log.truncate(safe_target, Box::new(|_| {}));
                last_truncated[i] = safe_target;
            }
            if safe_target < desired_before_flush {
                all_caught_up = false;
            }
        }
        if all_caught_up {
            self.reclaim
                .deferred_truncate
                .store(false, Ordering::Release);
        }
    }

    pub(super) fn continue_session(&self, guid: Guid) -> Option<(F2Session<'_, K, V>, u64)> {
        let _gate = self
            .session_gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.ready || self.checkpoint.phase() != F2CheckpointPhase::Rest {
            return None;
        }
        let mut history = self
            .persistent
            .as_ref()?
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let serial = *history.resumable.get(&guid)?;
        let session = self.start_session_unlocked(guid, serial, true)?;
        history.resumable.remove(&guid);
        Some((session, serial))
    }
}
