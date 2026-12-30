//! The WAL boundary owns recovery, publication ordering and checkpoint cuts.
//! No runtime write path requires a WalCodec bound on the store itself.

mod batch;
pub(in crate::store) use batch::BatchWalGuard;

use super::checkpoint_dirs::{CheckpointRank, CommittedCheckpointPair};
use super::state::{Action, Phase, SystemState};
use super::{FasterKv, FasterKvCore, StoreConfig};
use crate::codec::wire::invalid;
use crate::common::epoch::SlotId;
use crate::device::{Device, open_device};
use crate::index::{IndexBucketFormat, Slot};
use crate::types::address::Address;
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use crate::types::options::DeleteOptions;
use crate::types::record::Record;
use crate::types::status::Status;
use crate::types::wal_codec::{WalCodec, WalReplayDelete, WalReplayUpsert, encode_wal_record_ptr};
use crate::wal::{
    WalCheckpointRef, WalConfig, WalEngine, WalOpKind, WalOpenState, WalRecoverySummary,
    create_dir_all_durable,
};
use std::io;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard};

#[derive(Clone, Copy)]
pub(crate) enum WalCheckpointPolicy {
    AutoSingleTier,
    DeferredJoint,
}

pub(in crate::store) struct StoreWal<K: Key, V: Value> {
    engine: Arc<WalEngine>,
    encode_key: unsafe fn(*const K, &mut Vec<u8>),
    encode_val: unsafe fn(*const V, &mut Vec<u8>),
    cut_policy: WalCheckpointPolicy,
}

/// No reference to the stripe, the store or a protected epoch can escape in
/// this ticket. A no-op ticket is the entire non-WAL acknowledgement path.
#[must_use]
pub(in crate::store) struct WalSyncTicket(Option<NonZeroU64>);

const _: () = assert!(size_of::<WalSyncTicket>() == 8);

impl WalSyncTicket {
    #[inline(always)]
    pub(in crate::store) fn noop() -> Self {
        Self(None)
    }

    #[inline(always)]
    pub(in crate::store) fn is_noop(&self) -> bool {
        self.0.is_none()
    }

    /// Used after a cross-tier publication has retired its hot reservation.
    pub(in crate::store) fn wait_parked<K: Key, V: Value>(
        self,
        store: &FasterKvCore<K, V>,
        status: Status,
    ) -> Status {
        if let Some(lsn) = self.0
            && store
                .active_wal()
                .expect("live WAL ticket")
                .engine
                .wait_durable(lsn.get())
                .is_err()
        {
            return Status::IoError;
        }
        status
    }

    /// A successful publication can retire a pending old-side mark before
    /// waiting. Park epoch protection for the whole group-commit wait.
    #[inline]
    pub(in crate::store) fn wait<K: Key, V: Value>(
        self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
        hash: u64,
        pending_marked: Option<&mut bool>,
    ) -> Status {
        if self.is_noop() {
            return Status::Ok;
        }
        if let Some(marked) = pending_marked
            && std::mem::take(marked)
        {
            store.locks().expect("marked WAL write").unlock_old(hash);
        }
        self.wait_outside_epoch(store, slot)
    }

    #[cold]
    #[inline(never)]
    fn wait_outside_epoch<K: Key, V: Value>(
        self,
        store: &FasterKvCore<K, V>,
        slot: &SlotId,
    ) -> Status {
        struct Restore<'a, K: Key, V: Value>(&'a FasterKvCore<K, V>, &'a SlotId);
        impl<K: Key, V: Value> Drop for Restore<'_, K, V> {
            fn drop(&mut self) {
                self.0.epoch.protect(self.1);
                std::sync::atomic::fence(Ordering::SeqCst);
            }
        }
        let _restore = store.epoch.is_protected(slot).then(|| {
            store.epoch.unprotect(slot);
            Restore(store, slot)
        });
        self.wait_parked(store, Status::Ok)
    }
}

/// In-place updates can invalidate a staged RMW value without changing
/// its address. This stamp is local to a running engine and is never logged.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::store) struct WalStripeStamp(u64);

/// The private constructor ties recording a post-image to ownership of its
/// stripe. Returning a ticket consumes this guard and releases the mutex.
pub(in crate::store) struct WalStripeGuard<'a, K: Key, V: Value> {
    wal: &'a StoreWal<K, V>,
    sequence: MutexGuard<'a, u64>,
}

impl<'a, K: Key, V: Value> WalStripeGuard<'a, K, V> {
    fn lock(wal: &'a StoreWal<K, V>, hash: u64) -> Self {
        Self {
            wal,
            sequence: wal.engine.lock_stripe(hash),
        }
    }

    /// # Safety
    /// The complete initialized record belongs to the locked stripe and
    /// remains protected by the caller's epoch through this call.
    pub(in crate::store) unsafe fn upsert(
        self,
        version: u32,
        record: Record<K, V>,
    ) -> WalSyncTicket {
        // SAFETY: The caller protects both inline allocations.
        unsafe { self.record(version, WalOpKind::Upsert, record) }
    }

    /// # Safety
    /// The tombstone belongs to the locked stripe and its complete key
    /// remains protected by the caller's epoch through this call.
    pub(in crate::store) unsafe fn delete(
        self,
        version: u32,
        force_tombstone: bool,
        record: Record<K, V>,
    ) -> WalSyncTicket {
        // SAFETY: Delete frames only encode the key.
        unsafe { self.record(version, WalOpKind::Delete { force_tombstone }, record) }
    }

    /// # Safety
    /// The key and any live value are complete, aligned and epoch-protected.
    unsafe fn record(
        mut self,
        version: u32,
        kind: WalOpKind,
        record: Record<K, V>,
    ) -> WalSyncTicket {
        *self.sequence = self.sequence.wrapping_add(1);
        let lsn = self.wal.engine.enqueue_record(
            version,
            kind,
            &mut |buf| {
                // SAFETY: The caller protects the complete key allocation.
                unsafe { (self.wal.encode_key)(record.key_ptr(), buf) };
            },
            &mut |buf| {
                if kind == WalOpKind::Upsert {
                    // SAFETY: Only a live, protected post-image is encoded.
                    unsafe { (self.wal.encode_val)(record.value_ptr(), buf) };
                }
            },
        );
        WalSyncTicket(Some(NonZeroU64::new(lsn).expect("WAL LSNs start at one")))
    }
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    #[inline(always)]
    pub(in crate::store) fn active_wal(&self) -> Option<&StoreWal<K, V>> {
        self.wal.get().map(Arc::as_ref)
    }

    #[inline(always)]
    pub(in crate::store) fn has_poisoned_wal(&self) -> bool {
        self.active_wal().is_some_and(|w| w.engine.is_poisoned())
    }

    /// Take a short observation before the context stages a source-dependent
    /// value. Neither sizing nor page allocation holds this lock.
    #[inline]
    pub(in crate::store) fn wal_rmw_stamp(&self, enabled: bool, hash: u64) -> WalStripeStamp {
        if enabled && let Some(wal) = self.active_wal() {
            WalStripeStamp(*wal.engine.lock_stripe(self.stripe_hash(hash)))
        } else {
            WalStripeStamp(0)
        }
    }

    /// An intervening publisher may have replaced the observed chain before
    /// this writer acquired its stripe. In that case retry without mutating.
    #[inline(always)]
    pub(in crate::store) fn lock_wal_stripe_in_place(
        &self,
        enabled: bool,
        hash: u64,
        slot: Slot<'_>,
        expected: Address,
    ) -> Result<Option<WalStripeGuard<'_, K, V>>, ()> {
        if enabled && let Some(wal) = self.active_wal() {
            let stripe = WalStripeGuard::lock(wal, self.stripe_hash(hash));
            if wal.engine.is_poisoned()
                || self.skip_read_cache(slot.reload().entry.address()) != expected
            {
                return Err(());
            }
            return Ok(Some(stripe));
        }
        Ok(None)
    }

    /// Serialize the final source read, index CAS and post-image capture.
    /// Allocation and any epoch refresh have completed outside the stripe.
    /// A resident RMW must copy under the same lock as in-place mutations:
    /// those mutations can change its source without changing the index.
    /// Pass the current stamp to the initializer so a changed source can
    /// retry without evaluating a user transform twice on every copy.
    #[inline(always)]
    pub(in crate::store) fn publish_appended_wal_record(
        &self,
        enabled: bool,
        slot: Slot<'_>,
        allocation: (Address, bool),
        hash: impl FnOnce() -> u64,
        initialize: impl FnOnce(WalStripeStamp) -> bool,
        capture: impl FnOnce(WalStripeGuard<'_, K, V>, Record<K, V>) -> WalSyncTicket,
    ) -> Option<WalSyncTicket> {
        let (new_address, refreshed) = allocation;
        if enabled && let Some(wal) = self.active_wal() {
            let hash = hash();
            let stripe = WalStripeGuard::lock(wal, self.stripe_hash(hash));
            if wal.engine.is_poisoned() || !initialize(WalStripeStamp(*stripe.sequence)) {
                return None;
            }
            self.try_update_after_alloc(slot, new_address, refreshed, || hash)
                .then(|| capture(stripe, self.record(new_address)))
        } else {
            (initialize(WalStripeStamp(0))
                && self.try_update_after_alloc(slot, new_address, refreshed, hash))
            .then(WalSyncTicket::noop)
        }
    }
}

struct Cut {
    engine: Arc<WalEngine>,
    lsn: u64,
}

/// A WAL checkpoint cut is owned by exactly one checkpoint attempt. Dropping
/// either stage abandons the cut without advancing the manifest or pruning.
#[derive(Default)]
#[must_use]
pub(crate) struct WalCheckpointCut(Option<Cut>);

#[must_use]
pub(crate) struct PreparedWalCheckpointCut(WalCheckpointCut);

impl WalCheckpointCut {
    fn begin<K: Key, V: Value>(wal: &StoreWal<K, V>) -> Result<Self, Status> {
        wal.engine.check_healthy().map_err(|_| Status::IoError)?;
        Ok(Self(Some(Cut {
            engine: wal.engine.clone(),
            lsn: wal.engine.assigned_lsn(),
        })))
    }

    /// Complete this step before publishing the durable checkpoint metadata.
    pub(crate) fn prepare(self) -> Result<PreparedWalCheckpointCut, Status> {
        if let Some(cut) = &self.0 {
            cut.engine
                .check_healthy()
                .and_then(|()| cut.engine.wait_durable(cut.lsn))
                .map_err(|_| Status::IoError)?;
        }
        Ok(PreparedWalCheckpointCut(self))
    }
}

impl PreparedWalCheckpointCut {
    /// Only published checkpoints may advance the manifest.
    pub(crate) fn commit(
        self,
        index_token: Guid,
        log_token: Guid,
        committed_version: u32,
    ) -> io::Result<()> {
        let WalCheckpointCut(cut) = self.0;
        if let Some(cut) = cut {
            cut.engine.commit_checkpoint(WalCheckpointRef {
                index_token,
                log_token,
                committed_version,
                cut_lsn: cut.lsn,
            })?;
        }
        Ok(())
    }
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    pub(in crate::store) fn begin_auto_cpr_cut(
        &self,
        action: Action,
    ) -> Result<WalCheckpointCut, Status> {
        let Some(wal) = self.active_wal() else {
            return Ok(WalCheckpointCut::default());
        };
        if matches!(wal.cut_policy, WalCheckpointPolicy::AutoSingleTier)
            && matches!(action, Action::CheckpointFull | Action::CheckpointHybridLog)
        {
            WalCheckpointCut::begin(wal)
        } else {
            wal.engine.check_healthy().map_err(|_| Status::IoError)?;
            Ok(WalCheckpointCut::default())
        }
    }
}

pub(crate) fn status_to_io_error(status: Status, context: &str) -> io::Error {
    let kind = match status {
        Status::Corruption => io::ErrorKind::InvalidData,
        Status::NotFound => io::ErrorKind::NotFound,
        Status::InvalidArgument => io::ErrorKind::InvalidInput,
        Status::OutOfMemory => io::ErrorKind::OutOfMemory,
        _ => io::ErrorKind::Other,
    };
    io::Error::new(kind, format!("{context}: {status:?}"))
}

#[inline]
pub(crate) fn map_status<T>(res: Result<T, Status>, context: &str) -> io::Result<T> {
    match res {
        Ok(v) => Ok(v),
        Err(s) => Err(status_to_io_error(s, context)),
    }
}

/// A validated disk checkpoint. Address progress precedes the CPR version in
/// the target-specific rank because C++ recovery can reset that version to 0.
#[derive(Clone, Copy)]
pub(crate) struct WalBaseline<R> {
    pub(crate) index_token: Guid,
    pub(crate) log_token: Guid,
    pub(crate) version: u32,
    pub(crate) rank: R,
}

pub(crate) struct WalBaselines<R> {
    pub(crate) latest: Option<WalBaseline<R>>,
    pub(crate) anchor: Option<WalBaseline<R>>,
}

pub(crate) trait WalRecoveryTarget<K: Key, V: Value> {
    type Rank: Ord + Copy;
    const CHECKPOINT_POLICY: WalCheckpointPolicy;

    fn probe_disk_baselines(
        &self,
        anchor: Option<(Guid, Guid)>,
    ) -> Result<WalBaselines<Self::Rank>, Status>;
    fn recover_checkpoint(&mut self, index_token: Guid, log_token: Guid) -> Result<(), Status>;
    fn hot_store(&self) -> &FasterKv<K, V>;
    fn force_delete_tombstone(&self) -> bool;

    /// Release the hot session before moving a memory-only hot prefix to
    /// persistent cold storage. A new session is opened only after a spill.
    fn spill_hot_for_replay(&self, _release_hot: impl FnOnce()) -> Result<(), Status> {
        Ok(())
    }
}

impl<K: Key, V: Value> WalRecoveryTarget<K, V> for FasterKv<K, V> {
    type Rank = CheckpointRank;
    const CHECKPOINT_POLICY: WalCheckpointPolicy = WalCheckpointPolicy::AutoSingleTier;

    fn probe_disk_baselines(
        &self,
        anchor: Option<(Guid, Guid)>,
    ) -> Result<WalBaselines<Self::Rank>, Status> {
        let dirs = self.inner.dirs.as_ref();
        let baseline = |pair: CommittedCheckpointPair| WalBaseline {
            index_token: pair.index_token,
            log_token: pair.log_token,
            version: pair.version,
            rank: pair.rank(),
        };
        Ok(WalBaselines {
            latest: dirs.and_then(|d| d.latest_committed_pair()).map(baseline),
            anchor: anchor
                .and_then(|(index, log)| dirs?.read_committed_pair(index, log, &self.inner.hlog))
                .map(baseline),
        })
    }

    fn recover_checkpoint(&mut self, index_token: Guid, log_token: Guid) -> Result<(), Status> {
        self.recover(index_token, log_token).map(|_| ())
    }

    fn hot_store(&self) -> &FasterKv<K, V> {
        self
    }

    fn force_delete_tombstone(&self) -> bool {
        false
    }
}

fn select_baseline<R: Ord>(
    manifest: Option<WalCheckpointRef>,
    disk: WalBaselines<R>,
    durable_at_open: u64,
) -> io::Result<Option<WalCheckpointRef>> {
    let Some(latest) = disk.latest else {
        if manifest.is_some() {
            return Err(status_to_io_error(
                Status::NotFound,
                "WAL manifest checkpoint is missing on disk",
            ));
        }
        return Ok(None);
    };
    let cut_lsn = if let Some(m) = manifest {
        // A missing anchor can mean rollback just as easily as pruning.
        // Never use a different disk generation to guess its former rank.
        let anchor = disk
            .anchor
            .ok_or_else(|| invalid("WAL manifest checkpoint metadata is missing or corrupt"))?;
        if anchor.index_token != m.index_token
            || anchor.log_token != m.log_token
            || anchor.version != m.committed_version
        {
            return Err(invalid("WAL manifest does not match its disk checkpoint"));
        }
        if latest.rank <= anchor.rank
            || (latest.index_token, latest.log_token) == (m.index_token, m.log_token)
        {
            return Ok(Some(m));
        }
        // An external C++ checkpoint with a reset version already supersedes
        // every pre-open frame, including writes made in Phase::Prepare.
        if latest.version <= m.committed_version {
            durable_at_open
        } else {
            m.cut_lsn
        }
    } else {
        0
    };
    Ok(Some(WalCheckpointRef {
        index_token: latest.index_token,
        log_token: latest.log_token,
        committed_version: latest.version,
        cut_lsn,
    }))
}

/// Validate both disk baselines before mutating any checkpoint state. Replay
/// bypasses user sessions on the outer target and installs the WAL last.
pub(crate) fn recover_and_install_wal<K, V, T>(
    target: &mut T,
    state: WalOpenState,
) -> io::Result<WalRecoverySummary>
where
    K: Key + WalCodec,
    V: Value + WalCodec,
    T: WalRecoveryTarget<K, V>,
{
    let manifest = state.manifest_checkpoint();
    let disk = map_status(
        target.probe_disk_baselines(manifest.map(|m| (m.index_token, m.log_token))),
        "WAL checkpoint discovery failed",
    )?;
    let scan = state.scan(disk.latest.is_some())?;
    let durable_lsn = scan.durable_lsn;
    let selected = select_baseline(manifest, disk, durable_lsn)?;
    if let Some(checkpoint) = selected {
        map_status(
            target.recover_checkpoint(checkpoint.index_token, checkpoint.log_token),
            "checkpoint recovery failed",
        )?;
    }

    let hot = target.hot_store();
    let replay = {
        let mut session = None;
        scan.replay(
            selected.map(|c| c.committed_version),
            selected.map_or(0, |c| c.cut_lsn),
            &mut |record, replay| {
                let active = if replay {
                    map_status(
                        target.spill_hot_for_replay(|| drop(session.take())),
                        "hot WAL replay spill failed",
                    )?;
                    Some(session.get_or_insert_with(|| hot.start_session()))
                } else {
                    None
                };
                match record.kind {
                    WalOpKind::Batch | WalOpKind::RecoveryMarker => {
                        unreachable!("WAL replay only yields mutations")
                    }
                    WalOpKind::Upsert => {
                        let mut ctx = WalReplayUpsert::<K, V>::new(record.key, record.value)
                            .ok_or_else(|| invalid("corrupt WAL upsert key/value payload"))?;
                        let Some(s) = active else { return Ok(()) };
                        let status = s.upsert(&mut ctx, record.lsn);
                        if status != Status::Ok {
                            return Err(status_to_io_error(status, "WAL upsert replay failed"));
                        }
                    }
                    WalOpKind::Delete { force_tombstone } => {
                        let ctx = WalReplayDelete::<K>::new(record.key)
                            .ok_or_else(|| invalid("corrupt WAL delete key payload"))?;
                        let Some(s) = active else { return Ok(()) };
                        let status = s.delete_with_options(
                            &ctx,
                            record.lsn,
                            DeleteOptions {
                                force_tombstone: force_tombstone || target.force_delete_tombstone(),
                            },
                        );
                        if !matches!(status, Status::Ok | Status::NotFound) {
                            return Err(status_to_io_error(status, "WAL delete replay failed"));
                        }
                    }
                }
                Ok(())
            },
        )?
    };
    hot.advance_rest_version_at_least(replay.min_next_version);
    let outcome = scan.outcome;
    let truncated_from_lsn = scan.truncated_from_lsn;
    let wal = Arc::new(StoreWal {
        engine: Arc::new(scan.finish(selected)?),
        encode_key: encode_wal_record_ptr::<K>,
        encode_val: encode_wal_record_ptr::<V>,
        cut_policy: T::CHECKPOINT_POLICY,
    });
    assert!(hot.inner.wal.set(wal).is_ok(), "WAL already installed");
    Ok(WalRecoverySummary {
        checkpoint_index_token: selected.map(|c| c.index_token),
        checkpoint_log_token: selected.map(|c| c.log_token),
        replayed_records: replay.replayed_records,
        durable_lsn,
        outcome,
        truncated_from_lsn,
    })
}

impl<K: Key, V: Value> FasterKv<K, V> {
    /// Returns `true` if this store was opened with the Group-Commit WAL enabled.
    #[inline]
    pub fn wal_enabled(&self) -> bool {
        self.inner.wal.get().is_some()
    }

    /// Returns the highest durably `fdatasync`'d WAL LSN, or `None` when WAL is disabled.
    #[inline]
    pub fn wal_durable_lsn(&self) -> Option<u64> {
        self.inner.wal.get().map(|w| w.engine.durable_lsn())
    }

    /// Flush all frames assigned before this call and return their highest
    /// LSN. Returns zero when WAL is disabled.
    pub fn sync_wal(&self) -> io::Result<u64> {
        self.inner.active_wal().map_or(Ok(0), |w| w.engine.sync())
    }

    #[inline]
    pub(crate) fn has_poisoned_wal(&self) -> bool {
        self.inner.has_poisoned_wal()
    }

    pub(crate) fn begin_wal_checkpoint_cut(&self) -> Result<WalCheckpointCut, Status> {
        self.inner
            .active_wal()
            .map_or_else(|| Ok(WalCheckpointCut::default()), WalCheckpointCut::begin)
    }

    /// Advances the store's resting CPR `SystemState::version` to at least
    /// `min_version` during `open_with_wal` initialization so post-recovery WAL
    /// `op_version` tags remain monotonic across uncommitted checkpoints or C++
    /// FASTER version-0 resets.
    fn advance_rest_version_at_least(&self, min_version: Option<u32>) {
        let Some(min_ver) = min_version else {
            return;
        };
        let cur = self.inner.state.load();
        debug_assert_eq!(cur.phase, Phase::Rest);
        debug_assert_eq!(cur.action, Action::None);
        if (min_ver.wrapping_sub(cur.version) as i32) > 0 {
            self.inner.state.store(SystemState::rest(min_ver));
        }
    }
}

impl<K: Key + WalCodec, V: Value + WalCodec> FasterKv<K, V> {
    /// Opens a file-backed `FasterKv` with the sidecar Group-Commit WAL enabled,
    /// automatically restoring the latest committed CPR checkpoint (if any) and
    /// replaying the retained post-checkpoint WAL records. Synchronized writes
    /// survive process crashes and power loss. Recovery from media damage can
    /// discard acknowledged writes. See [`crate::WalRecoveryMode`].
    ///
    /// Custom `Key` and `Value` types used without WAL do **not** need to
    /// implement [`WalCodec`]; this constructor adds the [`WalCodec`] bound only
    /// when WAL is explicitly enabled.
    pub fn open_with_wal(
        mut config: StoreConfig,
        wal_config: WalConfig,
    ) -> io::Result<(Self, WalRecoverySummary)> {
        Self::validate_store_config(&config)?;
        wal_config.validate()?;
        let Some(filepath) = config.filepath.clone() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "FasterKv::open_with_wal requires StoreConfig::filepath to back the hybrid log; use with_device_and_wal for custom devices",
            ));
        };
        if config.checkpoint_dir.is_none() {
            config.checkpoint_dir = Some(filepath.clone());
        }
        let wal_dir = resolve_single_store_wal_dir(&config, &wal_config)?;
        // Durably create and sync `wal_dir`, `filepath`, and `checkpoint_dir`
        // (along with their existing parent directories) BEFORE `open_device`
        // runs plain `fs::create_dir_all`, so newly created store directory
        // entries cannot vanish on power loss after writes return `Status::Ok`.
        let wal_state = WalOpenState::open(wal_dir, &wal_config)?;
        create_dir_all_durable(&filepath)?;
        if let Some(ckpt_dir) = config.checkpoint_dir.as_ref()
            && ckpt_dir != &filepath
        {
            create_dir_all_durable(ckpt_dir)?;
        }
        let device: Arc<dyn Device> = open_device(&filepath, config.device)?;
        Self::finish_open_with_wal(config, device, wal_state)
    }

    /// Opens a `FasterKv` backed by a custom [`Device`] with the sidecar
    /// Group-Commit WAL enabled, restoring any latest committed checkpoint and
    /// replaying the retained post-checkpoint WAL records. The same
    /// [`crate::WalRecoveryMode`] rules apply as in [`Self::open_with_wal`].
    pub fn with_device_and_wal(
        config: StoreConfig,
        device: Arc<dyn Device>,
        wal_config: WalConfig,
    ) -> io::Result<(Self, WalRecoverySummary)> {
        Self::validate_store_config(&config)?;
        wal_config.validate()?;
        let wal_dir = resolve_single_store_wal_dir(&config, &wal_config)?;
        let wal_state = WalOpenState::open(wal_dir, &wal_config)?;
        if let Some(ckpt_dir) = config.checkpoint_dir.as_ref() {
            create_dir_all_durable(ckpt_dir)?;
        }
        Self::finish_open_with_wal(config, device, wal_state)
    }

    fn finish_open_with_wal(
        config: StoreConfig,
        device: Arc<dyn Device>,
        wal_state: WalOpenState,
    ) -> io::Result<(Self, WalRecoverySummary)> {
        let read_cache = config.read_cache;
        let start_bg = config.auto_compaction.is_some();
        let mut store = Self::with_options_and_bg(
            config,
            device,
            read_cache,
            IndexBucketFormat::Hot7PlusOverflow,
            None,
            false,
        );

        let summary = recover_and_install_wal(&mut store, wal_state)?;
        if start_bg {
            store.start_background_compaction();
        }
        Ok((store, summary))
    }
}

fn resolve_single_store_wal_dir(
    config: &StoreConfig,
    wal_config: &WalConfig,
) -> io::Result<PathBuf> {
    if let Some(dir) = &wal_config.dir {
        return Ok(dir.clone());
    }
    if let Some(base) = config.checkpoint_dir.as_ref().or(config.filepath.as_ref()) {
        return Ok(base.join("wal"));
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "WalConfig::dir or StoreConfig::filepath/checkpoint_dir is required to enable WAL",
    ))
}

#[cfg(test)]
mod tests;
