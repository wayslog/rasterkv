//! Integration seam connecting [`FasterKv`] and [`FasterKvCore`] to the
//! optional sidecar Group-Commit [`WalEngine`].

use super::checkpoint_dirs::CommittedCheckpointPair;
use super::state::{Action, Phase, SystemState};
use super::{FasterKv, FasterKvCore, StoreConfig};
use crate::codec::wire::invalid;
use crate::common::epoch::SlotId;
use crate::device::{Device, open_device};
use crate::index::IndexBucketFormat;
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use crate::types::options::DeleteOptions;
use crate::types::status::Status;
use crate::types::wal_codec::{WalCodec, WalReplayDelete, WalReplayUpsert, encode_wal_record_ptr};
use crate::wal::{
    WalCheckpointRef, WalConfig, WalEngine, WalOpKind, WalOpenState, WalRecoverySummary,
    create_dir_all_durable,
};
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) struct StoreWal<K: Key, V: Value> {
    pub(crate) engine: Arc<WalEngine>,
    pub(crate) encode_key: unsafe fn(*const K, &mut Vec<u8>),
    pub(crate) encode_val: unsafe fn(*const V, &mut Vec<u8>),
    /// `true` on standalone `FasterKv`; `false` when owned by `F2Kv`, where
    /// joint checkpoints advance the WAL manifest only after Phase 2 commits.
    pub(crate) auto_checkpoint_cut: bool,
    pub(crate) in_flight_cut_lsn: AtomicU64,
}

impl<K: Key, V: Value> StoreWal<K, V> {
    /// # Safety
    /// `key` and `val` must point to complete, aligned, initialized `K` and `V`
    /// allocations protected for the duration of this call.
    #[inline]
    pub(crate) unsafe fn enqueue_upsert(
        &self,
        op_version: u32,
        key: *const K,
        val: *const V,
    ) -> u64 {
        let enc_k = self.encode_key;
        let enc_v = self.encode_val;
        self.engine.enqueue_record(
            op_version,
            WalOpKind::Upsert,
            &mut |buf| {
                // SAFETY: caller guarantees `key` points to a complete, aligned `K`.
                unsafe { enc_k(key, buf) };
            },
            &mut |buf| {
                // SAFETY: caller guarantees `val` points to a complete, aligned `V`.
                unsafe { enc_v(val, buf) };
            },
        )
    }

    /// # Safety
    /// `key` must point to a complete, aligned, initialized `K` allocation
    /// protected for the duration of this call.
    #[inline]
    pub(crate) unsafe fn enqueue_delete(
        &self,
        op_version: u32,
        force_tombstone: bool,
        key: *const K,
    ) -> u64 {
        let enc_k = self.encode_key;
        self.engine.enqueue_record(
            op_version,
            WalOpKind::Delete { force_tombstone },
            &mut |buf| {
                // SAFETY: caller guarantees `key` points to a complete, aligned `K`.
                unsafe { enc_k(key, buf) };
            },
            &mut |_| {},
        )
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

#[inline]
pub(crate) fn decode_wal_replay_upsert<K: Key + WalCodec, V: Value + WalCodec>(
    key: &[u8],
    value: &[u8],
) -> io::Result<WalReplayUpsert<K, V>> {
    WalReplayUpsert::<K, V>::new(key, value)
        .ok_or_else(|| invalid("corrupt WAL upsert key/value payload"))
}

#[inline]
pub(crate) fn decode_wal_replay_delete<K: Key + WalCodec>(
    key: &[u8],
) -> io::Result<WalReplayDelete<K>> {
    WalReplayDelete::<K>::new(key).ok_or_else(|| invalid("corrupt WAL delete key payload"))
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    #[inline(always)]
    pub(in crate::store) fn active_wal(&self) -> Option<&StoreWal<K, V>> {
        self.wal.get().map(Arc::as_ref)
    }

    #[inline(always)]
    pub(in crate::store) fn has_poisoned_wal(&self) -> bool {
        self.wal.get().is_some_and(|w| w.engine.is_poisoned())
    }

    /// Waits for `lsn` to be batch-`fdatasync`'d while temporarily parking
    /// `slot_id`'s epoch protection so disk syncs never stall page eviction or
    /// buffer reclamation on other sessions.
    #[cold]
    #[inline(never)]
    pub(in crate::store) fn wait_wal_lsn_unprotected(&self, slot_id: &SlotId, lsn: u64) -> Status {
        struct ReparkGuard<'a, K: Key, V: Value> {
            core: &'a FasterKvCore<K, V>,
            slot_id: &'a SlotId,
            was_protected: bool,
        }
        impl<K: Key, V: Value> Drop for ReparkGuard<'_, K, V> {
            fn drop(&mut self) {
                if self.was_protected {
                    self.core.epoch.protect(self.slot_id);
                }
            }
        }
        let was_protected = self.epoch.is_protected(slot_id);
        if was_protected {
            self.epoch.unprotect(slot_id);
        }
        let _guard = ReparkGuard {
            core: self,
            slot_id,
            was_protected,
        };
        let wal = self.wal.get().expect("WAL must exist when waiting for LSN");
        match wal.engine.wait_durable(lsn) {
            Ok(()) => Status::Ok,
            Err(_) => Status::IoError,
        }
    }

    /// Releases any held `Phase::Prepare` old-side `CheckpointLocks` mark for a
    /// already-published pending operation before blocking on WAL `fdatasync`.
    #[cold]
    #[inline(never)]
    pub(in crate::store) fn wait_wal_lsn_releasing_old(
        &self,
        slot_id: &SlotId,
        lsn: u64,
        hash: u64,
        pending_marked: Option<&mut bool>,
    ) -> Status {
        if let Some(marked) = pending_marked
            && *marked
        {
            *marked = false;
            if let Some(locks) = self.locks() {
                locks.unlock_old(hash);
            }
        }
        self.wait_wal_lsn_unprotected(slot_id, lsn)
    }

    pub(in crate::store) fn capture_wal_checkpoint_cut(&self) {
        if let Some(wal) = self.wal.get()
            && wal.auto_checkpoint_cut
        {
            wal.in_flight_cut_lsn
                .store(wal.engine.assigned_lsn(), Ordering::Release);
        }
    }

    /// Flushes WAL records up to `in_flight_cut_lsn` and verifies the WAL has
    /// not latched a fatal I/O error BEFORE `LogMetadata` (`info.dat`) commits.
    pub(in crate::store) fn prepare_wal_before_checkpoint_commit(&self) -> bool {
        let Some(wal) = self.wal.get() else {
            return true;
        };
        if wal.engine.check_healthy().is_err() {
            return false;
        }
        if wal.auto_checkpoint_cut {
            let cut_lsn = wal.in_flight_cut_lsn.load(Ordering::Acquire);
            if cut_lsn > 0 && wal.engine.wait_durable(cut_lsn).is_err() {
                return false;
            }
        }
        true
    }

    pub(in crate::store) fn commit_wal_checkpoint_auto(
        &self,
        index_token: Guid,
        log_token: Guid,
        committed_version: u32,
    ) {
        if let Some(wal) = self.wal.get()
            && wal.auto_checkpoint_cut
        {
            let cut_lsn = wal.in_flight_cut_lsn.load(Ordering::Acquire);
            let _ = wal.engine.commit_checkpoint(WalCheckpointRef {
                index_token,
                log_token,
                committed_version,
                cut_lsn,
            });
        }
    }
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

    #[inline]
    pub(crate) fn has_poisoned_wal(&self) -> bool {
        self.inner.has_poisoned_wal()
    }

    pub(crate) fn wal_assigned_lsn(&self) -> Option<u64> {
        self.inner.wal.get().map(|w| w.engine.assigned_lsn())
    }

    pub(crate) fn prepare_wal_checkpoint_commit(&self, cut_lsn: u64) -> Result<(), Status> {
        if let Some(wal) = self.inner.wal.get() {
            wal.engine.check_healthy().map_err(|_| Status::IoError)?;
            if cut_lsn > 0 {
                wal.engine
                    .wait_durable(cut_lsn)
                    .map_err(|_| Status::IoError)?;
            }
        }
        Ok(())
    }

    pub(crate) fn commit_wal_checkpoint(
        &self,
        index_token: Guid,
        log_token: Guid,
        committed_version: u32,
        cut_lsn: u64,
    ) -> io::Result<()> {
        if let Some(wal) = self.inner.wal.get() {
            wal.engine.commit_checkpoint(WalCheckpointRef {
                index_token,
                log_token,
                committed_version,
                cut_lsn,
            })?;
        }
        Ok(())
    }

    pub(crate) fn wait_wal_lsn_parked(&self, lsn: Option<u64>) -> Result<(), Status> {
        if let Some(lsn) = lsn {
            let wal = self
                .inner
                .wal
                .get()
                .expect("WAL must exist when waiting for LSN");
            wal.engine.wait_durable(lsn).map_err(|_| Status::IoError)?;
        }
        Ok(())
    }

    /// Advances the store's resting CPR `SystemState::version` to at least
    /// `min_version` during `open_with_wal` initialization so post-recovery WAL
    /// `op_version` tags remain monotonic across uncommitted checkpoints or C++
    /// FASTER version-0 resets.
    pub(crate) fn advance_rest_version_at_least(&self, min_version: Option<u32>) {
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
    pub(crate) fn install_wal_engine(&self, engine: Arc<WalEngine>, auto_checkpoint_cut: bool) {
        let store_wal = Arc::new(StoreWal {
            engine,
            encode_key: encode_wal_record_ptr::<K>,
            encode_val: encode_wal_record_ptr::<V>,
            auto_checkpoint_cut,
            in_flight_cut_lsn: AtomicU64::new(0),
        });
        let _ = self.inner.wal.set(store_wal);
    }

    /// Opens a file-backed `FasterKv` with the sidecar Group-Commit WAL enabled,
    /// automatically restoring the latest committed CPR checkpoint (if any) and
    /// replaying all post-checkpoint committed WAL records so zero acknowledged
    /// writes are lost across process crashes or power loss (`RPO = 0`).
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
        let wal_state = WalEngine::open(wal_dir, &wal_config)?;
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
    /// replaying all post-checkpoint WAL records.
    pub fn with_device_and_wal(
        config: StoreConfig,
        device: Arc<dyn Device>,
        wal_config: WalConfig,
    ) -> io::Result<(Self, WalRecoverySummary)> {
        Self::validate_store_config(&config)?;
        wal_config.validate()?;
        let wal_dir = resolve_single_store_wal_dir(&config, &wal_config)?;
        let wal_state = WalEngine::open(wal_dir, &wal_config)?;
        if let Some(ckpt_dir) = config.checkpoint_dir.as_ref() {
            create_dir_all_durable(ckpt_dir)?;
        }
        Self::finish_open_with_wal(config, device, wal_state)
    }

    fn finish_open_with_wal(
        config: StoreConfig,
        device: Arc<dyn Device>,
        mut wal_state: WalOpenState,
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

        // Determine the latest committed checkpoint on disk, even if a crash
        // occurred right after `cpr-checkpoints/<tok>/info.dat` committed and
        // before `<wal_dir>/manifest` was updated, or if upstream C++ FASTER
        // opened the folded store and wrote a newer checkpoint after resetting
        // `version` to `0` (`ADR-0009`).
        let dirs = store.inner.dirs.as_ref();
        let disk_pair = dirs.and_then(|d| d.latest_committed_pair());
        let selected_ckpt = match (wal_state.manifest_checkpoint, disk_pair) {
            (Some(m), Some(dp))
                if is_disk_pair_newer_than_manifest(
                    dirs.and_then(|d| d.read_committed_pair(m.index_token, m.log_token)),
                    m.committed_version,
                    dp,
                ) =>
            {
                Some((dp.index_token, dp.log_token, dp.version, m.cut_lsn))
            }
            (Some(m), _) => Some((m.index_token, m.log_token, m.committed_version, m.cut_lsn)),
            (None, Some(dp)) => Some((dp.index_token, dp.log_token, dp.version, 0)),
            (None, None) => None,
        };

        let (checkpoint_index_token, checkpoint_log_token, committed_version, skip_lsn) =
            if let Some((idx_tok, log_tok, ver, cut_lsn)) = selected_ckpt {
                map_status(
                    store.recover(idx_tok, log_tok),
                    "FasterKv checkpoint recovery failed",
                )?;
                (Some(idx_tok), Some(log_tok), Some(ver), cut_lsn)
            } else {
                (None, None, None, 0)
            };

        let replay_outcome = {
            let mut session = store.start_session();
            let outcome =
                wal_state.replay(committed_version, skip_lsn, &mut |rec| match rec.kind {
                    WalOpKind::Upsert => {
                        let mut ctx = decode_wal_replay_upsert::<K, V>(rec.key, rec.value)?;
                        let status = session.upsert(&mut ctx, rec.lsn);
                        if status != Status::Ok {
                            return Err(status_to_io_error(status, "WAL upsert replay failed"));
                        }
                        Ok(())
                    }
                    WalOpKind::Delete { force_tombstone } => {
                        let ctx = decode_wal_replay_delete::<K>(rec.key)?;
                        let status = session.delete_with_options(
                            &ctx,
                            rec.lsn,
                            DeleteOptions { force_tombstone },
                        );
                        if !matches!(status, Status::Ok | Status::NotFound) {
                            return Err(status_to_io_error(status, "WAL delete replay failed"));
                        }
                        Ok(())
                    }
                })?;
            session.complete_pending(true);
            outcome
        };
        store.advance_rest_version_at_least(replay_outcome.min_next_version);

        let engine = Arc::new(wal_state.engine);
        let durable_lsn = engine.durable_lsn();
        store.install_wal_engine(engine, true);
        if start_bg {
            store.start_background_compaction();
        }
        Ok((
            store,
            WalRecoverySummary {
                checkpoint_index_token,
                checkpoint_log_token,
                replayed_records: replay_outcome.replayed_records,
                durable_lsn,
            },
        ))
    }
}

fn is_disk_pair_newer_than_manifest(
    manifest_on_disk: Option<CommittedCheckpointPair>,
    manifest_version: u32,
    disk_pair: CommittedCheckpointPair,
) -> bool {
    let Some(mp) = manifest_on_disk else {
        // The manifest's old checkpoint pair was already pruned on disk while a
        // valid committed checkpoint pair `disk_pair` exists.
        return true;
    };
    if mp.index_token == disk_pair.index_token && mp.log_token == disk_pair.log_token {
        return false;
    }
    let disk_addr = (disk_pair.final_address, disk_pair.log_begin_address);
    let manifest_addr = (mp.final_address, mp.log_begin_address);
    if disk_addr != manifest_addr {
        disk_addr > manifest_addr
    } else {
        (disk_pair.version.wrapping_sub(manifest_version) as i32) > 0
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
mod tests {
    use super::*;

    #[test]
    fn status_to_io_error_maps_all_error_categories() {
        assert_eq!(
            status_to_io_error(Status::Corruption, "ctx").kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            status_to_io_error(Status::NotFound, "ctx").kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(
            status_to_io_error(Status::InvalidArgument, "ctx").kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            status_to_io_error(Status::OutOfMemory, "ctx").kind(),
            io::ErrorKind::OutOfMemory
        );
        assert_eq!(
            status_to_io_error(Status::IoError, "ctx").kind(),
            io::ErrorKind::Other
        );
        assert_eq!(map_status(Ok(7u32), "ctx").unwrap(), 7);
        assert_eq!(
            map_status::<u32>(Err(Status::Corruption), "ctx")
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn disk_pair_comparison_and_wal_poison_hooks_handle_all_branches() {
        use crate::device::NullDevice;
        use crate::device::segment_cache::capture_synced_dirs;
        use crate::log::LogConfig;
        use crate::tier::f2::{F2Config, F2Kv};
        use crate::types::address::Address;
        use std::fs;

        let g1 = Guid::new();
        let g2 = Guid::new();
        let base_pair = CommittedCheckpointPair {
            index_token: g1,
            log_token: g1,
            version: 1,
            log_begin_address: Address::from_control(64),
            final_address: Address::from_control(1024),
        };
        // Pruned manifest checkpoint on disk -> disk pair wins.
        assert!(is_disk_pair_newer_than_manifest(None, 5, base_pair));
        // Identical tokens -> not newer.
        assert!(!is_disk_pair_newer_than_manifest(
            Some(base_pair),
            1,
            base_pair
        ));
        // Higher address wins even when C++ reset version to 0.
        let higher_addr = CommittedCheckpointPair {
            index_token: g2,
            log_token: g2,
            version: 0,
            log_begin_address: Address::from_control(64),
            final_address: Address::from_control(2048),
        };
        assert!(is_disk_pair_newer_than_manifest(
            Some(base_pair),
            5,
            higher_addr
        ));
        // Equal addresses fall back to wrapped version comparison.
        let same_addr_newer_ver = CommittedCheckpointPair {
            index_token: g2,
            log_token: g2,
            version: 3,
            ..base_pair
        };
        assert!(is_disk_pair_newer_than_manifest(
            Some(base_pair),
            2,
            same_addr_newer_ver
        ));
        assert!(!is_disk_pair_newer_than_manifest(
            Some(base_pair),
            4,
            same_addr_newer_ver
        ));

        let root = std::env::temp_dir().join(format!("raster-wal-hook-{}", Guid::new()));
        fs::create_dir_all(&root).unwrap();
        let root_canon = root.canonicalize().unwrap();
        let small_log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        };

        // 1) `FasterKv::open_with_wal` with separate `filepath`, `checkpoint_dir`, and `WalConfig::dir`
        //    durably syncs every missing ancestor directory + existing parent BEFORE opening devices.
        let fp = root.join("s1/s2/store");
        let ck = root.join("c1/c2/ckpt");
        let wd = root.join("w1/w2/wal");
        let (res, synced_single) = capture_synced_dirs(|| {
            FasterKv::<u64, u64>::open_with_wal(
                StoreConfig {
                    index_buckets: 64,
                    filepath: Some(fp.clone()),
                    checkpoint_dir: Some(ck.clone()),
                    log: small_log,
                    ..StoreConfig::default()
                },
                WalConfig {
                    dir: Some(wd.clone()),
                    segment_bytes: 64 * 1024,
                    pre_allocate: false,
                },
            )
        });
        let (store, _) = res.unwrap();
        for expected in [
            root_canon.clone(),
            root.join("s1").canonicalize().unwrap(),
            root.join("s1/s2").canonicalize().unwrap(),
            fp.canonicalize().unwrap(),
            root.join("c1").canonicalize().unwrap(),
            root.join("c1/c2").canonicalize().unwrap(),
            ck.canonicalize().unwrap(),
            root.join("w1").canonicalize().unwrap(),
            root.join("w1/w2").canonicalize().unwrap(),
            wd.canonicalize().unwrap(),
        ] {
            assert!(
                synced_single.contains(&expected),
                "missing durable sync for {}",
                expected.display()
            );
        }
        store.advance_rest_version_at_least(None);
        drop(store);

        // 2) `FasterKv::with_device_and_wal` durably syncs missing `checkpoint_dir` ancestors
        //    and exercises `wait_wal_lsn_unprotected` / `prepare_wal_checkpoint_commit` poison paths.
        let dev_ck = root.join("d1/d2/ckpt");
        let dev_wd = root.join("dw1/wal");
        let (dev_res, synced_dev) = capture_synced_dirs(|| {
            FasterKv::<u64, u64>::with_device_and_wal(
                StoreConfig {
                    index_buckets: 64,
                    filepath: None,
                    checkpoint_dir: Some(dev_ck.clone()),
                    log: small_log,
                    ..StoreConfig::default()
                },
                Arc::new(NullDevice),
                WalConfig {
                    dir: Some(dev_wd.clone()),
                    segment_bytes: 64 * 1024,
                    pre_allocate: false,
                },
            )
        });
        let (dev_store, _) = dev_res.unwrap();
        assert!(synced_dev.contains(&root.join("d1").canonicalize().unwrap()));
        assert!(synced_dev.contains(&dev_ck.canonicalize().unwrap()));

        // Exercise unprotected `wait_wal_lsn_unprotected` (`was_protected == false`) and poison hooks.
        let slot = dev_store.inner.epoch.reserve().unwrap();
        assert!(!dev_store.inner.epoch.is_protected(&slot));
        let k = 42u64;
        let v = 99u64;
        // SAFETY: `k` and `v` are live, aligned stack `u64` values for the duration of the call.
        let lsn = unsafe {
            dev_store
                .inner
                .active_wal()
                .unwrap()
                .enqueue_upsert(0, &raw const k, &raw const v)
        };
        assert_eq!(
            dev_store.inner.wait_wal_lsn_unprotected(&slot, lsn),
            Status::Ok
        );
        assert!(dev_store.inner.prepare_wal_before_checkpoint_commit());

        // Poison WAL via obstructed `manifest.tmp` and verify all pre-commit/wait hooks fail closed.
        fs::create_dir_all(dev_wd.join("manifest.tmp")).unwrap();
        assert!(dev_store.commit_wal_checkpoint(g1, g1, 0, lsn).is_err());
        assert!(dev_store.has_poisoned_wal());
        assert!(!dev_store.inner.prepare_wal_before_checkpoint_commit());
        assert_eq!(
            dev_store.prepare_wal_checkpoint_commit(lsn),
            Err(Status::IoError)
        );
        assert_eq!(
            dev_store.wait_wal_lsn_parked(Some(lsn + 1)),
            Err(Status::IoError)
        );
        assert_eq!(
            dev_store.inner.wait_wal_lsn_unprotected(&slot, lsn + 1),
            Status::IoError
        );
        dev_store.inner.epoch.release(slot);
        drop(dev_store);

        // 3) `F2Kv::open_with_wal` with multi-level missing `F2Config::root` AND separate
        //    `WalConfig::dir` (plus standalone `root = ""` mode) durably syncs EVERY missing
        //    ancestor directory before opening devices.
        let f2_root = root.join("f1/f2/f2_store");
        let f2_wal = root.join("fw1/fw2/wal");
        let mut f2_cfg = F2Config::new(&f2_root);
        f2_cfg.hot_dir = PathBuf::from("nested_hot/hot");
        f2_cfg.cold_dir = PathBuf::from("nested_cold/cold");
        f2_cfg.hot_index_buckets = 64;
        f2_cfg.cold_index_buckets = 64;
        f2_cfg.hot_log = small_log;
        f2_cfg.cold_log = small_log;
        f2_cfg.cold_index_log = small_log;
        let (f2_res, synced_f2) = capture_synced_dirs(|| {
            F2Kv::<u64, u64>::open_with_wal(
                f2_cfg,
                WalConfig {
                    dir: Some(f2_wal.clone()),
                    segment_bytes: 64 * 1024,
                    pre_allocate: false,
                },
            )
        });
        let (f2_store, _) = f2_res.unwrap();
        for expected in [
            root_canon.clone(),
            root.join("f1").canonicalize().unwrap(),
            root.join("f1/f2").canonicalize().unwrap(),
            f2_root.canonicalize().unwrap(),
            f2_root.join("nested_cold").canonicalize().unwrap(),
            f2_root.join("nested_cold/cold").canonicalize().unwrap(),
            f2_root
                .join("nested_cold/cold/cold-index")
                .canonicalize()
                .unwrap(),
            f2_root.join("nested_hot").canonicalize().unwrap(),
            f2_root.join("nested_hot/hot").canonicalize().unwrap(),
            root.join("fw1").canonicalize().unwrap(),
            root.join("fw1/fw2").canonicalize().unwrap(),
            f2_wal.canonicalize().unwrap(),
        ] {
            assert!(
                synced_f2.contains(&expected),
                "missing durable F2 sync for {}",
                expected.display()
            );
        }
        drop(f2_store);

        // Standalone C++ FASTER mode (`root == ""`) with default `wal_dir` under `hot_dir` and `cold_dir`.
        let sh_hot = root.join("sh1/sh2/hot");
        let sc_cold = root.join("sc1/sc2/cold");
        let mut standalone_f2 = F2Config::new("");
        standalone_f2.hot_dir = sh_hot.clone();
        standalone_f2.cold_dir = sc_cold.clone();
        standalone_f2.hot_index_buckets = 64;
        standalone_f2.cold_index_buckets = 64;
        standalone_f2.hot_log = small_log;
        standalone_f2.cold_log = small_log;
        standalone_f2.cold_index_log = small_log;
        let (st_res, synced_st) = capture_synced_dirs(|| {
            F2Kv::<u64, u64>::open_with_wal(
                standalone_f2,
                WalConfig {
                    dir: None,
                    segment_bytes: 64 * 1024,
                    pre_allocate: false,
                },
            )
        });
        let (st_store, _) = st_res.unwrap();
        for expected in [
            root_canon,
            root.join("sh1").canonicalize().unwrap(),
            root.join("sh1/sh2").canonicalize().unwrap(),
            sh_hot.canonicalize().unwrap(),
            sh_hot.join("wal").canonicalize().unwrap(),
            root.join("sc1").canonicalize().unwrap(),
            root.join("sc1/sc2").canonicalize().unwrap(),
            sc_cold.canonicalize().unwrap(),
            sc_cold.join("cold-index").canonicalize().unwrap(),
        ] {
            assert!(
                synced_st.contains(&expected),
                "missing standalone F2 sync for {}",
                expected.display()
            );
        }
        drop(st_store);

        // Memory-hot standalone mode (`root == ""` and `hot_dir == ""`) defaults `wal_dir` to `cold_dir/wal`.
        let mc_cold = root.join("mc1/cold");
        let mut mem_hot_standalone = F2Config::new("");
        mem_hot_standalone.hot_dir = PathBuf::new();
        mem_hot_standalone.cold_dir = mc_cold.clone();
        mem_hot_standalone.hot_index_buckets = 64;
        mem_hot_standalone.cold_index_buckets = 64;
        mem_hot_standalone.hot_log = small_log;
        mem_hot_standalone.cold_log = small_log;
        mem_hot_standalone.cold_index_log = small_log;
        let (mh_store, _) = F2Kv::<u64, u64>::open_with_wal(
            mem_hot_standalone,
            WalConfig {
                dir: None,
                segment_bytes: 64 * 1024,
                pre_allocate: false,
            },
        )
        .unwrap();
        assert!(mc_cold.join("wal").is_dir());
        drop(mh_store);

        fs::remove_dir_all(&root).unwrap();
    }
}
