//! Integration seam connecting [`FasterKv`] and [`FasterKvCore`] to the
//! optional sidecar Group-Commit [`WalEngine`].

use super::{FasterKv, FasterKvCore, MAX_CONFIGURABLE_SLOTS, StoreConfig};
use crate::codec::wire::invalid;
use crate::common::epoch::SlotId;
use crate::device::{Device, open_device};
use crate::index::IndexBucketFormat;
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use crate::types::options::DeleteOptions;
use crate::types::status::Status;
use crate::types::wal_codec::{WalCodec, WalReplayDelete, WalReplayUpsert};
use crate::wal::{
    WalCheckpointRef, WalConfig, WalEngine, WalOpKind, WalOpenState, WalRecoverySummary,
};
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub(crate) struct StoreWal<K: Key, V: Value> {
    pub(crate) engine: Arc<WalEngine>,
    pub(crate) encode_key: unsafe fn(*const K, &mut Vec<u8>),
    pub(crate) encode_val: unsafe fn(*const V, &mut Vec<u8>),
    /// `true` on standalone `FasterKv`; `false` when owned by `F2Kv`, where
    /// joint checkpoints advance the WAL manifest only after Phase 2 commits.
    pub(crate) auto_checkpoint_cut: bool,
    pub(crate) in_flight_cut_lsn: AtomicU64,
    pub(crate) logging_enabled: AtomicBool,
}

impl<K: Key, V: Value> StoreWal<K, V> {
    #[inline(always)]
    pub(crate) fn is_logging(&self) -> bool {
        self.logging_enabled.load(Ordering::Acquire)
    }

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

impl<K: Key, V: Value> FasterKvCore<K, V> {
    #[inline(always)]
    pub(in crate::store) fn active_wal(&self) -> Option<&StoreWal<K, V>> {
        self.wal.get().map(Arc::as_ref).filter(|w| w.is_logging())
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

    pub(in crate::store) fn capture_wal_checkpoint_cut(&self) {
        if let Some(wal) = self.wal.get()
            && wal.auto_checkpoint_cut
        {
            wal.in_flight_cut_lsn
                .store(wal.engine.assigned_lsn(), Ordering::Release);
        }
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

    pub(crate) fn wal_assigned_lsn(&self) -> Option<u64> {
        self.inner.wal.get().map(|w| w.engine.assigned_lsn())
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
}

impl<K: Key + WalCodec, V: Value + WalCodec> FasterKv<K, V> {
    pub(crate) fn install_wal_engine(
        &self,
        engine: Arc<WalEngine>,
        auto_checkpoint_cut: bool,
        logging_enabled: bool,
    ) {
        let store_wal = Arc::new(StoreWal {
            engine,
            encode_key: K::encode_wal_ptr,
            encode_val: V::encode_wal_ptr,
            auto_checkpoint_cut,
            in_flight_cut_lsn: AtomicU64::new(0),
            logging_enabled: AtomicBool::new(logging_enabled),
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
        Self::validate_open_config(&config)?;
        wal_config.validate()?;
        let Some(filepath) = config.filepath.as_ref() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "FasterKv::open_with_wal requires StoreConfig::filepath to back the hybrid log; use with_device_and_wal for custom devices",
            ));
        };
        if config.checkpoint_dir.is_none() {
            config.checkpoint_dir = Some(filepath.clone());
        }
        let wal_dir = resolve_single_store_wal_dir(&config, &wal_config)?;
        let device: Arc<dyn Device> = open_device(filepath, config.device)?;
        Self::finish_open_with_wal(config, device, wal_dir, wal_config)
    }

    /// Opens a `FasterKv` backed by a custom [`Device`] with the sidecar
    /// Group-Commit WAL enabled, restoring any latest committed checkpoint and
    /// replaying all post-checkpoint WAL records.
    pub fn with_device_and_wal(
        config: StoreConfig,
        device: Arc<dyn Device>,
        wal_config: WalConfig,
    ) -> io::Result<(Self, WalRecoverySummary)> {
        Self::validate_open_config(&config)?;
        wal_config.validate()?;
        let wal_dir = resolve_single_store_wal_dir(&config, &wal_config)?;
        Self::finish_open_with_wal(config, device, wal_dir, wal_config)
    }

    fn validate_open_config(config: &StoreConfig) -> io::Result<()> {
        if !config.index_buckets.is_power_of_two() || config.index_buckets > i32::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "index_buckets must be a power of two in 1..=i32::MAX",
            ));
        }
        if config.max_sessions > MAX_CONFIGURABLE_SLOTS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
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

    fn finish_open_with_wal(
        config: StoreConfig,
        device: Arc<dyn Device>,
        wal_dir: PathBuf,
        wal_config: WalConfig,
    ) -> io::Result<(Self, WalRecoverySummary)> {
        let mut wal_state: WalOpenState = WalEngine::open(wal_dir, &wal_config)?;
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
        // before `<wal_dir>/manifest` was updated.
        let disk_pair = store
            .inner
            .dirs
            .as_ref()
            .and_then(|dirs| dirs.latest_committed_pair());
        let selected_ckpt = match (wal_state.manifest_checkpoint, disk_pair) {
            (Some(m), Some((d_idx, d_log, d_ver, _)))
                if (d_ver.wrapping_sub(m.committed_version) as i32) > 0 =>
            {
                Some((d_idx, d_log, d_ver, m.cut_lsn))
            }
            (Some(m), _) => Some((m.index_token, m.log_token, m.committed_version, m.cut_lsn)),
            (None, Some((d_idx, d_log, d_ver, _))) => Some((d_idx, d_log, d_ver, 0)),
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

        let replayed_records = {
            let mut session = store.start_session();
            let count =
                wal_state.replay(committed_version, skip_lsn, &mut |rec| match rec.kind {
                    WalOpKind::Upsert => {
                        let Some(mut ctx) = WalReplayUpsert::<K, V>::new(rec.key, rec.value) else {
                            return Err(invalid("corrupt WAL upsert key/value payload"));
                        };
                        let status = session.upsert(&mut ctx, rec.lsn);
                        if status != Status::Ok {
                            return Err(status_to_io_error(status, "WAL upsert replay failed"));
                        }
                        Ok(())
                    }
                    WalOpKind::Delete { force_tombstone } => {
                        let Some(ctx) = WalReplayDelete::<K>::new(rec.key) else {
                            return Err(invalid("corrupt WAL delete key payload"));
                        };
                        let mut status = session.delete_with_options(
                            &ctx,
                            rec.lsn,
                            DeleteOptions { force_tombstone },
                        );
                        if status == Status::Pending {
                            session.complete_pending(true);
                            status = Status::Ok;
                        }
                        if !matches!(status, Status::Ok | Status::NotFound) {
                            return Err(status_to_io_error(status, "WAL delete replay failed"));
                        }
                        Ok(())
                    }
                })?;
            session.complete_pending(true);
            count
        };

        let engine = Arc::new(wal_state.engine);
        let durable_lsn = engine.durable_lsn();
        store.install_wal_engine(engine, true, true);
        if start_bg {
            store.start_background_compaction();
        }
        Ok((
            store,
            WalRecoverySummary {
                checkpoint_index_token,
                checkpoint_log_token,
                replayed_records,
                durable_lsn,
            },
        ))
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
}
