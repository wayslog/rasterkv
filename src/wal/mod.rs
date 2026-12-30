//! Optional sidecar Group-Commit Write-Ahead Log (WAL) providing `RPO = 0`
//! durability (batch `fdatasync` / `sync_data` before write acknowledgement)
//! while preserving 100% C++ FASTER on-disk binary compatibility (`ADR-0009`).
//!
//! The durability guarantee covers crashes and power loss. Media corruption
//! and external file loss can destroy acknowledged writes. In particular, a
//! missing last segment can look like clean EOF in a contiguous WAL.

mod engine;
mod frame;
mod manifest;

pub(crate) use engine::{
    WalEngine, WalOpenState, WalStripeMask, WalStripes, create_dir_all_durable,
};
pub(crate) use frame::{MAX_BATCH_BODY, WalBatch, WalOpKind};
pub(crate) use manifest::WalCheckpointRef;

use crate::types::guid::Guid;
use std::io;
use std::path::PathBuf;

/// Default WAL segment pre-allocation size (`64 MiB`).
pub const DEFAULT_WAL_SEGMENT_BYTES: u64 = 64 * 1024 * 1024;

/// Minimum allowed WAL segment size (`64 KiB`).
pub const MIN_WAL_SEGMENT_BYTES: u64 = 64 * 1024;

/// How to handle detectable WAL damage when opening a store.
///
/// Both modes reject I/O errors, unsupported formats, invalid checksummed
/// records and unreadable checkpoint anchors. Neither can reconstruct a
/// missing segment zero without a checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WalRecoveryMode {
    /// Repair torn frames and checksum failures in the final segment only.
    #[default]
    Strict,
    /// Keep the contiguous prefix from the checkpoint cut (or LSN 1) and
    /// discard the suffix at the first uncovered gap, even in a closed segment.
    /// **This can permanently discard acknowledged writes.**
    PointInTime,
}

/// What recovery did during this open. A clean restart after a repair
/// returns [`Clean`](Self::Clean), even when it reads a recovery marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WalRecoveryOutcome {
    /// The WAL required no repair.
    #[default]
    Clean,
    /// Recovery removed damaged history and retained a contiguous WAL prefix.
    Repaired,
    /// Damage left only the verified checkpoint. The next write follows its cut.
    CheckpointOnly,
}

/// Configuration for the sidecar Group-Commit Write-Ahead Log (WAL).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalConfig {
    /// Directory storing WAL segment files (`wal.<seq>.log`) and `manifest`.
    /// When `None`, defaults to `<checkpoint_dir_or_filepath>/wal` on
    /// [`crate::FasterKv`] and `<root>/wal` (or `<hot_dir>/wal` when `root` is
    /// empty) on [`crate::F2Kv`].
    pub dir: Option<PathBuf>,
    /// Target pre-allocated WAL segment size in bytes (default [`DEFAULT_WAL_SEGMENT_BYTES`],
    /// minimum [`MIN_WAL_SEGMENT_BYTES`]).
    pub segment_bytes: u64,
    /// Pre-allocate segment files to `segment_bytes` so steady-state batch
    /// commits use `sync_data` (`fdatasync`) without updating file-size metadata
    /// on every batch (default `true`).
    pub pre_allocate: bool,
    /// Policy for this open. Defaults to [`WalRecoveryMode::Strict`].
    pub recovery_mode: WalRecoveryMode,
}

impl Default for WalConfig {
    fn default() -> Self {
        Self {
            dir: None,
            segment_bytes: DEFAULT_WAL_SEGMENT_BYTES,
            pre_allocate: true,
            recovery_mode: WalRecoveryMode::Strict,
        }
    }
}

impl WalConfig {
    pub(crate) fn validate(&self) -> io::Result<()> {
        if self.segment_bytes < MIN_WAL_SEGMENT_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "WalConfig::segment_bytes ({}) must be at least MIN_WAL_SEGMENT_BYTES ({MIN_WAL_SEGMENT_BYTES})",
                    self.segment_bytes
                ),
            ));
        }
        if let Some(dir) = &self.dir
            && dir.as_os_str().is_empty()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "WalConfig::dir must not be an empty path",
            ));
        }
        Ok(())
    }
}

/// Summary returned when opening or recovering a store with WAL enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WalRecoverySummary {
    /// Restored index checkpoint token, if a prior committed checkpoint existed.
    pub checkpoint_index_token: Option<Guid>,
    /// Restored hybrid-log (or joint F2) checkpoint token, if a prior committed checkpoint existed.
    pub checkpoint_log_token: Option<Guid>,
    /// Number of replayed mutations. Each sub-record of a write batch counts
    /// once, even though all sub-records share one LSN.
    pub replayed_records: u64,
    /// Highest durable WAL LSN after recovery completes.
    pub durable_lsn: u64,
    /// Whether this open repaired the WAL or fell back to the checkpoint.
    pub outcome: WalRecoveryOutcome,
    /// First expected LSN at the truncation point, when known. This is
    /// `None` on a clean open or if only checkpoint-covered damage was
    /// removed and all required later frames survived.
    pub truncated_from_lsn: Option<u64>,
}

#[cfg(test)]
mod batch_tests;
