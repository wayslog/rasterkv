//! Crash-safe atomic WAL manifest (`<wal_dir>/manifest`) tracking the latest
//! committed checkpoint cut and minimum retained WAL segment.

use crate::codec::wire::{Decoder, Encoder, invalid, read_bounded_metadata, write_durable};
use crate::types::guid::Guid;
use std::io;
use std::path::Path;

const WAL_MANIFEST_MAGIC: u64 = u64::from_le_bytes(*b"RASTERW1");
const WAL_MANIFEST_FORMAT: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WalCheckpointRef {
    pub(crate) index_token: Guid,
    pub(crate) log_token: Guid,
    pub(crate) committed_version: u32,
    /// Highest WAL LSN already captured before the checkpoint cut began
    /// (records with `lsn <= cut_lsn` and `op_version <= committed_version` are
    /// guaranteed to be persisted inside the checkpoint).
    pub(crate) cut_lsn: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WalManifest {
    pub(crate) checkpoint: Option<WalCheckpointRef>,
    pub(crate) min_kept_segment: u64,
}

impl WalManifest {
    pub(crate) fn path(dir: &Path) -> std::path::PathBuf {
        dir.join("manifest")
    }

    pub(crate) fn encode_bytes(&self) -> Vec<u8> {
        let mut enc = Encoder::new(WAL_MANIFEST_MAGIC)
            .u64(WAL_MANIFEST_FORMAT)
            .u64(self.min_kept_segment);
        match self.checkpoint {
            Some(ckpt) => {
                enc = enc
                    .u64(1)
                    .u128(ckpt.index_token.0)
                    .u128(ckpt.log_token.0)
                    .u64(ckpt.committed_version as u64)
                    .u64(ckpt.cut_lsn);
            }
            None => {
                enc = enc.u64(0);
            }
        }
        enc.into_checked_bytes()
    }

    pub(crate) fn decode_bytes(bytes: &[u8]) -> io::Result<Self> {
        let mut dec = Decoder::new_checked(bytes)?;
        dec.magic(WAL_MANIFEST_MAGIC)?;
        if dec.u64()? != WAL_MANIFEST_FORMAT {
            return Err(invalid("unsupported WAL manifest format version"));
        }
        let min_kept_segment = dec.u64()?;
        let has_ckpt = dec.u64()?;
        let checkpoint = match has_ckpt {
            0 => None,
            1 => {
                let index_token = Guid(dec.u128()?);
                let log_token = Guid(dec.u128()?);
                if index_token.is_null() || log_token.is_null() {
                    return Err(invalid("null checkpoint GUID in WAL manifest"));
                }
                let raw_ver = dec.u64()?;
                let committed_version = u32::try_from(raw_ver)
                    .map_err(|_| invalid("WAL manifest committed_version exceeds u32::MAX"))?;
                let cut_lsn = dec.u64()?;
                Some(WalCheckpointRef {
                    index_token,
                    log_token,
                    committed_version,
                    cut_lsn,
                })
            }
            _ => return Err(invalid("invalid checkpoint flag in WAL manifest")),
        };
        dec.finish()?;
        Ok(Self {
            checkpoint,
            min_kept_segment,
        })
    }

    pub(crate) fn read_optional(dir: &Path) -> io::Result<Option<Self>> {
        let path = Self::path(dir);
        match read_bounded_metadata(&path) {
            Ok(bytes) => Self::decode_bytes(&bytes).map(Some),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub(crate) fn write(&self, dir: &Path) -> io::Result<()> {
        write_durable(&Self::path(dir), &self.encode_bytes())
    }
}
