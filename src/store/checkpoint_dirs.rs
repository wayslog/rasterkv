//! Checkpoint directory layout and durable directory management.
//!
//! ```text
//! <root>/index-checkpoints/<token>/{info.dat, ht.dat, ofb.<part>.dat ...}
//! <root>/cpr-checkpoints/<token>/{info.dat, <session-guid>.dat ...}
//! ```
use crate::codec::{IndexMetadata, LogMetadata};
use crate::device::segment_cache::{parent_dir, sync_dir};
use crate::log::{FIRST_VALID_OFFSET, HybridLog};
use crate::types::address::Address;
use crate::types::guid::Guid;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct CheckpointDirs {
    pub root: PathBuf,
}

impl CheckpointDirs {
    fn resolve_token_dir(parent: PathBuf, token: Guid) -> PathBuf {
        let lower = token.to_string();
        let lower_path = parent.join(&lower);
        if lower_path.exists() {
            return lower_path;
        }
        let upper_path = parent.join(lower.to_ascii_uppercase());
        if upper_path.exists() {
            return upper_path;
        }
        lower_path
    }

    pub fn index(&self, token: Guid) -> PathBuf {
        Self::resolve_token_dir(self.root.join("index-checkpoints"), token)
    }

    pub fn log(&self, token: Guid) -> PathBuf {
        Self::resolve_token_dir(self.root.join("cpr-checkpoints"), token)
    }

    /// Creates fresh, empty directories for `token` and syncs parent entries.
    pub fn create(&self, token: Guid) -> io::Result<()> {
        self.create_for(token, true, true)
    }

    /// Creates fresh, empty subdirectories for `token` according to which
    /// checkpoint artifacts (`index`, `log`) will be written, then syncs parent
    /// directory metadata.
    pub(crate) fn create_for(&self, token: Guid, index: bool, log: bool) -> io::Result<()> {
        if index {
            let dir = self.index(token);
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir)?;
        }
        if log {
            let dir = self.log(token);
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir)?;
        }
        self.sync_parents()?;
        Ok(())
    }

    /// Removes the `index-checkpoints/<token>` and/or `cpr-checkpoints/<token>`
    /// directories if present (ignoring missing directories).
    pub(crate) fn remove_for(&self, token: Guid, index: bool, log: bool) {
        if index {
            let _ = fs::remove_dir_all(self.index(token));
        }
        if log {
            let _ = fs::remove_dir_all(self.log(token));
        }
    }

    /// Removes both index and log checkpoint directories for `token` if present.
    pub fn remove(&self, token: Guid) {
        self.remove_for(token, true, true);
    }

    /// Removes all canonical `<Guid>` checkpoint subdirectories under
    /// `index-checkpoints` and `cpr-checkpoints` whose token is not in `keep`.
    /// Non-GUID entries are left untouched. Returns the number of unique
    /// checkpoint tokens pruned.
    pub fn prune_except(&self, keep: &[Guid]) -> io::Result<usize> {
        let keep_set: std::collections::HashSet<Guid> = keep.iter().copied().collect();
        let mut pruned_tokens = std::collections::HashSet::new();
        for child in ["index-checkpoints", "cpr-checkpoints"] {
            let dir = self.root.join(child);
            let entries = match fs::read_dir(&dir) {
                Ok(entries) => entries,
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err),
            };
            for entry in entries {
                let entry = entry?;
                if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                    continue;
                }
                let file_name = entry.file_name();
                let Some(name) = file_name.to_str() else {
                    continue;
                };
                let Some(token) = Guid::parse(name) else {
                    continue;
                };
                if !name.eq_ignore_ascii_case(&token.to_string()) || keep_set.contains(&token) {
                    continue;
                }
                match fs::remove_dir_all(entry.path()) {
                    Ok(()) => {
                        pruned_tokens.insert(token);
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                    Err(err) => return Err(err),
                }
            }
        }
        if !pruned_tokens.is_empty() {
            let _ = self.sync_parents();
        }
        Ok(pruned_tokens.len())
    }

    /// Flushes the root, `index-checkpoints`, and `cpr-checkpoints` directory
    /// metadata so newly created token subdirectories survive power loss.
    pub fn sync_parents(&self) -> io::Result<()> {
        let root = if self.root.as_os_str().is_empty() {
            Path::new(".")
        } else {
            self.root.as_path()
        };
        if root.parent().is_some() {
            sync_dir(parent_dir(root))?;
        }
        sync_dir(root)?;
        for sub in ["index-checkpoints", "cpr-checkpoints"] {
            let dir = root.join(sub);
            if dir.exists() {
                sync_dir(&dir)?;
            }
        }
        Ok(())
    }

    fn list_token_dirs(dir: &Path) -> Vec<(Guid, PathBuf)> {
        let Ok(entries) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            let Some(token) = Guid::parse(name) else {
                continue;
            };
            if name.eq_ignore_ascii_case(&token.to_string()) {
                out.push((token, entry.path()));
            }
        }
        out
    }

    /// Scans `index-checkpoints` and `cpr-checkpoints` for existing committed
    /// checkpoints, returning:
    /// 1. `latest_pair`: the highest-ranked recoverable [`CommittedCheckpointPair`].
    /// 2. `latest_index`: `(index_token, version, log_begin_address)` of the most
    ///    advanced valid `IndexMetadata`.
    pub(crate) fn scan_committed_checkpoints(
        &self,
    ) -> (Option<CommittedCheckpointPair>, Option<IndexCheckpointInfo>) {
        let mut index_metas = Vec::new();
        let mut latest_index: Option<(CheckpointRank, IndexCheckpointInfo)> = None;
        for (tok, dir) in Self::list_token_dirs(&self.root.join("index-checkpoints")) {
            let Ok(meta) = IndexMetadata::read(&dir) else {
                continue;
            };
            if meta.log_begin_address > meta.checkpoint_start_address {
                continue;
            }
            let rank = (
                meta.checkpoint_start_address,
                meta.log_begin_address,
                meta.version,
            );
            if latest_index.is_none_or(|(best, _)| rank > best) {
                latest_index = Some((
                    rank,
                    IndexCheckpointInfo {
                        token: tok,
                        version: meta.version,
                        log_begin_address: meta.log_begin_address,
                    },
                ));
            }
            index_metas.push((tok, meta));
        }

        let mut best_pair: Option<(CheckpointRank, CommittedCheckpointPair)> = None;
        for (tok, log_dir) in Self::list_token_dirs(&self.root.join("cpr-checkpoints")) {
            let Ok(log) = LogMetadata::read(&log_dir) else {
                continue;
            };
            if !log.session_serials(&log_dir).all(|res| res.is_ok()) {
                continue;
            }
            let paired_idx = index_metas
                .iter()
                .find(|(idx_tok, idx)| {
                    *idx_tok == tok
                        && idx.version == log.version
                        && idx.checkpoint_start_address <= log.final_address
                })
                .or_else(|| {
                    index_metas
                        .iter()
                        .filter(|(_, idx)| {
                            idx.version == log.version
                                && idx.checkpoint_start_address <= log.final_address
                        })
                        .max_by_key(|(_, idx)| {
                            (idx.checkpoint_start_address, idx.log_begin_address)
                        })
                });
            let Some(&(idx_tok, ref idx)) = paired_idx else {
                continue;
            };
            let pair = CommittedCheckpointPair {
                index_token: idx_tok,
                log_token: tok,
                version: log.version,
                log_begin_address: idx.log_begin_address,
                final_address: log.final_address,
            };
            let rank = pair.rank();
            if best_pair.is_none_or(|(best, _)| rank > best) {
                best_pair = Some((rank, pair));
            }
        }

        (
            best_pair.map(|(_, info)| info),
            latest_index.map(|(_, info)| info),
        )
    }

    pub(crate) fn latest_committed_pair(&self) -> Option<CommittedCheckpointPair> {
        self.scan_committed_checkpoints().0
    }

    /// Reads and validates a specific `(index_token, log_token)` committed pair
    /// on disk, returning `None` if either component was pruned or invalid.
    pub(super) fn read_committed_pair(
        &self,
        index_token: Guid,
        log_token: Guid,
        hlog: &HybridLog,
    ) -> Option<CommittedCheckpointPair> {
        let idx = IndexMetadata::read(&self.index(index_token)).ok()?;
        let log_dir = self.log(log_token);
        let log = LogMetadata::read(&log_dir).ok()?;
        if !valid_checkpoint_metadata(hlog, &idx, &log)
            || !log.session_serials(&log_dir).all(|res| res.is_ok())
        {
            return None;
        }
        Some(CommittedCheckpointPair {
            index_token,
            log_token,
            version: log.version,
            log_begin_address: idx.log_begin_address,
            final_address: log.final_address,
        })
    }
}

/// Apply the same geometry and version checks to a WAL anchor and to the
/// pair selected for recovery, even when a newer generation is available.
pub(super) fn valid_checkpoint_metadata(
    hlog: &HybridLog,
    index: &IndexMetadata,
    log: &LogMetadata,
) -> bool {
    let begin = index.log_begin_address;
    let start = index.checkpoint_start_address;
    let end = log.final_address;
    index.version == log.version
        && (!log.use_snapshot_file
            || (log.flushed_address <= end && hlog.valid_address(log.flushed_address)))
        && begin >= Address::new(0, FIRST_VALID_OFFSET)
        && begin <= start
        && start <= end
        && [begin, start, end]
            .into_iter()
            .all(|a| hlog.valid_record_boundary(a))
}

pub(crate) type CheckpointRank = (Address, Address, u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndexCheckpointInfo {
    pub(crate) token: Guid,
    pub(crate) version: u32,
    pub(crate) log_begin_address: Address,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CommittedCheckpointPair {
    pub(crate) index_token: Guid,
    pub(crate) log_token: Guid,
    pub(crate) version: u32,
    pub(crate) log_begin_address: Address,
    pub(crate) final_address: Address,
}

impl CommittedCheckpointPair {
    #[inline]
    pub(crate) fn rank(&self) -> CheckpointRank {
        (self.final_address, self.log_begin_address, self.version)
    }
}
