//! Recovery from a CPR checkpoint (FASTER `Recover`, `RecoverFromPage`,
//! `RestoreHybridLog`, `ContinueSession`).
use super::session::Session;
use super::state::{Action, Phase, SystemState, is_next_record_version};
use super::{FasterKv, FasterKvCore};
use crate::codec::{IndexMetadata, LogMetadata};
use crate::device::SECTOR;
use crate::device::aligned_buf::AlignedBuf;
use crate::index::CheckpointVerify;
use crate::log::FIRST_VALID_OFFSET;
use crate::types::address::Address;
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use crate::types::record::Layout;
use crate::types::record::page_frame::{RawFrameStep, decode_raw_frame};
use crate::types::status::Status;
use std::sync::PoisonError;
use std::sync::mpsc;

/// What a successful recovery restored.
#[derive(Clone, Debug)]
pub struct RecoveryInfo {
    /// Version of the recovered checkpoint; the store continues at `version + 1`.
    pub version: u32,
    /// Sessions that can resume with `continue_session`.
    pub sessions: Vec<Guid>,
}

type ReplayUpdate<'a> = dyn FnMut(u64, Address) -> Result<(), Status> + 'a;

impl<K: Key, V: Value> FasterKv<K, V> {
    /// Restores a freshly created store, built on the same log device, from
    /// an index checkpoint and a hybrid-log checkpoint with the same version.
    /// Recovery requires exclusive access, including exclusion of scanners.
    ///
    /// ```compile_fail
    /// use rasterkv::{FasterKv, Guid, StoreConfig};
    /// let mut store = FasterKv::<u64, u64>::new(StoreConfig::default());
    /// let session = store.start_session();
    /// let _ = store.recover(Guid::new(), Guid::new());
    /// drop(session);
    /// ```
    ///
    /// ```compile_fail
    /// use rasterkv::{FasterKv, Guid, StoreConfig};
    /// let mut store = FasterKv::<u64, u64>::new(StoreConfig::default());
    /// let scanner = store.scan(store.begin_address(), store.tail_address());
    /// let _ = store.recover(Guid::new(), Guid::new());
    /// drop(scanner);
    /// ```
    /// Returns Aborted for a used log or storage still retained by deferred
    /// work. A failure once index loading starts leaves the store unavailable:
    /// new sessions and recovery retries are rejected. Use a fresh store.
    pub fn recover(&mut self, index_token: Guid, log_token: Guid) -> Result<RecoveryInfo, Status> {
        self.recover_with_index(index_token, log_token, None)
    }

    pub(crate) fn recover_with_index(
        &mut self,
        index_token: Guid,
        log_token: Guid,
        replay: Option<&mut ReplayUpdate<'_>>,
    ) -> Result<RecoveryInfo, Status> {
        let was_running = self.stop_background_compaction();
        let result = self
            .core_mut()
            .recover_with_index(index_token, log_token, replay);
        if was_running && (result.is_ok() || self.inner.state.load().action != Action::Recover) {
            self.start_background_compaction();
        }
        result
    }

    /// Resumes a recovered session and returns it with its persisted serial
    /// number: every operation up to that serial survived the checkpoint.
    ///
    /// Matches C++ FASTER single-store semantics: recovered tokens remain
    /// available until resumed on this instance, and subsequent single-store
    /// checkpoints persist only active participating sessions (use `F2Kv`
    /// if un-resumed sessions must carry forward across joint checkpoints).
    pub fn continue_session(&self, guid: Guid) -> Option<(Session<'_, K, V>, u64)> {
        self.inner.continue_session(guid)
    }
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    pub(crate) fn recover_with_index(
        &mut self,
        index_token: Guid,
        log_token: Guid,
        mut replay: Option<&mut ReplayUpdate<'_>>,
    ) -> Result<RecoveryInfo, Status> {
        let dirs = self.dirs.as_ref().ok_or(Status::IoError)?;
        let index_dir = dirs.index(index_token);
        let log_dir = dirs.log(log_token);
        if !self.hlog.recovery_ready() {
            return Err(Status::Aborted);
        }
        let rest = self.state.load();
        let recovering = rest.start(Action::Recover);
        if rest.phase != Phase::Rest
            || rest.action != Action::None
            || !self.state.compare_exchange(rest, recovering)
        {
            return Err(Status::Aborted);
        }
        let mut index_load_started = false;
        let result = self.recover_inner(
            index_token,
            index_dir,
            log_dir,
            &mut index_load_started,
            &mut replay,
        );
        let version = result
            .as_ref()
            .map_or(rest.version, |info| info.version.wrapping_add(1));
        // Keeping Action::Recover after a possibly partial index load poisons
        // this store through the existing session and action admission checks.
        if result.is_ok() || !index_load_started {
            self.state.store(SystemState::rest(version));
        }
        result
    }

    fn recover_inner(
        &mut self,
        index_token: Guid,
        index_dir: std::path::PathBuf,
        log_dir: std::path::PathBuf,
        index_load_started: &mut bool,
        replay: &mut Option<&mut ReplayUpdate<'_>>,
    ) -> Result<RecoveryInfo, Status> {
        let meta_err = |err: std::io::Error| {
            if err.kind() == std::io::ErrorKind::InvalidData {
                Status::Corruption
            } else {
                Status::IoError
            }
        };
        let index_meta = IndexMetadata::read(&index_dir).map_err(meta_err)?;
        let log_meta = LogMetadata::read(&log_dir).map_err(meta_err)?;
        if index_meta.version != log_meta.version {
            return Err(Status::Corruption);
        }
        if log_meta.use_snapshot_file
            && (log_meta.flushed_address > log_meta.final_address
                || !self.hlog.valid_address(log_meta.flushed_address))
        {
            return Err(Status::Corruption);
        }
        let begin = index_meta.log_begin_address;
        let start = index_meta.checkpoint_start_address;
        let end = log_meta.final_address;
        if ![begin, start, end]
            .into_iter()
            .all(|address| self.hlog.valid_record_boundary(address))
            || begin < Address::new(0, FIRST_VALID_OFFSET)
            || begin > start
            || start > end
        {
            return Err(Status::Corruption);
        }
        let artifact_err = |err: std::io::Error| match err.kind() {
            std::io::ErrorKind::InvalidData
            | std::io::ErrorKind::UnexpectedEof
            | std::io::ErrorKind::NotFound => Status::Corruption,
            _ => Status::IoError,
        };
        let snapshot_source = if log_meta.use_snapshot_file {
            let file = std::fs::File::open(log_dir.join("snapshot.dat")).map_err(artifact_err)?;
            Some((file, log_meta.flushed_address.page()))
        } else {
            None
        };
        let tokens = log_meta
            .session_serials(&log_dir)
            .collect::<std::io::Result<_>>()
            .map_err(artifact_err)?;
        *index_load_started = true;
        if replay.is_none() {
            if index_meta.num_ht_bytes == 0
                || index_meta.num_ht_bytes != index_meta.table_size.saturating_mul(64)
            {
                return Err(Status::Corruption);
            }
            let valid_boundary = |address| self.hlog.valid_record_boundary(address);
            let verify = CheckpointVerify {
                expected_table_size: index_meta.table_size,
                expected_num_ht_bytes: index_meta.num_ht_bytes,
                expected_num_ofb_bytes: index_meta.num_ofb_bytes,
                expected_ofb_count: index_meta.ofb_count,
                final_address: end,
                valid_record_boundary: &valid_boundary,
            };
            self.index
                .read_checkpoint_verified(
                    &index_dir.join("ht.dat"),
                    &index_dir.join("ofb.dat"),
                    &verify,
                )
                .map_err(artifact_err)?;
        }
        // Replay fuzzy-window records `[start, end)`, persist `v+1` invalidations,
        // and (when `use_snapshot_file` is true) materialize every active page
        // from `snapshot.dat` onto the main HLog device before `restore_hybrid_log`
        // reloads the in-memory tail window from the HLog device (matching C++
        // `RecoverHybridLog` / `RecoverHybridLogFromSnapshotFile` + `RestoreHybridLog`).
        let mut wrote_to_hlog = false;
        if let Some((ref snap_file, snap_start_page)) = snapshot_source {
            if begin < end {
                let end_page = end.page() + u64::from(end.offset() > 0);
                if start < end && start.page() < snap_start_page {
                    let hlog_replay_end = snap_start_page.min(end_page);
                    for page in start.page()..hlog_replay_end {
                        wrote_to_hlog |=
                            self.recover_hlog_page(page, start, end, log_meta.version, replay)?;
                    }
                }
                let first_snap_page = snap_start_page.max(begin.page());
                for page in first_snap_page..end_page {
                    self.recover_and_persist_snapshot_page(
                        snap_file,
                        snap_start_page,
                        page,
                        begin,
                        start,
                        end,
                        log_meta.version,
                        replay,
                    )?;
                    wrote_to_hlog = true;
                }
            }
        } else if start < end {
            let end_page = end.page() + u64::from(end.offset() > 0);
            for page in start.page()..end_page {
                wrote_to_hlog |=
                    self.recover_hlog_page(page, start, end, log_meta.version, replay)?;
            }
        }
        if wrote_to_hlog {
            self.hlog.sync_device().map_err(|_| Status::IoError)?;
        }
        self.restore_hybrid_log(index_meta.log_begin_address, end)?;
        self.cpr_start_tail.store(end);
        if self.external_index_buckets.is_none() {
            self.checkpoint_floor.store(index_meta.log_begin_address);
            *self
                .last_index_checkpoint
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                Some(super::checkpoint_dirs::IndexCheckpointInfo {
                    token: index_token,
                    version: index_meta.version,
                    log_begin_address: index_meta.log_begin_address,
                });
        }
        *self
            .continue_tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = tokens;
        Ok(RecoveryInfo {
            version: log_meta.version,
            sessions: log_meta.sessions,
        })
    }

    #[inline]
    fn page_limit_until(&self, page: u64, end: Address) -> usize {
        if end.page() == page {
            end.offset() as usize
        } else {
            self.hlog.page_size() as usize
        }
    }

    #[inline]
    fn page_valid_start_offset(page: u64, begin: Address) -> usize {
        let page_floor = if page == 0 { FIRST_VALID_OFFSET } else { 0 };
        if page == begin.page() {
            begin.offset().max(page_floor) as usize
        } else {
            page_floor as usize
        }
    }

    /// Reads `[0, min(page_size, end))` of `page` from the backing HLog device.
    fn read_page_prefix_from_hlog(&self, page: u64, end: Address) -> Result<Vec<u8>, Status> {
        let limit = self.page_limit_until(page, end);
        let (tx, rx) = mpsc::channel();
        self.hlog.read_async(
            Address::new(page, 0),
            limit,
            Box::new(move |r| drop(tx.send(r))),
        );
        let bytes = self
            .hlog
            .device
            .wait_for_completion(rx)
            .map_err(|_| Status::IoError)?
            .map_err(|_| Status::IoError)?;
        if bytes.len() != limit {
            return Err(Status::IoError);
        }
        Ok(bytes)
    }

    /// Reads `[0, min(page_size, end))` of `page` (`>= snap_start_page`) from
    /// `snapshot.dat` into a `DIRECT_IO_ALIGN`-aligned buffer (`>= RECORD_ALIGN`).
    fn read_page_prefix_from_snapshot(
        &self,
        snap_file: &std::fs::File,
        snap_start_page: u64,
        page: u64,
        end: Address,
    ) -> Result<AlignedBuf, Status> {
        let limit = self.page_limit_until(page, end);
        let file_offset = (page - snap_start_page) * self.hlog.page_size();
        let mut aligned = AlignedBuf::new_direct(limit.next_multiple_of(SECTOR as usize));
        crate::device::segment_cache::read_exact_at(
            snap_file,
            &mut aligned.as_mut_slice()[..limit],
            file_offset,
        )
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                Status::Corruption
            } else {
                Status::IoError
            }
        })?;
        Ok(aligned)
    }

    /// Replays records on a single main-HLog page within `[start, end)` and
    /// writes back the page prefix whenever any `v+1` record is invalidated.
    fn recover_hlog_page(
        &self,
        page: u64,
        start: Address,
        end: Address,
        version: u32,
        replay: &mut Option<&mut ReplayUpdate<'_>>,
    ) -> Result<bool, Status> {
        let mut input = self.read_page_prefix_from_hlog(page, end)?;
        let mut aligned = None;
        let bytes = record_aligned_page(&mut input, Layout::<K, V>::RECORD_ALIGN, &mut aligned);
        let changed = self.recover_page_buffer(page, start, version, bytes, replay)?;
        if changed {
            self.write_page_prefix(page, aligned.unwrap_or_else(|| padded_page(&input)))?;
        }
        Ok(changed)
    }

    /// Reads one active snapshot page from `snapshot.dat`, replays and
    /// invalidates any fuzzy-window records (`>= start`) in place, validates
    /// framing, and persists the page onto the main HLog device.
    #[allow(clippy::too_many_arguments)]
    fn recover_and_persist_snapshot_page(
        &self,
        snap_file: &std::fs::File,
        snap_start_page: u64,
        page: u64,
        begin: Address,
        start: Address,
        end: Address,
        version: u32,
        replay: &mut Option<&mut ReplayUpdate<'_>>,
    ) -> Result<(), Status> {
        let limit = self.page_limit_until(page, end);
        let mut buf = self.read_page_prefix_from_snapshot(snap_file, snap_start_page, page, end)?;
        let bytes = &mut buf.as_mut_slice()[..limit];
        if start < end && page >= start.page() {
            let _ = self.recover_page_buffer(page, start, version, bytes, replay)?;
        }
        let validate_start = Self::page_valid_start_offset(page, begin);
        self.validate_page_bytes(page, validate_start, bytes)?;
        self.write_page_prefix(page, buf)
    }

    /// Replays the records in `bytes` (aligned to `>= RECORD_ALIGN`) for `page`
    /// starting at `max(start, page_start)` into the index and marks records
    /// newer than `version` invalid in place (FASTER `RecoverFromPage`).
    fn recover_page_buffer(
        &self,
        page: u64,
        start: Address,
        version: u32,
        bytes: &mut [u8],
        replay: &mut Option<&mut ReplayUpdate<'_>>,
    ) -> Result<bool, Status> {
        let align = Layout::<K, V>::RECORD_ALIGN;
        debug_assert_eq!(bytes.as_ptr().align_offset(align), 0);
        let mut offset = if start.page() == page {
            start.offset() as usize
        } else {
            0
        };
        if !offset.is_multiple_of(align) {
            return Err(Status::Corruption);
        }
        let mut changed = false;
        let len = bytes.len();
        let base_ptr = bytes.as_mut_ptr();
        loop {
            // SAFETY: `base_ptr` is aligned to `RECORD_ALIGN` over `len` initialized bytes.
            match unsafe { decode_raw_frame::<K, V>(base_ptr, len, &mut offset) } {
                RawFrameStep::Skip { .. } => continue,
                RawFrameStep::EndOfPage { .. } => break,
                RawFrameStep::Corruption => return Err(Status::Corruption),
                RawFrameStep::Record {
                    offset: rec_off,
                    info,
                    record,
                    ..
                } => {
                    let address = Address::new(page, rec_off as u64);
                    if !self.valid_previous(info.previous(), address) {
                        return Err(Status::Corruption);
                    }
                    let next_version = is_next_record_version(info.version(), version);
                    if info.invalid() && (!next_version || replay.is_some()) {
                        continue;
                    }
                    let target = if next_version {
                        if !info.invalid() {
                            record.set_invalid();
                            changed = true;
                        }
                        if info.previous() >= start {
                            continue;
                        }
                        info.previous()
                    } else {
                        if !info.tombstone()
                            // SAFETY: complete aligned value lies within `bytes`.
                            && !unsafe { V::validate_persisted_ptr(record.value_ptr()) }
                        {
                            return Err(Status::Corruption);
                        }
                        address
                    };
                    // SAFETY: the complete inline key is available in aligned memory.
                    let hash = unsafe { K::hash_ptr(record.key_ptr()) };
                    if let Some(replay) = replay.as_deref_mut() {
                        replay(hash, target)?;
                    } else if !info.invalid() && target != Address::INVALID {
                        self.index.find_or_create(hash).store(target);
                    } else if let Some(slot) = self.index.find(hash)
                        && (!info.invalid() || slot.entry.address() >= address)
                    {
                        if target == Address::INVALID {
                            let _ = slot.try_clear();
                        } else {
                            slot.store(target);
                        }
                    }
                }
            }
        }
        Ok(changed)
    }

    fn write_page_prefix(&self, page: u64, aligned: AlignedBuf) -> Result<(), Status> {
        let (tx, rx) = mpsc::channel();
        let data = aligned.as_ptr();
        let len = aligned.len();
        let offset = self.hlog.device_offset(Address::new(page, 0));
        // SAFETY: `aligned` stays alive in the callback until the write ends.
        unsafe {
            self.hlog.write_async(
                offset,
                data,
                len,
                Box::new(move |r| {
                    drop(aligned);
                    drop(tx.send(r));
                }),
            )
        };
        self.hlog
            .device
            .wait_for_completion(rx)
            .map_err(|_| Status::IoError)?
            .map_err(|_| Status::IoError)
    }

    /// Validates every record header, payload length, `previous` pointer, and
    /// trailing zero padding in a resident page slice before loading it into
    /// the hybrid log. Takes `&mut [u8]` to preserve mutable provenance for
    /// interior-mutable `Value` types (e.g. `AtomicU64`) under Stacked Borrows.
    fn validate_page_bytes(
        &self,
        page: u64,
        start_offset: usize,
        input: &mut [u8],
    ) -> Result<(), Status> {
        validate_page_bytes_raw::<K, V>(page, start_offset, input, |prev, addr| {
            self.valid_previous(prev, addr)
        })
    }

    fn issue_hlog_page_read(
        &self,
        page: u64,
        tail: Address,
    ) -> (u64, usize, mpsc::Receiver<std::io::Result<Vec<u8>>>) {
        let limit = self.page_limit_until(page, tail);
        let (tx, rx) = mpsc::channel();
        self.hlog.read_async(
            Address::new(page, 0),
            limit,
            Box::new(move |r| drop(tx.send(r))),
        );
        (page, limit, rx)
    }

    /// Loads the last pages from the main HLog device into memory and resets
    /// the log boundaries (FASTER `RestoreHybridLog`).
    fn restore_hybrid_log(&mut self, begin: Address, tail: Address) -> Result<(), Status> {
        if begin > tail || !self.hlog.valid_address(begin) || !self.hlog.valid_address(tail) {
            return Err(Status::Corruption);
        }
        if begin == tail {
            self.hlog.recovery_reset(begin, begin, tail);
            return Ok(());
        }
        let end_page = tail.page() + (tail.offset() > 0) as u64;
        // GC may have deleted every segment before begin. Only the retained
        // window can be read, even when it is smaller than the memory window.
        let start_page = end_page
            .saturating_sub(self.hlog.frames().saturating_sub(4).max(1))
            .max(begin.page());
        const PIPELINE_DEPTH: usize = 8;
        let mut inflight = std::collections::VecDeque::with_capacity(PIPELINE_DEPTH);
        let mut next_issue = start_page;
        while next_issue < end_page && inflight.len() < PIPELINE_DEPTH {
            inflight.push_back(self.issue_hlog_page_read(next_issue, tail));
            next_issue += 1;
        }
        let mut status = Ok(());
        while let Some((page, limit, rx)) = inflight.pop_front() {
            let received = self
                .hlog
                .device
                .wait_for_completion(rx)
                .map_err(|_| Status::IoError)
                .and_then(|res| res.map_err(|_| Status::IoError));
            if status.is_err() {
                continue;
            }
            let mut bytes = match received {
                Ok(bytes) if bytes.len() == limit => bytes,
                _ => {
                    status = Err(Status::IoError);
                    continue;
                }
            };
            if next_issue < end_page {
                inflight.push_back(self.issue_hlog_page_read(next_issue, tail));
                next_issue += 1;
            }
            let start_offset = Self::page_valid_start_offset(page, begin);
            if let Err(err) = self.validate_page_bytes(page, start_offset, &mut bytes) {
                status = Err(err);
                continue;
            }
            if page == start_page
                && let Some(cache) = self.cold_blocks.as_mut().and_then(std::sync::Arc::get_mut)
            {
                cache.restore_index(begin, start_page, &bytes);
            }
            self.hlog.load_page(page, &bytes);
        }
        status?;
        let head = if start_page == 0 {
            Address::new(0, FIRST_VALID_OFFSET)
        } else {
            Address::new(start_page, 0)
        };
        self.hlog.recovery_reset(begin, head.max(begin), tail);
        Ok(())
    }

    /// Resumes a recovered session and returns it with its persisted serial
    /// number: every operation up to that serial survived the checkpoint.
    pub(crate) fn continue_session(&self, guid: Guid) -> Option<(Session<'_, K, V>, u64)> {
        let mut tokens = self
            .continue_tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let serial = *tokens.get(&guid)?;
        let session = Session::try_new(self, guid, serial)?;
        tokens.remove(&guid);
        Some((session, serial))
    }
}

fn padded_page(input: &[u8]) -> AlignedBuf {
    let mut buf = AlignedBuf::new_direct(input.len().next_multiple_of(SECTOR as usize));
    buf.as_mut_prefix(input.len()).copy_from_slice(input);
    buf
}

fn record_aligned_page<'a>(
    input: &'a mut [u8],
    align: usize,
    aligned: &'a mut Option<AlignedBuf>,
) -> &'a mut [u8] {
    if input.as_ptr().align_offset(align) == 0 {
        input
    } else {
        aligned
            .insert(padded_page(input))
            .as_mut_prefix(input.len())
    }
}

/// Stateless page validator shared by recovery and in-memory fuzzing.
///
/// Validates every record header, payload length, `previous` pointer, and
/// trailing zero padding in `input`. Takes `&mut [u8]` to preserve mutable
/// provenance for interior-mutable `Value` types under Stacked Borrows.
pub(crate) fn validate_page_bytes_raw<K: Key, V: Value>(
    page: u64,
    start_offset: usize,
    input: &mut [u8],
    valid_previous: impl Fn(Address, Address) -> bool,
) -> Result<(), Status> {
    let align = Layout::<K, V>::RECORD_ALIGN;
    if !start_offset.is_multiple_of(align) {
        return Err(Status::Corruption);
    }
    if input.is_empty() {
        return if start_offset == 0 {
            Ok(())
        } else {
            Err(Status::Corruption)
        };
    }
    let mut aligned = None;
    let bytes = record_aligned_page(input, align, &mut aligned);
    let mut offset = start_offset;
    let len = bytes.len();
    let base_ptr = bytes.as_mut_ptr();
    loop {
        // SAFETY: `base_ptr` is aligned to `RECORD_ALIGN` over `len` initialized bytes.
        match unsafe { decode_raw_frame::<K, V>(base_ptr, len, &mut offset) } {
            RawFrameStep::Skip { .. } => continue,
            RawFrameStep::EndOfPage {
                null_sentinel,
                trailing_sub_word,
            } => {
                if !null_sentinel && trailing_sub_word != 0 {
                    return Err(Status::Corruption);
                }
                return Ok(());
            }
            RawFrameStep::Corruption => return Err(Status::Corruption),
            RawFrameStep::Record {
                offset: rec_off,
                info,
                record,
                ..
            } => {
                let address = Address::new(page, rec_off as u64);
                if !valid_previous(info.previous(), address) {
                    return Err(Status::Corruption);
                }
                if !info.invalid()
                    && !info.tombstone()
                    // SAFETY: complete aligned value lies within `bytes`.
                    && !unsafe { V::validate_persisted_ptr(record.value_ptr()) }
                {
                    return Err(Status::Corruption);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::codec::{IndexMetadata, LogMetadata};
    use crate::device::{Device, DeviceOptions, FileDevice, ReadCallback, WriteCallback};
    use crate::index::HashIndex;
    use crate::log::{Allocation, FIRST_VALID_OFFSET, LogConfig, NewPageResult};
    use crate::store::checkpoint_dirs::CheckpointDirs;
    use crate::store::state::{Action, Phase, SystemState};
    use crate::store::{FasterKv, StoreConfig};
    use crate::types::address::Address;
    use crate::types::guid::Guid;
    use crate::types::kv::{KeyContext, ReadContext, RmwContext, UpsertContext, ValueSlot};
    use crate::types::status::Status;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use std::cell::Cell;
    use std::rc::Rc;

    #[derive(Clone)]
    struct PutGet {
        key: u64,
        value: u64,
        out: Rc<Cell<Option<(Status, u64)>>>,
    }
    // SAFETY: fixed-size u64 key.
    unsafe impl KeyContext<u64> for PutGet {
        fn key(&self) -> &u64 {
            &self.key
        }
    }
    impl ReadContext<u64, AtomicU64> for PutGet {
        fn get(&mut self, value: &AtomicU64) {
            self.value = value.load(Ordering::Relaxed);
        }
        fn on_complete(&mut self, status: Status) {
            self.out.set(Some((status, self.value)));
        }
    }
    // SAFETY: fixed-size AtomicU64 value with atomic in-place store.
    unsafe impl UpsertContext<u64, AtomicU64> for PutGet {
        fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
            slot.write(AtomicU64::new(self.value));
        }
        fn put_atomic(&mut self, value: &AtomicU64) -> bool {
            value.store(self.value, Ordering::Relaxed);
            true
        }
    }

    #[derive(Default)]
    struct NoReads(AtomicU64);

    impl Device for NoReads {
        unsafe fn write_async(&self, _: u64, _: *const u8, _: usize, done: WriteCallback) {
            done(Ok(()));
        }

        fn read_async(&self, _: u64, _: usize, done: ReadCallback) {
            self.0.fetch_add(1, Ordering::Relaxed);
            done(Err(std::io::Error::other("segment was truncated")));
        }
    }

    #[test]
    fn replay_reuses_aligned_input_and_keeps_changes_in_padded_copy_otherwise() {
        let mut buf = super::AlignedBuf::new(128, 64);
        let input = buf.as_mut_slice();
        let mut aligned = None;
        super::record_aligned_page(&mut input[..64], 64, &mut aligned)[0] = 1;
        assert!(aligned.is_none());
        assert_eq!(input[0], 1);

        input[1..65].fill(2);
        let bytes = super::record_aligned_page(&mut input[1..65], 64, &mut aligned);
        assert_eq!(bytes.as_ptr().align_offset(64), 0);
        assert_eq!(bytes, &[2; 64]);
        bytes[0] = 3;
        let page = aligned.unwrap();
        assert_eq!(page.len(), super::SECTOR as usize);
        assert_eq!(page.as_slice()[0], 3);
        assert!(page.as_slice()[64..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn page_validation_accepts_unaligned_buffers_and_rejects_partial_records() {
        let validate = |start, input: &mut [u8]| {
            super::validate_page_bytes_raw::<u64, u64>(1, start, input, |_, _| true)
        };
        let mut data = [[0; 8]; 3];
        data[0] = (1u64 << 48).to_ne_bytes();
        data[1] = 123u64.to_ne_bytes();
        data[2] = 456u64.to_ne_bytes();
        let mut buf = [0; 32];
        let offset = buf.as_ptr().align_offset(8) + 1;
        let bytes = &mut buf[offset..offset + 24];
        bytes.copy_from_slice(&data.as_flattened()[..24]);
        assert_eq!(validate(0, bytes), Ok(()));
        assert_eq!(validate(1, bytes), Err(Status::Corruption));
        assert_eq!(validate(0, &mut bytes[..7]), Err(Status::Corruption));
        assert_eq!(validate(0, &mut []), Ok(()));
        assert_eq!(validate(8, &mut []), Err(Status::Corruption));
    }

    #[test]
    fn empty_recovery_window_never_reads_a_truncated_segment() {
        let device = Arc::new(NoReads::default());
        let mut store = FasterKv::<u64, AtomicU64>::with_device(
            StoreConfig {
                index_buckets: 16,
                log: LogConfig {
                    page_bits: 12,
                    memory_pages: 16,
                    mutable_fraction: 0.5,
                },
                ..Default::default()
            },
            device.clone(),
        );
        for tail in [Address::new(32, 0), Address::new(32, 72)] {
            assert_eq!(store.core_mut().restore_hybrid_log(tail, tail), Ok(()));
            assert_eq!(store.inner.hlog.begin.load(), tail);
            assert_eq!(store.inner.hlog.head.load(), tail);
            assert_eq!(store.inner.hlog.tail(), tail);
        }
        assert_eq!(device.0.load(Ordering::Relaxed), 0);
        assert_eq!(
            store
                .core_mut()
                .restore_hybrid_log(Address::new(33, 0), Address::new(32, 0)),
            Err(Status::Corruption)
        );
        for boundary in [Address::new(0, 4097), Address::new(1, 0).to_read_cache()] {
            assert_eq!(
                store.core_mut().restore_hybrid_log(boundary, boundary),
                Err(Status::Corruption)
            );
        }
    }

    #[test]
    fn recovery_excludes_other_actions_and_new_sessions() {
        let dir = std::env::temp_dir().join(format!("raster-recover-excl-{}", std::process::id()));
        let mut store = FasterKv::<u64, AtomicU64>::new(StoreConfig {
            index_buckets: 64,
            checkpoint_dir: Some(dir),
            ..StoreConfig::default()
        });
        // An action that has started but not yet left REST.
        store
            .inner
            .state
            .store(SystemState::rest(1).start(Action::Gc));
        assert_eq!(
            store.recover(Guid::new(), Guid::new()).err(),
            Some(Status::Aborted)
        );
        // Recovery itself stays in REST while it loads the log.
        store
            .inner
            .state
            .store(SystemState::rest(1).start(Action::Recover));
        assert!(store.try_start_session().is_none());
        store.inner.state.store(SystemState::rest(1));
        assert!(store.try_start_session().is_some());
    }

    #[test]
    fn recovery_rejects_used_and_partially_restored_logs() {
        let dir = std::env::temp_dir().join(format!("raster-recover-fresh-{}", Guid::new()));
        let config = StoreConfig {
            index_buckets: 16,
            log: LogConfig {
                page_bits: 12,
                memory_pages: 4,
                mutable_fraction: 0.5,
            },
            checkpoint_dir: Some(dir),
            ..Default::default()
        };
        let mut store = FasterKv::<u64, u64>::new(config.clone());
        // Metadata errors before a page load still allow a corrected retry.
        for _ in 0..2 {
            assert_eq!(
                store.recover(Guid::new(), Guid::new()).err(),
                Some(Status::IoError)
            );
        }
        let _ = store.inner.hlog.allocate(8);
        assert_eq!(
            store.recover(Guid::new(), Guid::new()).err(),
            Some(Status::Aborted)
        );

        for reset in [false, true] {
            let mut store = FasterKv::<u64, u64>::new(config.clone());
            let start = store.inner.hlog.tail();
            if reset {
                store.core_mut().hlog.recovery_reset(start, start, start);
            } else {
                store.core_mut().hlog.load_page(0, &[0; 64]);
            }
            assert_eq!(store.inner.hlog.tail(), start);
            assert_eq!(
                store.recover(Guid::new(), Guid::new()).err(),
                Some(Status::Aborted)
            );
        }
    }

    #[test]
    fn recovery_rejects_unaligned_metadata_before_reading_pages() {
        let root = std::env::temp_dir().join(format!("raster-recover-alignment-{}", Guid::new()));
        let dirs = CheckpointDirs { root: root.clone() };
        let token = Guid::new();
        dirs.create(token).unwrap();
        let summary = HashIndex::new(16)
            .write_checkpoint_with_direct(
                &dirs.index(token).join("ht.dat"),
                &dirs.index(token).join("ofb.dat"),
                Some(&|address| address),
                false,
            )
            .unwrap();
        let device = Arc::new(NoReads::default());
        for [begin, start, end] in [[64, 65, 96], [65, 72, 96], [64, 64, 89]] {
            IndexMetadata {
                version: 1,
                table_size: 16,
                num_ht_bytes: summary.num_ht_bytes,
                num_ofb_bytes: summary.num_ofb_bytes,
                ofb_count: summary.ofb_count,
                log_begin_address: Address::new(0, begin),
                checkpoint_start_address: Address::new(0, start),
            }
            .write(&dirs.index(token))
            .unwrap();
            LogMetadata {
                version: 1,
                flushed_address: Address::new(0, begin),
                final_address: Address::new(0, end),
                ..Default::default()
            }
            .write(&dirs.log(token))
            .unwrap();
            let mut store = FasterKv::<u64, u64>::with_device(
                StoreConfig {
                    index_buckets: 16,
                    checkpoint_dir: Some(root.clone()),
                    log: LogConfig {
                        page_bits: 12,
                        memory_pages: 4,
                        mutable_fraction: 0.5,
                    },
                    ..Default::default()
                },
                device.clone(),
            );
            assert_eq!(store.recover(token, token).err(), Some(Status::Corruption));
            assert_eq!(device.0.load(Ordering::Relaxed), 0);
            assert_eq!(store.inner.hlog.tail(), Address::new(0, 64));
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn recovery_page_read_failure_poisoned_after_index_load() {
        let root = std::env::temp_dir().join(format!("raster-recover-poison-{}", Guid::new()));
        let dirs = CheckpointDirs { root: root.clone() };
        let token = Guid::new();
        dirs.create(token).unwrap();
        let index = HashIndex::new(16);
        let begin = Address::new(0, 64);
        let end = Address::new(0, 88);
        assert!(index.find_or_create(1).try_update(begin));
        let summary = index
            .write_checkpoint_with_direct(
                &dirs.index(token).join("ht.dat"),
                &dirs.index(token).join("ofb.dat"),
                Some(&|address| address),
                false,
            )
            .unwrap();
        for start in [begin, end] {
            IndexMetadata {
                version: 1,
                table_size: 16,
                num_ht_bytes: summary.num_ht_bytes,
                num_ofb_bytes: summary.num_ofb_bytes,
                ofb_count: summary.ofb_count,
                log_begin_address: begin,
                checkpoint_start_address: start,
            }
            .write(&dirs.index(token))
            .unwrap();
            LogMetadata {
                version: 1,
                flushed_address: end,
                final_address: end,
                ..Default::default()
            }
            .write(&dirs.log(token))
            .unwrap();
            let device = Arc::new(NoReads::default());
            let mut store = FasterKv::<u64, u64>::with_device(
                StoreConfig {
                    index_buckets: 16,
                    checkpoint_dir: Some(root.clone()),
                    log: LogConfig {
                        page_bits: 12,
                        memory_pages: 4,
                        mutable_fraction: 0.5,
                    },
                    ..Default::default()
                },
                device.clone(),
            );
            assert_eq!(store.recover(token, token).err(), Some(Status::IoError));
            assert_eq!(device.0.load(Ordering::Relaxed), 1);
            assert_eq!(store.inner.index.find(1).unwrap().entry.address(), begin);
            assert!(store.try_start_session().is_none());
            assert_eq!(store.recover(token, token).err(), Some(Status::Aborted));
            assert_eq!(device.0.load(Ordering::Relaxed), 1);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn checkpoint_and_recovery_work_across_4096_8191_and_u32_max_versions() {
        for start_version in [4095u32, 4096, 4097, 4098, 8191, 8192, 8193, u32::MAX] {
            let root = std::env::temp_dir().join(format!(
                "raster-recover-wrap-{start_version}-{}",
                Guid::new()
            ));
            let log_dir = root.join("log");
            let ckpt_dir = root.join("checkpoints");
            let cfg = || StoreConfig {
                index_buckets: 64,
                filepath: Some(log_dir.clone()),
                checkpoint_dir: Some(ckpt_dir.clone()),
                log: LogConfig {
                    page_bits: 12,
                    memory_pages: 4,
                    mutable_fraction: 0.5,
                },
                ..StoreConfig::default()
            };

            let token = {
                let store = FasterKv::<u64, AtomicU64>::open(cfg()).unwrap();
                // Insert an ancient v=1 record on page 0 before jumping versions.
                {
                    let mut s = store.start_session();
                    let mut op = PutGet {
                        key: 1,
                        value: 99,
                        out: Rc::default(),
                    };
                    assert_eq!(s.upsert(&mut op, 1), Status::Ok);
                    let tail = store.tail_address();
                    op.value = 100;
                    assert_eq!(s.upsert(&mut op, 2), Status::Ok);
                    assert_eq!(store.tail_address(), tail);
                }
                // Advance the store's version to `start_version` as if thousands of
                // prior checkpoints completed.
                store.inner.state.store(SystemState::rest(start_version));
                let mut s1 = store.start_session();
                let mut s2 = store.start_session();
                let mut op_v = PutGet {
                    key: 2,
                    value: 200,
                    out: Rc::default(),
                };
                assert_eq!(s1.upsert(&mut op_v, 1), Status::Ok);

                let token = store.checkpoint(None, None).unwrap();
                // Drive the checkpoint from IndexCheckpoint through Prepare into InProgress.
                while store.system_state().phase != Phase::InProgress {
                    s1.refresh();
                    s2.refresh();
                }
                // Advance s1 itself into InProgress (v+1) while s2 keeps the barrier open.
                s1.refresh();
                // Write a v+1 record for key 2 (must NOT survive recovery of `start_version`).
                let mut op_v_next = PutGet {
                    key: 2,
                    value: 999,
                    out: Rc::default(),
                };
                assert_eq!(s1.upsert(&mut op_v_next, 2), Status::Ok);
                // Also update the ancient key 1 in v+1 (must ForceRcu, NOT overwrite v=1 in-place).
                let mut op_ancient_next = PutGet {
                    key: 1,
                    value: 777,
                    out: Rc::default(),
                };
                assert_eq!(s1.upsert(&mut op_ancient_next, 3), Status::Ok);

                while store.system_state().phase != Phase::Rest {
                    s1.complete_pending(false);
                    s2.complete_pending(false);
                }
                assert_eq!(store.system_state().version, start_version.wrapping_add(1));
                token
            };

            let mut recovered = FasterKv::<u64, AtomicU64>::open(cfg()).unwrap();
            let info = recovered.recover(token, token).unwrap();
            assert_eq!(info.version, start_version);
            assert_eq!(
                recovered.system_state().version,
                start_version.wrapping_add(1)
            );
            let mut session = recovered.start_session();
            if start_version == u32::MAX {
                for key in 10_000..11_000 {
                    let mut next = PutGet {
                        key,
                        value: key,
                        out: Rc::default(),
                    };
                    assert_eq!(session.upsert(&mut next, key), Status::Ok);
                }
                assert!(recovered.head_address().page() > 0);
            }
            for (k, expected) in [(1u64, 100u64), (2u64, 200u64)] {
                let mut op = PutGet {
                    key: k,
                    value: 0,
                    out: Rc::default(),
                };
                let status = session.read(&mut op, 11_000 + k);
                if start_version == u32::MAX {
                    assert_eq!(status, Status::Pending);
                }
                let val = if status == Status::Pending {
                    assert!(session.complete_pending(true));
                    let (st, v) = op.out.get().unwrap();
                    assert_eq!(st, Status::Ok);
                    v
                } else {
                    assert_eq!(status, Status::Ok);
                    op.value
                };
                assert_eq!(
                    val, expected,
                    "start_version={start_version} key={k} must keep pre-checkpoint value"
                );
            }
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn disk_pending_rmw_and_multi_checkpoint_across_4095_4098_and_8191_8194() {
        #[derive(Clone)]
        struct RmwOp {
            key: u64,
            delta: u64,
            out: Rc<Cell<Option<(Status, u64)>>>,
        }
        // SAFETY: fixed-size u64 key.
        unsafe impl KeyContext<u64> for RmwOp {
            fn key(&self) -> &u64 {
                &self.key
            }
        }
        impl ReadContext<u64, AtomicU64> for RmwOp {
            fn get(&mut self, value: &AtomicU64) {
                self.delta = value.load(Ordering::Relaxed);
            }
            fn on_complete(&mut self, status: Status) {
                self.out.set(Some((status, self.delta)));
            }
        }
        // SAFETY: fixed-size AtomicU64 value.
        unsafe impl UpsertContext<u64, AtomicU64> for RmwOp {
            fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
                slot.write(AtomicU64::new(self.delta));
            }
            fn put_atomic(&mut self, value: &AtomicU64) -> bool {
                value.store(self.delta, Ordering::Relaxed);
                true
            }
        }
        // SAFETY: fixed-size AtomicU64 value with atomic fetch_add.
        unsafe impl RmwContext<u64, AtomicU64> for RmwOp {
            fn rmw_initial(&mut self, slot: ValueSlot<'_, AtomicU64>) {
                slot.write(AtomicU64::new(self.delta));
            }
            fn rmw_copy(&mut self, old: &AtomicU64, slot: ValueSlot<'_, AtomicU64>) {
                slot.write(AtomicU64::new(old.load(Ordering::Relaxed) + self.delta));
            }
            fn rmw_atomic(&mut self, value: &AtomicU64) -> bool {
                value.fetch_add(self.delta, Ordering::Relaxed);
                true
            }
            fn on_complete(&mut self, status: Status) {
                self.out.set(Some((status, self.delta)));
            }
        }

        for base_version in [4095u32, 8191u32] {
            let root = std::env::temp_dir().join(format!(
                "raster-disk-rmw-wrap-{base_version}-{}",
                Guid::new()
            ));
            let log_dir = root.join("log");
            let ckpt_dir = root.join("checkpoints");
            let cfg = || StoreConfig {
                index_buckets: 128,
                filepath: Some(log_dir.clone()),
                checkpoint_dir: Some(ckpt_dir.clone()),
                log: LogConfig {
                    page_bits: 12,
                    memory_pages: 4,
                    mutable_fraction: 0.5,
                },
                ..StoreConfig::default()
            };

            let store = FasterKv::<u64, AtomicU64>::open(cfg()).unwrap();
            // Insert enough keys to page early keys (e.g. key 1..=8) onto disk.
            {
                let mut s = store.start_session();
                for k in 1..=1000u64 {
                    let mut op = RmwOp {
                        key: k,
                        delta: 10,
                        out: Rc::default(),
                    };
                    assert_eq!(s.upsert(&mut op, k), Status::Ok);
                    if k % 64 == 0 {
                        s.refresh();
                    }
                }
                s.complete_pending(true);
            }
            assert!(
                store.inner.hlog.head.load() > Address::new(0, FIRST_VALID_OFFSET),
                "early keys must be paged to disk"
            );

            // Jump to `base_version` and execute 3 consecutive checkpoints:
            // 4095 -> 4096 -> 4097 -> 4098 and 8191 -> 8192 -> 8193 -> 8194.
            store.inner.state.store(SystemState::rest(base_version));
            let mut expected_vals = [10u64; 4];
            let mut last_token = Guid(0);
            for step in 0..3u32 {
                let target_key = (step + 1) as u64;
                // Ensure `target_key` is on disk before starting this checkpoint.
                let mut s_old = store.start_session();
                let mut s_new = store.start_session();
                let token = store.checkpoint(None, None).unwrap();
                while store.system_state().phase != Phase::Prepare {
                    s_old.refresh();
                    s_new.refresh();
                }
                // Issue a disk-backed RMW in Prepare (v) so it acquires old_lock and goes Pending.
                let mut op_old = RmwOp {
                    key: target_key,
                    delta: 5,
                    out: Rc::default(),
                };
                let st_old = s_old.rmw(&mut op_old, 1);
                assert!(
                    matches!(st_old, Status::Ok | Status::Pending),
                    "unexpected status {st_old:?}"
                );
                // Advance s_old and s_new to InProgress (v+1); s_new races RMW on the SAME key.
                while store.system_state().phase != Phase::InProgress {
                    s_old.refresh();
                    s_new.refresh();
                }
                s_new.refresh();
                let mut op_new = RmwOp {
                    key: target_key,
                    delta: 100,
                    out: Rc::default(),
                };
                let st_new = s_new.rmw(&mut op_new, 1);
                assert!(
                    matches!(st_new, Status::Ok | Status::Pending),
                    "unexpected v+1 status {st_new:?}"
                );
                while store.system_state().phase != Phase::Rest {
                    s_old.complete_pending(false);
                    s_new.complete_pending(false);
                }
                s_old.complete_pending(true);
                s_new.complete_pending(true);
                drop(s_old);
                drop(s_new);

                assert_eq!(
                    store.system_state().version,
                    base_version.wrapping_add(step + 1)
                );
                // Recover `token` in a fresh store and verify `op_old` (+5) survived while
                // `op_new` (+100, v+1) was rolled back.
                let mut recovered = FasterKv::<u64, AtomicU64>::open(cfg()).unwrap();
                let info = recovered.recover(token, token).unwrap();
                assert_eq!(info.version, base_version.wrapping_add(step));
                let mut rs = recovered.start_session();
                let mut post = RmwOp {
                    key: 10_000,
                    delta: 2,
                    out: Rc::default(),
                };
                assert_eq!(rs.rmw(&mut post, 1), Status::Ok);
                let first_tail = recovered.tail_address();
                assert_eq!(rs.rmw(&mut post, 2), Status::Ok);
                assert_eq!(rs.read(&mut post, 3), Status::Ok);
                assert_eq!(post.delta, 4);
                post.delta = 12;
                assert_eq!(rs.upsert(&mut post, 4), Status::Ok);
                assert_eq!(recovered.tail_address(), first_tail);
                for (serial, key, expected) in [
                    (5, target_key, expected_vals[step as usize] + 5),
                    (6, 99, 10),
                    (7, post.key, 12),
                ] {
                    let mut r = RmwOp {
                        key,
                        delta: 0,
                        out: Rc::default(),
                    };
                    let st = rs.read(&mut r, serial);
                    if key == 99 {
                        assert_eq!(st, Status::Pending);
                    }
                    let got = if st == Status::Pending {
                        assert!(rs.complete_pending(true));
                        let (cst, val) = r.out.get().unwrap();
                        assert_eq!(cst, Status::Ok);
                        val
                    } else {
                        assert_eq!(st, Status::Ok);
                        r.delta
                    };
                    assert_eq!(got, expected, "base={base_version} step={step} key={key}");
                }
                // Both +5 and +100 are present in the live store for subsequent checkpoints.
                expected_vals[step as usize] += 105;
                last_token = token;
            }
            assert_ne!(last_token, Guid(0));
            drop(store);
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn lazy_recovery_at_exact_page_boundary_tail_offset_zero() {
        #[derive(Clone)]
        struct KvOp {
            key: u64,
            value: u64,
        }
        // SAFETY: fixed-size u64 key.
        unsafe impl KeyContext<u64> for KvOp {
            fn key(&self) -> &u64 {
                &self.key
            }
        }
        impl ReadContext<u64, AtomicU64> for KvOp {
            fn get(&mut self, value: &AtomicU64) {
                self.value = value.load(Ordering::Relaxed);
            }
        }
        // SAFETY: fixed-size AtomicU64 value.
        unsafe impl UpsertContext<u64, AtomicU64> for KvOp {
            fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
                slot.write(AtomicU64::new(self.value));
            }
            fn put_atomic(&mut self, value: &AtomicU64) -> bool {
                value.store(self.value, Ordering::Relaxed);
                true
            }
        }

        let root = std::env::temp_dir().join(format!("raster-lazy-exact-boundary-{}", Guid::new()));
        let log_dir = root.join("log");
        let cp_dir = root.join("checkpoints");
        let log_cfg = LogConfig {
            page_bits: 12,
            memory_pages: 16,
            mutable_fraction: 0.5,
        };
        let token = {
            let device = Arc::new(FileDevice::open_with(&log_dir, 20, 2, false).unwrap());
            let store = FasterKv::<u64, AtomicU64>::with_device(
                StoreConfig {
                    index_buckets: 256,
                    device: DeviceOptions {
                        pre_allocate: false,
                        ..Default::default()
                    },
                    log: log_cfg,
                    checkpoint_dir: Some(cp_dir.clone()),
                    ..Default::default()
                },
                device,
            );
            let mut session = store.start_session();
            let mut key = 0u64;
            while store.tail_address().page() < 4 {
                let mut op = KvOp {
                    key,
                    value: key + 500,
                };
                assert_eq!(session.upsert(&mut op, key + 1), Status::Ok);
                key += 1;
            }
            let current_page = store.tail_address().page();
            let remaining = store.log_page_size() - store.tail_address().offset();
            assert!(matches!(
                store.inner.hlog.allocate(remaining),
                Allocation::Ok(_)
            ));
            assert_eq!(
                store.inner.hlog.new_page(current_page),
                NewPageResult::Opened
            );
            assert_eq!(store.tail_address(), Address::new(current_page + 1, 0));

            let token = store.checkpoint(None, None).unwrap();
            assert!(session.complete_pending(true));
            token
        };

        let device = Arc::new(FileDevice::open_with(&log_dir, 20, 2, false).unwrap());
        let mut recovered = FasterKv::<u64, AtomicU64>::with_device(
            StoreConfig {
                index_buckets: 256,
                device: DeviceOptions {
                    pre_allocate: false,
                    ..Default::default()
                },
                log: log_cfg,
                checkpoint_dir: Some(cp_dir),
                ..Default::default()
            },
            device,
        );
        recovered.recover(token, token).unwrap();
        assert_eq!(recovered.tail_address().offset(), 0);
        assert!(recovered.tail_address().page() >= 5);
        assert!(recovered.log_allocated_frames() < recovered.log_frames());

        let mut session = recovered.start_session();
        let mut op = KvOp {
            key: 99_999,
            value: 4242,
        };
        assert_eq!(session.upsert(&mut op, 1), Status::Ok);
        let first_tail = recovered.tail_address();
        op.value = 4343;
        assert_eq!(session.upsert(&mut op, 2), Status::Ok);
        assert_eq!(recovered.tail_address(), first_tail);
        let mut read = KvOp {
            key: 99_999,
            value: 0,
        };
        assert_eq!(session.read(&mut read, 3), Status::Ok);
        assert_eq!(read.value, 4343);

        drop(session);
        drop(recovered);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn snapshot_recovery_exceeding_memory_frames_persists_pages_and_v_plus_1_invalidations() {
        use crate::types::record::{Layout, Record, RecordInfo};
        use std::io::Write;

        // Write one aligned `<u64, AtomicU64>` record into `page_buf` at `offset`
        // and return `(record_address, next_offset)`.
        fn write_rec(
            page: u64,
            page_buf: &mut [u8],
            offset: usize,
            version: u32,
            previous: Address,
            key: u64,
            val: u64,
        ) -> (Address, usize) {
            let rec_size = Layout::<u64, AtomicU64>::size(8, 8) as usize;
            assert!(offset + rec_size <= page_buf.len());
            let ptr = page_buf.as_mut_ptr().wrapping_add(offset);
            let info = RecordInfo::new(previous, version, false);
            // SAFETY: `page_buf` is 4096-byte aligned via `AlignedBuf` and `offset..offset+rec_size` is in bounds.
            unsafe {
                ptr.cast::<RecordInfo>().write(info);
                let rec = Record::<u64, AtomicU64>::from_ptr(ptr);
                rec.key_ptr().cast_mut().write(key);
                rec.value_ptr().cast_mut().write(AtomicU64::new(val));
            }
            (Address::new(page, offset as u64), offset + rec_size)
        }

        let root = std::env::temp_dir().join(format!("raster-snap-overflow-{}", Guid::new()));
        let log_dir = root.join("log");
        let ckpt_dir = root.join("checkpoints");
        std::fs::create_dir_all(&log_dir).unwrap();
        let dirs = CheckpointDirs {
            root: ckpt_dir.clone(),
        };
        let token = Guid::new();
        dirs.create(token).unwrap();

        let page_size = 4096usize;
        let ckpt_version = 5u32;
        let next_version = ckpt_version + 1;
        let begin = Address::new(0, FIRST_VALID_OFFSET);
        // Fuzzy index checkpoint starts at page 1 (< flushed_address at page 2),
        // exercising both main-HLog (< page 2) and snapshot.dat (pages 2..=7) paths.
        let start = Address::new(1, 0);
        let flushed = Address::new(2, 0);

        // Build 8 pages (0..=7):
        // - Page 0 (< start, on log.log0): pre-checkpoint keys 0, 1, 2 (to be overwritten at v+1) + keys 100..110.
        // - Page 1 (>= start, < flushed, on log.log0): fuzzy v keys 1000..1010 + v+1 overwrite of key 0 + v+1 fresh key 9001.
        // - Pages 2..=7 (6 pages ONLY in snapshot.dat; recovery uses memory_pages=4 => 1 resident page 7!):
        //   - Each page p in 2..=7 has fuzzy v keys (p*1000 .. p*1000 + 10).
        //   - Non-resident snapshot page 3 ALSO has v+1 overwrite of key 1 + v+1 fresh key 9003.
        //   - Resident snapshot page 7 ALSO has v+1 overwrite of key 2 + v+1 fresh key 9007.
        let mut pages: Vec<crate::device::aligned_buf::AlignedBuf> = (0..8)
            .map(|_| crate::device::aligned_buf::AlignedBuf::new_direct(page_size))
            .collect();

        let index = HashIndex::new(64);
        let mut off0 = FIRST_VALID_OFFSET as usize;
        let mut pre_addrs = [Address::INVALID; 3];
        for (k, slot) in pre_addrs.iter_mut().enumerate() {
            let key = k as u64;
            let (addr, next) = write_rec(
                0,
                pages[0].as_mut_slice(),
                off0,
                ckpt_version,
                Address::INVALID,
                key,
                10_000 + key,
            );
            off0 = next;
            *slot = addr;
            assert!(
                index
                    .find_or_create(<u64 as crate::types::kv::Key>::hash(&key))
                    .try_update(addr)
            );
        }
        for k in 100..110u64 {
            let (addr, next) = write_rec(
                0,
                pages[0].as_mut_slice(),
                off0,
                ckpt_version,
                Address::INVALID,
                k,
                k * 10,
            );
            off0 = next;
            assert!(
                index
                    .find_or_create(<u64 as crate::types::kv::Key>::hash(&k))
                    .try_update(addr)
            );
        }

        // Simulate fuzzy index checkpoint containing the v+1 pointer for key 0 (as if updated
        // before bucket 0 was written during fuzzy index checkpointing) so rollback must restore `pre_addrs[0]`.
        let mut last_offset_p7 = 0usize;
        for p in 1..8u64 {
            let buf = pages[p as usize].as_mut_slice();
            let mut off = 0usize;
            for i in 0..10u64 {
                let k = p * 1000 + i;
                let (_addr, next) =
                    write_rec(p, buf, off, ckpt_version, Address::INVALID, k, k * 10 + 7);
                off = next;
            }
            if p == 1 {
                let (v1_over0, next) =
                    write_rec(1, buf, off, next_version, pre_addrs[0], 0, 999_000);
                off = next;
                index
                    .find_or_create(<u64 as crate::types::kv::Key>::hash(&0u64))
                    .store(v1_over0);
                let (v1_new1, next) =
                    write_rec(1, buf, off, next_version, Address::INVALID, 9001, 999_001);
                let (v1_head, next) = write_rec(1, buf, next, next_version, v1_new1, 9001, 999_002);
                index
                    .find_or_create(<u64 as crate::types::kv::Key>::hash(&9001u64))
                    .store(v1_head);
                let failed_offset = next;
                write_rec(
                    1,
                    buf,
                    failed_offset,
                    next_version,
                    Address::INVALID,
                    1000,
                    999_003,
                );
                let failed = RecordInfo::new(Address::INVALID, next_version, false).with_invalid();
                buf[failed_offset..failed_offset + 8]
                    .copy_from_slice(&failed.to_word().to_ne_bytes());
            } else if p == 3 {
                let (v1_over1, next) =
                    write_rec(3, buf, off, next_version, pre_addrs[1], 1, 999_111);
                off = next;
                index
                    .find_or_create(<u64 as crate::types::kv::Key>::hash(&1u64))
                    .store(v1_over1);
                let (_v1_new3, _next) =
                    write_rec(3, buf, off, next_version, Address::INVALID, 9003, 999_003);
            } else if p == 7 {
                let (v1_over2, next) =
                    write_rec(7, buf, off, next_version, pre_addrs[2], 2, 999_222);
                off = next;
                index
                    .find_or_create(<u64 as crate::types::kv::Key>::hash(&2u64))
                    .store(v1_over2);
                let (v1_new7, next) =
                    write_rec(7, buf, off, next_version, Address::INVALID, 9007, 999_007);
                index
                    .find_or_create(<u64 as crate::types::kv::Key>::hash(&9007u64))
                    .store(v1_new7);
                last_offset_p7 = next;
            }
        }
        let end = Address::new(7, last_offset_p7 as u64);

        // Write ONLY pages 0 and 1 (`< flushed`) to `log.log0`; pages 2..=7 live ONLY in `snapshot.dat`!
        {
            let mut seg0 = std::fs::File::create(log_dir.join("log.log0")).unwrap();
            seg0.write_all(pages[0].as_slice()).unwrap();
            seg0.write_all(pages[1].as_slice()).unwrap();
            seg0.sync_all().unwrap();
        }
        {
            let mut snap = std::fs::File::create(dirs.log(token).join("snapshot.dat")).unwrap();
            for page in &pages[2..8] {
                snap.write_all(page.as_slice()).unwrap();
            }
            snap.sync_all().unwrap();
        }

        let summary = index
            .write_checkpoint_with_direct(
                &dirs.index(token).join("ht.dat"),
                &dirs.index(token).join("ofb.dat"),
                Some(&|a| a),
                false,
            )
            .unwrap();
        IndexMetadata {
            version: ckpt_version,
            table_size: 64,
            num_ht_bytes: summary.num_ht_bytes,
            num_ofb_bytes: summary.num_ofb_bytes,
            ofb_count: summary.ofb_count,
            log_begin_address: begin,
            checkpoint_start_address: start,
        }
        .write(&dirs.index(token))
        .unwrap();
        LogMetadata {
            use_snapshot_file: true,
            version: ckpt_version,
            flushed_address: flushed,
            final_address: end,
            sessions: Vec::new(),
        }
        .write(&dirs.log(token))
        .unwrap();

        // Recover with `memory_pages = 4` (only page 7 fits in memory; pages 2..=6 MUST be on log.log0!).
        let recover_cfg = || StoreConfig {
            index_buckets: 64,
            filepath: Some(log_dir.clone()),
            checkpoint_dir: Some(ckpt_dir.clone()),
            log: LogConfig {
                page_bits: 12,
                memory_pages: 4,
                mutable_fraction: 0.5,
            },
            ..Default::default()
        };
        let mut recovered = FasterKv::<u64, AtomicU64>::open(recover_cfg()).unwrap();
        let info = recovered.recover(token, token).unwrap();
        assert_eq!(info.version, ckpt_version);
        assert_eq!(recovered.inner.hlog.head.load(), Address::new(7, 0));
        assert_eq!(recovered.tail_address(), end);

        let read_key = |session: &mut crate::store::Session<'_, u64, AtomicU64>,
                        k: u64,
                        serial: u64|
         -> (Status, u64) {
            let out = Rc::new(Cell::new(None));
            let mut op = PutGet {
                key: k,
                value: 0,
                out: out.clone(),
            };
            let st = session.read(&mut op, serial);
            if st == Status::Pending {
                assert!(session.complete_pending(true));
                out.get().unwrap()
            } else {
                (st, op.value)
            }
        };

        {
            let mut session = recovered.start_session();
            let mut serial = 1u64;
            // Pre-checkpoint keys 0, 1, 2 rolled back from v+1 overwrites.
            for k in 0..3u64 {
                assert_eq!(
                    read_key(&mut session, k, serial),
                    (Status::Ok, 10_000 + k),
                    "rolled-back pre-checkpoint key {k}"
                );
                serial += 1;
            }
            for k in 100..110u64 {
                assert_eq!(read_key(&mut session, k, serial), (Status::Ok, k * 10));
                serial += 1;
            }
            // All fuzzy keys across page 1 (device) and pages 2..=7 (non-resident + resident snapshot)!
            for p in 1..8u64 {
                for i in 0..10u64 {
                    let k = p * 1000 + i;
                    assert_eq!(
                        read_key(&mut session, k, serial),
                        (Status::Ok, k * 10 + 7),
                        "snapshot/fuzzy key {k} on page {p}"
                    );
                    serial += 1;
                }
            }
            // Fresh v+1 keys on page 1, page 3, and page 7 must not exist.
            for fresh_v1 in [9001u64, 9003, 9007] {
                assert_eq!(
                    read_key(&mut session, fresh_v1, serial).0,
                    Status::NotFound,
                    "v+1 key {fresh_v1} must be rolled back"
                );
                serial += 1;
            }
        }

        // Full scan across disk pages 0..=6 and resident page 7 must observe every
        // v+1 record marked `invalid == true` and every <= v record marked `invalid == false`!
        {
            let mut scanner = recovered.scan(recovered.begin_address(), recovered.tail_address());
            let mut valid_keys = Vec::new();
            let mut invalidated_v1 = Vec::new();
            while let Some(mut page) = scanner.next_page().unwrap() {
                for rec in page.records() {
                    if rec.info.invalid() {
                        assert_eq!(rec.info.version(), next_version);
                        invalidated_v1.push((rec.address.page(), *rec.key));
                    } else {
                        assert_ne!(
                            rec.info.version(),
                            next_version,
                            "rolled-back v+1 record at {:?} leaked as valid into scan",
                            rec.address
                        );
                        let val = rec.value.unwrap().load(Ordering::Relaxed);
                        valid_keys.push((*rec.key, val));
                    }
                }
                assert_eq!(page.error(), None);
            }
            // 3 (keys 0..3) + 10 (keys 100..110) + 7 * 10 (pages 1..=7) = 83 valid records!
            assert_eq!(valid_keys.len(), 83);
            for &(k, v) in &valid_keys {
                assert!(!matches!(k, 9001 | 9003 | 9007));
                assert!(v < 999_000);
            }
            assert_eq!(
                invalidated_v1,
                vec![
                    (1, 0),
                    (1, 9001),
                    (1, 9001),
                    (1, 1000),
                    (3, 1),
                    (3, 9003),
                    (7, 2),
                    (7, 9007)
                ]
            );
        }

        drop(recovered);
        let mut recovered = FasterKv::<u64, AtomicU64>::open(recover_cfg()).unwrap();
        recovered.recover(token, token).unwrap();
        {
            let mut session = recovered.start_session();
            assert_eq!(read_key(&mut session, 0, 1), (Status::Ok, 10_000));
            assert_eq!(read_key(&mut session, 9001, 2).0, Status::NotFound);
            assert_eq!(read_key(&mut session, 1000, 3), (Status::Ok, 10_007));
        }

        let tok2 = {
            let mut session = recovered.start_session();
            for (serial, k) in (10_000u64..).zip(20_000..21_000u64) {
                let mut op = PutGet {
                    key: k,
                    value: k + 42,
                    out: Rc::new(Cell::new(None)),
                };
                assert_eq!(session.upsert(&mut op, serial), Status::Ok);
            }
            session.refresh();
            recovered.wait_for_flushes().unwrap();
            session.refresh();
            assert!(recovered.inner.hlog.head.load().page() > 7);
            let tok2 = recovered.checkpoint(None, None).unwrap();
            assert!(session.complete_pending(true));
            tok2
        };
        drop(recovered);

        let mut third = FasterKv::<u64, AtomicU64>::open(recover_cfg()).unwrap();
        third.recover(tok2, tok2).unwrap();
        {
            let mut session = third.start_session();
            let mut serial = 1u64;
            for p in 2..8u64 {
                let k = p * 1000 + 5;
                assert_eq!(read_key(&mut session, k, serial), (Status::Ok, k * 10 + 7));
                serial += 1;
            }
            for fresh_v1 in [9001u64, 9003, 9007] {
                assert_eq!(read_key(&mut session, fresh_v1, serial).0, Status::NotFound);
                serial += 1;
            }
        }
        drop(third);
        std::fs::remove_dir_all(root).unwrap();
    }
}
