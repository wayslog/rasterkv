//! Leader-Follower batch-`fdatasync` Group-Commit WAL engine, segment rotation,
//! crash-recovery scanner, and post-checkpoint segment pruning.

use super::WalConfig;
use super::frame::{
    FrameScan, SEGMENT_HEADER_BYTES, SegmentHeaderDecode, WalOpKind, WalRecordRef,
    append_record_frame, decode_next_frame, decode_segment_header, encode_segment_header,
};
use super::manifest::{WalCheckpointRef, WalManifest};
use crate::codec::wire::invalid;
use crate::device::segment_cache::sync_dir;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

const STRIPE_COUNT: usize = 256;
const SEGMENT_PREFIX: &str = "wal.";
const SEGMENT_SUFFIX: &str = ".log";

#[inline]
fn segment_file_name(seq: u64) -> String {
    format!("{SEGMENT_PREFIX}{seq:016x}{SEGMENT_SUFFIX}")
}

fn parse_segment_file_name(name: &str) -> Option<u64> {
    let hex = name
        .strip_prefix(SEGMENT_PREFIX)?
        .strip_suffix(SEGMENT_SUFFIX)?;
    if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

fn list_wal_segments(dir: &Path) -> io::Result<Vec<(u64, PathBuf)>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    let mut segments = Vec::new();
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if let Some(seq) = parse_segment_file_name(name) {
            segments.push((seq, entry.path()));
        }
    }
    segments.sort_by_key(|(seq, _)| *seq);
    Ok(segments)
}

struct BatchState {
    next_lsn: u64,
    pending_buf: Vec<u8>,
    spare_buf: Vec<u8>,
    pending_first_lsn: u64,
    pending_max_lsn: u64,
    flushing: bool,
    durable_lsn: u64,
    failed_lsn: u64,
    failed_kind: io::ErrorKind,
}

struct ActiveSegment {
    seq: u64,
    file: File,
    write_offset: u64,
    allocated_len: u64,
}

struct WriterIo {
    dir: PathBuf,
    segment_bytes: u64,
    pre_allocate: bool,
    active: Option<ActiveSegment>,
    next_segment_seq: u64,
    /// Maps `segment_seq -> first_lsn` written in that segment so checkpoint
    /// pruning only unlinks segments strictly older than the cut segment.
    segment_first_lsns: BTreeMap<u64, u64>,
    manifest: WalManifest,
}

impl WriterIo {
    fn create_segment(&mut self, seq: u64, min_payload: usize) -> io::Result<ActiveSegment> {
        let path = self.dir.join(segment_file_name(seq));
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)?;
        let needed = (SEGMENT_HEADER_BYTES + min_payload) as u64;
        let alloc_len = if self.pre_allocate {
            self.segment_bytes.max(needed)
        } else {
            SEGMENT_HEADER_BYTES as u64
        };
        if self.pre_allocate && alloc_len > SEGMENT_HEADER_BYTES as u64 {
            file.set_len(alloc_len)?;
        }
        let header = encode_segment_header(seq);
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header)?;
        file.sync_all()?;
        sync_dir(&self.dir)?;
        self.next_segment_seq = seq + 1;
        Ok(ActiveSegment {
            seq,
            file,
            write_offset: SEGMENT_HEADER_BYTES as u64,
            allocated_len: alloc_len,
        })
    }

    fn write_and_sync_batch(&mut self, bytes: &[u8], first_lsn: u64) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let rotate = match &self.active {
            None => true,
            Some(seg) => {
                seg.write_offset > SEGMENT_HEADER_BYTES as u64
                    && seg.write_offset.saturating_add(bytes.len() as u64) > self.segment_bytes
            }
        };
        if rotate {
            if let Some(prev) = self.active.take() {
                prev.file.sync_data()?;
            }
            let seq = self.next_segment_seq;
            let seg = self.create_segment(seq, bytes.len())?;
            self.segment_first_lsns.insert(seq, first_lsn);
            self.active = Some(seg);
        } else if let Some(seg) = &self.active {
            self.segment_first_lsns.entry(seg.seq).or_insert(first_lsn);
        }

        let seg = self.active.as_mut().expect("active WAL segment");
        let start_offset = seg.write_offset;
        let end_offset = start_offset + bytes.len() as u64;
        let extended_file = end_offset > seg.allocated_len;
        seg.file.seek(SeekFrom::Start(start_offset))?;
        if let Err(err) = seg.file.write_all(bytes) {
            // Rewind/clear any partial write before releasing the segment lock so
            // subsequent batches never append after torn unwritten bytes.
            let _ = seg.file.set_len(start_offset);
            if self.pre_allocate && seg.allocated_len > start_offset {
                let _ = seg.file.set_len(seg.allocated_len);
            }
            return Err(err);
        }
        let sync_res = if extended_file {
            seg.file.sync_all()
        } else {
            seg.file.sync_data()
        };
        if let Err(err) = sync_res {
            let _ = seg.file.set_len(start_offset);
            if self.pre_allocate && seg.allocated_len > start_offset {
                let _ = seg.file.set_len(seg.allocated_len);
            }
            return Err(err);
        }
        seg.write_offset = end_offset;
        if extended_file {
            seg.allocated_len = end_offset;
        }
        Ok(())
    }

    fn commit_checkpoint(&mut self, ckpt: WalCheckpointRef) -> io::Result<()> {
        let active_seq = self.active.as_ref().map(|s| s.seq);
        // Keep every segment that might contain records with `lsn > ckpt.cut_lsn`.
        // Because `segment_first_lsns` is monotonically ordered by `seq`, any segment
        // `s` whose successor `s_next` has `first_lsn <= ckpt.cut_lsn + 1` (Wait: strictly
        // if `s_next.first_lsn <= ckpt.cut_lsn`, all records in `s` have `lsn < s_next.first_lsn <= ckpt.cut_lsn`;
        // even if `s_next.first_lsn == ckpt.cut_lsn + 1`, all records in `s` have `lsn <= ckpt.cut_lsn`!)
        let mut min_kept = self.manifest.min_kept_segment;
        let entries: Vec<(u64, u64)> = self
            .segment_first_lsns
            .iter()
            .map(|(&seq, &first)| (seq, first))
            .collect();
        for window in entries.windows(2) {
            let (_cur_seq, _) = window[0];
            let (next_seq, next_first_lsn) = window[1];
            if next_first_lsn <= ckpt.cut_lsn.saturating_add(1) {
                min_kept = min_kept.max(next_seq);
            }
        }
        if let Some(act_seq) = active_seq {
            min_kept = min_kept.min(act_seq);
        }
        let next_manifest = WalManifest {
            checkpoint: Some(ckpt),
            min_kept_segment: min_kept,
        };
        next_manifest.write(&self.dir)?;
        self.manifest = next_manifest;

        let obsolete: Vec<u64> = self
            .segment_first_lsns
            .range(..min_kept)
            .map(|(&seq, _)| seq)
            .filter(|&seq| Some(seq) != active_seq)
            .collect();
        let mut unlinked = false;
        for seq in obsolete {
            let path = self.dir.join(segment_file_name(seq));
            match fs::remove_file(&path) {
                Ok(()) => {
                    self.segment_first_lsns.remove(&seq);
                    unlinked = true;
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    self.segment_first_lsns.remove(&seq);
                }
                Err(err) => return Err(err),
            }
        }
        if unlinked {
            sync_dir(&self.dir)?;
        }
        Ok(())
    }
}

pub(crate) struct WalOpenState {
    pub(crate) engine: WalEngine,
    pub(crate) manifest_checkpoint: Option<WalCheckpointRef>,
    /// Raw segment files (`seq >= min_kept_segment`) validated and repaired on open,
    /// ready for post-checkpoint replay.
    segments_to_replay: Vec<(u64, Vec<u8>)>,
}

impl WalOpenState {
    /// Replays all validated WAL frames whose `lsn > skip_up_to_lsn` AND
    /// (if `committed_version` is `Some(v)`) `(op_version.wrapping_sub(v) as i32) > 0`.
    pub(crate) fn replay<F>(
        &mut self,
        committed_version: Option<u32>,
        skip_up_to_lsn: u64,
        mut apply: F,
    ) -> io::Result<u64>
    where
        F: FnMut(WalRecordRef<'_>) -> io::Result<()>,
    {
        let segments = std::mem::take(&mut self.segments_to_replay);
        let mut replayed = 0u64;
        for (_seq, bytes) in &segments {
            let mut offset = SEGMENT_HEADER_BYTES;
            while offset < bytes.len() {
                match decode_next_frame(&bytes[offset..]) {
                    FrameScan::Record {
                        record,
                        frame_bytes,
                    } => {
                        offset += frame_bytes;
                        let in_checkpoint = committed_version
                            .is_some_and(|v| (record.op_version.wrapping_sub(v) as i32) <= 0);
                        if record.lsn <= skip_up_to_lsn || in_checkpoint {
                            continue;
                        }
                        apply(record)?;
                        replayed += 1;
                    }
                    FrameScan::ZeroTail | FrameScan::InvalidTail(_) => break,
                }
            }
        }
        Ok(replayed)
    }
}

/// Concurrent Group-Commit Write-Ahead Log engine.
pub(crate) struct WalEngine {
    stripes: Box<[Mutex<()>]>,
    batch: Mutex<BatchState>,
    cv: Condvar,
    io: Mutex<WriterIo>,
}

impl WalEngine {
    /// Opens `<dir>`, validates the manifest and existing WAL segments, repairs
    /// any torn un-synced power-loss tail on the final segment, and prepares an
    /// active segment cursor for subsequent group-commit appends.
    pub(crate) fn open(dir: PathBuf, config: &WalConfig) -> io::Result<WalOpenState> {
        config.validate()?;
        fs::create_dir_all(&dir)?;
        let manifest = WalManifest::read_optional(&dir)?.unwrap_or_default();
        let all_segments = list_wal_segments(&dir)?;

        let mut kept_segments = Vec::new();
        for (seq, path) in all_segments {
            if seq < manifest.min_kept_segment {
                let _ = fs::remove_file(&path);
                continue;
            }
            kept_segments.push((seq, path));
        }

        // If the final segment has an unwritten or torn header (crash mid-rotation
        // before any record in that segment was synced), remove it cleanly.
        if let Some((_last_seq, last_path)) = kept_segments.last() {
            let bytes = fs::read(last_path)?;
            match decode_segment_header(&bytes) {
                SegmentHeaderDecode::Valid(_) => {}
                SegmentHeaderDecode::UnwrittenZero | SegmentHeaderDecode::Corrupt(_)
                    if bytes.len() <= SEGMENT_HEADER_BYTES
                        || bytes[SEGMENT_HEADER_BYTES..].iter().all(|&b| b == 0) =>
                {
                    fs::remove_file(last_path)?;
                    sync_dir(&dir)?;
                    kept_segments.pop();
                }
                SegmentHeaderDecode::Corrupt(err) => return Err(err),
                SegmentHeaderDecode::UnwrittenZero => {
                    return Err(invalid("non-zero payload after zero WAL segment header"));
                }
            }
        }

        let mut highest_lsn = manifest.checkpoint.map_or(0, |c| c.cut_lsn);
        let mut prev_lsn: Option<u64> = None;
        let mut segment_first_lsns = BTreeMap::new();
        let mut segments_to_replay = Vec::with_capacity(kept_segments.len());
        let mut active: Option<ActiveSegment> = None;
        let mut next_segment_seq = manifest.min_kept_segment;

        let total_kept = kept_segments.len();
        for (idx, (seq, path)) in kept_segments.into_iter().enumerate() {
            let is_last = idx + 1 == total_kept;
            if idx > 0 && seq != next_segment_seq {
                return Err(invalid("missing interior WAL segment file in sequence"));
            }
            next_segment_seq = seq + 1;

            let mut bytes = fs::read(&path)?;
            match decode_segment_header(&bytes) {
                SegmentHeaderDecode::Valid(header_seq) if header_seq == seq => {}
                SegmentHeaderDecode::Valid(_) => {
                    return Err(invalid("WAL segment sequence number mismatch"));
                }
                SegmentHeaderDecode::UnwrittenZero => {
                    return Err(invalid("uninitialized interior WAL segment header"));
                }
                SegmentHeaderDecode::Corrupt(err) => return Err(err),
            }

            let mut offset = SEGMENT_HEADER_BYTES;
            let mut seg_first_lsn: Option<u64> = None;
            while offset < bytes.len() {
                match decode_next_frame(&bytes[offset..]) {
                    FrameScan::Record {
                        record,
                        frame_bytes,
                    } => {
                        if let Some(expected_prev) = prev_lsn
                            && record.lsn != expected_prev + 1
                        {
                            if is_last {
                                // Out-of-order / stale sector beyond the synced prefix.
                                break;
                            }
                            return Err(invalid("non-contiguous LSN in interior WAL segment"));
                        }
                        prev_lsn = Some(record.lsn);
                        highest_lsn = highest_lsn.max(record.lsn);
                        seg_first_lsn.get_or_insert(record.lsn);
                        offset += frame_bytes;
                    }
                    FrameScan::ZeroTail => break,
                    FrameScan::InvalidTail(reason) => {
                        if !is_last {
                            return Err(invalid(reason));
                        }
                        // Torn un-synced batch at the tail of the active segment.
                        break;
                    }
                }
            }

            if let Some(first) = seg_first_lsn {
                segment_first_lsns.insert(seq, first);
            }

            if is_last {
                // Repair any torn bytes beyond `offset` and keep this segment open
                // for subsequent appends if space remains.
                let file = OpenOptions::new().read(true).write(true).open(&path)?;
                let orig_len = bytes.len() as u64;
                if (offset as u64) < orig_len {
                    let had_nonzero_tail = bytes[offset..].iter().any(|&b| b != 0);
                    if had_nonzero_tail {
                        file.set_len(offset as u64)?;
                        if config.pre_allocate && config.segment_bytes > offset as u64 {
                            file.set_len(config.segment_bytes)?;
                        }
                        file.sync_all()?;
                    }
                    bytes.truncate(offset);
                }
                let allocated_len = file.metadata()?.len();
                active = Some(ActiveSegment {
                    seq,
                    file,
                    write_offset: offset as u64,
                    allocated_len,
                });
            } else {
                bytes.truncate(offset);
            }
            segments_to_replay.push((seq, bytes));
        }

        let stripes = (0..STRIPE_COUNT)
            .map(|_| Mutex::new(()))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let engine = Self {
            stripes,
            batch: Mutex::new(BatchState {
                next_lsn: highest_lsn + 1,
                pending_buf: Vec::with_capacity(64 * 1024),
                spare_buf: Vec::with_capacity(64 * 1024),
                pending_first_lsn: 0,
                pending_max_lsn: highest_lsn,
                flushing: false,
                durable_lsn: highest_lsn,
                failed_lsn: 0,
                failed_kind: io::ErrorKind::Other,
            }),
            cv: Condvar::new(),
            io: Mutex::new(WriterIo {
                dir,
                segment_bytes: config.segment_bytes,
                pre_allocate: config.pre_allocate,
                active,
                next_segment_seq,
                segment_first_lsns,
                manifest,
            }),
        };

        Ok(WalOpenState {
            engine,
            manifest_checkpoint: manifest.checkpoint,
            segments_to_replay,
        })
    }

    #[inline]
    pub(crate) fn lock_stripe(&self, hash: u64) -> MutexGuard<'_, ()> {
        self.stripes[(hash as usize) & (STRIPE_COUNT - 1)]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub(crate) fn durable_lsn(&self) -> u64 {
        self.batch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .durable_lsn
    }

    /// Highest LSN assigned so far (used to capture a conservative checkpoint cut
    /// floor before `Phase::Prepare` begins).
    #[inline]
    pub(crate) fn assigned_lsn(&self) -> u64 {
        self.batch
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .next_lsn
            .saturating_sub(1)
    }

    /// Appends an encoded record into the current group-commit buffer and returns
    /// its assigned LSN without performing disk I/O.
    pub(crate) fn enqueue_record(
        &self,
        op_version: u32,
        kind: WalOpKind,
        encode_key: impl FnOnce(&mut Vec<u8>),
        encode_val: impl FnOnce(&mut Vec<u8>),
    ) -> u64 {
        let mut state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
        let lsn = state.next_lsn;
        state.next_lsn = lsn + 1;
        if state.pending_buf.is_empty() {
            state.pending_first_lsn = lsn;
        }
        state.pending_max_lsn = lsn;
        append_record_frame(
            &mut state.pending_buf,
            lsn,
            op_version,
            kind,
            encode_key,
            encode_val,
        );
        lsn
    }

    /// Blocks until `target_lsn` has been durably written and `fdatasync`'d (`sync_data`),
    /// coalescing concurrent callers via Leader-Follower batch commits.
    pub(crate) fn wait_durable(&self, target_lsn: u64) -> io::Result<()> {
        let mut state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if state.durable_lsn >= target_lsn {
                return Ok(());
            }
            if state.failed_lsn >= target_lsn {
                return Err(io::Error::from(state.failed_kind));
            }
            if !state.flushing {
                state.flushing = true;
                let spare = std::mem::take(&mut state.spare_buf);
                let mut flush_buf = std::mem::replace(&mut state.pending_buf, spare);
                flush_buf.shrink_to(4 * 1024 * 1024);
                let first_lsn = state.pending_first_lsn;
                let batch_lsn = state.pending_max_lsn;
                state.pending_first_lsn = 0;
                drop(state);

                struct FlushLeaderGuard<'a> {
                    engine: &'a WalEngine,
                    armed: bool,
                }
                impl Drop for FlushLeaderGuard<'_> {
                    fn drop(&mut self) {
                        if self.armed {
                            let mut st = self
                                .engine
                                .batch
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner);
                            st.flushing = false;
                            self.engine.cv.notify_all();
                        }
                    }
                }
                let mut leader_guard = FlushLeaderGuard {
                    engine: self,
                    armed: true,
                };

                let io_res = self
                    .io
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .write_and_sync_batch(&flush_buf, first_lsn);

                state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
                leader_guard.armed = false;
                state.flushing = false;
                flush_buf.clear();
                if state.spare_buf.capacity() < flush_buf.capacity() {
                    state.spare_buf = flush_buf;
                }
                match io_res {
                    Ok(()) => {
                        if batch_lsn > state.durable_lsn {
                            state.durable_lsn = batch_lsn;
                        }
                        self.cv.notify_all();
                    }
                    Err(err) => {
                        let kind = err.kind();
                        if batch_lsn > state.failed_lsn {
                            state.failed_lsn = batch_lsn;
                            state.failed_kind = kind;
                        }
                        self.cv.notify_all();
                        if target_lsn <= batch_lsn {
                            return Err(err);
                        }
                    }
                }
            } else {
                state = self.cv.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    /// Flushes any buffered WAL frames and updates `<wal_dir>/manifest`, pruning
    /// obsolete WAL segment files older than `ckpt.cut_lsn`.
    pub(crate) fn commit_checkpoint(&self, ckpt: WalCheckpointRef) -> io::Result<()> {
        let assigned = self.assigned_lsn();
        if assigned > 0 {
            self.wait_durable(assigned)?;
        }
        self.io
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .commit_checkpoint(ckpt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::guid::Guid;
    use std::sync::Arc;

    #[test]
    fn group_commit_rotation_torn_tail_repair_and_checkpoint_pruning() {
        let dir = std::env::temp_dir().join(format!("raster-wal-engine-{}", Guid::new()));
        let cfg = WalConfig {
            dir: Some(dir.clone()),
            segment_bytes: 64 * 1024,
            pre_allocate: true,
        };
        assert!(
            WalConfig {
                segment_bytes: 1024,
                ..cfg.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            WalConfig {
                dir: Some(PathBuf::new()),
                ..cfg.clone()
            }
            .validate()
            .is_err()
        );

        let mut opened = WalEngine::open(dir.clone(), &cfg).unwrap();
        assert_eq!(opened.manifest_checkpoint, None);
        assert_eq!(opened.replay(None, 0, |_| Ok(())).unwrap(), 0);
        let engine = Arc::new(opened.engine);

        // Concurrent multi-threaded group commit spanning multiple 64 KiB segments.
        std::thread::scope(|scope| {
            for tid in 0..8u64 {
                let eng = engine.clone();
                scope.spawn(move || {
                    for i in 0..40u64 {
                        let key = tid * 1000 + i;
                        let payload = [0xA0 + tid as u8; 1024];
                        let lsn = {
                            let _g = eng.lock_stripe(key);
                            eng.enqueue_record(
                                1,
                                WalOpKind::Upsert,
                                |b| b.extend_from_slice(&key.to_le_bytes()),
                                |b| b.extend_from_slice(&payload),
                            )
                        };
                        eng.wait_durable(lsn).unwrap();
                    }
                });
            }
        });
        assert_eq!(engine.durable_lsn(), 320);
        assert!(list_wal_segments(&dir).unwrap().len() >= 5);
        drop(engine);

        // Append simulated torn un-synced bytes onto the tail of the active segment.
        let segs = list_wal_segments(&dir).unwrap();
        let last_path = &segs.last().unwrap().1;
        {
            let mut raw = fs::read(last_path).unwrap();
            let mut tail_off = SEGMENT_HEADER_BYTES;
            while let FrameScan::Record { frame_bytes, .. } = decode_next_frame(&raw[tail_off..]) {
                tail_off += frame_bytes;
            }
            if tail_off + 16 <= raw.len() {
                raw[tail_off..tail_off + 16].copy_from_slice(&[0xDE; 16]);
            } else {
                raw.extend_from_slice(&[0xDE; 16]);
            }
            fs::write(last_path, raw).unwrap();
        }

        let mut reopened = WalEngine::open(dir.clone(), &cfg).unwrap();
        let mut count = 0u64;
        let replayed = reopened
            .replay(None, 0, |_rec| {
                count += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(replayed, 320);
        assert_eq!(count, 320);
        assert_eq!(reopened.engine.durable_lsn(), 320);

        // Commit a checkpoint at LSN 280 (version 1) and verify older segments are pruned
        // while post-cut records (version 2) survive.
        let lsn_v2 = reopened.engine.enqueue_record(
            2,
            WalOpKind::Delete {
                force_tombstone: true,
            },
            |b| b.extend_from_slice(&7u64.to_le_bytes()),
            |_| {},
        );
        reopened.engine.wait_durable(lsn_v2).unwrap();
        let tok = Guid::new();
        reopened
            .engine
            .commit_checkpoint(WalCheckpointRef {
                index_token: tok,
                log_token: tok,
                committed_version: 1,
                cut_lsn: 280,
            })
            .unwrap();
        assert!(list_wal_segments(&dir).unwrap().len() < segs.len());
        drop(reopened);

        let mut after_ckpt = WalEngine::open(dir.clone(), &cfg).unwrap();
        assert_eq!(after_ckpt.manifest_checkpoint.unwrap().index_token, tok);
        // Only the version-2 delete record (`lsn == 321`) should replay past `committed_version = 1`.
        let mut seen = Vec::new();
        let n = after_ckpt
            .replay(Some(1), 0, |rec| {
                seen.push((rec.lsn, rec.op_version, rec.kind));
                Ok(())
            })
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(
            seen,
            vec![(
                321,
                2,
                WalOpKind::Delete {
                    force_tombstone: true
                }
            )]
        );

        // Simulate crash mid-segment-rotation: trailing empty/zero next segment file is cleaned up.
        let orphan_seg = dir.join(segment_file_name(999));
        fs::write(&orphan_seg, [0u8; SEGMENT_HEADER_BYTES]).unwrap();
        let reopened_after_rot = WalEngine::open(dir.clone(), &cfg).unwrap();
        assert!(!orphan_seg.exists());
        drop(reopened_after_rot);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn manifest_and_frame_validation_reject_corrupt_inputs() {
        use crate::codec::wire::Encoder;
        use crate::common::checksum::{checksum_word, crc32c};
        use crate::wal::frame::{
            MIN_RECORD_FRAME_BYTES, RECORD_HEADER_BYTES, SegmentHeaderDecode, append_record_frame,
            decode_next_frame, decode_segment_header, encode_segment_header,
        };
        use crate::wal::manifest::WalManifest;

        const MAGIC: u64 = u64::from_le_bytes(*b"RASTERW1");

        // Manifest empty-checkpoint round trip + negative paths
        let empty_m = WalManifest {
            checkpoint: None,
            min_kept_segment: 4,
        };
        assert_eq!(
            WalManifest::decode_bytes(&empty_m.encode_bytes()).unwrap(),
            empty_m
        );
        assert!(WalManifest::decode_bytes(b"short").is_err());
        let valid_m = WalManifest {
            checkpoint: Some(WalCheckpointRef {
                index_token: Guid::new(),
                log_token: Guid::new(),
                committed_version: 3,
                cut_lsn: 12,
            }),
            min_kept_segment: 1,
        };
        let mut raw_m = valid_m.encode_bytes();
        assert_eq!(WalManifest::decode_bytes(&raw_m).unwrap(), valid_m);
        raw_m[0] ^= 0xFF;
        assert!(WalManifest::decode_bytes(&raw_m).is_err());

        // Bad format version, invalid has_ckpt flag, null GUIDs, version > u32::MAX
        let bad_ver = Encoder::new(MAGIC)
            .u64(99)
            .u64(0)
            .u64(0)
            .into_checked_bytes();
        assert!(WalManifest::decode_bytes(&bad_ver).is_err());
        let bad_flag = Encoder::new(MAGIC)
            .u64(1)
            .u64(0)
            .u64(5)
            .into_checked_bytes();
        assert!(WalManifest::decode_bytes(&bad_flag).is_err());
        let null_guid = Encoder::new(MAGIC)
            .u64(1)
            .u64(0)
            .u64(1)
            .u128(0)
            .u128(Guid::new().0)
            .u64(1)
            .u64(0)
            .into_checked_bytes();
        assert!(WalManifest::decode_bytes(&null_guid).is_err());
        let big_cpr_ver = Encoder::new(MAGIC)
            .u64(1)
            .u64(0)
            .u64(1)
            .u128(Guid::new().0)
            .u128(Guid::new().0)
            .u64(u64::from(u32::MAX) + 1)
            .u64(0)
            .into_checked_bytes();
        assert!(WalManifest::decode_bytes(&big_cpr_ver).is_err());

        let m_dir = std::env::temp_dir().join(format!("raster-wal-manifest-{}", Guid::new()));
        fs::create_dir_all(&m_dir).unwrap();
        assert_eq!(WalManifest::read_optional(&m_dir).unwrap(), None);
        fs::write(WalManifest::path(&m_dir), b"corrupt").unwrap();
        assert!(WalManifest::read_optional(&m_dir).is_err());
        fs::remove_dir_all(&m_dir).unwrap();

        // Segment header negative paths
        assert!(matches!(
            decode_segment_header(&[]),
            SegmentHeaderDecode::UnwrittenZero
        ));
        assert!(matches!(
            decode_segment_header(&[0u8; 32]),
            SegmentHeaderDecode::UnwrittenZero
        ));
        assert!(matches!(
            decode_segment_header(&[1u8; 10]),
            SegmentHeaderDecode::Corrupt(_)
        ));
        let mut hdr = encode_segment_header(7);
        assert!(matches!(
            decode_segment_header(&hdr),
            SegmentHeaderDecode::Valid(7)
        ));
        hdr[0] ^= 1;
        assert!(matches!(
            decode_segment_header(&hdr),
            SegmentHeaderDecode::Corrupt(_)
        ));

        // Valid checksum over wrong magic and wrong format/reserved
        let mut bad_magic = encode_segment_header(1);
        bad_magic[0..8].copy_from_slice(b"BADMAGIC");
        let crc = checksum_word(crc32c(&bad_magic[0..24]));
        bad_magic[24..32].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            decode_segment_header(&bad_magic),
            SegmentHeaderDecode::Corrupt(_)
        ));

        let mut bad_fmt = encode_segment_header(1);
        bad_fmt[8..12].copy_from_slice(&2u32.to_le_bytes());
        let crc = checksum_word(crc32c(&bad_fmt[0..24]));
        bad_fmt[24..32].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            decode_segment_header(&bad_fmt),
            SegmentHeaderDecode::Corrupt(_)
        ));

        // Record frame round-trip for non-forced delete + negative paths
        let mut del_frame = Vec::new();
        append_record_frame(
            &mut del_frame,
            5,
            2,
            WalOpKind::Delete {
                force_tombstone: false,
            },
            |b| b.extend_from_slice(b"k"),
            |_| {},
        );
        match decode_next_frame(&del_frame) {
            FrameScan::Record { record, .. } => {
                assert_eq!(record.lsn, 5);
                assert_eq!(
                    record.kind,
                    WalOpKind::Delete {
                        force_tombstone: false
                    }
                );
                assert_eq!(record.key, b"k");
            }
            _ => panic!("expected valid non-forced delete frame"),
        }

        assert!(matches!(decode_next_frame(&[]), FrameScan::ZeroTail));
        assert!(matches!(decode_next_frame(&[0, 0]), FrameScan::ZeroTail));
        assert!(matches!(
            decode_next_frame(&[1, 2]),
            FrameScan::InvalidTail(_)
        ));
        assert!(matches!(
            decode_next_frame(&[0, 0, 0, 0, 1]),
            FrameScan::InvalidTail(_)
        ));
        assert!(matches!(
            decode_next_frame(&[1u8; MIN_RECORD_FRAME_BYTES - 1]),
            FrameScan::InvalidTail(_)
        ));
        // Bad frame magic
        assert!(matches!(
            decode_next_frame(&[0xFF; MIN_RECORD_FRAME_BYTES]),
            FrameScan::InvalidTail(_)
        ));
        // Unknown opcode
        let mut bad_op = del_frame.clone();
        bad_op[3] = 99;
        assert!(matches!(
            decode_next_frame(&bad_op),
            FrameScan::InvalidTail(_)
        ));
        // Zero LSN
        let mut zero_lsn = del_frame.clone();
        zero_lsn[8..16].copy_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            decode_next_frame(&zero_lsn),
            FrameScan::InvalidTail(_)
        ));
        // Delete with non-empty value
        let mut del_with_val = del_frame.clone();
        del_with_val[20..24].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            decode_next_frame(&del_with_val),
            FrameScan::InvalidTail(_)
        ));
        // Truncated payload
        let mut trunc_payload = del_frame.clone();
        trunc_payload[16..20].copy_from_slice(&100u32.to_le_bytes());
        assert!(matches!(
            decode_next_frame(&trunc_payload),
            FrameScan::InvalidTail(_)
        ));
        // Payload CRC mismatch
        let mut bad_crc = del_frame;
        bad_crc[RECORD_HEADER_BYTES] ^= 0x01;
        assert!(matches!(
            decode_next_frame(&bad_crc),
            FrameScan::InvalidTail(_)
        ));
    }

    #[test]
    fn non_preallocated_segments_and_interior_corruption_guards() {
        assert_eq!(parse_segment_file_name("manifest"), None);
        assert_eq!(parse_segment_file_name("wal.123.log"), None);
        assert_eq!(parse_segment_file_name("wal.00000000000000zz.log"), None);
        assert_eq!(
            parse_segment_file_name("wal.000000000000001a.log"),
            Some(0x1a)
        );

        let missing_dir = std::env::temp_dir().join(format!("raster-wal-missing-{}", Guid::new()));
        assert!(list_wal_segments(&missing_dir).unwrap().is_empty());

        let dir = std::env::temp_dir().join(format!("raster-wal-noprealloc-{}", Guid::new()));
        let cfg = WalConfig {
            dir: Some(dir.clone()),
            segment_bytes: 64 * 1024,
            pre_allocate: false,
        };
        {
            let opened = WalEngine::open(dir.clone(), &cfg).unwrap();
            // Subdirectories and unrelated files in `wal_dir` must be ignored.
            fs::create_dir_all(dir.join("ignore-subdir")).unwrap();
            fs::write(dir.join("notes.txt"), b"ignore").unwrap();

            for i in 0..90u64 {
                let lsn = opened.engine.enqueue_record(
                    1,
                    WalOpKind::Upsert,
                    |b| b.extend_from_slice(&i.to_le_bytes()),
                    |b| b.extend_from_slice(&[0x5A; 1024]),
                );
                opened.engine.wait_durable(lsn).unwrap();
            }
            let tok = Guid::new();
            opened
                .engine
                .commit_checkpoint(WalCheckpointRef {
                    index_token: tok,
                    log_token: tok,
                    committed_version: 1,
                    cut_lsn: 80,
                })
                .unwrap();
        }
        // Plant an obsolete segment `< min_kept_segment` and verify `open` cleans it up.
        let stale_seg0 = dir.join(segment_file_name(0));
        fs::write(&stale_seg0, encode_segment_header(0)).unwrap();
        {
            let reopened = WalEngine::open(dir.clone(), &cfg).unwrap();
            assert!(!stale_seg0.exists());
            let lsn = reopened.engine.enqueue_record(
                2,
                WalOpKind::Upsert,
                |b| b.extend_from_slice(&999u64.to_le_bytes()),
                |b| b.extend_from_slice(&[0x7B; 60 * 1024]),
            );
            reopened.engine.wait_durable(lsn).unwrap();
        }

        // Non-contiguous LSN on the LAST segment is repaired as an un-synced stale sector.
        let segs = list_wal_segments(&dir).unwrap();
        assert!(segs.len() >= 2);
        {
            let last_path = &segs.last().unwrap().1;
            let mut raw = fs::read(last_path).unwrap();
            append_record_frame(
                &mut raw,
                99_999,
                2,
                WalOpKind::Upsert,
                |b| b.extend_from_slice(&1u64.to_le_bytes()),
                |b| b.extend_from_slice(&2u64.to_le_bytes()),
            );
            fs::write(last_path, raw).unwrap();
            let mut ok_open = WalEngine::open(dir.clone(), &cfg).unwrap();
            assert_eq!(ok_open.replay(Some(1), 0, |_| Ok(())).unwrap(), 1);
        }

        // Corrupt interior segment frame, zero/corrupt interior header, and non-contiguous
        // interior LSN must all fail `WalEngine::open` rather than silently truncating!
        {
            let first_path = &segs[0].1;
            let orig = fs::read(first_path).unwrap();
            let mut corrupted = orig.clone();
            corrupted[SEGMENT_HEADER_BYTES + 4] ^= 0xFF;
            fs::write(first_path, &corrupted).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());

            // Sequence mismatch in interior segment header must fail.
            let mut bad_seq = orig.clone();
            bad_seq[0..SEGMENT_HEADER_BYTES].copy_from_slice(&encode_segment_header(777));
            fs::write(first_path, &bad_seq).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());

            // Uninitialized zero header in interior segment must fail.
            let mut zero_hdr = orig.clone();
            zero_hdr[0..SEGMENT_HEADER_BYTES].fill(0);
            fs::write(first_path, &zero_hdr).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());

            // Corrupt checksum in interior segment header must fail.
            let mut bad_hdr_crc = orig.clone();
            bad_hdr_crc[0] ^= 0x55;
            fs::write(first_path, &bad_hdr_crc).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());

            // Non-contiguous LSN inside an interior segment must fail.
            let mut gap_lsn_seg = encode_segment_header(segs[0].0).to_vec();
            append_record_frame(
                &mut gap_lsn_seg,
                1,
                1,
                WalOpKind::Upsert,
                |b| b.extend_from_slice(&1u64.to_le_bytes()),
                |b| b.extend_from_slice(&1u64.to_le_bytes()),
            );
            append_record_frame(
                &mut gap_lsn_seg,
                5,
                1,
                WalOpKind::Upsert,
                |b| b.extend_from_slice(&2u64.to_le_bytes()),
                |b| b.extend_from_slice(&2u64.to_le_bytes()),
            );
            fs::write(first_path, &gap_lsn_seg).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());

            fs::write(first_path, orig).unwrap();
        }

        // Missing interior segment file in sequence (`seq` gap) must fail.
        {
            let gap_seg = dir.join(segment_file_name(segs.last().unwrap().0 + 5));
            fs::write(&gap_seg, encode_segment_header(segs.last().unwrap().0 + 5)).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());
            fs::remove_file(&gap_seg).unwrap();
        }

        // Zero or corrupt final segment header followed by non-zero payload bytes must fail.
        {
            let bad_tail = dir.join(segment_file_name(segs.last().unwrap().0 + 1));
            let mut zero_hdr_nonzero_body = vec![0u8; SEGMENT_HEADER_BYTES];
            zero_hdr_nonzero_body.extend_from_slice(&[0xAA; 16]);
            fs::write(&bad_tail, &zero_hdr_nonzero_body).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());

            let mut corrupt_hdr_nonzero_body = vec![0xBB; SEGMENT_HEADER_BYTES + 16];
            corrupt_hdr_nonzero_body[0] = 0xCC;
            fs::write(&bad_tail, &corrupt_hdr_nonzero_body).unwrap();
            assert!(WalEngine::open(dir.clone(), &cfg).is_err());
            fs::remove_file(&bad_tail).unwrap();
        }

        // Already-unlinked obsolete segment during `commit_checkpoint` and deterministic
        // rotation I/O failure propagation in `wait_durable` (including `failed_lsn` fast-fail).
        {
            let opened = WalEngine::open(dir.clone(), &cfg).unwrap();
            // Empty batch no-op check
            assert!(
                opened
                    .engine
                    .io
                    .lock()
                    .unwrap()
                    .write_and_sync_batch(&[], 0)
                    .is_ok()
            );

            let cur_segs = list_wal_segments(&dir).unwrap();
            fs::remove_file(&cur_segs[0].1).unwrap();
            let tok = Guid::new();
            opened
                .engine
                .commit_checkpoint(WalCheckpointRef {
                    index_token: tok,
                    log_token: tok,
                    committed_version: 3,
                    cut_lsn: opened.engine.durable_lsn(),
                })
                .unwrap();

            // Block the next segment rotation by pre-creating its target filename as a directory.
            let next_seq = opened.engine.io.lock().unwrap().next_segment_seq;
            fs::create_dir_all(dir.join(segment_file_name(next_seq))).unwrap();
            let failing_lsn = opened.engine.enqueue_record(
                4,
                WalOpKind::Upsert,
                |b| b.extend_from_slice(&42u64.to_le_bytes()),
                |b| b.extend_from_slice(&[0xEE; 64 * 1024]),
            );
            assert!(opened.engine.wait_durable(failing_lsn).is_err());
            // Subsequent wait for the already-failed LSN returns immediately via `failed_lsn >= target_lsn`.
            assert!(opened.engine.wait_durable(failing_lsn).is_err());
        }

        fs::remove_dir_all(dir).unwrap();
    }
}
