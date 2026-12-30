//! Leader-Follower batch-`fdatasync` Group-Commit WAL engine, segment rotation,
//! crash-recovery scanner, and post-checkpoint segment pruning.

use super::WalConfig;
use super::frame::{
    FrameScan, MIN_RECORD_FRAME_BYTES, RECORD_HEADER_BYTES, SEGMENT_HEADER_BYTES,
    SegmentHeaderDecode, WalBatch, WalOpKind, WalRecordRef, append_record_frame,
    decode_frame_header, decode_next_frame, decode_segment_header, encode_segment_header,
};
use super::manifest::{WalCheckpointRef, WalManifest};
use crate::codec::wire::invalid;
use crate::device::segment_cache::sync_dir;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

const STRIPE_COUNT: usize = 256;
const SEGMENT_PREFIX: &str = "wal.";
const SEGMENT_SUFFIX: &str = ".log";
const STREAM_BUF_BYTES: usize = 64 * 1024;

/// Creates `dir` (and any missing ancestor directories) and durably syncs every
/// newly created directory along with the existing parent directory that links
/// them into the filesystem, so newly acknowledged WAL writes cannot lose their
/// directory entries on power loss.
pub(crate) fn create_dir_all_durable(dir: &Path) -> io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    let mut created = Vec::new();
    let mut cursor = Some(dir);
    let mut existing_parent = None;
    while let Some(path) = cursor {
        if path.as_os_str().is_empty() {
            break;
        }
        if path.exists() {
            existing_parent = Some(path);
            break;
        }
        created.push(path);
        cursor = path.parent();
    }
    fs::create_dir_all(dir)?;
    for path in created {
        sync_dir(path)?;
    }
    sync_dir(existing_parent.unwrap_or_else(|| Path::new(".")))?;
    Ok(())
}

fn read_chunk(reader: &mut dyn Read, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        match reader.read(buf) {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

fn read_up_to(reader: &mut dyn Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        let n = read_chunk(reader, &mut buf[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

fn stream_is_all_zero(reader: &mut dyn Read) -> io::Result<bool> {
    let mut scratch = [0u8; 8192];
    loop {
        let n = read_chunk(reader, &mut scratch)?;
        if n == 0 {
            return Ok(true);
        }
        if scratch[..n].iter().any(|&b| b != 0) {
            return Ok(false);
        }
    }
}

fn read_segment_header_stream(file: &mut File) -> io::Result<SegmentHeaderDecode> {
    let mut hdr = [0u8; SEGMENT_HEADER_BYTES];
    let n = read_up_to(file, &mut hdr)?;
    Ok(decode_segment_header(&hdr[..n]))
}

/// Streams and validates the next WAL record frame from `reader` at `offset`
/// within `[SEGMENT_HEADER_BYTES, limit)` using a single reusable `frame_buf`,
/// keeping recovery memory strictly bounded regardless of total WAL size.
fn read_next_frame_stream<'a>(
    reader: &mut BufReader<File>,
    offset: u64,
    limit: u64,
    frame_buf: &'a mut Vec<u8>,
) -> io::Result<FrameScan<'a>> {
    let remaining = limit - offset;
    if remaining == 0 {
        return Ok(FrameScan::ZeroTail);
    }
    let mut first = [0u8; 4];
    let first_len = remaining.min(4) as usize;
    reader.read_exact(&mut first[..first_len])?;
    if first[..first_len].iter().all(|&b| b == 0) {
        if first_len < 4 || remaining == 4 {
            return Ok(FrameScan::ZeroTail);
        }
        return if stream_is_all_zero(&mut reader.by_ref().take(remaining - 4))? {
            Ok(FrameScan::ZeroTail)
        } else {
            Ok(FrameScan::InvalidTail(
                "non-zero bytes after zero WAL frame header",
            ))
        };
    }
    if first_len < 4 {
        return Ok(FrameScan::InvalidTail("truncated WAL frame tag"));
    }
    if remaining < MIN_RECORD_FRAME_BYTES as u64 {
        return Ok(FrameScan::InvalidTail("truncated WAL record header"));
    }
    let mut header = [0u8; RECORD_HEADER_BYTES];
    header[0..4].copy_from_slice(&first);
    reader.read_exact(&mut header[4..RECORD_HEADER_BYTES])?;

    // Validate frame magic, opcode, LSN, and checked `usize` length BEFORE
    // growing `frame_buf` so torn/garbage headers cannot trigger unbounded
    // heap allocations or 32-bit `u64 as usize` truncation.
    let parsed = match decode_frame_header(&header) {
        Ok(parsed) => parsed,
        Err(reason) => return Ok(FrameScan::InvalidTail(reason)),
    };
    if (parsed.frame_bytes as u64) > remaining {
        return Ok(FrameScan::InvalidTail(
            "truncated WAL record payload or trailer",
        ));
    }
    frame_buf.clear();
    frame_buf.resize(parsed.frame_bytes, 0);
    frame_buf[..RECORD_HEADER_BYTES].copy_from_slice(&header);
    reader.read_exact(&mut frame_buf[RECORD_HEADER_BYTES..parsed.frame_bytes])?;
    Ok(decode_next_frame(frame_buf))
}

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
    /// Latched on the first WAL write/sync failure so subsequent higher-LSN
    /// batches can never be acknowledged across an LSN gap on disk.
    fatal_err: Option<io::ErrorKind>,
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

    fn write_and_sync_batch(
        &mut self,
        bytes: &[u8],
        first_lsn: u64,
        poisoned: &AtomicBool,
    ) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let res = self.write_and_sync_batch_inner(bytes, first_lsn);
        if res.is_err() {
            poisoned.store(true, Ordering::Release);
        }
        res
    }

    fn write_and_sync_batch_inner(&mut self, bytes: &[u8], first_lsn: u64) -> io::Result<()> {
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
            self.active = Some(seg);
        }

        let seg = self.active.as_mut().expect("active WAL segment");
        let seg_seq = seg.seq;
        let start_offset = seg.write_offset;
        let end_offset = start_offset + bytes.len() as u64;
        let extended_file = end_offset > seg.allocated_len;
        seg.file.seek(SeekFrom::Start(start_offset))?;
        let write_sync_res = seg.file.write_all(bytes).and_then(|()| {
            if extended_file {
                seg.file.sync_all()
            } else {
                seg.file.sync_data()
            }
        });
        if let Err(err) = write_sync_res {
            // Rewind/clear any partial write before releasing the segment lock so
            // subsequent batches never append after torn unwritten bytes.
            let _ = seg.file.set_len(start_offset);
            if self.pre_allocate && seg.allocated_len > start_offset {
                let _ = seg.file.set_len(seg.allocated_len);
            }
            return Err(err);
        }
        // Record `first_lsn` only AFTER the batch is durably written and synced so
        // an empty 32B rotated segment whose initial write failed can never advance
        // `min_kept_segment` past the previous segment holding `cut_lsn`.
        self.segment_first_lsns.entry(seg_seq).or_insert(first_lsn);
        seg.write_offset = end_offset;
        if extended_file {
            seg.allocated_len = end_offset;
        }
        Ok(())
    }

    fn commit_checkpoint(
        &mut self,
        ckpt: WalCheckpointRef,
        poisoned: &AtomicBool,
    ) -> io::Result<()> {
        if poisoned.load(Ordering::Acquire) {
            return Err(io::Error::other(
                "WAL engine is poisoned by a prior I/O failure",
            ));
        }
        let res = self.commit_checkpoint_inner(ckpt);
        if res.is_err() {
            poisoned.store(true, Ordering::Release);
        }
        res
    }

    fn commit_checkpoint_inner(&mut self, ckpt: WalCheckpointRef) -> io::Result<()> {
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

struct ValidatedSegment {
    path: PathBuf,
    valid_end: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WalReplayOutcome {
    pub(crate) replayed_records: u64,
    /// Minimum safe CPR `SystemState::version` required before accepting new
    /// post-recovery writes so WAL `op_version` remains monotonic even after
    /// aborted checkpoints or C++ FASTER version resets.
    pub(crate) min_next_version: Option<u32>,
}

#[inline]
fn max_cpr_version(current: Option<u32>, candidate: u32) -> Option<u32> {
    Some(match current {
        Some(cur) if (candidate.wrapping_sub(cur) as i32) <= 0 => cur,
        _ => candidate,
    })
}

pub(crate) struct WalOpenState {
    pub(crate) engine: WalEngine,
    pub(crate) manifest_checkpoint: Option<WalCheckpointRef>,
    /// Metadata for validated segments (`seq >= min_kept_segment`) replayed in
    /// bounded-memory streaming fashion without loading all WAL bytes into RAM.
    segments_to_replay: Vec<ValidatedSegment>,
}

impl WalOpenState {
    /// Streams and replays all validated WAL frames whose `lsn > skip_up_to_lsn`
    /// AND (if `committed_version` is `Some(v)`)
    /// `(op_version.wrapping_sub(v) as i32) > 0`.
    pub(crate) fn replay(
        &mut self,
        committed_version: Option<u32>,
        skip_up_to_lsn: u64,
        apply: &mut dyn FnMut(WalRecordRef<'_>) -> io::Result<()>,
    ) -> io::Result<WalReplayOutcome> {
        let segments = std::mem::take(&mut self.segments_to_replay);
        let mut frame_buf = Vec::new();
        let mut replayed = 0u64;
        let mut min_next_version = None;
        for seg in segments {
            if seg.valid_end <= SEGMENT_HEADER_BYTES as u64 {
                continue;
            }
            let mut file = File::open(&seg.path)?;
            file.seek(SeekFrom::Start(SEGMENT_HEADER_BYTES as u64))?;
            let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, file);
            let mut offset = SEGMENT_HEADER_BYTES as u64;
            while offset < seg.valid_end {
                match read_next_frame_stream(&mut reader, offset, seg.valid_end, &mut frame_buf)? {
                    FrameScan::Record {
                        record,
                        frame_bytes,
                    } => {
                        offset += frame_bytes as u64;
                        let in_checkpoint = committed_version
                            .is_some_and(|v| (record.op_version.wrapping_sub(v) as i32) <= 0);
                        if record.lsn <= skip_up_to_lsn || in_checkpoint {
                            min_next_version = max_cpr_version(
                                min_next_version,
                                record.op_version.wrapping_add(1),
                            );
                            continue;
                        }
                        min_next_version = max_cpr_version(min_next_version, record.op_version);
                        replayed += record.apply(apply)?;
                    }
                    FrameScan::Corrupt(err) => return Err(err),
                    FrameScan::ZeroTail | FrameScan::InvalidTail(_) => {
                        return Err(invalid(
                            "previously validated WAL frame changed during replay",
                        ));
                    }
                }
            }
        }
        Ok(WalReplayOutcome {
            replayed_records: replayed,
            min_next_version,
        })
    }
}

/// Concurrent Group-Commit Write-Ahead Log engine.
pub(crate) struct WalEngine {
    // A publication counter per stripe detects changes while its owner
    // temporarily releases the mutex for an allocation.
    stripes: Box<[Mutex<u64>]>,
    poisoned: AtomicBool,
    batch: Mutex<BatchState>,
    cv: Condvar,
    io: Mutex<WriterIo>,
}

impl WalEngine {
    /// Opens `<dir>`, durably creates missing WAL directory entries, validates
    /// the manifest and existing WAL segments in bounded memory, repairs any
    /// torn un-synced power-loss tail on the final segment, and prepares an
    /// active segment cursor for subsequent group-commit appends.
    pub(crate) fn open(dir: PathBuf, config: &WalConfig) -> io::Result<WalOpenState> {
        config.validate()?;
        create_dir_all_durable(&dir)?;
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

        let cut_lsn = manifest.checkpoint.map_or(0, |c| c.cut_lsn);
        let requires_retained_segment = manifest.min_kept_segment > 0 || cut_lsn > 0;

        // If a newly rotated trailing segment (`last_seq > min_kept_segment`, or
        // `seq == 0` before any checkpoint manifest requires retained records) has
        // an unwritten or torn header from a crash mid-rotation, remove it cleanly.
        // Never remove the required anchor segment `min_kept_segment` when `manifest`
        // demands retained WAL history.
        if let Some(&(last_seq, ref last_path)) = kept_segments.last() {
            let is_required_anchor =
                requires_retained_segment && last_seq == manifest.min_kept_segment;
            let mut file = File::open(last_path)?;
            match read_segment_header_stream(&mut file)? {
                SegmentHeaderDecode::Valid(_) => {}
                SegmentHeaderDecode::UnwrittenZero | SegmentHeaderDecode::Corrupt(_)
                    if !is_required_anchor && stream_is_all_zero(&mut file)? =>
                {
                    drop(file);
                    fs::remove_file(last_path)?;
                    sync_dir(&dir)?;
                    kept_segments.pop();
                }
                SegmentHeaderDecode::Corrupt(err) => return Err(err),
                SegmentHeaderDecode::UnwrittenZero => {
                    return Err(invalid(
                        "uninitialized or zeroed WAL segment header on required segment",
                    ));
                }
            }
        }

        if kept_segments.is_empty() && requires_retained_segment {
            return Err(invalid("missing retained WAL segment required by manifest"));
        }

        let mut highest_lsn = cut_lsn;
        let mut prev_lsn: Option<u64> = None;
        let mut segment_first_lsns = BTreeMap::new();
        let mut segments_to_replay = Vec::with_capacity(kept_segments.len());
        let mut active: Option<ActiveSegment> = None;
        let mut next_segment_seq = manifest.min_kept_segment;
        let mut frame_buf = Vec::new();

        let total_kept = kept_segments.len();
        for (idx, (seq, path)) in kept_segments.into_iter().enumerate() {
            let is_last = idx + 1 == total_kept;
            if seq != next_segment_seq {
                return Err(invalid("missing WAL segment file in sequence"));
            }
            next_segment_seq = seq + 1;

            let mut file = File::open(&path)?;
            let file_len = file.metadata()?.len();
            match read_segment_header_stream(&mut file)? {
                SegmentHeaderDecode::Valid(header_seq) if header_seq == seq => {}
                SegmentHeaderDecode::Valid(_) => {
                    return Err(invalid("WAL segment sequence number mismatch"));
                }
                SegmentHeaderDecode::UnwrittenZero => {
                    return Err(invalid("uninitialized interior WAL segment header"));
                }
                SegmentHeaderDecode::Corrupt(err) => return Err(err),
            }

            let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, file);
            let mut offset = SEGMENT_HEADER_BYTES as u64;
            let mut seg_first_lsn: Option<u64> = None;
            let mut had_nonzero_tail = false;
            while offset < file_len {
                match read_next_frame_stream(&mut reader, offset, file_len, &mut frame_buf)? {
                    FrameScan::Record {
                        record,
                        frame_bytes,
                    } => {
                        match prev_lsn {
                            None => {
                                if record.lsn > cut_lsn.saturating_add(1) {
                                    return Err(invalid("leading LSN gap in retained WAL segment"));
                                }
                            }
                            Some(expected_prev) if record.lsn != expected_prev + 1 => {
                                if is_last {
                                    // Out-of-order / stale sector beyond the synced prefix.
                                    had_nonzero_tail = true;
                                    break;
                                }
                                return Err(invalid("non-contiguous LSN in interior WAL segment"));
                            }
                            Some(_) => {}
                        }
                        prev_lsn = Some(record.lsn);
                        highest_lsn = highest_lsn.max(record.lsn);
                        seg_first_lsn.get_or_insert(record.lsn);
                        offset += frame_bytes as u64;
                    }
                    FrameScan::Corrupt(err) => return Err(err),
                    FrameScan::ZeroTail => break,
                    FrameScan::InvalidTail(reason) => {
                        if !is_last {
                            return Err(invalid(reason));
                        }
                        // Torn un-synced batch at the tail of the active segment.
                        had_nonzero_tail = true;
                        break;
                    }
                }
            }
            drop(reader);

            if !is_last && seg_first_lsn.is_none() {
                return Err(invalid("empty interior WAL segment"));
            }

            if let Some(first) = seg_first_lsn {
                segment_first_lsns.insert(seq, first);
            }

            if is_last {
                // Repair any torn bytes beyond `offset` and keep this segment open
                // for subsequent appends if space remains.
                let file = OpenOptions::new().read(true).write(true).open(&path)?;
                if offset < file_len && had_nonzero_tail {
                    file.set_len(offset)?;
                    if config.pre_allocate && config.segment_bytes > offset {
                        file.set_len(config.segment_bytes)?;
                    }
                    file.sync_all()?;
                }
                let allocated_len = file.metadata()?.len();
                active = Some(ActiveSegment {
                    seq,
                    file,
                    write_offset: offset,
                    allocated_len,
                });
            }
            if offset > SEGMENT_HEADER_BYTES as u64 {
                segments_to_replay.push(ValidatedSegment {
                    path,
                    valid_end: offset,
                });
            }
        }

        if cut_lsn > 0 && prev_lsn.unwrap_or(0) < cut_lsn {
            return Err(invalid(
                "retained WAL segments truncated below manifest checkpoint cut_lsn",
            ));
        }

        let stripes = (0..STRIPE_COUNT)
            .map(|_| Mutex::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let engine = Self {
            stripes,
            poisoned: AtomicBool::new(false),
            batch: Mutex::new(BatchState {
                next_lsn: highest_lsn + 1,
                pending_buf: Vec::with_capacity(64 * 1024),
                spare_buf: Vec::with_capacity(64 * 1024),
                pending_first_lsn: 0,
                pending_max_lsn: highest_lsn,
                flushing: false,
                durable_lsn: highest_lsn,
                fatal_err: None,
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

    #[inline(always)]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub(crate) fn check_healthy(&self) -> io::Result<()> {
        if !self.is_poisoned() {
            return Ok(());
        }
        let state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
        Err(io::Error::from(
            state.fatal_err.unwrap_or(io::ErrorKind::Other),
        ))
    }

    #[inline]
    pub(crate) fn lock_stripe(&self, hash: u64) -> MutexGuard<'_, u64> {
        self.stripes[WalStripeMask::stripe(hash)]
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
        encode_key: &mut dyn FnMut(&mut Vec<u8>),
        encode_val: &mut dyn FnMut(&mut Vec<u8>),
    ) -> u64 {
        let mut state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
        let lsn = state.next_lsn;
        state.next_lsn = lsn + 1;
        if state.fatal_err.is_some() {
            return lsn;
        }
        if state.pending_buf.is_empty() {
            state.pending_first_lsn = lsn;
        }
        state.pending_max_lsn = lsn;
        // If a custom `WalCodec::encode_wal` panics mid-frame, latch `fatal_err`
        // and discard buffered bytes before unwinding so no partial frame or LSN
        // gap can ever be flushed and acknowledged by subsequent operations.
        struct EncodeGuard<'a> {
            state: &'a mut BatchState,
            poisoned: &'a AtomicBool,
            cv: &'a Condvar,
            armed: bool,
        }
        impl Drop for EncodeGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    latch_fatal(self.state, self.poisoned, self.cv, io::ErrorKind::Other);
                }
            }
        }
        let mut guard = EncodeGuard {
            state: &mut state,
            poisoned: &self.poisoned,
            cv: &self.cv,
            armed: true,
        };
        append_record_frame(
            &mut guard.state.pending_buf,
            lsn,
            op_version,
            kind,
            encode_key,
            encode_val,
        );
        guard.armed = false;
        lsn
    }

    /// Blocks until `target_lsn` has been durably written and `fdatasync`'d (`sync_data`),
    /// coalescing concurrent callers via Leader-Follower batch commits.
    ///
    /// Once any WAL write or sync fails, the engine latches `fatal_err` and rejects
    /// all unpersisted and subsequent writes so an LSN gap can never be committed
    /// onto disk.
    pub(crate) fn wait_durable(&self, target_lsn: u64) -> io::Result<()> {
        let mut state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if state.durable_lsn >= target_lsn {
                return Ok(());
            }
            if let Some(kind) = state.fatal_err {
                return Err(io::Error::from(kind));
            }
            if !state.flushing {
                state.flushing = true;
                let spare = std::mem::take(&mut state.spare_buf);
                let mut flush_buf = std::mem::replace(&mut state.pending_buf, spare);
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
                            latch_fatal(
                                &mut st,
                                &self.engine.poisoned,
                                &self.engine.cv,
                                io::ErrorKind::Other,
                            );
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
                    .write_and_sync_batch(&flush_buf, first_lsn, &self.poisoned);
                flush_buf.clear();
                flush_buf.shrink_to(4 * 1024 * 1024);

                state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
                leader_guard.armed = false;
                state.flushing = false;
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
                        latch_fatal(&mut state, &self.poisoned, &self.cv, err.kind());
                        return Err(err);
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
        self.check_healthy()?;
        let assigned = self.assigned_lsn();
        if assigned > 0 {
            self.wait_durable(assigned)?;
        }
        let res = self
            .io
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .commit_checkpoint(ckpt, &self.poisoned);
        if let Err(ref err) = res {
            let mut state = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
            latch_fatal(&mut state, &self.poisoned, &self.cv, err.kind());
        }
        res
    }
}

/// Deduplicate all affected stripes without allocating or sorting hashes.
#[derive(Default)]
pub(crate) struct WalStripeMask([u64; 4]);

impl WalStripeMask {
    #[inline]
    fn stripe(hash: u64) -> usize {
        hash as usize & (STRIPE_COUNT - 1)
    }

    pub(crate) fn insert(&mut self, hash: u64) {
        let bit = Self::stripe(hash);
        self.0[bit / 64] |= 1 << (bit % 64);
    }

    fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.0
            .iter()
            .copied()
            .enumerate()
            .flat_map(|(word, mut mask)| {
                std::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    Some(word * 64 + bit)
                })
            })
    }
}

/// All stripe guards are acquired in numeric order and released as one set.
pub(crate) struct WalStripes<'a>(Vec<(usize, MutexGuard<'a, u64>)>);

impl WalStripes<'_> {
    pub(crate) fn sequence(&self, hash: u64) -> u64 {
        let stripe = WalStripeMask::stripe(hash);
        let index = self
            .0
            .binary_search_by_key(&stripe, |(id, _)| *id)
            .expect("locked batch stripe");
        *self.0[index].1
    }

    pub(crate) fn record_publication(&mut self) {
        for (_, sequence) in &mut self.0 {
            **sequence = sequence.wrapping_add(1);
        }
    }
}

impl WalEngine {
    pub(crate) fn lock_stripes(&self, mask: &WalStripeMask) -> WalStripes<'_> {
        // Allocate once, before acquiring the first stripe.
        let count = mask.0.iter().map(|word| word.count_ones() as usize).sum();
        let mut locked = Vec::with_capacity(count);
        for stripe in mask.indices() {
            locked.push((stripe, self.lock_stripe(stripe as u64)));
        }
        WalStripes(locked)
    }

    pub(crate) fn enqueue_batch(&self, version: u32, batch: &WalBatch) -> u64 {
        assert!(!batch.body().is_empty());
        self.enqueue_record(version, WalOpKind::Batch, &mut |_| {}, &mut |out| {
            out.extend_from_slice(batch.body())
        })
    }

    pub(crate) fn sync(&self) -> io::Result<u64> {
        self.check_healthy()?;
        let lsn = self.assigned_lsn();
        self.wait_durable(lsn)?;
        Ok(lsn)
    }
}

impl Drop for WalEngine {
    fn drop(&mut self) {
        if std::thread::panicking() || self.is_poisoned() {
            return;
        }
        let state = self.batch.get_mut().unwrap_or_else(PoisonError::into_inner);
        if !state.pending_buf.is_empty() {
            let last = state.pending_max_lsn;
            let _ = self.wait_durable(last);
        }
    }
}

fn latch_fatal(state: &mut BatchState, poisoned: &AtomicBool, cv: &Condvar, kind: io::ErrorKind) {
    state.fatal_err.get_or_insert(kind);
    poisoned.store(true, Ordering::Release);
    state.pending_buf.clear();
    state.pending_first_lsn = 0;
    cv.notify_all();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::guid::Guid;
    use std::sync::Arc;

    fn noop_enc(_: &mut Vec<u8>) {}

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
        assert_eq!(
            opened.replay(None, 0, &mut |_| Ok(())).unwrap(),
            WalReplayOutcome::default()
        );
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
                                &mut |b| b.extend_from_slice(&key.to_le_bytes()),
                                &mut |b| b.extend_from_slice(&payload),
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
            .replay(None, 0, &mut |_rec| {
                count += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(replayed.replayed_records, 320);
        assert_eq!(replayed.min_next_version, Some(1));
        assert_eq!(count, 320);
        assert_eq!(reopened.engine.durable_lsn(), 320);

        // Commit a checkpoint at LSN 280 (version 1) and verify older segments are pruned
        // while post-cut records (version 2) survive.
        let lsn_v2 = reopened.engine.enqueue_record(
            2,
            WalOpKind::Delete {
                force_tombstone: true,
            },
            &mut |b| b.extend_from_slice(&7u64.to_le_bytes()),
            &mut noop_enc,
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
            .replay(Some(1), 0, &mut |rec| {
                seen.push((rec.lsn, rec.op_version, rec.kind));
                Ok(())
            })
            .unwrap();
        assert_eq!(n.replayed_records, 1);
        assert_eq!(n.min_next_version, Some(2));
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
        let null_log_guid = Encoder::new(MAGIC)
            .u64(1)
            .u64(0)
            .u64(1)
            .u128(Guid::new().0)
            .u128(0)
            .u64(1)
            .u64(0)
            .into_checked_bytes();
        assert!(WalManifest::decode_bytes(&null_log_guid).is_err());
        let trailing_bytes = Encoder::new(MAGIC)
            .u64(1)
            .u64(0)
            .u64(0)
            .u64(0xDEAD)
            .into_checked_bytes();
        assert!(WalManifest::decode_bytes(&trailing_bytes).is_err());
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
            &mut |b| b.extend_from_slice(b"k"),
            &mut noop_enc,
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
        assert_eq!(parse_segment_file_name("wal.0000000000000001.bad"), None);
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
                    &mut |b| b.extend_from_slice(&i.to_le_bytes()),
                    &mut |b| b.extend_from_slice(&[0x5A; 1024]),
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
                &mut |b| b.extend_from_slice(&999u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&[0x7B; 60 * 1024]),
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
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&2u64.to_le_bytes()),
            );
            fs::write(last_path, raw).unwrap();
            let mut ok_open = WalEngine::open(dir.clone(), &cfg).unwrap();
            assert_eq!(
                ok_open
                    .replay(Some(1), 0, &mut |_| Ok(()))
                    .unwrap()
                    .replayed_records,
                1
            );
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
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
            );
            append_record_frame(
                &mut gap_lsn_seg,
                5,
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&2u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&2u64.to_le_bytes()),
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
                    .write_and_sync_batch(&[], 0, &opened.engine.poisoned)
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
            let durable_before = opened.engine.durable_lsn();
            let next_seq = opened.engine.io.lock().unwrap().next_segment_seq;
            let blocker = dir.join(segment_file_name(next_seq));
            fs::create_dir_all(&blocker).unwrap();
            let failing_lsn = opened.engine.enqueue_record(
                4,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&42u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&[0xEE; 64 * 1024]),
            );
            assert!(opened.engine.wait_durable(failing_lsn).is_err());
            // Subsequent wait for the already-failed LSN returns immediately via latched `fatal_err`.
            assert!(opened.engine.wait_durable(failing_lsn).is_err());
            // Remove the blocker (simulating transient I/O recovery): higher LSNs MUST STILL
            // fail rather than committing across an LSN gap on disk!
            fs::remove_dir(&blocker).unwrap();
            let later_lsn =
                opened
                    .engine
                    .enqueue_record(4, WalOpKind::Upsert, &mut noop_enc, &mut noop_enc);
            assert!(later_lsn > failing_lsn);
            assert!(opened.engine.wait_durable(later_lsn).is_err());
            assert_eq!(opened.engine.durable_lsn(), durable_before);
            assert!(
                opened
                    .engine
                    .commit_checkpoint(WalCheckpointRef {
                        index_token: Guid::new(),
                        log_token: Guid::new(),
                        committed_version: 4,
                        cut_lsn: durable_before,
                    })
                    .is_err()
            );
            // Already-durable LSNs prior to the failure still observe `Ok(())`.
            assert!(opened.engine.wait_durable(durable_before).is_ok());
            drop(opened);

            // Reopening after the failed batch recovers cleanly up to `durable_before` with no gap.
            let reopened = WalEngine::open(dir.clone(), &cfg).unwrap();
            assert_eq!(reopened.engine.durable_lsn(), durable_before);
        }

        // Durable creation of multi-level nested WAL directories + streaming tail edge cases
        // (short zero tail, non-zero short tail, truncated header, zero header + non-zero tail).
        {
            let nested = dir.join("nested").join("lvl1").join("wal");
            let nested_cfg = WalConfig {
                dir: Some(nested.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
            };
            let opened = WalEngine::open(nested.clone(), &nested_cfg).unwrap();
            let lsn = opened.engine.enqueue_record(
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&9u64.to_le_bytes()),
            );
            opened.engine.wait_durable(lsn).unwrap();
            drop(opened);

            // File path colliding with a WAL directory must fail `create_dir_all_durable`
            // and `list_wal_segments`.
            let file_blocker = dir.join("not-a-dir");
            fs::write(&file_blocker, b"file").unwrap();
            assert!(create_dir_all_durable(&file_blocker).is_err());
            assert!(list_wal_segments(&file_blocker).is_err());

            let seg_path = list_wal_segments(&nested).unwrap()[0].1.clone();
            let valid_bytes = fs::read(&seg_path).unwrap();
            // Include a frame header claiming a payload longer than the remaining file bytes.
            let mut truncated_payload = vec![0u8; RECORD_HEADER_BYTES + 12];
            truncated_payload[0..4].copy_from_slice(&(0x0152_574Cu32).to_le_bytes());
            truncated_payload[8..16].copy_from_slice(&2u64.to_le_bytes());
            truncated_payload[16..20].copy_from_slice(&500u32.to_le_bytes());
            for suffix in [
                vec![0u8, 0u8],
                vec![0u8, 0u8, 0u8, 0u8],
                vec![0u8, 0u8, 0u8, 0u8, 0x01],
                vec![0x01, 0x02],
                vec![0x4C, 0x57, 0x52, 0x01, 0x00, 0x00],
                truncated_payload,
            ] {
                let mut mutated = valid_bytes.clone();
                mutated.extend_from_slice(&suffix);
                fs::write(&seg_path, &mutated).unwrap();
                let mut reopened = WalEngine::open(nested.clone(), &nested_cfg).unwrap();
                assert_eq!(
                    reopened
                        .replay(None, 0, &mut |_| Ok(()))
                        .unwrap()
                        .replayed_records,
                    1
                );
            }
        }

        // Missing leading retained segment (`seq != manifest.min_kept_segment`) must fail open!
        {
            let prefix_dir = dir.join("missing-first-seg");
            let prefix_cfg = WalConfig {
                dir: Some(prefix_dir.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
            };
            let opened = WalEngine::open(prefix_dir.clone(), &prefix_cfg).unwrap();
            for i in 0..90u64 {
                let lsn = opened.engine.enqueue_record(
                    1,
                    WalOpKind::Upsert,
                    &mut |b| b.extend_from_slice(&i.to_le_bytes()),
                    &mut |b| b.extend_from_slice(&[0x33; 1024]),
                );
                opened.engine.wait_durable(lsn).unwrap();
            }
            drop(opened);
            let segs = list_wal_segments(&prefix_dir).unwrap();
            assert!(segs.len() >= 2 && segs[0].0 == 0);
            fs::remove_file(&segs[0].1).unwrap();
            assert!(WalEngine::open(prefix_dir, &prefix_cfg).is_err());
        }

        // Panicking encoder during `enqueue_record` must latch `fatal_err`, discard partial
        // frame bytes, and prevent any subsequent write from being acknowledged.
        {
            let panic_dir = dir.join("encoder-panic");
            let panic_cfg = WalConfig {
                dir: Some(panic_dir.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
            };
            let opened = WalEngine::open(panic_dir.clone(), &panic_cfg).unwrap();
            let lsn1 = opened.engine.enqueue_record(
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&10u64.to_le_bytes()),
            );
            opened.engine.wait_durable(lsn1).unwrap();

            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                opened.engine.enqueue_record(
                    1,
                    WalOpKind::Upsert,
                    &mut |b| {
                        b.extend_from_slice(&[0xAB; 4]);
                        panic!("simulated WalCodec::encode_wal panic");
                    },
                    &mut noop_enc,
                );
            }));
            assert!(panicked.is_err());

            let lsn3 =
                opened
                    .engine
                    .enqueue_record(1, WalOpKind::Upsert, &mut noop_enc, &mut noop_enc);
            assert!(opened.engine.wait_durable(lsn3).is_err());
            assert_eq!(opened.engine.durable_lsn(), lsn1);
            drop(opened);

            let mut reopened = WalEngine::open(panic_dir, &panic_cfg).unwrap();
            assert_eq!(reopened.engine.durable_lsn(), lsn1);
            assert_eq!(
                reopened
                    .replay(None, 0, &mut |_| Ok(()))
                    .unwrap()
                    .replayed_records,
                1
            );
        }

        // Write error on an active pre-allocated segment must exercise the rewind path and latch
        // `fatal_err`; also cover `read_chunk` EINTR retry, `read_up_to` short EOF, empty-segment
        // replay skip, and `read_next_frame_stream` at `remaining == 0`.
        {
            struct FlakyReader {
                interrupted: bool,
                data: &'static [u8],
                pos: usize,
            }
            impl Read for FlakyReader {
                fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                    if !self.interrupted {
                        self.interrupted = true;
                        return Err(io::Error::from(io::ErrorKind::Interrupted));
                    }
                    let rem = &self.data[self.pos..];
                    let take = rem.len().min(buf.len()).min(2);
                    buf[..take].copy_from_slice(&rem[..take]);
                    self.pos += take;
                    Ok(take)
                }
            }
            let mut flaky = FlakyReader {
                interrupted: false,
                data: b"abc",
                pos: 0,
            };
            let mut out = [0u8; 8];
            assert_eq!(read_up_to(&mut flaky, &mut out).unwrap(), 3);
            assert_eq!(&out[..3], b"abc");

            let ro_dir = dir.join("readonly-write-fail");
            let ro_cfg = WalConfig {
                dir: Some(ro_dir.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: true,
            };
            let opened = WalEngine::open(ro_dir.clone(), &ro_cfg).unwrap();
            let lsn1 = opened.engine.enqueue_record(
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&2u64.to_le_bytes()),
            );
            opened.engine.wait_durable(lsn1).unwrap();
            let seg_path = list_wal_segments(&ro_dir).unwrap()[0].1.clone();
            {
                let mut reader = BufReader::new(File::open(&seg_path).unwrap());
                let mut frame_buf = Vec::new();
                assert!(matches!(
                    read_next_frame_stream(&mut reader, 32, 32, &mut frame_buf).unwrap(),
                    FrameScan::ZeroTail
                ));
            }
            {
                let mut io_guard = opened.engine.io.lock().unwrap();
                io_guard.active.as_mut().unwrap().file = File::open(&seg_path).unwrap();
            }
            let lsn2 = opened.engine.enqueue_record(
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&2u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&3u64.to_le_bytes()),
            );
            assert!(opened.engine.wait_durable(lsn2).is_err());

            // Empty segment (header only, `valid_end == SEGMENT_HEADER_BYTES`) is skipped on replay.
            let empty_dir = dir.join("empty-seg-replay");
            fs::create_dir_all(&empty_dir).unwrap();
            let empty_seg = empty_dir.join(segment_file_name(0));
            fs::write(&empty_seg, encode_segment_header(0)).unwrap();
            let mut empty_open = WalEngine::open(
                empty_dir,
                &WalConfig {
                    dir: None,
                    segment_bytes: 64 * 1024,
                    pre_allocate: false,
                },
            )
            .unwrap();
            assert_eq!(
                empty_open
                    .replay(None, 0, &mut |_| Ok(()))
                    .unwrap()
                    .replayed_records,
                0
            );

            // Missing ALL retained segments, zeroed anchor segment header, leading LSN gap,
            // empty interior segment, cut_lsn truncation, and garbage huge-length header guard.
            let guard_dir = dir.join("missing-and-gap-guards");
            let guard_cfg = WalConfig {
                dir: Some(guard_dir.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: true,
            };
            {
                let g_open = WalEngine::open(guard_dir.clone(), &guard_cfg).unwrap();
                for i in 0..80u64 {
                    let lsn = g_open.engine.enqueue_record(
                        1,
                        WalOpKind::Upsert,
                        &mut |b| b.extend_from_slice(&i.to_le_bytes()),
                        &mut |b| b.extend_from_slice(&[0x44; 1024]),
                    );
                    g_open.engine.wait_durable(lsn).unwrap();
                }
                let tok = Guid::new();
                g_open
                    .engine
                    .commit_checkpoint(WalCheckpointRef {
                        index_token: tok,
                        log_token: tok,
                        committed_version: 1,
                        cut_lsn: 80,
                    })
                    .unwrap();
            }
            let retained = list_wal_segments(&guard_dir).unwrap();
            assert_eq!(retained.len(), 1);
            let anchor_seq = retained[0].0;
            let anchor_path = retained[0].1.clone();
            let saved_anchor = fs::read(&anchor_path).unwrap();

            // 1) Zeroed anchor segment must NOT be popped as a mid-rotation spare.
            fs::write(&anchor_path, vec![0u8; 64 * 1024]).unwrap();
            assert!(WalEngine::open(guard_dir.clone(), &guard_cfg).is_err());

            // 2) All retained segments missing while manifest requires `cut_lsn = 80` must fail.
            fs::remove_file(&anchor_path).unwrap();
            assert!(WalEngine::open(guard_dir.clone(), &guard_cfg).is_err());

            // 3) Leading LSN gap (`lsn = 95 > cut_lsn + 1 = 81`) must fail.
            let mut gap_head = encode_segment_header(anchor_seq).to_vec();
            append_record_frame(
                &mut gap_head,
                95,
                2,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
            );
            fs::write(&anchor_path, &gap_head).unwrap();
            assert!(WalEngine::open(guard_dir.clone(), &guard_cfg).is_err());

            // 4) Retained segment truncated below `cut_lsn` (`lsn = 70 < 80`) must fail.
            let mut short_cut = encode_segment_header(anchor_seq).to_vec();
            append_record_frame(
                &mut short_cut,
                70,
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
            );
            fs::write(&anchor_path, &short_cut).unwrap();
            assert!(WalEngine::open(guard_dir.clone(), &guard_cfg).is_err());

            // 5) Empty interior segment (`anchor_seq` has header only, followed by `anchor_seq + 1`) must fail.
            fs::write(&anchor_path, encode_segment_header(anchor_seq)).unwrap();
            let next_path = guard_dir.join(segment_file_name(anchor_seq + 1));
            let mut seg_next = encode_segment_header(anchor_seq + 1).to_vec();
            append_record_frame(
                &mut seg_next,
                81,
                2,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
            );
            fs::write(&next_path, &seg_next).unwrap();
            assert!(WalEngine::open(guard_dir.clone(), &guard_cfg).is_err());
            fs::remove_file(&next_path).unwrap();

            // 6) Garbage 24B header claiming 512 MiB payload on a sparse/huge limit rejects at
            //    header check without allocating 512 MiB in `frame_buf`.
            fs::write(&anchor_path, &saved_anchor).unwrap();
            {
                let bogus_path = dir.join("bogus-huge-hdr.log");
                let mut bogus = encode_segment_header(0).to_vec();
                let mut bad_hdr = [0xEEu8; RECORD_HEADER_BYTES];
                bad_hdr[16..20].copy_from_slice(&(512u32 * 1024 * 1024).to_le_bytes());
                bogus.extend_from_slice(&bad_hdr);
                fs::write(&bogus_path, &bogus).unwrap();
                let mut f = File::open(&bogus_path).unwrap();
                f.seek(SeekFrom::Start(SEGMENT_HEADER_BYTES as u64))
                    .unwrap();
                let mut reader = BufReader::new(f);
                let mut frame_buf = Vec::new();
                let scan = read_next_frame_stream(
                    &mut reader,
                    SEGMENT_HEADER_BYTES as u64,
                    1024 * 1024 * 1024,
                    &mut frame_buf,
                )
                .unwrap();
                assert!(matches!(scan, FrameScan::InvalidTail(_)));
                assert_eq!(frame_buf.capacity(), 0);
            }
        }

        // 7) `commit_checkpoint` failure latches fatal poison on the WAL engine.
        {
            let ckpt_err_dir = dir.join("ckpt-err");
            let opened = WalEngine::open(
                ckpt_err_dir.clone(),
                &WalConfig {
                    dir: Some(ckpt_err_dir.clone()),
                    segment_bytes: 64 * 1024,
                    pre_allocate: false,
                },
            )
            .unwrap();
            let lsn = opened.engine.enqueue_record(
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&2u64.to_le_bytes()),
            );
            opened.engine.wait_durable(lsn).unwrap();
            // Obstruct `manifest.tmp` with a directory so `WalManifest::write` fails.
            fs::create_dir_all(ckpt_err_dir.join("manifest.tmp")).unwrap();
            let g = Guid::new();
            assert!(
                opened
                    .engine
                    .commit_checkpoint(WalCheckpointRef {
                        index_token: g,
                        log_token: g,
                        committed_version: 1,
                        cut_lsn: lsn,
                    })
                    .is_err()
            );
            assert!(opened.engine.is_poisoned());
            assert!(opened.engine.check_healthy().is_err());
        }

        // 8) Failed rotated-segment write latches `poisoned` under `self.io` without recording
        //    an empty segment in `segment_first_lsns` or allowing `commit_checkpoint` to prune
        //    the `cut_lsn` anchor segment.
        {
            let race_dir = dir.join("rotate-poison-race");
            let opened = WalEngine::open(
                race_dir.clone(),
                &WalConfig {
                    dir: Some(race_dir.clone()),
                    segment_bytes: 64 * 1024,
                    pre_allocate: false,
                },
            )
            .unwrap();
            let lsn1 = opened.engine.enqueue_record(
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&1u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&[0xAB; 40_000]),
            );
            opened.engine.wait_durable(lsn1).unwrap();
            // Simulate a failed rotated write directly on `WriterIo` (e.g. obstructed segment 1)
            // and verify `WriterIo::commit_checkpoint` under `self.io` immediately rejects and
            // preserves segment 0 on disk.
            fs::create_dir_all(race_dir.join(segment_file_name(1))).unwrap();
            let mut big_frame = Vec::new();
            append_record_frame(
                &mut big_frame,
                lsn1 + 1,
                1,
                WalOpKind::Upsert,
                &mut |b| b.extend_from_slice(&2u64.to_le_bytes()),
                &mut |b| b.extend_from_slice(&[0xCD; 40_000]),
            );
            {
                let mut io_guard = opened.engine.io.lock().unwrap();
                assert!(
                    io_guard
                        .write_and_sync_batch(&big_frame, lsn1 + 1, &opened.engine.poisoned)
                        .is_err()
                );
                assert!(opened.engine.is_poisoned());
                let g = Guid::new();
                assert!(
                    io_guard
                        .commit_checkpoint(
                            WalCheckpointRef {
                                index_token: g,
                                log_token: g,
                                committed_version: 1,
                                cut_lsn: lsn1,
                            },
                            &opened.engine.poisoned,
                        )
                        .is_err()
                );
            }
            assert!(race_dir.join(segment_file_name(0)).is_file());
        }

        fs::remove_dir_all(dir).unwrap();
    }
}
