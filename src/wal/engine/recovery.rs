//! Read-only WAL inspection and replay. Only `WalScan::finish` can open
//! the append cursor, publish a checkpoint or change the retained files.

use super::{
    ActiveSegment, STREAM_BUF_BYTES, WalEngine, WriterIo, create_dir_all_durable,
    list_wal_segments, read_next_frame_stream, read_segment_header_stream, segment_file_name,
    stream_is_all_zero,
};
use crate::codec::wire::{invalid, write_durable};
use crate::device::segment_cache::sync_dir;
use crate::wal::frame::{
    FrameScan, SEGMENT_HEADER_BYTES, SegmentHeaderDecode, WalOpKind, WalRecordRef,
    append_record_frame, encode_segment_header,
};
use crate::wal::manifest::{WalCheckpointRef, WalManifest};
use crate::wal::{WalConfig, WalRecoveryMode, WalRecoveryOutcome};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader};
use std::ops::Range;
use std::path::PathBuf;

pub(crate) struct WalOpenState {
    dir: PathBuf,
    config: WalConfig,
    manifest: WalManifest,
}

impl WalOpenState {
    pub(crate) fn open(dir: PathBuf, config: &WalConfig) -> io::Result<Self> {
        config.validate()?;
        create_dir_all_durable(&dir)?;
        let manifest = WalManifest::read_optional(&dir)?.unwrap_or_default();
        if manifest.checkpoint.is_none() && manifest.min_kept_segment != 0 {
            return Err(invalid("WAL manifest pruned history without a checkpoint"));
        }
        Ok(Self {
            dir,
            config: config.clone(),
            manifest,
        })
    }

    pub(crate) fn manifest_checkpoint(&self) -> Option<WalCheckpointRef> {
        self.manifest.checkpoint
    }

    /// A disk checkpoint discovered without a manifest has a cut of zero.
    /// Its existence still matters when segment zero is missing.
    pub(crate) fn scan(self, has_checkpoint: bool) -> io::Result<WalScan> {
        let mut files = list_wal_segments(&self.dir)?;
        let min = self.manifest.min_kept_segment;
        let cut = self.manifest.checkpoint.map_or(0, |c| c.cut_lsn);
        if cut == u64::MAX || min == u64::MAX {
            return Err(invalid("WAL manifest sequence exhausted"));
        }
        if !has_checkpoint && files.first().is_some_and(|(seq, _)| *seq != 0) {
            return Err(invalid("missing WAL segment zero without a checkpoint"));
        }
        // A crash after publishing the manifest may have left obsolete files.
        // Even these must survive a subsequent failure to restore or replay.
        let first = files.partition_point(|(seq, _)| *seq < min);
        let obsolete = files.drain(..first).map(|(_, path)| path).collect();
        let mut segments = Vec::with_capacity(files.len());
        let mut frame_buf = Vec::new();
        for (seq, path) in files {
            segments.push(Segment::scan(seq, path, min, cut, &mut frame_buf)?);
        }

        let prefix = Prefix::select(
            &segments,
            min,
            cut,
            has_checkpoint,
            self.config.recovery_mode,
        )?;
        Ok(WalScan {
            state: self,
            segments,
            keep: prefix.keep,
            obsolete,
            outcome: prefix.outcome,
            truncated_from_lsn: prefix.truncated_from_lsn,
            durable_lsn: prefix.durable_lsn,
        })
    }
}

#[derive(Clone, Copy)]
enum Damage {
    Header {
        empty_body: bool,
        reason: &'static str,
    },
    TornFrame(&'static str),
    LsnGap,
}

/// Only segment boundaries are retained in memory. A checksum failure
/// ends the scan. A checksummed LSN gap ends the replayable prefix, but
/// leaves trustworthy frame boundaries for detecting incompatible data.
struct Segment {
    seq: u64,
    path: PathBuf,
    first: Option<u64>,
    last: Option<u64>,
    valid_end: u64,
    checked_end: u64,
    damage: Option<Damage>,
}

impl Segment {
    fn scan(seq: u64, path: PathBuf, min: u64, cut: u64, buf: &mut Vec<u8>) -> io::Result<Self> {
        let mut file = File::open(&path)?;
        let len = file.metadata()?.len();
        let mut segment = Self {
            seq,
            path,
            first: None,
            last: None,
            valid_end: 0,
            checked_end: 0,
            damage: None,
        };
        match read_segment_header_stream(&mut file)? {
            SegmentHeaderDecode::Valid(n) if n == seq => {}
            SegmentHeaderDecode::Valid(_) => {
                return Err(invalid("WAL segment sequence number mismatch"));
            }
            SegmentHeaderDecode::Corrupt(err) => return Err(err),
            SegmentHeaderDecode::Damaged(reason) => {
                segment.damage = Some(Damage::Header {
                    reason,
                    empty_body: stream_is_all_zero(&mut file)?,
                });
                return Ok(segment);
            }
        }
        let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, file);
        segment.valid_end = SEGMENT_HEADER_BYTES as u64;
        segment.checked_end = segment.valid_end;
        while segment.checked_end < len {
            match read_next_frame_stream(&mut reader, segment.checked_end, len, buf)? {
                FrameScan::Record {
                    record,
                    frame_bytes,
                } => {
                    // Later checkpoints can advance the cut while retaining
                    // the segment that starts with an older recovery marker.
                    if record.kind == WalOpKind::RecoveryMarker
                        && (seq != min || segment.first.is_some() || record.lsn > cut)
                    {
                        return Err(invalid("misplaced WAL recovery marker"));
                    }
                    segment.checked_end += frame_bytes as u64;
                    if segment.damage.is_some() {
                        continue;
                    }
                    if segment
                        .last
                        .is_some_and(|prev| prev.checked_add(1) != Some(record.lsn))
                    {
                        segment.damage = Some(Damage::LsnGap);
                        continue;
                    }
                    segment.first.get_or_insert(record.lsn);
                    segment.last = Some(record.lsn);
                    segment.valid_end = segment.checked_end;
                }
                FrameScan::ZeroTail => break,
                FrameScan::InvalidTail(reason) => {
                    segment.damage.get_or_insert(Damage::TornFrame(reason));
                    break;
                }
                FrameScan::Corrupt(err) => return Err(err),
            }
        }
        Ok(segment)
    }
}

struct Prefix {
    keep: Range<usize>,
    outcome: WalRecoveryOutcome,
    truncated_from_lsn: Option<u64>,
    durable_lsn: u64,
}

impl Prefix {
    fn select(
        segments: &[Segment],
        min: u64,
        cut: u64,
        has_checkpoint: bool,
        mode: WalRecoveryMode,
    ) -> io::Result<Self> {
        let strict = mode == WalRecoveryMode::Strict;
        // An interrupted rotation can leave an unwritten spare. It cannot
        // replace the manifest's anchor or turn the active file into an
        // interior segment. Defer unlinking it until replay succeeds.
        let spare = segments.last().is_some_and(|segment| {
            matches!(
                segment.damage,
                Some(Damage::Header {
                    empty_body: true,
                    ..
                })
            ) && (segment.seq != min || (min == 0 && cut == 0))
        });
        let segments = &segments[..segments.len() - usize::from(spare)];
        let mut keep = 0..0;
        let mut last: Option<u64> = None;
        let mut next_seq = min;
        let mut damaged = false;
        let mut repaired_history = false;
        for (i, segment) in segments.iter().enumerate() {
            let final_segment = i + 1 == segments.len();
            let gap = segment.seq != next_seq
                || segment.first.is_some_and(|lsn| {
                    last.map_or(lsn > cut + 1, |prev| prev.checked_add(1) != Some(lsn))
                });
            if gap && strict {
                return Err(invalid("missing WAL segment or non-contiguous LSN"));
            }
            if damaged || gap {
                // This is the only permitted restart across damage. Do not
                // search within a segment or jump over a required mutation.
                if last.unwrap_or(0) < cut && segment.first == Some(cut + 1) {
                    repaired_history = true;
                    keep.start = i;
                } else {
                    damaged = true;
                    break;
                }
            }

            match segment.damage {
                Some(Damage::Header { reason, .. }) => {
                    if strict {
                        return Err(invalid(reason));
                    }
                    damaged = true;
                    continue;
                }
                Some(Damage::TornFrame(reason)) if strict && !final_segment => {
                    return Err(invalid(reason));
                }
                Some(Damage::LsnGap) if strict => return Err(invalid("non-contiguous WAL LSN")),
                None if segment.first.is_none() && !final_segment => {
                    if strict {
                        return Err(invalid("empty interior WAL segment"));
                    }
                    damaged = true;
                    continue;
                }
                _ => {}
            }
            keep.end = i + 1;
            last = segment.last.or(last);
            next_seq = segment
                .seq
                .checked_add(1)
                .ok_or_else(|| invalid("WAL segment sequence exhausted"))?;
            damaged = segment.damage.is_some();
        }
        damaged |= spare;
        if last.unwrap_or(0) < cut || (min > 0 && keep.is_empty()) {
            if strict {
                return Err(invalid(
                    "retained WAL ends below the manifest checkpoint cut",
                ));
            }
            damaged = true;
        }
        if last == Some(u64::MAX) {
            return Err(invalid("WAL LSN exhausted"));
        }
        let durable_lsn = last.unwrap_or(0).max(cut);
        let outcome = if damaged && has_checkpoint && durable_lsn == cut {
            keep = 0..0;
            WalRecoveryOutcome::CheckpointOnly
        } else if damaged || repaired_history {
            WalRecoveryOutcome::Repaired
        } else {
            WalRecoveryOutcome::Clean
        };
        let truncated_from_lsn = if !damaged {
            None
        } else if let Some(lsn) = last {
            Some(lsn + 1)
        } else if !has_checkpoint || cut == 0 {
            Some(1)
        } else if segments
            .first()
            .and_then(|s| s.first)
            .is_some_and(|lsn| lsn > cut + 1)
        {
            Some(cut + 1)
        } else {
            None
        };
        Ok(Self {
            keep,
            outcome,
            truncated_from_lsn,
            durable_lsn,
        })
    }
}

pub(crate) struct WalScan {
    state: WalOpenState,
    segments: Vec<Segment>,
    keep: Range<usize>,
    obsolete: Vec<PathBuf>,
    pub(crate) outcome: WalRecoveryOutcome,
    pub(crate) truncated_from_lsn: Option<u64>,
    pub(crate) durable_lsn: u64,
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

impl WalScan {
    /// Decode every checksummed mutation exactly once. The visitor may
    /// apply only retained mutations past both the cut and the CPR version.
    /// A codec error is fatal even for a frame we would otherwise discard.
    pub(crate) fn replay(
        &self,
        committed_version: Option<u32>,
        skip_up_to_lsn: u64,
        visit: &mut dyn FnMut(WalRecordRef<'_>, bool) -> io::Result<()>,
    ) -> io::Result<WalReplayOutcome> {
        let mut frame_buf = Vec::new();
        let mut replayed = 0u64;
        let mut min_next_version = None;
        for (index, seg) in self.segments.iter().enumerate() {
            if seg.checked_end <= SEGMENT_HEADER_BYTES as u64 {
                continue;
            }
            let mut file = File::open(&seg.path)?;
            if !matches!(read_segment_header_stream(&mut file)?, SegmentHeaderDecode::Valid(n) if n == seg.seq)
            {
                return Err(invalid("WAL segment header changed during replay"));
            }
            let mut expected_lsn = seg.first;
            let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, file);
            let mut offset = SEGMENT_HEADER_BYTES as u64;
            while offset < seg.checked_end {
                match read_next_frame_stream(&mut reader, offset, seg.checked_end, &mut frame_buf)?
                {
                    FrameScan::Record {
                        record,
                        frame_bytes,
                    } => {
                        if offset < seg.valid_end && Some(record.lsn) != expected_lsn {
                            return Err(invalid("WAL LSN changed during replay"));
                        }
                        expected_lsn = record.lsn.checked_add(1);
                        offset += frame_bytes as u64;
                        if record.kind == WalOpKind::RecoveryMarker {
                            continue;
                        }
                        let retained = self.keep.contains(&index) && offset <= seg.valid_end;
                        let covered = record.lsn <= skip_up_to_lsn
                            || committed_version
                                .is_some_and(|v| (record.op_version.wrapping_sub(v) as i32) <= 0);
                        if retained {
                            let next = record.op_version.wrapping_add(u32::from(covered));
                            min_next_version = max_cpr_version(min_next_version, next);
                        }
                        let replay = retained && !covered;
                        let count = record.visit_mutations(|mutation| visit(mutation, replay))?;
                        if replay {
                            replayed += count;
                        }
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

    /// Install a new segment under the existing manifest's minimum number.
    /// Atomic replacement makes a retry safe even if publication of a newly
    /// adopted checkpoint fails. No second segment can contain a stray marker.
    fn replace_with_marker(
        &mut self,
        checkpoint: WalCheckpointRef,
        existing: Option<PathBuf>,
    ) -> io::Result<()> {
        let seq = self.state.manifest.min_kept_segment;
        let path = existing.unwrap_or_else(|| self.state.dir.join(segment_file_name(seq)));
        let cut = checkpoint.cut_lsn;
        let mut bytes = encode_segment_header(seq).to_vec();
        append_record_frame(
            &mut bytes,
            cut,
            checkpoint.committed_version,
            WalOpKind::RecoveryMarker,
            &mut |_| {},
            &mut |_| {},
        );
        write_durable(&path, &bytes)?;
        self.segments.push(Segment {
            seq,
            path,
            first: Some(cut),
            last: Some(cut),
            valid_end: bytes.len() as u64,
            checked_end: bytes.len() as u64,
            damage: None,
        });
        Ok(())
    }

    /// Called after checkpoint restoration, replay and CPR version advancement.
    /// Discard the suffix before erasing the evidence of the break. Publish
    /// a replacement anchor before unlinking checkpoint-covered history.
    pub(crate) fn finish(mut self, selected: Option<WalCheckpointRef>) -> io::Result<WalEngine> {
        let needs_marker =
            self.outcome == WalRecoveryOutcome::CheckpointOnly && self.durable_lsn != 0;
        let mut marker_path = None;
        let mut unlinked = false;
        for segment in self.segments.drain(self.keep.end..).rev() {
            if needs_marker && segment.seq == self.state.manifest.min_kept_segment {
                marker_path = Some(segment.path);
                continue;
            }
            fs::remove_file(segment.path)?;
            unlinked = true;
        }
        if unlinked {
            sync_dir(&self.state.dir)?;
        }
        self.obsolete
            .extend(self.segments.drain(..self.keep.start).map(|s| s.path));
        if needs_marker {
            self.replace_with_marker(
                selected.ok_or_else(|| invalid("missing WAL recovery checkpoint"))?,
                marker_path,
            )?;
        }
        let WalOpenState {
            dir,
            config,
            manifest,
        } = self.state;
        let mut writer = WriterIo {
            dir,
            segment_bytes: config.segment_bytes,
            pre_allocate: config.pre_allocate,
            active: None,
            next_segment_seq: 0,
            segment_first_lsns: BTreeMap::new(),
            manifest,
        };
        writer.manifest.min_kept_segment = self.segments.first().map_or(0, |s| s.seq);
        for segment in &self.segments {
            if let Some(lsn) = segment.first {
                writer.segment_first_lsns.insert(segment.seq, lsn);
            }
        }
        if let Some(last) = self.segments.last() {
            let file = OpenOptions::new().read(true).write(true).open(&last.path)?;
            if last.damage.is_some() {
                file.set_len(last.valid_end)?;
            }
            let extend = (needs_marker || last.damage.is_some())
                && config.pre_allocate
                && config.segment_bytes > last.valid_end;
            if extend {
                file.set_len(config.segment_bytes)?;
            }
            if extend || last.damage.is_some() {
                file.sync_all()?;
            }
            writer.active = Some(ActiveSegment {
                seq: last.seq,
                allocated_len: file.metadata()?.len(),
                file,
                write_offset: last.valid_end,
            });
            writer.next_segment_seq = last.seq + 1;
        }

        if let Some(checkpoint) = selected
            && (selected != manifest.checkpoint || writer.manifest != manifest)
        {
            writer.commit_checkpoint_inner(checkpoint)?;
        }
        if !self.obsolete.is_empty() {
            for path in self.obsolete {
                fs::remove_file(path)?;
            }
            sync_dir(&writer.dir)?;
        }
        Ok(WalEngine::from_recovery(writer, self.durable_lsn))
    }
}
