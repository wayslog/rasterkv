//! Binary framing for WAL segment headers and CRC32C-checked mutation records.

use crate::codec::wire::invalid;
use crate::common::checksum::{Crc32c, checksum_word, crc32c};
use std::io::{self, Read};

pub(crate) const SEGMENT_HEADER_BYTES: usize = 32;
pub(crate) const RECORD_HEADER_BYTES: usize = 24;
pub(crate) const RECORD_TRAILER_BYTES: usize = 8;
pub(crate) const MIN_RECORD_FRAME_BYTES: usize = RECORD_HEADER_BYTES + RECORD_TRAILER_BYTES;

const SEGMENT_MAGIC: [u8; 8] = *b"RASTWSEG";
const SEGMENT_FORMAT: u32 = 1;
const FRAME_TAG: u32 = 0x0052_574C; // "RWL"

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalOpKind {
    Upsert,
    Delete { force_tombstone: bool },
    Batch,
    RecoveryMarker,
}

impl WalOpKind {
    #[inline]
    fn to_code(self) -> u8 {
        match self {
            Self::Upsert => 1,
            Self::Delete {
                force_tombstone: false,
            } => 2,
            Self::Delete {
                force_tombstone: true,
            } => 3,
            Self::Batch => 4,
            Self::RecoveryMarker => 5,
        }
    }

    #[inline]
    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Upsert),
            2 => Some(Self::Delete {
                force_tombstone: false,
            }),
            3 => Some(Self::Delete {
                force_tombstone: true,
            }),
            4 => Some(Self::Batch),
            5 => Some(Self::RecoveryMarker),
            _ => None,
        }
    }
}

pub(crate) struct WalRecordRef<'a> {
    pub(crate) lsn: u64,
    pub(crate) op_version: u32,
    pub(crate) kind: WalOpKind,
    pub(crate) key: &'a [u8],
    pub(crate) value: &'a [u8],
}

/// The complete envelope, including its header and checksum, fits in u32.
pub(crate) const MAX_BATCH_BODY: u64 = u32::MAX as u64 - MIN_RECORD_FRAME_BYTES as u64;
const SUB_HEADER: usize = 9;

/// A validated, fully encoded batch body. Key and value bytes remain opaque
/// to the WAL. The engine assigns one LSN to the whole body at enqueue time.
#[derive(Default)]
pub(crate) struct WalBatch {
    bytes: Vec<u8>,
    count: u32,
}

impl WalBatch {
    pub(crate) fn push(
        &mut self,
        kind: WalOpKind,
        key: impl FnOnce(&mut Vec<u8>),
        value: impl FnOnce(&mut Vec<u8>),
    ) -> Result<(), u64> {
        debug_assert!(matches!(kind, WalOpKind::Upsert | WalOpKind::Delete { .. }));
        if self.count == 0 {
            self.bytes.extend_from_slice(&0u32.to_le_bytes());
        }
        let start = self.bytes.len();
        self.bytes.resize(start + SUB_HEADER, 0);
        key(&mut self.bytes);
        let split = self.bytes.len();
        if kind == WalOpKind::Upsert {
            value(&mut self.bytes);
        }
        let size = self.bytes.len();
        if size as u64 > MAX_BATCH_BODY {
            return Err(size as u64);
        }
        self.count += 1;
        self.bytes[..4].copy_from_slice(&self.count.to_le_bytes());
        self.bytes[start] = kind.to_code();
        self.bytes[start + 1..start + 5]
            .copy_from_slice(&((split - start - SUB_HEADER) as u32).to_le_bytes());
        self.bytes[start + 5..start + SUB_HEADER]
            .copy_from_slice(&((size - split) as u32).to_le_bytes());
        Ok(())
    }

    pub(crate) fn body(&self) -> &[u8] {
        &self.bytes
    }
}

/// Walk an already checksummed body without allocating a list of borrowed
/// records. Validation runs to completion before any recovery callback.
fn walk_batch(
    record: &WalRecordRef<'_>,
    mut visit: impl FnMut(WalRecordRef<'_>) -> io::Result<()>,
) -> io::Result<u64> {
    if !record.key.is_empty() || record.value.len() as u64 > MAX_BATCH_BODY {
        return Err(invalid("invalid WAL batch envelope"));
    }
    let (count, mut body) = record
        .value
        .split_first_chunk::<4>()
        .ok_or_else(|| invalid("missing WAL batch count"))?;
    let count = u32::from_le_bytes(*count);
    if count == 0 {
        return Err(invalid("empty WAL batch"));
    }
    for _ in 0..count {
        let (header, rest) = body
            .split_first_chunk::<SUB_HEADER>()
            .ok_or_else(|| invalid("truncated WAL batch sub-record header"))?;
        let kind = WalOpKind::from_code(header[0])
            .filter(|k| matches!(k, WalOpKind::Upsert | WalOpKind::Delete { .. }))
            .ok_or_else(|| invalid("invalid WAL batch operation"))?;
        let key_bytes = u32::from_le_bytes(header[1..5].try_into().unwrap()) as usize;
        let value_bytes = u32::from_le_bytes(header[5..].try_into().unwrap()) as usize;
        if kind != WalOpKind::Upsert && value_bytes != 0 {
            return Err(invalid("non-empty WAL batch delete value"));
        }
        let (key, rest) = rest
            .split_at_checked(key_bytes)
            .ok_or_else(|| invalid("truncated WAL batch key"))?;
        let (value, rest) = rest
            .split_at_checked(value_bytes)
            .ok_or_else(|| invalid("truncated WAL batch value"))?;
        body = rest;
        visit(WalRecordRef {
            lsn: record.lsn,
            op_version: record.op_version,
            kind,
            key,
            value,
        })?;
    }
    if !body.is_empty() {
        return Err(invalid("trailing bytes in WAL batch"));
    }
    Ok(u64::from(count))
}

impl WalRecordRef<'_> {
    pub(super) fn visit_mutations(
        self,
        mut visit: impl FnMut(WalRecordRef<'_>) -> io::Result<()>,
    ) -> io::Result<u64> {
        if self.kind == WalOpKind::Batch {
            walk_batch(&self, visit)
        } else {
            visit(self)?;
            Ok(1)
        }
    }
}

pub(crate) struct ParsedFrameHeader {
    pub(crate) lsn: u64,
    pub(crate) op_version: u32,
    pub(crate) kind: WalOpKind,
    pub(crate) key_len: usize,
    pub(crate) payload_end: usize,
    pub(crate) frame_bytes: usize,
}

pub(crate) fn decode_frame_header(
    bytes: &[u8; RECORD_HEADER_BYTES],
) -> Result<ParsedFrameHeader, &'static str> {
    let tag_and_op = u32::from_le_bytes(bytes[0..4].try_into().expect("4B"));
    if (tag_and_op & 0x00FF_FFFF) != FRAME_TAG {
        return Err("unexpected WAL record frame magic");
    }
    let Some(kind) = WalOpKind::from_code((tag_and_op >> 24) as u8) else {
        return Err("unknown WAL operation code");
    };
    let op_version = u32::from_le_bytes(bytes[4..8].try_into().expect("4B"));
    let lsn = u64::from_le_bytes(bytes[8..16].try_into().expect("8B"));
    if lsn == 0 {
        return Err("zero LSN in WAL record");
    }
    let key_len = u32::from_le_bytes(bytes[16..20].try_into().expect("4B")) as usize;
    let val_len = u32::from_le_bytes(bytes[20..24].try_into().expect("4B")) as usize;
    if matches!(kind, WalOpKind::Delete { .. }) && val_len != 0 {
        return Err("non-empty value payload in WAL delete record");
    }
    if kind == WalOpKind::RecoveryMarker && (key_len != 0 || val_len != 0) {
        return Err("non-empty WAL recovery marker");
    }
    let Some(payload_end) = RECORD_HEADER_BYTES
        .checked_add(key_len)
        .and_then(|n| n.checked_add(val_len))
    else {
        return Err("WAL record length overflow");
    };
    let Some(frame_bytes) = payload_end.checked_add(RECORD_TRAILER_BYTES) else {
        return Err("WAL frame total length overflow");
    };
    Ok(ParsedFrameHeader {
        lsn,
        op_version,
        kind,
        key_len,
        payload_end,
        frame_bytes,
    })
}

pub(crate) fn encode_segment_header(segment_seq: u64) -> [u8; SEGMENT_HEADER_BYTES] {
    let mut buf = [0u8; SEGMENT_HEADER_BYTES];
    buf[0..8].copy_from_slice(&SEGMENT_MAGIC);
    buf[8..12].copy_from_slice(&SEGMENT_FORMAT.to_le_bytes());
    buf[12..16].copy_from_slice(&0u32.to_le_bytes());
    buf[16..24].copy_from_slice(&segment_seq.to_le_bytes());
    let crc = checksum_word(crc32c(&buf[0..24]));
    buf[24..32].copy_from_slice(&crc.to_le_bytes());
    buf
}

pub(crate) enum SegmentHeaderDecode {
    Valid(u64),
    Damaged(&'static str),
    Corrupt(io::Error),
}

pub(crate) fn decode_segment_header(bytes: &[u8]) -> SegmentHeaderDecode {
    let probe = &bytes[..bytes.len().min(SEGMENT_HEADER_BYTES)];
    if probe.is_empty() || probe.iter().all(|&b| b == 0) {
        return SegmentHeaderDecode::Damaged("unwritten WAL segment header");
    }
    if bytes.len() < SEGMENT_HEADER_BYTES {
        return SegmentHeaderDecode::Damaged("truncated WAL segment header");
    }
    let header = &bytes[..SEGMENT_HEADER_BYTES];
    let stored = u64::from_le_bytes(header[24..32].try_into().expect("8B"));
    let expected = checksum_word(crc32c(&header[0..24]));
    if stored != expected {
        return SegmentHeaderDecode::Damaged("WAL segment header checksum mismatch");
    }
    if header[0..8] != SEGMENT_MAGIC {
        return SegmentHeaderDecode::Corrupt(invalid("unexpected WAL segment magic"));
    }
    let format = u32::from_le_bytes(header[8..12].try_into().expect("4B"));
    let reserved = u32::from_le_bytes(header[12..16].try_into().expect("4B"));
    if format != SEGMENT_FORMAT || reserved != 0 {
        return SegmentHeaderDecode::Corrupt(invalid("unsupported WAL segment format or flags"));
    }
    let seq = u64::from_le_bytes(header[16..24].try_into().expect("8B"));
    SegmentHeaderDecode::Valid(seq)
}

/// Appends one complete WAL record frame directly into `buf` without intermediate
/// key/value heap allocations.
#[inline]
pub(crate) fn append_record_frame(
    buf: &mut Vec<u8>,
    lsn: u64,
    op_version: u32,
    kind: WalOpKind,
    encode_key: &mut dyn FnMut(&mut Vec<u8>),
    encode_val: &mut dyn FnMut(&mut Vec<u8>),
) {
    let start = buf.len();
    buf.resize(start + RECORD_HEADER_BYTES, 0);
    let key_start = buf.len();
    encode_key(buf);
    let key_len = u32::try_from(buf.len() - key_start).expect("WAL key exceeds u32::MAX");
    let val_start = buf.len();
    encode_val(buf);
    let val_len = u32::try_from(buf.len() - val_start).expect("WAL value exceeds u32::MAX");

    let tag_and_op = FRAME_TAG | ((kind.to_code() as u32) << 24);
    buf[start..start + 4].copy_from_slice(&tag_and_op.to_le_bytes());
    buf[start + 4..start + 8].copy_from_slice(&op_version.to_le_bytes());
    buf[start + 8..start + 16].copy_from_slice(&lsn.to_le_bytes());
    buf[start + 16..start + 20].copy_from_slice(&key_len.to_le_bytes());
    buf[start + 20..start + 24].copy_from_slice(&val_len.to_le_bytes());

    let crc = checksum_word(crc32c(&buf[start..]));
    buf.extend_from_slice(&crc.to_le_bytes());
}

pub(crate) enum FrameScan<'a> {
    Record {
        record: WalRecordRef<'a>,
        frame_bytes: usize,
    },
    /// Clean zero-filled remainder of a pre-allocated segment (or exact EOF).
    ZeroTail,
    /// Incomplete or checksum-mismatched frame. The recovery mode and
    /// position in the WAL determine whether the suffix may be discarded.
    InvalidTail(&'static str),
    /// A valid checksum with an invalid body cannot be a torn suffix.
    Corrupt(io::Error),
}

/// Even an unknown opcode might have been written deliberately by a newer
/// writer. Check the CRC before treating an invalid header as a torn frame.
/// Never allocate a buffer based on the lengths in an invalid header.
pub(super) fn check_invalid_header(
    header: &[u8; RECORD_HEADER_BYTES],
    reader: &mut dyn Read,
    reason: &'static str,
) -> io::Result<FrameScan<'static>> {
    let key_len = u32::from_le_bytes(header[16..20].try_into().unwrap());
    let val_len = u32::from_le_bytes(header[20..24].try_into().unwrap());
    let mut remaining = u64::from(key_len) + u64::from(val_len);
    let mut crc = Crc32c::new();
    crc.update(header);
    let mut scratch = [0; 8192];
    while remaining > 0 {
        let len = remaining.min(scratch.len() as u64) as usize;
        match reader.read(&mut scratch[..len]) {
            Ok(0) => return Ok(FrameScan::InvalidTail(reason)),
            Ok(n) => {
                crc.update(&scratch[..n]);
                remaining -= n as u64;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    let mut trailer = [0; RECORD_TRAILER_BYTES];
    match reader.read_exact(&mut trailer) {
        Ok(()) if u64::from_le_bytes(trailer) == checksum_word(crc.finalize()) => {
            Ok(FrameScan::Corrupt(invalid(reason)))
        }
        Ok(()) => Ok(FrameScan::InvalidTail(reason)),
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => {
            Ok(FrameScan::InvalidTail(reason))
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn decode_next_frame(bytes: &[u8]) -> FrameScan<'_> {
    if bytes.iter().all(|&b| b == 0) {
        return FrameScan::ZeroTail;
    }
    if bytes.len() < MIN_RECORD_FRAME_BYTES {
        return FrameScan::InvalidTail("truncated WAL record header");
    }
    let header: &[u8; RECORD_HEADER_BYTES] = bytes[..RECORD_HEADER_BYTES].try_into().expect("24B");
    let parsed = match decode_frame_header(header) {
        Ok(parsed) => parsed,
        Err(reason) => {
            return check_invalid_header(header, &mut &bytes[RECORD_HEADER_BYTES..], reason)
                .expect("slice reads cannot fail");
        }
    };
    if bytes.len() < parsed.frame_bytes {
        return FrameScan::InvalidTail("truncated WAL record payload or trailer");
    }
    let stored_crc = u64::from_le_bytes(
        bytes[parsed.payload_end..parsed.frame_bytes]
            .try_into()
            .expect("8B"),
    );
    let expected_crc = checksum_word(crc32c(&bytes[..parsed.payload_end]));
    if stored_crc != expected_crc {
        return FrameScan::InvalidTail("WAL record CRC32C mismatch");
    }
    let key = &bytes[RECORD_HEADER_BYTES..RECORD_HEADER_BYTES + parsed.key_len];
    let value = &bytes[RECORD_HEADER_BYTES + parsed.key_len..parsed.payload_end];
    let record = WalRecordRef {
        lsn: parsed.lsn,
        op_version: parsed.op_version,
        kind: parsed.kind,
        key,
        value,
    };
    if record.kind == WalOpKind::Batch
        && let Err(err) = walk_batch(&record, |_| Ok(()))
    {
        return FrameScan::Corrupt(err);
    }
    FrameScan::Record {
        record,
        frame_bytes: parsed.frame_bytes,
    }
}
