//! Binary framing for WAL segment headers and CRC32C-checked mutation records.

use crate::codec::wire::invalid;
use crate::common::checksum::{checksum_word, crc32c};
use std::io;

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
    UnwrittenZero,
    Corrupt(io::Error),
}

pub(crate) fn decode_segment_header(bytes: &[u8]) -> SegmentHeaderDecode {
    let probe = &bytes[..bytes.len().min(SEGMENT_HEADER_BYTES)];
    if probe.is_empty() || probe.iter().all(|&b| b == 0) {
        return SegmentHeaderDecode::UnwrittenZero;
    }
    if bytes.len() < SEGMENT_HEADER_BYTES {
        return SegmentHeaderDecode::Corrupt(invalid("truncated WAL segment header"));
    }
    let header = &bytes[..SEGMENT_HEADER_BYTES];
    let stored = u64::from_le_bytes(header[24..32].try_into().expect("8B"));
    let expected = checksum_word(crc32c(&header[0..24]));
    if stored != expected {
        return SegmentHeaderDecode::Corrupt(invalid("WAL segment header checksum mismatch"));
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
    /// Incomplete or checksum-mismatched frame (valid as an un-synced torn tail
    /// on the final active segment; fatal corruption in an earlier closed segment).
    InvalidTail(&'static str),
}

pub(crate) fn decode_next_frame(bytes: &[u8]) -> FrameScan<'_> {
    if bytes.is_empty() {
        return FrameScan::ZeroTail;
    }
    if bytes.len() < 4 {
        return if bytes.iter().all(|&b| b == 0) {
            FrameScan::ZeroTail
        } else {
            FrameScan::InvalidTail("truncated WAL frame tag")
        };
    }
    let tag_and_op = u32::from_le_bytes(bytes[0..4].try_into().expect("4B"));
    if tag_and_op == 0 {
        return if bytes.iter().all(|&b| b == 0) {
            FrameScan::ZeroTail
        } else {
            FrameScan::InvalidTail("non-zero bytes after zero WAL frame header")
        };
    }
    if bytes.len() < MIN_RECORD_FRAME_BYTES {
        return FrameScan::InvalidTail("truncated WAL record header");
    }
    let header: &[u8; RECORD_HEADER_BYTES] = bytes[..RECORD_HEADER_BYTES].try_into().expect("24B");
    let parsed = match decode_frame_header(header) {
        Ok(parsed) => parsed,
        Err(reason) => return FrameScan::InvalidTail(reason),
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
    FrameScan::Record {
        record: WalRecordRef {
            lsn: parsed.lsn,
            op_version: parsed.op_version,
            kind: parsed.kind,
            key,
            value,
        },
        frame_bytes: parsed.frame_bytes,
    }
}
