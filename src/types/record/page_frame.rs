//! Canonical single-source-of-truth page-frame decoder shared by log scanners,
//! compaction boundary verification, recovery replay/restore, and fuzz harnesses.

use super::{Layout, Record, RecordInfo};
use crate::types::kv::{Key, Value};

/// Outcome of decoding one aligned entry (published record, unwind skip, or page end)
/// from an initialized hybrid-log page buffer.
pub(crate) enum RawFrameStep<K, V> {
    /// A complete record spanning `offset..offset + size`.
    Record {
        offset: usize,
        size: usize,
        info: RecordInfo,
        record: Record<K, V>,
    },
    /// An unwind-inserted skip entry spanning `offset..offset + size`.
    Skip { offset: usize, size: usize },
    /// End of valid records on the page (`null_sentinel` is `true` if terminated
    /// by an 8-byte `0` header word, or `false` when `offset` reached `valid_bytes`
    /// or `< 8` zero trailing bytes).
    EndOfPage {
        null_sentinel: bool,
        trailing_sub_word: usize,
    },
    /// Structural corruption: non-zero bytes after a null sentinel or in a `< 8`
    /// byte tail, misaligned/out-of-bounds skip or record size, or truncated payload.
    Corruption,
}

/// Decodes and validates the next entry starting at `*offset` inside an aligned
/// page buffer of `valid_bytes` initialized bytes, advancing `*offset` past the
/// decoded entry on `Record` or `Skip`.
///
/// # Safety
/// `base_ptr` must be aligned to `Layout::<K, V>::RECORD_ALIGN` with valid
/// provenance over `0..valid_bytes` initialized bytes, and `*offset` must be a
/// multiple of `Layout::<K, V>::RECORD_ALIGN` with `*offset <= valid_bytes`.
#[inline]
pub(crate) unsafe fn decode_raw_frame<K: Key, V: Value>(
    base_ptr: *mut u8,
    valid_bytes: usize,
    offset: &mut usize,
) -> RawFrameStep<K, V> {
    let min_size = Layout::<K, V>::min_io_size();
    let align = Layout::<K, V>::RECORD_ALIGN;
    let cur = *offset;
    debug_assert!(cur <= valid_bytes && cur.is_multiple_of(align));

    if cur + 8 > valid_bytes {
        let trailing = valid_bytes - cur;
        if trailing > 0 {
            // SAFETY: `cur..valid_bytes` lies within initialized page bytes.
            let tail = unsafe { std::slice::from_raw_parts(base_ptr.add(cur), trailing) };
            if tail.iter().any(|&b| b != 0) {
                return RawFrameStep::Corruption;
            }
        }
        return RawFrameStep::EndOfPage {
            null_sentinel: false,
            trailing_sub_word: trailing,
        };
    }

    // SAFETY: `cur` is aligned to `RECORD_ALIGN` and `cur + 8 <= valid_bytes`.
    let record = unsafe { Record::<K, V>::from_ptr(base_ptr.add(cur)) };
    let info = record.info();
    if info.is_null() {
        // SAFETY: `(cur + 8)..valid_bytes` lies within initialized page bytes.
        let tail =
            unsafe { std::slice::from_raw_parts(base_ptr.add(cur + 8), valid_bytes - cur - 8) };
        if tail.iter().any(|&b| b != 0) {
            return RawFrameStep::Corruption;
        }
        return RawFrameStep::EndOfPage {
            null_sentinel: true,
            trailing_sub_word: 0,
        };
    }

    let remaining = valid_bytes - cur;
    if info.is_skip() {
        let skip = info.skip_size();
        if skip < align || !skip.is_multiple_of(align) || skip > remaining {
            return RawFrameStep::Corruption;
        }
        *offset = cur + skip;
        return RawFrameStep::Skip {
            offset: cur,
            size: skip,
        };
    }

    if remaining < min_size {
        return RawFrameStep::Corruption;
    }
    // SAFETY: `remaining` initialized bytes exist at the aligned record pointer.
    let required = match unsafe { record.required_bytes::<false>(remaining, remaining) } {
        Ok(required) => required,
        Err(()) => return RawFrameStep::Corruption,
    };
    if required > remaining {
        return RawFrameStep::Corruption;
    }
    // SAFETY: key and value headers were validated by `required_bytes`.
    let size = unsafe { record.size() } as usize;
    if size < align || !size.is_multiple_of(align) || size > remaining {
        return RawFrameStep::Corruption;
    }
    *offset = cur + size;
    RawFrameStep::Record {
        offset: cur,
        size,
        info,
        record,
    }
}
