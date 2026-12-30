//! Variable-length inline `SpanByteKey` and append-only `SpanByte` value layout.

use crate::types::kv::{Key, Value, ValueSlot, faster_hash};
use crate::types::wal_codec::{InternalWalKeyOps, InternalWalValOps, InternalWalVtable, WalCodec};
use std::fmt;

#[inline]
pub(super) fn checked_inline_size(header: usize, payload: usize, label: &str) -> u32 {
    let total = header
        .checked_add(payload)
        .unwrap_or_else(|| panic!("{label} exceeds usize::MAX"));
    u32::try_from(total).unwrap_or_else(|_| panic!("{label} exceeds u32::MAX"))
}

/// Writes `bytes` into an aligned, unpublished `SpanByteKey` record allocation.
///
/// # Safety
/// `dst` must be aligned for `SpanByteKey` and writable for `4 + bytes.len()`
/// non-overlapping bytes.
#[inline]
pub(in crate::types) unsafe fn write_span_key(bytes: &[u8], dst: *mut SpanByteKey) {
    let len = u32::try_from(bytes.len()).expect("SpanByteKey payload exceeds u32::MAX");
    // SAFETY: caller guarantees `dst` is aligned for `SpanByteKey` and writable
    // for `4 + bytes.len()` bytes with no overlap.
    unsafe {
        dst.write(SpanByteKey { len });
        if !bytes.is_empty() {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                dst.cast::<u8>().add(SpanByteKey::HEADER_SIZE),
                bytes.len(),
            );
        }
    }
}

/// Inline variable-length byte key (`4`-byte length header followed by inline bytes).
///
/// The payload bytes live immediately after this header inside the log record.
/// Inspect scanned keys safely with `ScannedRecord::key_bytes` or read from
/// a complete record pointer with [`SpanByteKey::as_bytes_ptr`].
#[repr(C)]
pub struct SpanByteKey {
    pub(super) len: u32,
}

const _: () = {
    assert!(size_of::<SpanByteKey>() == 4);
    assert!(align_of::<SpanByteKey>() == 4);
};

impl SpanByteKey {
    /// Fixed header size in bytes (`4`).
    pub const HEADER_SIZE: usize = size_of::<Self>();

    pub(crate) const EMPTY: Self = Self { len: 0 };

    /// Number of inline payload bytes.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether the key has zero payload bytes.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads the inline key bytes from a complete, record-aligned pointer
    /// without truncating provenance to `size_of::<Self>()`.
    ///
    /// # Safety
    /// `this` must be aligned for `SpanByteKey` and point to a complete, live,
    /// initialized `SpanByteKey` allocation of `4 + (*this).len` bytes for `'a`.
    #[inline(always)]
    pub unsafe fn as_bytes_ptr<'a>(this: *const Self) -> &'a [u8] {
        // SAFETY: caller guarantees an aligned, complete key allocation.
        unsafe {
            let len = (*this).len as usize;
            std::slice::from_raw_parts(this.cast::<u8>().add(Self::HEADER_SIZE), len)
        }
    }
}

impl fmt::Debug for SpanByteKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpanByteKey")
            .field("len", &self.len)
            .finish()
    }
}

impl PartialEq for SpanByteKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // Safe code cannot construct a standalone `SpanByteKey` with `len > 0`;
        // comparing via `&self` must never read beyond `size_of::<Self>()` under
        // Stacked/Tree Borrows. The engine compares stored keys via `Key::eq_ptr`.
        (self.len == 0 && other.len == 0) || std::ptr::eq(self, other)
    }
}

impl Eq for SpanByteKey {}

// SAFETY: `SpanByteKey`'s fixed 4-byte `u32` header accepts every bit pattern,
// owns no heap resources, and supports bytewise relocation. `size` / `size_ptr`
// inspect only the header and use saturating addition so corrupt headers never
// panic before `Record::required_bytes` rejects them. `hash_ptr` / `eq_ptr`
// preserve full-record provenance across the inline payload.
unsafe impl Key for SpanByteKey {
    #[inline(always)]
    fn size(&self) -> u32 {
        (Self::HEADER_SIZE as u32).saturating_add(self.len)
    }

    #[inline(always)]
    fn hash(&self) -> u64 {
        faster_hash(&[])
    }

    #[inline(always)]
    unsafe fn size_ptr(this: *const Self) -> u32 {
        // SAFETY: caller guarantees an aligned, live fixed header.
        (Self::HEADER_SIZE as u32).saturating_add(unsafe { (*this).len })
    }

    #[inline(always)]
    unsafe fn hash_ptr(this: *const Self) -> u64 {
        // SAFETY: caller guarantees a complete, aligned, initialized key.
        faster_hash(unsafe { Self::as_bytes_ptr(this) })
    }

    #[inline(always)]
    unsafe fn eq_ptr(lhs: *const Self, rhs: *const Self) -> bool {
        // SAFETY: caller guarantees complete, aligned, initialized keys.
        unsafe { Self::as_bytes_ptr(lhs) == Self::as_bytes_ptr(rhs) }
    }
}

/// Immutable append-on-update inline byte value (`4`-byte length header followed
/// by inline bytes).
///
/// Updates and RMWs always append a new record to the hybrid log tail, avoiding
/// per-record synchronization overhead. Use [`super::AtomicSpanByte`] if you need
/// concurrent in-place updates within pre-allocated capacity.
#[repr(C)]
pub struct SpanByte {
    len: u32,
}

const _: () = {
    assert!(size_of::<SpanByte>() == 4);
    assert!(align_of::<SpanByte>() == 4);
};

impl SpanByte {
    /// Fixed header size in bytes (`4`).
    pub const HEADER_SIZE: usize = size_of::<Self>();

    /// Number of inline payload bytes.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether the value has zero payload bytes.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads the inline value bytes from a complete, record-aligned pointer
    /// without truncating provenance to `size_of::<Self>()`.
    ///
    /// # Safety
    /// `this` must be aligned for `SpanByte` and point to a complete, live,
    /// initialized `SpanByte` allocation of `4 + (*this).len` bytes for `'a`.
    #[inline(always)]
    pub unsafe fn as_bytes_ptr<'a>(this: *const Self) -> &'a [u8] {
        // SAFETY: caller guarantees an aligned, complete value allocation.
        unsafe {
            let len = (*this).len as usize;
            std::slice::from_raw_parts(this.cast::<u8>().add(Self::HEADER_SIZE), len)
        }
    }

    pub(in crate::types) fn write_into(bytes: &[u8], mut slot: ValueSlot<'_, Self>) {
        let required = checked_inline_size(Self::HEADER_SIZE, bytes.len(), "SpanByte value size");
        assert_eq!(
            slot.len(),
            required,
            "SpanByte slot length mismatch: expected {required}, got {}",
            slot.len()
        );
        let dst = slot.as_mut_ptr();
        // SAFETY: `slot` exclusively owns `required` aligned writable bytes.
        unsafe {
            dst.write(Self {
                len: bytes.len() as u32,
            });
            if !bytes.is_empty() {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    dst.cast::<u8>().add(Self::HEADER_SIZE),
                    bytes.len(),
                );
            }
        }
    }
}

impl fmt::Debug for SpanByte {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpanByte").field("len", &self.len).finish()
    }
}

// SAFETY: `SpanByte`'s fixed 4-byte `u32` header accepts every bit pattern,
// owns no resources, and preserves its allocation size for the record's
// lifetime. `initialize_empty` initializes the header and every payload byte.
unsafe impl Value for SpanByte {
    #[inline(always)]
    fn size(&self) -> u32 {
        (Self::HEADER_SIZE as u32).saturating_add(self.len)
    }

    #[inline(always)]
    unsafe fn size_ptr(this: *const Self) -> u32 {
        // SAFETY: caller guarantees an aligned, live fixed header.
        (Self::HEADER_SIZE as u32).saturating_add(unsafe { (*this).len })
    }

    fn initialize_empty(mut slot: ValueSlot<'_, Self>) {
        let payload = (slot.len() as usize)
            .checked_sub(Self::HEADER_SIZE)
            .expect("SpanByte slot smaller than fixed header");
        let dst = slot.as_mut_ptr();
        // SAFETY: `slot` exclusively owns `slot.len()` aligned writable bytes.
        unsafe {
            dst.write(Self {
                len: payload as u32,
            });
            if payload > 0 {
                std::ptr::write_bytes(dst.cast::<u8>().add(Self::HEADER_SIZE), 0, payload);
            }
        }
    }
}

impl SpanByteKey {
    #[inline]
    unsafe fn encode_wal_raw(this: *const Self, out: &mut Vec<u8>) {
        // SAFETY: caller supplies a complete, aligned `SpanByteKey` allocation.
        out.extend_from_slice(unsafe { Self::as_bytes_ptr(this) });
    }

    #[inline]
    fn wal_header(_bytes: &[u8]) -> Option<Self> {
        Some(Self::EMPTY)
    }

    #[inline]
    fn wal_size(bytes: &[u8]) -> Option<u32> {
        Self::HEADER_SIZE
            .checked_add(bytes.len())
            .and_then(|n| u32::try_from(n).ok())
    }

    #[inline]
    fn wal_hash(bytes: &[u8]) -> Option<u64> {
        Some(faster_hash(bytes))
    }

    #[inline]
    unsafe fn wal_eq_ptr(bytes: &[u8], stored: *const Self) -> bool {
        // SAFETY: caller supplies a complete, aligned `SpanByteKey` allocation.
        unsafe { Self::as_bytes_ptr(stored) == bytes }
    }

    #[inline]
    unsafe fn wal_write_ptr(bytes: &[u8], dst: *mut Self) {
        // SAFETY: caller supplies an aligned, writable `4 + bytes.len()` allocation.
        unsafe { write_span_key(bytes, dst) };
    }
}

impl WalCodec for SpanByteKey {
    #[inline]
    fn encode_wal(&self, _out: &mut Vec<u8>) {
        // Standalone `SpanByteKey` values in safe Rust always have `len == 0`
        // (reading trailing bytes via `&self` would violate `size_of::<Self>()`
        // provenance under Stacked/Tree Borrows; inline records use `__internal_vtable`).
        assert_eq!(
            self.len, 0,
            "non-empty inline SpanByteKey must be encoded via record pointer"
        );
    }

    #[inline]
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        bytes.is_empty().then_some(Self::EMPTY)
    }

    #[inline]
    fn __internal_vtable() -> Option<InternalWalVtable<Self>> {
        Some(InternalWalVtable {
            encode_ptr: Self::encode_wal_raw,
            key_ops: Some(InternalWalKeyOps {
                header_instance: Self::wal_header,
                inline_size: Self::wal_size,
                key_hash: Self::wal_hash,
                key_equals_ptr: Self::wal_eq_ptr,
                write_key: Self::wal_write_ptr,
            }),
            val_ops: None,
        })
    }
}

impl SpanByte {
    #[inline]
    unsafe fn encode_wal_raw(this: *const Self, out: &mut Vec<u8>) {
        // SAFETY: caller supplies a complete, aligned `SpanByte` allocation.
        out.extend_from_slice(unsafe { Self::as_bytes_ptr(this) });
    }

    #[inline]
    fn wal_size(bytes: &[u8]) -> Option<u32> {
        Self::HEADER_SIZE
            .checked_add(bytes.len())
            .and_then(|n| u32::try_from(n).ok())
    }
}

impl WalCodec for SpanByte {
    #[inline]
    fn encode_wal(&self, _out: &mut Vec<u8>) {
        assert_eq!(
            self.len, 0,
            "non-empty inline SpanByte must be encoded via record pointer"
        );
    }

    #[inline]
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        bytes.is_empty().then_some(Self { len: 0 })
    }

    #[inline]
    fn __internal_vtable() -> Option<InternalWalVtable<Self>> {
        Some(InternalWalVtable {
            encode_ptr: Self::encode_wal_raw,
            key_ops: None,
            val_ops: Some(InternalWalValOps {
                inline_size: Self::wal_size,
                write_value: Self::write_into,
            }),
        })
    }
}

#[test]
fn inline_headers_keep_empty_and_overflowing_payload_sizes_distinct() {
    for (len, size) in [
        (0, 4),
        (1, 5),
        (u32::MAX - 4, u32::MAX),
        (u32::MAX, u32::MAX),
    ] {
        let key = SpanByteKey { len };
        let value = SpanByte { len };
        assert_eq!(format!("{key:?}"), format!("SpanByteKey {{ len: {len} }}"));
        assert_eq!(format!("{value:?}"), format!("SpanByte {{ len: {len} }}"));
        assert_eq!((key.len(), value.len()), (len as usize, len as usize));
        assert_eq!((key.is_empty(), value.is_empty()), (len == 0, len == 0));
        assert_eq!((key.size(), value.size()), (size, size));
    }
    assert_eq!(SpanByteKey::EMPTY.hash(), faster_hash(b""));
    use super::{BytesRmw, BytesUpsert};
    use crate::types::kv::{RmwContext, UpsertContext};
    let empty = SpanByte { len: 0 };
    assert!(!BytesUpsert::<SpanByte>::new(b"key", b"new").put_atomic(&empty));
    assert!(!BytesRmw::<SpanByte>::new(b"key", b"v", <[u8]>::to_vec).rmw_atomic(&empty));
}
