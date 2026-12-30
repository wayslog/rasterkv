//! Record header, inline layout, and page-frame decoding (FASTER `record.h`).

pub(crate) mod page_frame;
pub(crate) use page_frame::{RawFrameStep, decode_raw_frame};

use super::address::Address;
use super::kv::{Key, KeyContext, Value, ValueSlot};
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};

/// First valid record offset in page 0 (reserving a full 64-byte cache line so
/// `Address::INVALID = 1` and maximum 64-byte record alignments never alias).
pub const FIRST_VALID_OFFSET: u64 = 64;

/// Maximum supported record alignment in bytes (`align_of::<K>()` and
/// `align_of::<V>()` must not exceed `FIRST_VALID_OFFSET = 64`).
pub(crate) const MAX_RECORD_ALIGN: usize = FIRST_VALID_OFFSET as usize;

/// 64-byte-aligned block of 8 uninitialized `u64` words.
///
/// Backing intermediate value buffers with `Vec<AlignedUninitBlock>` guarantees
/// valid alignment for every supported `V` (`align_of::<V>() <= 64`), including
/// empty `Vec::new()` buffers for aligned zero-sized types.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct AlignedUninitBlock(pub(crate) [MaybeUninit<u64>; 8]);

impl AlignedUninitBlock {
    #[inline]
    pub(crate) fn alloc_bytes(bytes: usize) -> Vec<Self> {
        let blocks = bytes.div_ceil(MAX_RECORD_ALIGN);
        let mut out = Vec::with_capacity(blocks);
        // SAFETY: `AlignedUninitBlock` consists exclusively of `MaybeUninit<u64>`.
        unsafe { out.set_len(blocks) };
        out
    }
}

/// 64-byte-aligned block of 8 `UnsafeCell<u64>` words preserving
/// `SharedReadWrite` provenance for interior-mutable values under Miri.
#[repr(C, align(64))]
pub(crate) struct AlignedCellBlock(pub(crate) [UnsafeCell<u64>; 8]);

/// 64-byte-aligned block of 8 `u64` words.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct AlignedU64Block(pub(crate) [u64; 8]);

/// Owned 64-byte-aligned word buffer for copied records (`PendingCopy`, etc.).
pub(crate) struct AlignedWords {
    blocks: Vec<AlignedU64Block>,
    words: usize,
}

impl AlignedWords {
    pub(crate) fn from_words(src: &[u64]) -> Self {
        let words = src.len();
        let blocks_len = words.div_ceil(8);
        let mut blocks = vec![AlignedU64Block([0u64; 8]); blocks_len];
        if words > 0 {
            // SAFETY: `blocks` holds at least `words * 8` writable bytes and is
            // disjoint from `src`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<u8>(),
                    blocks.as_mut_ptr().cast::<u8>(),
                    words * 8,
                );
            }
        }
        Self { blocks, words }
    }

    #[inline(always)]
    pub(crate) fn as_words(&self) -> &[u64] {
        if self.words == 0 {
            return &[];
        }
        // SAFETY: `blocks` is 64-byte aligned (hence 8-byte aligned) and owns
        // at least `self.words` initialized `u64` elements.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().cast::<u64>(), self.words) }
    }
}

/// `previous:48 | version:13 | invalid:1 | tombstone:1 | final:1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct RecordInfo(u64);

impl RecordInfo {
    const VERSION_SHIFT: u32 = 48;
    const VERSION_MASK: u64 = (1 << 13) - 1;
    const INVALID: u64 = 1 << 61;
    const TOMBSTONE: u64 = 1 << 62;
    const FINAL: u64 = 1 << 63;
    /// Reuses bit 63 on read-cache records (FASTER `ReadCacheRecordInfo::in_cold_hlog`).
    const IN_COLD_HLOG: u64 = Self::FINAL;

    #[inline(always)]
    pub fn new(previous: Address, version: u32, tombstone: bool) -> Self {
        // Set `FINAL` so a published main-log record never encodes to `0`
        // (the unused-page-tail sentinel), even if `previous` were 0 and
        // `version % 8192 == 0`.
        let mut word = Self::FINAL
            | previous.control()
            | ((version as u64 & Self::VERSION_MASK) << Self::VERSION_SHIFT);
        if tombstone {
            word |= Self::TOMBSTONE;
        }
        Self(word)
    }
    /// Header for a read-cache record; bit 63 marks records loaded from the F2 cold log.
    #[inline(always)]
    pub fn new_cached(previous: Address, in_cold_hlog: bool) -> Self {
        debug_assert!(!previous.in_read_cache());
        let mut word = previous.control();
        if in_cold_hlog {
            word |= Self::IN_COLD_HLOG;
        }
        Self(word)
    }
    /// Reinterprets a raw header word read from the log.
    #[inline(always)]
    pub fn from_word(word: u64) -> Self {
        Self(word)
    }
    #[inline(always)]
    pub const fn to_word(self) -> u64 {
        self.0
    }
    #[inline(always)]
    pub fn with_invalid(self) -> Self {
        Self(self.0 | Self::INVALID)
    }
    #[inline(always)]
    pub fn previous(self) -> Address {
        Address::from_control(self.0)
    }
    #[inline(always)]
    pub fn version(self) -> u32 {
        ((self.0 >> Self::VERSION_SHIFT) & Self::VERSION_MASK) as u32
    }
    #[inline(always)]
    pub fn invalid(self) -> bool {
        self.0 & Self::INVALID != 0
    }
    #[inline(always)]
    pub fn tombstone(self) -> bool {
        self.0 & Self::TOMBSTONE != 0
    }
    #[inline(always)]
    pub fn is_final(self) -> bool {
        self.0 & Self::FINAL != 0
    }
    /// Whether this read-cache record originated from the F2 cold store.
    #[inline(always)]
    pub fn in_cold_hlog(self) -> bool {
        self.0 & Self::IN_COLD_HLOG != 0
    }
    /// An all-zero header marks unused space at the end of a page.
    #[inline(always)]
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
    /// Header written on unwind over an unpublished log allocation so scanners,
    /// recovery, and read-cache eviction skip the exact byte span without
    /// treating it as an unused zero page tail or reading uninitialized payload.
    ///
    /// Encoding: `FINAL = 0`, `TOMBSTONE = 1`, `INVALID = 1`, `bits 32..61 = 0`,
    /// `bits 0..32 = size`. Disjoint from all normal main-log records (`FINAL = 1`),
    /// the zero tail sentinel (`0`), and all read-cache records (`TOMBSTONE = 0`).
    #[inline(always)]
    pub fn new_skip(size: u32) -> Self {
        debug_assert!(size >= 8 && size.is_multiple_of(8));
        Self(Self::INVALID | Self::TOMBSTONE | (size as u64))
    }
    /// Whether this header is an unwind-inserted skip record.
    #[inline(always)]
    pub fn is_skip(self) -> bool {
        (self.0 & !(u32::MAX as u64)) == (Self::INVALID | Self::TOMBSTONE)
    }
    /// Byte length spanned by a skip record (`self.is_skip()` must be true).
    #[inline(always)]
    pub fn skip_size(self) -> usize {
        debug_assert!(self.is_skip());
        (self.0 as u32) as usize
    }
}

/// Inline record layout; fixed-size trait methods constant-fold at call sites.
pub struct Layout<K, V>(PhantomData<(K, V)>);

const fn pad(size: usize, align: usize) -> usize {
    (size + align - 1) & !(align - 1)
}

const fn max_usize(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

impl<K, V> Layout<K, V> {
    /// Required byte alignment of every record in a `FasterKv<K, V>` log.
    ///
    /// Equals `max(8, align_of::<K>(), align_of::<V>())`. For standard types
    /// with `align <= 8`, this constant-folds to `8` with zero overhead.
    pub const RECORD_ALIGN: usize = max_usize(8, max_usize(align_of::<K>(), align_of::<V>()));
    pub const KEY_OFFSET: usize = pad(8, align_of::<K>());
    pub const ALIGN_OK: () = assert!(
        Self::RECORD_ALIGN <= MAX_RECORD_ALIGN && Self::RECORD_ALIGN.is_power_of_two(),
        "Key and Value alignment must be a power of two <= 64 bytes"
    );

    #[inline(always)]
    pub const fn value_offset(key_size: u32) -> usize {
        pad(Self::KEY_OFFSET + key_size as usize, align_of::<V>())
    }
    #[inline(always)]
    pub const fn size(key_size: u32, value_size: u32) -> u32 {
        assert!(
            key_size as usize >= size_of::<K>(),
            "key header does not fit"
        );
        assert!(
            value_size as usize >= size_of::<V>(),
            "value header does not fit"
        );
        let size = pad(
            Self::value_offset(key_size) + value_size as usize,
            Self::RECORD_ALIGN,
        );
        assert!(size <= u32::MAX as usize, "record size exceeds u32");
        size as u32
    }
    #[inline(always)]
    pub const fn disk_size(key_size: u32, value_size: u32) -> u32 {
        let size = Self::value_offset(key_size) + value_size as usize;
        assert!(size <= u32::MAX as usize, "record size exceeds u32");
        size as u32
    }
    #[inline(always)]
    pub const fn min_disk_key_size() -> usize {
        Self::KEY_OFFSET + size_of::<K>()
    }
    #[inline(always)]
    pub const fn min_disk_value_size(key_size: u32) -> usize {
        Self::value_offset(key_size) + size_of::<V>()
    }
    #[inline(always)]
    pub const fn min_io_size() -> usize {
        Self::min_disk_value_size(size_of::<K>() as u32)
    }
}

/// Borrowed view of a record inside a log page.
pub struct Record<K, V> {
    ptr: *mut u8,
    _types: PhantomData<(K, V)>,
}

impl<K, V> Clone for Record<K, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K, V> Copy for Record<K, V> {}

impl<K: Key, V: Value> Record<K, V> {
    /// # Safety
    /// `ptr` must be aligned to `Layout::<K, V>::RECORD_ALIGN`, point to enough
    /// bytes for every accessed header or payload of a live log page, and stay
    /// valid for the caller's epoch protection.
    #[inline(always)]
    pub unsafe fn from_ptr(ptr: *mut u8) -> Self {
        let () = Layout::<K, V>::ALIGN_OK;
        debug_assert_eq!(ptr.align_offset(Layout::<K, V>::RECORD_ALIGN), 0);
        Self {
            ptr,
            _types: PhantomData,
        }
    }
    #[inline(always)]
    fn header_word(&self) -> &AtomicU64 {
        // SAFETY: `from_ptr` guarantees an aligned, live 8-byte header.
        unsafe { &*(self.ptr as *const AtomicU64) }
    }
    #[inline(always)]
    pub fn info(&self) -> RecordInfo {
        RecordInfo(self.header_word().load(Ordering::Acquire))
    }
    #[inline(always)]
    pub fn set_invalid(&self) {
        self.header_word()
            .fetch_or(RecordInfo::INVALID, Ordering::AcqRel);
    }
    #[inline(always)]
    pub fn set_tombstone(&self) {
        self.header_word()
            .fetch_or(RecordInfo::TOMBSTONE, Ordering::AcqRel);
    }
    /// # Safety
    /// The key must have been initialized before the record was published.
    #[cfg(test)]
    #[inline(always)]
    pub unsafe fn key(&self) -> &K {
        // SAFETY: layout offsets are aligned for `K`; initialized per contract.
        unsafe { &*self.key_ptr() }
    }
    /// # Safety
    /// The record pointer must remain live for the pointer's use.
    #[inline(always)]
    pub(crate) unsafe fn key_ptr(&self) -> *const K {
        // SAFETY: layout offsets are aligned for `K`.
        unsafe { self.ptr.add(Layout::<K, V>::KEY_OFFSET).cast::<K>() }
    }
    /// # Safety
    /// The key and value header must be initialized and the payload available.
    #[cfg(test)]
    #[inline(always)]
    pub unsafe fn value(&self) -> &V {
        // SAFETY: the initialized value at this address is protected by the caller.
        unsafe { &*self.value_ptr() }
    }
    /// # Safety
    /// The complete key must be initialized and the record allocation live.
    #[inline(always)]
    pub(crate) unsafe fn value_ptr(&self) -> *const V {
        // SAFETY: the initialized key selects the aligned value offset without
        // retagging provenance to `size_of::<K>()`.
        unsafe {
            self.ptr
                .add(Layout::<K, V>::value_offset(K::size_ptr(self.key_ptr())))
                .cast::<V>()
        }
    }
    /// # Safety
    /// The key and value headers must be initialized.
    #[inline(always)]
    pub unsafe fn size(&self) -> u32 {
        // SAFETY: both headers are initialized by contract.
        unsafe { Layout::<K, V>::size(K::size_ptr(self.key_ptr()), V::size_ptr(self.value_ptr())) }
    }
    /// # Safety
    /// The key and value headers must be initialized.
    #[inline(always)]
    pub unsafe fn disk_size(&self) -> u32 {
        // SAFETY: both headers are initialized by contract.
        unsafe {
            Layout::<K, V>::disk_size(K::size_ptr(self.key_ptr()), V::size_ptr(self.value_ptr()))
        }
    }
    /// Returns the next required prefix length, validating each available header.
    /// A presence check stops at the end of the key and never reads the value.
    /// # Safety
    /// `available` initialized bytes exist at the aligned record pointer. Size
    /// methods must inspect only their fixed headers, as required by the traits.
    pub(crate) unsafe fn required_bytes<const KEY_ONLY: bool>(
        &self,
        available: usize,
        limit: usize,
    ) -> Result<usize, ()> {
        let key_header = Layout::<K, V>::min_disk_key_size();
        if key_header > limit {
            return Err(());
        }
        if available < key_header {
            return Ok(key_header);
        }
        // SAFETY: the key header is available; `size_ptr` reads only that header.
        let key_size = unsafe { K::size_ptr(self.key_ptr()) };
        if (key_size as usize) < size_of::<K>() || key_size as usize > limit {
            return Err(());
        }
        let value_header = Layout::<K, V>::min_disk_value_size(key_size);
        if value_header > limit {
            return Err(());
        }
        if KEY_ONLY {
            return Ok(Layout::<K, V>::KEY_OFFSET + key_size as usize);
        }
        if available < value_header {
            return Ok(value_header);
        }
        // SAFETY: the full key and value header are now available.
        let value_size = unsafe { V::size_ptr(self.value_ptr()) };
        if (value_size as usize) < size_of::<V>() || value_size as usize > limit {
            return Err(());
        }
        let disk_size = Layout::<K, V>::value_offset(key_size) + value_size as usize;
        if disk_size > limit {
            return Err(());
        }
        Ok(disk_size)
    }
    /// Writes the key and returns exclusive storage for the value.
    /// # Safety
    /// This unpublished record owns Layout::size(ctx.key_size(), value_size)
    /// bytes. The context writes a complete key of the reported size.
    #[inline(always)]
    pub unsafe fn initialize_key<C: KeyContext<K>>(
        &self,
        ctx: &C,
        value_size: u32,
    ) -> ValueSlot<'_, V> {
        // SAFETY: aligned, exclusively owned allocation per contract.
        unsafe {
            ctx.write_key(self.ptr.add(Layout::<K, V>::KEY_OFFSET).cast());
            ValueSlot::new(
                self.ptr
                    .add(Layout::<K, V>::value_offset(ctx.key_size()))
                    .cast(),
                value_size,
            )
        }
    }
    /// # Safety
    /// The entire key and value must be initialized before publication.
    #[inline(always)]
    pub unsafe fn publish(&self, info: RecordInfo) {
        self.header_word().store(info.0, Ordering::Release);
    }
    /// Initializes from a complete, immutable record's raw words.
    /// # Safety
    /// The destination owns words.len() * 8 exclusive bytes; words contains
    /// a complete valid record, including trailing alignment padding.
    #[inline]
    pub unsafe fn initialize_from(&self, info: RecordInfo, words: &[u64]) {
        // SAFETY: exclusive destination and complete source by contract.
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>().add(8),
                self.ptr.add(8),
                words.len() * 8 - 8,
            );
            self.publish(info);
        }
    }
    /// # Safety
    /// The destination owns source.size() exclusive bytes; source is complete
    /// and immutable. Source padding need not be present in a disk buffer.
    #[inline]
    pub unsafe fn initialize_copy(&self, info: RecordInfo, source: &Record<K, V>) {
        // SAFETY: both payloads are in bounds by contract; no overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.ptr.add(8),
                self.ptr.add(8),
                source.disk_size() as usize - 8,
            );
            self.publish(info);
        }
    }
    /// Initializes a tombstone or an allocation that will be marked invalid.
    /// # Safety
    /// Same allocation contract as initialize_key; unpublished destination.
    #[inline(always)]
    pub unsafe fn initialize_tombstone<C: KeyContext<K>>(
        &self,
        info: RecordInfo,
        ctx: &C,
        value_size: u32,
    ) {
        // SAFETY: exclusive allocation; initialize_empty writes a valid header.
        unsafe {
            V::initialize_empty(self.initialize_key(ctx, value_size));
            self.publish(info);
        }
    }
}

/// Zero-cost unwind guard for an unpublished log or read-cache allocation.
///
/// Disarming via [`Self::disarm`] immediately after [`Record::publish`] compiles
/// to nothing on the normal path (`std::mem::forget`). If user code (`write_key`,
/// `put`, `rmw_initial`, `rmw_copy`, `initialize_empty`, etc.) panics before
/// publication, [`Drop`] zeroes the payload bytes `8..size` and publishes a
/// [`RecordInfo::new_skip`] header so scanners, compaction, recovery, and
/// read-cache eviction skip the exact allocation instead of stopping at a `0`
/// header hole.
pub(crate) struct ReservationGuard<K: Key, V: Value> {
    record: Record<K, V>,
    size: u32,
}

impl<K: Key, V: Value> ReservationGuard<K, V> {
    /// # Safety
    /// `record` must point to an exclusively owned, unpublished allocation of
    /// `size` bytes (`size >= RECORD_ALIGN`, aligned to `Layout::<K, V>::RECORD_ALIGN`)
    /// that remains live until either [`Self::disarm`] or `Drop` runs.
    #[inline(always)]
    pub(crate) unsafe fn new(record: Record<K, V>, size: u32) -> Self {
        let align = Layout::<K, V>::RECORD_ALIGN as u32;
        debug_assert!(size >= align && size.is_multiple_of(align));
        Self { record, size }
    }

    #[inline(always)]
    pub(crate) fn disarm(self) {
        std::mem::forget(self);
    }
}

impl<K: Key, V: Value> Drop for ReservationGuard<K, V> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let len = self.size as usize;
        // SAFETY: `ReservationGuard::new` guarantees exclusive ownership of
        // `len` bytes at `self.record.ptr` with `len >= 8`.
        unsafe {
            if len > 8 {
                std::ptr::write_bytes(self.record.ptr.add(8), 0, len - 8);
            }
            self.record.publish(RecordInfo::new_skip(self.size));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u64_record_matches_cpp_size() {
        assert_eq!(Layout::<u64, u64>::size(8, 8), 24);
        assert_eq!(Layout::<u32, u64>::value_offset(4), 16);
        assert_eq!(Layout::<u64, u64>::min_io_size(), 24);
    }

    #[test]
    fn header_bits_round_trip() {
        let info = RecordInfo::new(Address::new(3, 64), 5, true);
        assert_eq!(info.previous(), Address::new(3, 64));
        assert_eq!(info.version(), 5);
        assert!(info.tombstone() && !info.invalid() && info.is_final());
        assert!(!RecordInfo::new(Address::INVALID, 0, false).is_null());
        assert!(!RecordInfo::new(Address::INVALID, 8192, false).is_null());
    }

    #[test]
    fn cached_header_in_cold_hlog_round_trip() {
        let cold = RecordInfo::new_cached(Address::INVALID, true);
        assert_eq!(cold.previous(), Address::INVALID);
        assert_eq!(cold.version(), 0);
        assert!(cold.in_cold_hlog() && !cold.invalid() && !cold.tombstone());

        let hot = RecordInfo::new_cached(Address::new(2, 128), false);
        assert_eq!(hot.previous(), Address::new(2, 128));
        assert!(!hot.in_cold_hlog() && !hot.invalid() && !hot.tombstone());
    }

    #[test]
    fn initialize_and_mark() {
        struct Context(u64);
        // SAFETY: The context owns a fixed-size integer key with stable bytes;
        // default hashing, equality and copying use that complete field.
        unsafe impl KeyContext<u64> for Context {
            fn key(&self) -> &u64 {
                &self.0
            }
        }
        let mut page = [0u64; 3];
        // SAFETY: local aligned buffer of the right size, single thread.
        let record = unsafe { Record::<u64, u64>::from_ptr(page.as_mut_ptr().cast()) };
        // SAFETY: freshly zeroed and unpublished.
        unsafe {
            record.initialize_key(&Context(7), 8).write(42);
            record.publish(RecordInfo::new(Address::INVALID, 0, false));
        }
        record.set_invalid();
        // SAFETY: initialized above.
        assert_eq!(unsafe { (*record.key(), *record.value()) }, (7, 42));
        assert!(record.info().invalid());
    }

    #[test]
    fn skip_header_is_disjoint_and_guard_writes_skip_on_drop() {
        let skip = RecordInfo::new_skip(24);
        assert!(skip.is_skip());
        assert!(!skip.is_null());
        assert!(!skip.is_final());
        assert!(skip.invalid() && skip.tombstone());
        assert_eq!(skip.skip_size(), 24);

        assert!(!RecordInfo::new(Address::new(0, 64), 0, true).is_skip());
        assert!(!RecordInfo::new_cached(Address::INVALID, false).is_skip());
        assert!(!RecordInfo::new_cached(Address::new(1, 24), true).is_skip());
        assert!(!RecordInfo::from_word(0).is_skip());

        let mut page = [0xAAu64; 3];
        page[0] = 0;
        // SAFETY: local aligned buffer of 24 bytes, single thread.
        let record = unsafe { Record::<u64, u64>::from_ptr(page.as_mut_ptr().cast()) };
        {
            // SAFETY: exclusive unpublished 24-byte slot.
            let _guard = unsafe { ReservationGuard::new(record, 24) };
        }
        assert!(record.info().is_skip());
        assert_eq!(record.info().skip_size(), 24);
        assert_eq!(page[1], 0);
        assert_eq!(page[2], 0);
    }
}
