//! Inline keys, values, and operation contexts (FASTER context contract).
//!
//! Log data is copied bytewise and never dropped. Keys and values must not
//! own heap resources or contain pointers that become invalid after recovery.
//! Mutable values provide their own synchronization. Their allocated `size()`
//! stays constant for the record's lifetime, even if their logical length
//! changes. Size methods read only the fixed header, including on disk reads.
//!
//! A variable key can use `#[repr(C)] struct BytesKey { len: u32 }` followed
//! by `len` inline bytes. Its `size()` returns `size_of::<Self>() + len`, and
//! equality/hash inspect those bytes. A shallow context owns the bytes and
//! overrides `key_size`, `write_key`, `key_hash`, and `key_equals`, so its
//! `key()` need only return a header. Accessing a trailing payload requires
//! unsafe pointer operations justified by the complete record allocation.

use super::status::Status;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicU64};

/// An inline key; its size and bytes are immutable once published.
///
/// # Safety
/// The fixed header must accept every bit pattern, contain no references or
/// owned resources, and support bytewise relocation without destruction.
/// `size` may inspect only the fixed header. For a complete key it reports the
/// exact initialized allocation, at least `size_of::<Self>()`, and never changes.
/// Hashing and equality must not modify a published key. Access to trailing
/// bytes must be restricted to complete keys supplied by the engine.
///
/// ```compile_fail
/// use rasterkv::Key;
/// #[derive(PartialEq, Eq)]
/// struct InvalidKey(u64);
/// impl Key for InvalidKey {
///     fn size(&self) -> u32 { 4096 }
///     fn hash(&self) -> u64 { 0 }
/// }
/// ```
pub unsafe trait Key: Eq + Sized + Send + Sync + 'static {
    #[inline(always)]
    fn size(&self) -> u32 {
        size_of::<Self>() as u32
    }
    /// Low hash bits select the bucket; bits 48..62 select the tag.
    fn hash(&self) -> u64;

    /// Raw-pointer size query preserving full-record provenance for inline
    /// variable-length keys under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `this` must be aligned for `Self` and point to a live, initialized
    /// fixed key header.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn size_ptr(this: *const Self) -> u32 {
        // SAFETY: caller guarantees an aligned, initialized fixed header.
        unsafe { (*this).size() }
    }

    /// Raw-pointer hash preserving full-record provenance for inline
    /// variable-length keys under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `this` must be aligned for `Self` and point to a complete, live,
    /// initialized key allocation of `Self::size_ptr(this)` bytes.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn hash_ptr(this: *const Self) -> u64 {
        // SAFETY: caller guarantees a complete, aligned, initialized key.
        unsafe { (*this).hash() }
    }

    /// Raw-pointer equality preserving full-record provenance for inline
    /// variable-length keys under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `lhs` and `rhs` must be aligned for `Self` and point to complete, live,
    /// initialized key allocations.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn eq_ptr(lhs: *const Self, rhs: *const Self) -> bool {
        // SAFETY: caller guarantees complete, aligned, initialized keys.
        unsafe { *lhs == *rhs }
    }
}

/// An inline value with a fixed header and an optional trailing payload.
/// Implementations must initialize all bytes they inspect, report the exact
/// allocation size, and support bytewise relocation without destruction.
///
/// # Safety
/// The fixed header must accept every bit pattern and contain no references or
/// owned resources. `size` reads only that header and reports the immutable
/// allocation size, at least `size_of::<Self>()`, for every initialized value.
/// `initialize_empty` must initialize a valid value of exactly the supplied
/// slot size, including all bytes later copied or read. All in-place mutation
/// must preserve the allocation size and the type's validity invariants.
///
/// ```compile_fail
/// use rasterkv::{Value, ValueSlot};
/// struct InvalidValue(u64);
/// impl Value for InvalidValue {
///     fn size(&self) -> u32 { 4096 }
///     fn initialize_empty(_: ValueSlot<'_, Self>) {}
/// }
/// ```
pub unsafe trait Value: Sized + Send + Sync + 'static {
    #[inline(always)]
    fn size(&self) -> u32 {
        size_of::<Self>() as u32
    }
    /// Raw-pointer size query preserving full-record provenance for inline
    /// variable-length values under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `this` must be aligned for `Self` and point to a live, initialized
    /// fixed value header.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn size_ptr(this: *const Self) -> u32 {
        // SAFETY: caller guarantees an aligned, initialized fixed header.
        unsafe { (*this).size() }
    }

    /// Validates persisted/on-disk value invariants before exposing a record
    /// from disk reads, scans, or recovery. Default types accept all bit
    /// patterns; interior-mutable lock-bearing types (such as
    /// [`super::bytes::AtomicSpanByte`]) reject corrupted transient lock bits.
    ///
    /// # Safety
    /// `this` must be aligned for `Self` and point to a complete, initialized
    /// value allocation of `Self::size_ptr(this)` bytes.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn validate_persisted_ptr(_this: *const Self) -> bool {
        true
    }
    /// Initializes a valid value of exactly `slot.len()` bytes for a tombstone
    /// or abandoned allocation. Only its size will be inspected by the engine.
    fn initialize_empty(slot: ValueSlot<'_, Self>);
}

/// Exclusive, unpublished value storage owned by a record allocation.
pub struct ValueSlot<'a, V> {
    ptr: *mut V,
    len: u32,
    _borrow: PhantomData<&'a mut V>,
}

impl<V> ValueSlot<'_, V> {
    /// # Safety
    /// `ptr` is aligned for V, writable for `len` bytes, and exclusively owned
    /// for the returned lifetime. `len` is at least the size of V.
    #[inline(always)]
    pub(crate) unsafe fn new(ptr: *mut V, len: u32) -> Self {
        debug_assert!(len as usize >= size_of::<V>());
        Self {
            ptr,
            len,
            _borrow: PhantomData,
        }
    }
    /// Writes a fixed-size value. Variable values initialize the whole slot
    /// through `as_mut_ptr`, including their allocation-size header.
    #[inline(always)]
    pub fn write(self, value: V) {
        assert!(self.len as usize >= size_of::<V>());
        // SAFETY: the slot exclusively owns aligned, sufficiently large memory.
        unsafe { self.ptr.write(value) };
    }
    #[inline(always)]
    pub fn len(&self) -> u32 {
        self.len
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut V {
        self.ptr
    }
}

/// Shared key operations, including FASTER's shallow-key/deep-write contract.
///
/// # Safety
/// Sizes, hashes, equality and key bytes remain consistent through an operation
/// and its pending clones. `write_key` initializes exactly `key_size` bytes with
/// a key whose `size` equals that allocation. The default copy requires `key`
/// to point to that complete initialized allocation; a shallow key must override
/// the copy, hash and equality methods. Every clone owns all referenced request
/// data until completion. Methods must return normally rather than unwind.
///
/// ```compile_fail
/// use rasterkv::KeyContext;
/// struct InvalidContext(u64);
/// impl KeyContext<u64> for InvalidContext {
///     fn key(&self) -> &u64 { &self.0 }
///     fn key_size(&self) -> u32 { 4096 }
/// }
/// ```
pub unsafe trait KeyContext<K: Key> {
    fn key(&self) -> &K;
    #[doc(hidden)]
    fn clear_write_status(&self) {}
    #[inline(always)]
    fn key_hash(&self) -> u64 {
        self.key().hash()
    }
    #[inline(always)]
    fn key_size(&self) -> u32 {
        self.key().size()
    }
    /// # Safety
    /// `dst` is aligned for K and writable for `key_size()` bytes. The default
    /// implementation requires `key()` to reference that many initialized bytes.
    #[inline(always)]
    unsafe fn write_key(&self, dst: *mut K) {
        // SAFETY: source and destination contain key_size bytes by contract;
        // the unpublished destination does not overlap the context.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.key() as *const K as *const u8,
                dst.cast(),
                self.key_size() as usize,
            )
        };
    }
    #[inline(always)]
    fn key_equals(&self, stored: &K) -> bool {
        stored == self.key()
    }
    /// Raw-pointer key comparison preserving full-record provenance for inline
    /// variable-length keys under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `stored` must be aligned for `K` and point to a complete, live,
    /// initialized key allocation.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: caller guarantees a complete, aligned, initialized key.
        unsafe { self.key_equals(&*stored) }
    }
}

/// Forwards all six [`KeyContext`] methods to an inner `KeyContext<K>` field or expression.
macro_rules! delegate_key_context {
    ([$($generics:tt)*] $target:ty => |$this:ident| $inner:expr) => {
        // SAFETY: The wrapped `KeyContext<K>` owns the key and upholds all
        // shallow/deep key size, hash, equality, and write invariants.
        unsafe impl<$($generics)*> $crate::types::kv::KeyContext<K> for $target {
            #[inline(always)]
            fn key(&$this) -> &K {
                ($inner).key()
            }
            #[inline(always)]
            fn key_hash(&$this) -> u64 {
                ($inner).key_hash()
            }
            #[inline(always)]
            fn key_size(&$this) -> u32 {
                ($inner).key_size()
            }
            #[inline(always)]
            fn key_equals(&$this, stored: &K) -> bool {
                ($inner).key_equals(stored)
            }
            #[inline(always)]
            unsafe fn key_equals_ptr(&$this, stored: *const K) -> bool {
                // SAFETY: caller guarantees a complete, aligned, initialized key.
                unsafe { ($inner).key_equals_ptr(stored) }
            }
            #[inline(always)]
            unsafe fn write_key(&$this, dst: *mut K) {
                // SAFETY: caller supplies an aligned, unpublished `key_size()` allocation.
                unsafe { ($inner).write_key(dst) };
            }
        }
    };
}
pub(crate) use delegate_key_context;

pub trait ReadContext<K: Key, V: Value>: KeyContext<K> {
    #[doc(hidden)]
    fn clear_read_result(&mut self) {}
    fn get(&mut self, value: &V);
    fn get_atomic(&mut self, value: &V) {
        self.get(value)
    }
    /// # Safety
    /// The pointer covers the complete initialized value allocation during
    /// this call. Access must use the atomic protocol when `atomic` is true.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn get_from_log(&mut self, value: *const V, atomic: bool) {
        // SAFETY: the caller supplies a live value for the callback.
        let value = unsafe { &*value };
        if atomic {
            self.get_atomic(value);
        } else {
            self.get(value);
        }
    }
    /// Called on the session thread only when a single-key operation that
    /// returned [`Status::Pending`] completes asynchronously. Synchronous
    /// operations and operations inside a [`crate::WriteBatch`] never call this
    /// method. A write batch reports one result through [`crate::BatchSubmit`].
    fn on_complete(&mut self, _status: Status) {}
}

/// # Safety
/// `put` initializes every byte of a valid V allocation of exactly `value_size`
/// bytes. `put_atomic` preserves that allocation size and synchronizes shared
/// writes. Callbacks return normally, and pending clones uphold the same contract.
///
/// ```compile_fail
/// use rasterkv::{KeyContext, UpsertContext, ValueSlot};
/// #[derive(Clone)]
/// struct MissingInitialization(u64);
/// unsafe impl KeyContext<u64> for MissingInitialization {
///     fn key(&self) -> &u64 { &self.0 }
/// }
/// impl UpsertContext<u64, u64> for MissingInitialization {
///     fn put(&mut self, _: ValueSlot<'_, u64>) {}
///     fn put_atomic(&mut self, _: &u64) -> bool { false }
/// }
/// ```
pub unsafe trait UpsertContext<K: Key, V: Value>: KeyContext<K> {
    #[inline(always)]
    fn value_size(&self) -> u32 {
        size_of::<V>() as u32
    }
    fn put(&mut self, slot: ValueSlot<'_, V>);
    /// Returns false if the existing allocation cannot hold the new value.
    fn put_atomic(&mut self, value: &V) -> bool;
    /// Raw-pointer in-place atomic update preserving full-record provenance
    /// for inline variable-length values under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `value` must be aligned for `V` and point to a complete, live,
    /// initialized value allocation in the mutable region.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn put_atomic_ptr(&mut self, value: *const V) -> bool {
        // SAFETY: caller guarantees a complete, aligned, live mutable value.
        unsafe { self.put_atomic(&*value) }
    }
    /// Called on the session thread only when a single-key operation that
    /// returned [`Status::Pending`] completes asynchronously. Synchronous
    /// operations and operations inside a [`crate::WriteBatch`] never call this
    /// method. A write batch reports one result through [`crate::BatchSubmit`].
    fn on_complete(&mut self, _status: Status) {}
}

/// # Safety
/// Initial and copy callbacks initialize every byte of a valid value whose
/// allocation size equals the corresponding size callback. In-place mutation
/// preserves allocation size and synchronizes shared writes; a failed growth
/// attempt must prevent later in-place updates from racing the copy. Callbacks
/// return normally, and pending clones uphold the same contract.
///
/// ```compile_fail
/// use rasterkv::{KeyContext, RmwContext, ValueSlot};
/// #[derive(Clone)]
/// struct MissingInitialization(u64);
/// unsafe impl KeyContext<u64> for MissingInitialization {
///     fn key(&self) -> &u64 { &self.0 }
/// }
/// impl RmwContext<u64, u64> for MissingInitialization {
///     fn rmw_initial(&mut self, _: ValueSlot<'_, u64>) {}
///     fn rmw_copy(&mut self, _: &u64, _: ValueSlot<'_, u64>) {}
///     fn rmw_atomic(&mut self, _: &u64) -> bool { false }
/// }
/// ```
pub unsafe trait RmwContext<K: Key, V: Value>: KeyContext<K> {
    #[inline(always)]
    fn initial_value_size(&self) -> u32 {
        size_of::<V>() as u32
    }
    #[inline(always)]
    fn copy_value_size(&self, _old: &V) -> u32 {
        size_of::<V>() as u32
    }
    fn rmw_initial(&mut self, slot: ValueSlot<'_, V>);
    fn rmw_copy(&mut self, old: &V, slot: ValueSlot<'_, V>);
    fn rmw_atomic(&mut self, value: &V) -> bool;
    /// Raw-pointer copy-size query preserving full-record provenance for
    /// inline variable-length values under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `old` must be aligned for `V` and point to a complete, live,
    /// initialized value allocation.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn copy_value_size_ptr(&self, old: *const V) -> u32 {
        // SAFETY: caller guarantees a complete, aligned, live value.
        unsafe { self.copy_value_size(&*old) }
    }
    /// Raw-pointer copy-modify-write preserving full-record provenance for
    /// inline variable-length values under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `old` must be aligned for `V` and point to a complete, live,
    /// initialized value allocation.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn rmw_copy_ptr(&mut self, old: *const V, slot: ValueSlot<'_, V>) {
        // SAFETY: caller guarantees a complete, aligned, live value.
        unsafe { self.rmw_copy(&*old, slot) }
    }
    /// Raw-pointer in-place RMW preserving full-record provenance for inline
    /// variable-length values under Stacked/Tree Borrows.
    ///
    /// # Safety
    /// `value` must be aligned for `V` and point to a complete, live,
    /// initialized value allocation in the mutable region.
    #[doc(hidden)]
    #[inline(always)]
    unsafe fn rmw_atomic_ptr(&mut self, value: *const V) -> bool {
        // SAFETY: caller guarantees a complete, aligned, live mutable value.
        unsafe { self.rmw_atomic(&*value) }
    }
    /// Called on the session thread only when a single-key operation that
    /// returned [`Status::Pending`] completes asynchronously. Synchronous
    /// operations and operations inside a [`crate::WriteBatch`] never call this
    /// method. A write batch reports one result through [`crate::BatchSubmit`].
    fn on_complete(&mut self, _status: Status) {}
}

/// # Safety
/// `value_size` must select an allocation the target store's Value implementation
/// can initialize to exactly that size. None selects the fixed header size.
/// The size remains stable throughout the operation and its pending clones.
///
/// ```compile_fail
/// use rasterkv::{DeleteContext, KeyContext};
/// struct InvalidDelete(u64);
/// unsafe impl KeyContext<u64> for InvalidDelete {
///     fn key(&self) -> &u64 { &self.0 }
/// }
/// impl DeleteContext<u64> for InvalidDelete {
///     fn value_size(&self) -> Option<u32> { Some(4096) }
/// }
/// ```
pub unsafe trait DeleteContext<K: Key>: KeyContext<K> {
    /// None uses the fixed value-header size; variable tombstones may reserve
    /// additional payload. The value type initializes this allocation.
    #[inline(always)]
    fn value_size(&self) -> Option<u32> {
        None
    }
    /// Called on the session thread only when a single-key operation that
    /// returned [`Status::Pending`] completes asynchronously. Synchronous
    /// operations and operations inside a [`crate::WriteBatch`] never call this
    /// method. A write batch reports one result through [`crate::BatchSubmit`].
    fn on_complete(&mut self, _status: Status) {}
}

macro_rules! values {
    ($($ty:ty),*) => { $(
    // SAFETY: scalar and atomic integer/float headers accept every bit pattern,
    // own no resources, and retain their fixed allocation size.
    unsafe impl Value for $ty {
        #[inline(always)]
        fn initialize_empty(slot: ValueSlot<'_, Self>) { slot.write(Self::default()); }
    })* };
}
values!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64, AtomicU32, AtomicU64,
    AtomicI32, AtomicI64
);

// SAFETY: fixed-size byte arrays accept every bit pattern, own no resources,
// and have a constant allocation size.
unsafe impl<const N: usize> Value for [u8; N] {
    #[inline(always)]
    fn initialize_empty(mut slot: ValueSlot<'_, Self>) {
        assert!(slot.len() as usize >= N);
        if N > 0 {
            // SAFETY: slot exclusively owns at least `N` writable bytes.
            unsafe { std::ptr::write_bytes(slot.as_mut_ptr().cast::<u8>(), 0, N) };
        }
    }
}

macro_rules! faster_u64_keys {
    ($($ty:ty),*) => { $(
        // SAFETY: primitive integers accept every bit pattern and have a fixed,
        // relocatable layout with no resources. Hashing converts to `u64` via
        // C++ standard integral conversion rules (`FasterHashHelper<T>::compute`
        // -> `Utility::FasterHash::compute(uint64_t)`).
        unsafe impl Key for $ty {
            #[inline(always)]
            fn hash(&self) -> u64 {
                faster_hash_u64(*self as u64)
            }
        }
    )* };
}
faster_u64_keys!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

macro_rules! faster_128_keys {
    ($($ty:ty),*) => { $(
        // SAFETY: 128-bit integers accept every bit pattern and have a fixed,
        // relocatable layout with no resources.
        unsafe impl Key for $ty {
            #[inline(always)]
            fn hash(&self) -> u64 {
                faster_hash(&self.to_le_bytes())
            }
        }
    )* };
}
faster_128_keys!(u128, i128);

// SAFETY: fixed-size byte arrays accept every bit pattern, own no resources,
// and have a constant, relocatable layout.
unsafe impl<const N: usize> Key for [u8; N] {
    #[inline(always)]
    fn hash(&self) -> u64 {
        faster_hash(self)
    }
}

/// Computes FASTER's multiplicative hash over a byte slice
/// (matching C++ `Utility::FasterHash::compute(const uint8_t*, size_t)`).
#[inline]
pub fn faster_hash(bytes: &[u8]) -> u64 {
    const MAGIC: u64 = 40343;
    let mut state = bytes.len() as u64;
    for &byte in bytes {
        state = MAGIC.wrapping_mul(state).wrapping_add(byte as u64);
    }
    MAGIC.wrapping_mul(state).rotate_right(6)
}

/// Computes FASTER's multiplicative hash for a 64-bit integer
/// (matching C++ `Utility::FasterHash::compute(uint64_t)`).
#[inline]
pub fn faster_hash_u64(input: u64) -> u64 {
    const MAGIC: u64 = 40343;
    const SECOND: u64 = MAGIC * MAGIC;
    const THIRD: u64 = SECOND * MAGIC;
    const FOURTH: u64 = SECOND * SECOND;
    const INITIAL: u64 = 8u64.wrapping_mul(FOURTH).wrapping_mul(MAGIC);
    let low = (input & 0xffff).wrapping_mul(FOURTH);
    let mid_low = ((input >> 16) & 0xffff).wrapping_mul(THIRD);
    let mid_high = ((input >> 32) & 0xffff).wrapping_mul(SECOND);
    let high = (input >> 48).wrapping_mul(MAGIC);
    INITIAL
        .wrapping_add(low)
        .wrapping_add(mid_low)
        .wrapping_add(mid_high)
        .wrapping_add(high)
        .rotate_right(43)
}
