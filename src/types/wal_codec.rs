//! Serialization contract ([`WalCodec`]) and internal replay contexts for the
//! optional Group-Commit Write-Ahead Log (WAL).
//!
//! Implementing [`WalCodec`] is **optional**: custom [`Key`] and [`Value`] types
//! that do not use `open_with_wal` / `with_device_and_wal` do not need to
//! implement it. All built-in scalar, atomic, `[u8; N]`, and `SpanByte*` types
//! implement [`WalCodec`] automatically.

use crate::types::kv::{DeleteContext, Key, KeyContext, UpsertContext, Value, ValueSlot};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};

/// Crate-sealed raw-pointer key hooks for variable-length inline key types
/// (`SpanByteKey`). All fields are `pub(crate)`, so external crates cannot
/// construct an instance in safe Rust.
#[doc(hidden)]
pub struct InternalWalKeyOps<K> {
    pub(crate) header_instance: fn(&[u8]) -> Option<K>,
    pub(crate) inline_size: fn(&[u8]) -> Option<u32>,
    pub(crate) key_hash: fn(&[u8]) -> Option<u64>,
    pub(crate) key_equals_ptr: unsafe fn(&[u8], *const K) -> bool,
    pub(crate) write_key: unsafe fn(&[u8], *mut K),
}

/// Crate-sealed raw-pointer value hooks for variable-length inline value types
/// (`SpanByte`, `AtomicSpanByte`). All fields are `pub(crate)`, so external
/// crates cannot construct an instance in safe Rust.
#[doc(hidden)]
pub struct InternalWalValOps<V> {
    pub(crate) inline_size: fn(&[u8]) -> Option<u32>,
    pub(crate) write_value: fn(&[u8], ValueSlot<'_, V>),
}

/// Crate-sealed inline-record dispatch table for built-in variable-length types.
/// Because every field is `pub(crate)` and no public constructor exists,
/// external safe implementations of [`WalCodec`] cannot forge custom allocation
/// sizes or skip full-slot initialization.
#[doc(hidden)]
pub struct InternalWalVtable<T> {
    pub(crate) encode_ptr: unsafe fn(*const T, &mut Vec<u8>),
    pub(crate) key_ops: Option<InternalWalKeyOps<T>>,
    pub(crate) val_ops: Option<InternalWalValOps<T>>,
}

/// Byte-level encoding and decoding contract for Write-Ahead Log (WAL) records.
///
/// Custom fixed-size [`Key`] and [`Value`] types only need to implement the safe
/// [`Self::encode_wal`] and [`Self::decode_wal`] methods to opt into WAL
/// durability (`FasterKv::open_with_wal`, `F2Kv::open_with_wal`).
pub trait WalCodec: Sized + Send + Sync + 'static {
    /// Appends the canonical byte representation of `self` to `out`.
    fn encode_wal(&self, out: &mut Vec<u8>);

    /// Reconstructs an owned `Self` from bytes produced by [`Self::encode_wal`],
    /// returning `None` if `bytes` is malformed.
    fn decode_wal(bytes: &[u8]) -> Option<Self>;

    /// Crate-sealed hook used solely by built-in variable-length inline types
    /// (`SpanByteKey`, `SpanByte`, `AtomicSpanByte`).
    #[doc(hidden)]
    #[inline]
    fn __internal_vtable() -> Option<InternalWalVtable<Self>> {
        None
    }
}

/// Encodes a live record allocation `this` into `out`, preserving full-record
/// provenance for inline variable-length types (`SpanByte*`).
///
/// # Safety
/// `this` must be aligned for `T` and point to a complete, live, initialized
/// `T` record allocation.
#[inline]
pub(crate) unsafe fn encode_wal_record_ptr<T: WalCodec>(this: *const T, out: &mut Vec<u8>) {
    if let Some(vt) = T::__internal_vtable() {
        // SAFETY: caller guarantees `this` points to a complete, aligned `T` record.
        unsafe { (vt.encode_ptr)(this, out) };
    } else {
        // SAFETY: fixed-size types inspect only `size_of::<T>()` bytes.
        unsafe { (*this).encode_wal(out) };
    }
}

#[inline]
fn validate_fixed_key<K: Key + WalCodec>(bytes: &[u8]) -> Option<(K, u32, u64)> {
    let expected = u32::try_from(size_of::<K>()).ok()?;
    let k = K::decode_wal(bytes)?;
    if k.size() != expected {
        return None;
    }
    let hash = k.hash();
    Some((k, expected, hash))
}

#[inline]
fn validate_fixed_val<V: Value + WalCodec>(bytes: &[u8]) -> Option<(Arc<V>, u32)> {
    let expected = u32::try_from(size_of::<V>()).ok()?;
    let v = V::decode_wal(bytes)?;
    (v.size() == expected).then(|| (Arc::new(v), expected))
}

#[inline]
fn resolve_wal_key<K: Key + WalCodec>(bytes: &[u8]) -> Option<(K, u32, u64)> {
    if let Some(ops) = K::__internal_vtable().and_then(|vt| vt.key_ops) {
        let header = (ops.header_instance)(bytes)?;
        let size = (ops.inline_size)(bytes)?;
        let hash = (ops.key_hash)(bytes)?;
        Some((header, size, hash))
    } else {
        validate_fixed_key::<K>(bytes)
    }
}

#[inline]
fn resolve_wal_val<V: Value + WalCodec>(bytes: &[u8]) -> Option<(Option<Arc<V>>, u32)> {
    if let Some(ops) = V::__internal_vtable().and_then(|vt| vt.val_ops) {
        Some((None, (ops.inline_size)(bytes)?))
    } else {
        let (v, size) = validate_fixed_val::<V>(bytes)?;
        Some((Some(v), size))
    }
}

/// # Safety
/// `stored` must be aligned for `K` and point to a complete, initialized `K`.
#[inline]
unsafe fn wal_key_equals_ptr<K: Key + WalCodec>(
    bytes: &[u8],
    decoded_key: &K,
    stored: *const K,
) -> bool {
    if let Some(ops) = K::__internal_vtable().and_then(|vt| vt.key_ops) {
        // SAFETY: caller guarantees `stored` is a complete, aligned `K`.
        unsafe { (ops.key_equals_ptr)(bytes, stored) }
    } else {
        // SAFETY: `decoded_key` and `stored` are complete, aligned `K` instances.
        unsafe { K::eq_ptr(&raw const *decoded_key, stored) }
    }
}

/// # Safety
/// `dst` must be aligned for `K` and writable for the validated key inline size.
#[inline]
unsafe fn write_wal_key<K: Key + WalCodec>(
    bytes: &[u8],
    decoded_key: &K,
    expected_size: u32,
    dst: *mut K,
) {
    if let Some(ops) = K::__internal_vtable().and_then(|vt| vt.key_ops) {
        // SAFETY: caller guarantees `dst` is aligned and writable for `expected_size` bytes.
        unsafe { (ops.write_key)(bytes, dst) };
    } else {
        debug_assert_eq!(expected_size as usize, size_of::<K>());
        // SAFETY: `K: Key` is bitwise relocatable without `Drop`; `decoded_key` was
        // decoded and size-validated once in `new()`, avoiding re-invoking safe `decode_wal`.
        unsafe { dst.write(std::ptr::read(&raw const *decoded_key)) };
    }
}

#[inline]
fn write_wal_value<V: Value + WalCodec>(
    bytes: &[u8],
    decoded_val: Option<&V>,
    slot: ValueSlot<'_, V>,
) {
    if let Some(ops) = V::__internal_vtable().and_then(|vt| vt.val_ops) {
        (ops.write_value)(bytes, slot);
    } else {
        let v = decoded_val.expect("fixed-size WAL replay value decoded upfront");
        assert_eq!(
            slot.len() as usize,
            size_of::<V>(),
            "ValueSlot length mismatch on WAL replay"
        );
        // SAFETY: `V: Value` is bitwise relocatable without `Drop`; `v` was decoded
        // and size-validated once in `WalReplayUpsert::new`.
        let copied = unsafe { std::ptr::read(&raw const *v) };
        slot.write(copied);
    }
}

macro_rules! impl_le_scalars {
    ($($ty:ty),*) => { $(
        impl WalCodec for $ty {
            #[inline]
            fn encode_wal(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }

            #[inline]
            fn decode_wal(bytes: &[u8]) -> Option<Self> {
                let arr: [u8; size_of::<Self>()] = bytes.try_into().ok()?;
                Some(Self::from_le_bytes(arr))
            }
        }
    )* };
}

impl_le_scalars!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

impl WalCodec for usize {
    #[inline]
    fn encode_wal(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(*self as u64).to_le_bytes());
    }

    #[inline]
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        let arr: [u8; 8] = bytes.try_into().ok()?;
        usize::try_from(u64::from_le_bytes(arr)).ok()
    }
}

impl WalCodec for isize {
    #[inline]
    fn encode_wal(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(*self as i64).to_le_bytes());
    }

    #[inline]
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        let arr: [u8; 8] = bytes.try_into().ok()?;
        isize::try_from(i64::from_le_bytes(arr)).ok()
    }
}

macro_rules! impl_atomic_scalars {
    ($($atomic:ty => $prim:ty),*) => { $(
        impl WalCodec for $atomic {
            #[inline]
            fn encode_wal(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.load(Ordering::Acquire).to_le_bytes());
            }

            #[inline]
            fn decode_wal(bytes: &[u8]) -> Option<Self> {
                let arr: [u8; size_of::<$prim>()] = bytes.try_into().ok()?;
                Some(Self::new(<$prim>::from_le_bytes(arr)))
            }
        }
    )* };
}

impl_atomic_scalars!(
    AtomicU32 => u32,
    AtomicU64 => u64,
    AtomicI32 => i32,
    AtomicI64 => i64
);

impl<const N: usize> WalCodec for [u8; N] {
    #[inline]
    fn encode_wal(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self);
    }

    #[inline]
    fn decode_wal(bytes: &[u8]) -> Option<Self> {
        bytes.try_into().ok()
    }
}

/// Validated replay context applying a post-image WAL `Upsert` into a `Session` or `F2Session`.
pub(crate) struct WalReplayUpsert<K, V> {
    key_bytes: Arc<[u8]>,
    val_bytes: Arc<[u8]>,
    header_key: Arc<K>,
    decoded_val: Option<Arc<V>>,
    key_size: u32,
    val_size: u32,
    hash: u64,
}

impl<K, V> Clone for WalReplayUpsert<K, V> {
    fn clone(&self) -> Self {
        Self {
            key_bytes: Arc::clone(&self.key_bytes),
            val_bytes: Arc::clone(&self.val_bytes),
            header_key: Arc::clone(&self.header_key),
            decoded_val: self.decoded_val.as_ref().map(Arc::clone),
            key_size: self.key_size,
            val_size: self.val_size,
            hash: self.hash,
        }
    }
}

impl<K: Key + WalCodec, V: Value + WalCodec> WalReplayUpsert<K, V> {
    pub(crate) fn new(key_bytes: &[u8], val_bytes: &[u8]) -> Option<Self> {
        let (header_key, key_size, hash) = resolve_wal_key::<K>(key_bytes)?;
        let (decoded_val, val_size) = resolve_wal_val::<V>(val_bytes)?;
        Some(Self {
            key_bytes: Arc::from(key_bytes),
            val_bytes: Arc::from(val_bytes),
            header_key: Arc::new(header_key),
            decoded_val,
            key_size,
            val_size,
            hash,
        })
    }
}

// SAFETY: `key_bytes` and `header_key` are decoded and validated once in `new()`
// (including `Key::size == size_of::<K>()` on fixed-size types or crate-sealed
// inline sizing on `SpanByteKey`) and immutable across clones; `write_key` and
// `key_equals_ptr` reuse the cached `header_key` without re-running `decode_wal`.
unsafe impl<K: Key + WalCodec, V: Value + WalCodec> KeyContext<K> for WalReplayUpsert<K, V> {
    #[inline]
    fn key(&self) -> &K {
        &self.header_key
    }

    #[inline]
    fn key_hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn key_size(&self) -> u32 {
        self.key_size
    }

    #[inline]
    unsafe fn write_key(&self, dst: *mut K) {
        // SAFETY: caller supplies an aligned, writable `self.key_size` allocation.
        unsafe { write_wal_key::<K>(&self.key_bytes, &self.header_key, self.key_size, dst) };
    }

    #[inline]
    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: caller supplies a complete, aligned, initialized `K`.
        unsafe { wal_key_equals_ptr::<K>(&self.key_bytes, &self.header_key, stored) }
    }
}

// SAFETY: `decoded_val` / `val_bytes` is decoded and validated once in `new()` to
// match `self.val_size`; `put` initializes all `val_size` bytes without re-running
// safe `V::decode_wal`, and `put_atomic` returns `false` for clean RCU appends.
unsafe impl<K: Key + WalCodec, V: Value + WalCodec> UpsertContext<K, V> for WalReplayUpsert<K, V> {
    #[inline]
    fn value_size(&self) -> u32 {
        self.val_size
    }

    #[inline]
    fn put(&mut self, slot: ValueSlot<'_, V>) {
        write_wal_value::<V>(&self.val_bytes, self.decoded_val.as_deref(), slot);
    }

    #[inline]
    fn put_atomic(&mut self, _value: &V) -> bool {
        false
    }
}

/// Validated replay context applying a WAL `Delete` into a `Session` or `F2Session`.
pub(crate) struct WalReplayDelete<K> {
    key_bytes: Arc<[u8]>,
    header_key: Arc<K>,
    key_size: u32,
    hash: u64,
}

impl<K> Clone for WalReplayDelete<K> {
    fn clone(&self) -> Self {
        Self {
            key_bytes: Arc::clone(&self.key_bytes),
            header_key: Arc::clone(&self.header_key),
            key_size: self.key_size,
            hash: self.hash,
        }
    }
}

impl<K: Key + WalCodec> WalReplayDelete<K> {
    pub(crate) fn new(key_bytes: &[u8]) -> Option<Self> {
        let (header_key, key_size, hash) = resolve_wal_key::<K>(key_bytes)?;
        Some(Self {
            key_bytes: Arc::from(key_bytes),
            header_key: Arc::new(header_key),
            key_size,
            hash,
        })
    }
}

// SAFETY: `key_bytes` is validated upfront and immutable across clones; all
// shallow-key methods use consistent `K::WalCodec` sizing, hashing, comparison,
// and exact `key_size` initialization.
unsafe impl<K: Key + WalCodec> KeyContext<K> for WalReplayDelete<K> {
    #[inline]
    fn key(&self) -> &K {
        &self.header_key
    }

    #[inline]
    fn key_hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn key_size(&self) -> u32 {
        self.key_size
    }

    #[inline]
    unsafe fn write_key(&self, dst: *mut K) {
        // SAFETY: caller supplies an aligned, writable `self.key_size` allocation.
        unsafe { write_wal_key::<K>(&self.key_bytes, &self.header_key, self.key_size, dst) };
    }

    #[inline]
    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: caller supplies a complete, aligned, initialized `K`.
        unsafe { wal_key_equals_ptr::<K>(&self.key_bytes, &self.header_key, stored) }
    }
}

// SAFETY: Default `value_size() -> None` delegates tombstone initialization to `V::initialize_empty`.
unsafe impl<K: Key + WalCodec> DeleteContext<K> for WalReplayDelete<K> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::bytes::{AtomicSpanByte, SpanByte, SpanByteKey};

    fn check_round_trip<T: WalCodec + PartialEq + std::fmt::Debug>(val: T) {
        let mut buf = Vec::new();
        val.encode_wal(&mut buf);
        assert_eq!(T::decode_wal(&buf), Some(val));
        buf.push(0xAA);
        assert_eq!(T::decode_wal(&buf), None);
    }

    #[test]
    fn builtin_wal_codecs_round_trip_and_reject_bad_lengths() {
        check_round_trip(7u8);
        check_round_trip(0x1234u16);
        check_round_trip(0x1234_5678u32);
        check_round_trip(0x1234_5678_9abc_def0u64);
        check_round_trip(u128::MAX - 5);
        check_round_trip(42usize);
        check_round_trip(-7i8);
        check_round_trip(-1234i16);
        check_round_trip(-123_456i32);
        check_round_trip(i64::MIN + 9);
        check_round_trip(i128::MIN + 3);
        check_round_trip(-99isize);
        check_round_trip(1.5f32);
        check_round_trip(-2.25f64);
        check_round_trip([1u8, 2, 3, 4, 5]);

        let mut buf = Vec::new();
        AtomicU64::new(999).encode_wal(&mut buf);
        assert_eq!(
            AtomicU64::decode_wal(&buf).unwrap().load(Ordering::Relaxed),
            999
        );
        buf.clear();
        AtomicI32::new(-77).encode_wal(&mut buf);
        assert_eq!(
            AtomicI32::decode_wal(&buf).unwrap().load(Ordering::Relaxed),
            -77
        );
        buf.clear();
        AtomicU32::new(55).encode_wal(&mut buf);
        assert_eq!(
            AtomicU32::decode_wal(&buf).unwrap().load(Ordering::Relaxed),
            55
        );
        buf.clear();
        AtomicI64::new(-888).encode_wal(&mut buf);
        assert_eq!(
            AtomicI64::decode_wal(&buf).unwrap().load(Ordering::Relaxed),
            -888
        );

        assert_eq!(SpanByteKey::decode_wal(b""), Some(SpanByteKey::EMPTY));
        assert_eq!(SpanByteKey::decode_wal(b"x"), None);
        assert!(SpanByte::decode_wal(b"").is_some());
        assert!(SpanByte::decode_wal(b"x").is_none());
        assert!(AtomicSpanByte::decode_wal(&0u32.to_le_bytes()).is_some());
        assert!(AtomicSpanByte::decode_wal(b"short").is_none());
        assert!(resolve_wal_val::<AtomicSpanByte>(&[1, 2, 3]).is_none());
        // Payload length (5) > declared capacity (2) must be rejected.
        let mut bad_atomic = 2u32.to_le_bytes().to_vec();
        bad_atomic.extend_from_slice(b"12345");
        assert!(resolve_wal_val::<AtomicSpanByte>(&bad_atomic).is_none());

        let mut empty_out = Vec::new();
        SpanByteKey::EMPTY.encode_wal(&mut empty_out);
        SpanByte::decode_wal(b"")
            .unwrap()
            .encode_wal(&mut empty_out);
        assert!(empty_out.is_empty());
        AtomicSpanByte::decode_wal(&0u32.to_le_bytes())
            .unwrap()
            .encode_wal(&mut empty_out);
        assert_eq!(empty_out, 0u32.to_le_bytes());
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct FixedPair(u32, u32);

    // SAFETY: POD fixed-size key without padding or interior resources.
    unsafe impl Key for FixedPair {
        fn size(&self) -> u32 {
            8
        }
        fn hash(&self) -> u64 {
            crate::faster_hash_u64(((self.0 as u64) << 32) | (self.1 as u64))
        }
    }

    // SAFETY: POD fixed-size value initialized across all 8 bytes.
    unsafe impl Value for FixedPair {
        fn size(&self) -> u32 {
            8
        }
        fn initialize_empty(slot: ValueSlot<'_, Self>) {
            slot.write(Self(0, 0));
        }
    }

    impl WalCodec for FixedPair {
        fn encode_wal(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.0.to_le_bytes());
            out.extend_from_slice(&self.1.to_le_bytes());
        }

        fn decode_wal(bytes: &[u8]) -> Option<Self> {
            if bytes.len() != 8 {
                return None;
            }
            let a = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
            let b = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
            Some(Self(a, b))
        }
    }

    #[test]
    fn default_wal_codec_hooks_and_replay_contexts_preserve_contracts() {
        let k = FixedPair(11, 22);
        let v = FixedPair(33, 44);
        assert_eq!(Key::size(&k), 8);
        assert_eq!(Value::size(&v), 8);
        let mut init_slot = FixedPair(9, 9);
        // SAFETY: `init_slot` is an aligned, writable 8-byte `FixedPair`.
        unsafe { FixedPair::initialize_empty(ValueSlot::new(&raw mut init_slot, 8)) };
        assert_eq!(init_slot, FixedPair(0, 0));

        let mut kb = Vec::new();
        let mut vb = Vec::new();
        // SAFETY: `&k` and `&v` are live, aligned `FixedPair` values.
        unsafe {
            encode_wal_record_ptr(&raw const k, &mut kb);
            encode_wal_record_ptr(&raw const v, &mut vb);
            assert!(wal_key_equals_ptr::<FixedPair>(&kb, &k, &raw const k));
            let other_k = FixedPair(99, 99);
            assert!(!wal_key_equals_ptr::<FixedPair>(
                &kb,
                &other_k,
                &raw const k
            ));
        }

        assert!(WalReplayUpsert::<FixedPair, FixedPair>::new(b"bad", &vb).is_none());
        assert!(WalReplayUpsert::<FixedPair, FixedPair>::new(&kb, b"bad").is_none());
        assert!(WalReplayDelete::<FixedPair>::new(b"bad").is_none());

        let up = WalReplayUpsert::<FixedPair, FixedPair>::new(&kb, &vb).unwrap();
        let mut up_clone = up.clone();
        assert_eq!(*up_clone.key(), k);
        assert_eq!(up_clone.key_hash(), k.hash());
        assert_eq!(up_clone.key_size(), 8);
        assert_eq!(up_clone.value_size(), 8);
        assert!(!up_clone.put_atomic(&FixedPair(0, 0)));

        let mut key_slot = FixedPair(0, 0);
        let mut val_slot = FixedPair(0, 0);
        // SAFETY: `key_slot` and `val_slot` are aligned, writable 8-byte `FixedPair` slots.
        unsafe {
            up_clone.write_key(&raw mut key_slot);
            assert!(up_clone.key_equals_ptr(&raw const key_slot));
            up_clone.put(ValueSlot::new(&raw mut val_slot, 8));
        }
        assert_eq!(key_slot, k);
        assert_eq!(val_slot, v);

        let del = WalReplayDelete::<FixedPair>::new(&kb).unwrap();
        let del_clone = del.clone();
        assert_eq!(*del_clone.key(), k);
        assert_eq!(del_clone.key_hash(), k.hash());
        assert_eq!(del_clone.key_size(), 8);
        assert_eq!(DeleteContext::value_size(&del_clone), None);
        let mut del_key = FixedPair(0, 0);
        // SAFETY: `del_key` is an aligned, writable 8-byte `FixedPair` slot.
        unsafe {
            del_clone.write_key(&raw mut del_key);
            assert!(del_clone.key_equals_ptr(&raw const del_key));
        }
        assert_eq!(del_key, k);

        // Custom fixed `WalCodec` whose `Key::size` / `Value::size` disagrees with
        // `size_of::<Self>()` must be safely rejected on replay instead of publishing
        // mismatched or uninitialized inline allocations.
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct MismatchedSizeHeader(u32);
        // SAFETY: test-only type exercising `WalCodec` inline-size mismatch guard.
        unsafe impl Key for MismatchedSizeHeader {
            fn size(&self) -> u32 {
                64
            }
            fn hash(&self) -> u64 {
                0
            }
        }
        // SAFETY: test-only type exercising `WalCodec` inline-size mismatch guard.
        unsafe impl Value for MismatchedSizeHeader {
            fn size(&self) -> u32 {
                64
            }
            fn initialize_empty(slot: ValueSlot<'_, Self>) {
                slot.write(Self(0));
            }
        }
        impl WalCodec for MismatchedSizeHeader {
            fn encode_wal(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.0.to_le_bytes());
            }
            fn decode_wal(bytes: &[u8]) -> Option<Self> {
                let raw: [u8; 4] = bytes.try_into().ok()?;
                Some(Self(u32::from_le_bytes(raw)))
            }
        }
        let raw4 = 7u32.to_le_bytes();
        let bad_hdr = MismatchedSizeHeader(7);
        assert_eq!(Key::hash(&bad_hdr), 0);
        assert_eq!(Key::size(&bad_hdr), 64);
        assert_eq!(Value::size(&bad_hdr), 64);
        let mut enc_bad = Vec::new();
        bad_hdr.encode_wal(&mut enc_bad);
        assert_eq!(enc_bad, raw4);
        assert!(MismatchedSizeHeader::decode_wal(&[1, 2]).is_none());
        let mut bad_slot = MismatchedSizeHeader(9);
        // SAFETY: `bad_slot` is an aligned writable 4-byte `MismatchedSizeHeader`.
        unsafe { MismatchedSizeHeader::initialize_empty(ValueSlot::new(&raw mut bad_slot, 4)) };
        assert_eq!(bad_slot, MismatchedSizeHeader(0));
        assert!(WalReplayUpsert::<MismatchedSizeHeader, FixedPair>::new(&raw4, &vb).is_none());
        assert!(WalReplayUpsert::<FixedPair, MismatchedSizeHeader>::new(&kb, &raw4).is_none());
        assert!(WalReplayDelete::<MismatchedSizeHeader>::new(&raw4).is_none());

        // Primitive, array, and variable-length negative decode boundaries.
        assert_eq!(u32::decode_wal(&[1, 2, 3]), None);
        assert_eq!(u128::decode_wal(&[1u8; 15]), None);
        assert_eq!(<[u8; 4]>::decode_wal(&[1, 2, 3]), None);
        assert!(WalReplayUpsert::<SpanByteKey, AtomicSpanByte>::new(b"k", &[1, 2]).is_none());
        assert!(
            WalReplayUpsert::<SpanByteKey, AtomicSpanByte>::new(b"k", &[2, 0, 0, 0, 1, 2, 3])
                .is_none()
        );
        assert!(WalReplayUpsert::<SpanByteKey, AtomicSpanByte>::new(b"k", &[0; 4]).is_some());
        assert!(WalReplayDelete::<SpanByteKey>::new(b"k").is_some());

        // Variable-length `SpanByte` / `AtomicSpanByte` `ValueSlot::len` and non-empty zeroing.
        let mut sb_buf = [0xFFu64; 3];
        // SAFETY: `sb_buf` is 8-byte aligned and 24 bytes wide (8B header + 16B payload).
        unsafe {
            let slot = ValueSlot::<SpanByte>::new(sb_buf.as_mut_ptr().cast::<SpanByte>(), 24);
            assert_eq!(slot.len(), 24);
            SpanByte::initialize_empty(slot);
            assert_eq!(
                SpanByte::as_bytes_ptr(sb_buf.as_ptr().cast::<SpanByte>()),
                &[0u8; 20]
            );
        }
        let empty_ka = SpanByteKey::EMPTY;
        let empty_kb = SpanByteKey::decode_wal(b"").unwrap();
        assert_eq!(empty_ka, empty_kb);
        let mut ne_buf = [0u64; 3];
        // SAFETY: `ne_buf` is 8-byte aligned and large enough for a 4B-payload `SpanByteKey`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                4u32.to_le_bytes().as_ptr(),
                ne_buf.as_mut_ptr().cast::<u8>(),
                4,
            );
            let ne_ref = &*ne_buf.as_ptr().cast::<SpanByteKey>();
            assert_eq!(ne_ref, ne_ref);
        }
        let mut asb_buf = [0u64; 4];
        // SAFETY: `asb_buf` is 8-byte aligned and 32 bytes wide (16B header + 16B capacity).
        unsafe {
            let slot =
                ValueSlot::<AtomicSpanByte>::new(asb_buf.as_mut_ptr().cast::<AtomicSpanByte>(), 32);
            assert_eq!(slot.len(), 32);
            AtomicSpanByte::initialize_empty(slot);
        }

        // Non-deterministic / stateful safe `WalCodec` must only be decoded ONCE in `new()`,
        // never re-invoked inside `key_equals_ptr`, `write_key`, or `put`.
        static ONE_SHOT_DECODES: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct OneShotCodec(u64);
        // SAFETY: plain `u64` wrapper.
        unsafe impl Key for OneShotCodec {
            fn hash(&self) -> u64 {
                crate::faster_hash_u64(self.0)
            }
        }
        // SAFETY: plain `u64` wrapper.
        unsafe impl Value for OneShotCodec {
            fn initialize_empty(slot: ValueSlot<'_, Self>) {
                slot.write(Self(0));
            }
        }
        impl WalCodec for OneShotCodec {
            fn encode_wal(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.0.to_le_bytes());
            }
            fn decode_wal(bytes: &[u8]) -> Option<Self> {
                let n = ONE_SHOT_DECODES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n >= 2 {
                    return None;
                }
                let raw: [u8; 8] = bytes.try_into().ok()?;
                Some(Self(u64::from_le_bytes(raw)))
            }
        }
        ONE_SHOT_DECODES.store(0, std::sync::atomic::Ordering::SeqCst);
        let k_raw = 111u64.to_le_bytes();
        let v_raw = 222u64.to_le_bytes();
        let mut one_up =
            WalReplayUpsert::<OneShotCodec, OneShotCodec>::new(&k_raw, &v_raw).unwrap();
        assert_eq!(
            ONE_SHOT_DECODES.load(std::sync::atomic::Ordering::SeqCst),
            2
        );
        let mut k_out = OneShotCodec(0);
        let mut v_out = OneShotCodec(0);
        // SAFETY: `k_out` and `v_out` are aligned writable 8B `OneShotCodec` slots.
        unsafe {
            one_up.write_key(&raw mut k_out);
            assert!(one_up.key_equals_ptr(&raw const k_out));
            one_up.put(ValueSlot::new(&raw mut v_out, 8));
        }
        assert_eq!(k_out, OneShotCodec(111));
        assert_eq!(v_out, OneShotCodec(222));
        assert_eq!(
            ONE_SHOT_DECODES.load(std::sync::atomic::Ordering::SeqCst),
            2
        );
    }
}
