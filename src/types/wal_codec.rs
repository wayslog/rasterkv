//! Serialization contract ([`WalCodec`]) and internal replay contexts for the
//! optional Group-Commit Write-Ahead Log (WAL).
//!
//! Implementing [`WalCodec`] is **optional**: custom [`Key`] and [`Value`] types
//! that do not use `open_with_wal` / `with_device_and_wal` do not need to
//! implement it. All built-in scalar, atomic, `[u8; N]`, and `SpanByte*` types
//! implement [`WalCodec`] automatically.

use crate::types::kv::{DeleteContext, Key, KeyContext, UpsertContext, Value, ValueSlot};
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};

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

    /// Raw-pointer encoding hook preserving full-record provenance for inline
    /// variable-length types (`SpanByteKey`, `SpanByte`, `AtomicSpanByte`).
    ///
    /// # Safety
    /// `this` must be aligned for `Self` and point to a complete, live,
    /// initialized `Self` record allocation.
    #[doc(hidden)]
    #[inline]
    unsafe fn encode_wal_ptr(this: *const Self, out: &mut Vec<u8>) {
        // SAFETY: fixed-size types inspect only `size_of::<Self>()` bytes.
        unsafe { (*this).encode_wal(out) };
    }

    /// Returns a standalone header placeholder for shallow replay contexts, or
    /// `None` if `bytes` fails validation.
    #[doc(hidden)]
    #[inline]
    fn wal_header_instance(bytes: &[u8]) -> Option<Self> {
        Self::decode_wal(bytes)
    }

    /// Validates `bytes` and returns the inline record allocation size in bytes
    /// (`Key::size` / `Value::size`), or `None` if `bytes` is malformed.
    #[doc(hidden)]
    #[inline]
    fn wal_inline_size(bytes: &[u8]) -> Option<u32> {
        let val = Self::decode_wal(bytes)?;
        let _ = val;
        u32::try_from(size_of::<Self>()).ok()
    }

    /// Computes [`Key::hash`] from validated WAL key bytes during replay.
    #[doc(hidden)]
    #[inline]
    fn wal_key_hash(bytes: &[u8]) -> Option<u64>
    where
        Self: Key,
    {
        Self::decode_wal(bytes).map(|k| k.hash())
    }

    /// Compares a live stored inline key pointer against validated WAL key bytes.
    ///
    /// # Safety
    /// `stored` must be aligned for `Self` and point to a complete, initialized `Self`.
    #[doc(hidden)]
    #[inline]
    unsafe fn wal_key_equals_ptr(bytes: &[u8], stored: *const Self) -> bool
    where
        Self: Key,
    {
        let Some(k) = Self::decode_wal(bytes) else {
            return false;
        };
        // SAFETY: caller guarantees `stored` is a complete, aligned `Self`.
        unsafe { Self::eq_ptr(&raw const k, stored) }
    }

    /// Writes a validated WAL key directly into an unpublished record key allocation.
    ///
    /// # Safety
    /// `dst` must be aligned for `Self` and writable for `Self::wal_inline_size(bytes)` bytes.
    #[doc(hidden)]
    #[inline]
    unsafe fn write_wal_key(bytes: &[u8], dst: *mut Self)
    where
        Self: Key,
    {
        let k = Self::decode_wal(bytes).expect("validated WAL key bytes");
        // SAFETY: caller guarantees `dst` is aligned and writable for `Self`.
        unsafe { dst.write(k) };
    }

    /// Writes a validated WAL value directly into an unpublished [`ValueSlot`].
    #[doc(hidden)]
    #[inline]
    fn write_wal_value(bytes: &[u8], slot: ValueSlot<'_, Self>)
    where
        Self: Value,
    {
        let v = Self::decode_wal(bytes).expect("validated WAL value bytes");
        slot.write(v);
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
    key_size: u32,
    val_size: u32,
    hash: u64,
    _marker: PhantomData<fn() -> V>,
}

impl<K, V> Clone for WalReplayUpsert<K, V> {
    fn clone(&self) -> Self {
        Self {
            key_bytes: Arc::clone(&self.key_bytes),
            val_bytes: Arc::clone(&self.val_bytes),
            header_key: Arc::clone(&self.header_key),
            key_size: self.key_size,
            val_size: self.val_size,
            hash: self.hash,
            _marker: PhantomData,
        }
    }
}

impl<K: Key + WalCodec, V: Value + WalCodec> WalReplayUpsert<K, V> {
    pub(crate) fn new(key_bytes: &[u8], val_bytes: &[u8]) -> Option<Self> {
        let header_key = K::wal_header_instance(key_bytes)?;
        let key_size = K::wal_inline_size(key_bytes)?;
        let val_size = V::wal_inline_size(val_bytes)?;
        let hash = K::wal_key_hash(key_bytes)?;
        Some(Self {
            key_bytes: Arc::from(key_bytes),
            val_bytes: Arc::from(val_bytes),
            header_key: Arc::new(header_key),
            key_size,
            val_size,
            hash,
            _marker: PhantomData,
        })
    }
}

// SAFETY: `key_bytes` is validated upfront and immutable across clones; all
// shallow-key methods use consistent `K::WalCodec` sizing, hashing, comparison,
// and exact `key_size` initialization.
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
        unsafe { K::write_wal_key(&self.key_bytes, dst) };
    }

    #[inline]
    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: caller supplies a complete, aligned, initialized `K`.
        unsafe { K::wal_key_equals_ptr(&self.key_bytes, stored) }
    }
}

// SAFETY: `val_bytes` is validated upfront to match `self.val_size`; `put`
// initializes all `val_size` bytes via `V::write_wal_value`, and `put_atomic`
// returns `false` so replay always performs clean RCU record appends.
unsafe impl<K: Key + WalCodec, V: Value + WalCodec> UpsertContext<K, V> for WalReplayUpsert<K, V> {
    #[inline]
    fn value_size(&self) -> u32 {
        self.val_size
    }

    #[inline]
    fn put(&mut self, slot: ValueSlot<'_, V>) {
        V::write_wal_value(&self.val_bytes, slot);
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
        let header_key = K::wal_header_instance(key_bytes)?;
        let key_size = K::wal_inline_size(key_bytes)?;
        let hash = K::wal_key_hash(key_bytes)?;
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
        unsafe { K::write_wal_key(&self.key_bytes, dst) };
    }

    #[inline]
    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: caller supplies a complete, aligned, initialized `K`.
        unsafe { K::wal_key_equals_ptr(&self.key_bytes, stored) }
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
        assert_eq!(AtomicSpanByte::wal_inline_size(&[1, 2, 3]), None);
        // Payload length (5) > declared capacity (2) must be rejected.
        let mut bad_atomic = 2u32.to_le_bytes().to_vec();
        bad_atomic.extend_from_slice(b"12345");
        assert_eq!(AtomicSpanByte::wal_inline_size(&bad_atomic), None);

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
            FixedPair::encode_wal_ptr(&raw const k, &mut kb);
            FixedPair::encode_wal_ptr(&raw const v, &mut vb);
            assert!(FixedPair::wal_key_equals_ptr(&kb, &raw const k));
            assert!(!FixedPair::wal_key_equals_ptr(b"bad", &raw const k));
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
    }
}
