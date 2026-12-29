//! Byte descriptors, reusable callback slots and the sealed inline value layouts.
use super::slots::{Reusable, Slot};
use super::{Descriptor, Kind, WriteBatch};
use crate::types::bytes::write_span_key;
use crate::types::{
    AtomicSpanByte, DeleteOptions, RmwOptions, SpanByte, SpanByteKey, Value, ValueSlot,
};
use std::sync::Arc;

/// Receives the original byte operations in order. Iteration never runs an
/// update closure. Override the option-aware hooks to inspect the policies.
pub trait WriteBatchHandler {
    /// Visit a put.
    fn put(&mut self, key: &[u8], value: &[u8]);
    /// Visit a delete.
    fn delete(&mut self, key: &[u8]);
    /// Visit an RMW and its initial value.
    fn rmw(&mut self, key: &[u8], initial: &[u8]);
    /// Visit a put including its reserved capacity.
    fn put_with_min_capacity(&mut self, key: &[u8], value: &[u8], _capacity: usize) {
        self.put(key, value);
    }
    /// Visit a delete including its tombstone policy.
    fn delete_with_options(&mut self, key: &[u8], _options: DeleteOptions) {
        self.delete(key);
    }
    /// Visit an RMW including its creation policy and reserved capacity.
    fn rmw_with_options(
        &mut self,
        key: &[u8],
        initial: &[u8],
        _options: RmwOptions,
        _capacity: usize,
    ) {
        self.rmw(key, initial);
    }
    /// Visit an opaque typed operation at its zero-based position.
    fn custom_op(&mut self, _op_index: usize) {}
}

pub(super) trait Update: Reusable {
    fn apply(&self, bytes: &[u8]) -> Vec<u8>;
}

impl<F: Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static> Update for Slot<F> {
    fn apply(&self, bytes: &[u8]) -> Vec<u8> {
        self(bytes)
    }
}

/// A supported inline byte value for [`WriteBatch`]. The two layouts are
/// [`SpanByte`] and [`AtomicSpanByte`].
pub trait SpanByteValue: Value + sealed::Bytes {}

mod sealed {
    use super::*;

    pub trait Bytes: Sized {
        fn write(bytes: &[u8], capacity: usize, slot: ValueSlot<'_, Self>);
        unsafe fn transform(value: *const Self, f: &dyn Fn(&[u8]) -> Vec<u8>) -> Vec<u8>;
        unsafe fn put_atomic(
            value: *const Self,
            bytes: &[u8],
            min_capacity: usize,
            generation: Option<u64>,
        ) -> bool;
    }
}

impl SpanByteValue for SpanByte {}
impl sealed::Bytes for SpanByte {
    fn write(bytes: &[u8], _: usize, slot: ValueSlot<'_, Self>) {
        Self::write_into(bytes, slot);
    }
    unsafe fn transform(value: *const Self, f: &dyn Fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
        // SAFETY: the caller supplies the protected, complete immutable allocation.
        f(unsafe { Self::as_bytes_ptr(value) })
    }
    unsafe fn put_atomic(_: *const Self, _: &[u8], _: usize, _: Option<u64>) -> bool {
        false
    }
}

impl SpanByteValue for AtomicSpanByte {}
impl sealed::Bytes for AtomicSpanByte {
    fn write(bytes: &[u8], capacity: usize, slot: ValueSlot<'_, Self>) {
        Self::write_into(bytes, capacity.max(bytes.len()), slot);
    }
    unsafe fn transform(value: *const Self, f: &dyn Fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
        // SAFETY: the caller supplies the full protected allocation.
        f(&unsafe { Self::snapshot_ptr(value) })
    }
    unsafe fn put_atomic(
        value: *const Self,
        bytes: &[u8],
        min_capacity: usize,
        generation: Option<u64>,
    ) -> bool {
        // SAFETY: the complete mutable allocation is protected. Only a
        // fitting update may modify the generation before publication.
        unsafe {
            (*value).capacity() >= min_capacity.max(bytes.len())
                && Self::try_update_matching(value, bytes, generation)
        }
    }
}

type Transform<'a> = dyn Fn(&[u8]) -> Vec<u8> + 'a;
pub(super) struct ByteApi<K: 'static, V> {
    pub(super) write_key: unsafe fn(&[u8], *mut K),
    pub(super) write: fn(&[u8], usize, ValueSlot<'_, V>),
    pub(super) transform: unsafe fn(*const V, &Transform<'_>) -> Vec<u8>,
    pub(super) put_atomic: unsafe fn(*const V, &[u8], usize, Option<u64>) -> bool,
}

impl<V: SpanByteValue> WriteBatch<SpanByteKey, V> {
    const BYTES: ByteApi<SpanByteKey, V> = ByteApi {
        write_key: write_span_key,
        write: V::write,
        transform: V::transform,
        put_atomic: V::put_atomic,
    };

    /// Append a put, copying both slices into the arena.
    pub fn put(&mut self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) {
        self.push_bytes(Kind::Put, key.as_ref(), value.as_ref(), 0, 0);
    }

    /// Append a delete with the default tombstone policy. A single-tier
    /// store can check disk key prefixes asynchronously to skip a missing key.
    pub fn delete(&mut self, key: impl AsRef<[u8]>) {
        self.delete_with_options(key, DeleteOptions::default());
    }

    /// Append a delete. F2 always forces the tombstone.
    pub fn delete_with_options(&mut self, key: impl AsRef<[u8]>, options: DeleteOptions) {
        self.push_bytes(Kind::Delete(options), key.as_ref(), &[], 0, 0);
    }

    /// Transform the old bytes or write `initial` on a miss. The transform
    /// can be retried on contention and should be free of external effects.
    pub fn rmw(
        &mut self,
        key: impl AsRef<[u8]>,
        initial: impl AsRef<[u8]>,
        update: impl Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static,
    ) {
        self.rmw_with_options(key, initial, update, RmwOptions::default());
    }

    /// Append a byte RMW with a configurable creation policy.
    pub fn rmw_with_options(
        &mut self,
        key: impl AsRef<[u8]>,
        initial: impl AsRef<[u8]>,
        update: impl Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static,
        options: RmwOptions,
    ) {
        let index = self.push_update(update);
        self.push_bytes(Kind::Rmw(options), key.as_ref(), initial.as_ref(), 0, index);
    }

    fn push_update(&mut self, update: impl Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static) -> u32 {
        let index = self.updates.push(update, |slot| Arc::new(slot));
        u32::try_from(index).expect("too many byte RMW operations")
    }

    fn push_bytes(&mut self, kind: Kind, key: &[u8], value: &[u8], capacity: usize, update: u32) {
        let offset = self.arena.len();
        self.byte_api = Some(&Self::BYTES);
        self.ops.push(Descriptor {
            kind,
            offset,
            custom: false,
            key_bytes: u32::try_from(key.len()).expect("batch key exceeds u32::MAX"),
            value_bytes: u32::try_from(value.len()).expect("batch value exceeds u32::MAX"),
            capacity: u32::try_from(capacity).unwrap_or(u32::MAX),
            update,
        });
        self.arena.extend_from_slice(key);
        self.arena.extend_from_slice(value);
    }

    /// Visit operations in insertion order, including overwritten operations.
    pub fn iterate(&self, handler: &mut impl WriteBatchHandler) {
        for (i, op) in self.ops.iter().enumerate() {
            if op.custom {
                handler.custom_op(i);
                continue;
            }
            let (key, value) = self.byte_slices(i);
            match op.kind {
                Kind::Put => handler.put_with_min_capacity(key, value, op.capacity as usize),
                Kind::Delete(options) => handler.delete_with_options(key, options),
                Kind::Rmw(options) => {
                    handler.rmw_with_options(key, value, options, op.capacity as usize)
                }
            }
        }
    }
}

impl WriteBatch<SpanByteKey, AtomicSpanByte> {
    /// Reserve at least `capacity` payload bytes when storing this value.
    pub fn put_with_min_capacity(
        &mut self,
        key: impl AsRef<[u8]>,
        value: impl AsRef<[u8]>,
        capacity: usize,
    ) {
        self.push_bytes(Kind::Put, key.as_ref(), value.as_ref(), capacity, 0);
    }

    /// Append an RMW with room for subsequent in-place updates.
    pub fn rmw_with_min_capacity(
        &mut self,
        key: impl AsRef<[u8]>,
        initial: impl AsRef<[u8]>,
        update: impl Fn(&[u8]) -> Vec<u8> + Send + Sync + 'static,
        capacity: usize,
    ) {
        let index = self.push_update(update);
        self.push_bytes(
            Kind::Rmw(RmwOptions::default()),
            key.as_ref(),
            initial.as_ref(),
            capacity,
            index,
        );
    }
}
