//! Type erasure is confined to typed requests. A borrowed byte post-image
//! stays in the arena until a custom context needs a native inline value.
use super::slots::{Reusable, Slot};
use super::{Kind, WriteBatch};
use crate::types::record::{AlignedUninitBlock, Layout};
use crate::types::{
    DeleteContext, Key, KeyContext, RmwContext, UpsertContext, Value, ValueSlot, faster_hash,
};
use std::marker::PhantomData;

pub(super) trait Custom<K: Key, V: Value>: Reusable {
    fn key(&self) -> &dyn KeyContext<K>;
    fn initial_size(&self) -> u32;
    /// # Safety
    /// A source must be a complete protected value, including its inline tail.
    unsafe fn stage(&self, old: Option<*const V>, limit: u32) -> Result<InlineValue<V>, u32>;
    /// # Safety
    /// The caller must hold a protected mutable record.
    unsafe fn try_atomic(&self, value: *const V) -> bool;
}

pub(super) struct Put<C>(pub C);
pub(super) struct Delete<C>(pub C);
pub(super) struct Rmw<C>(pub C);

impl<K: Key, V: Value, C: UpsertContext<K, V> + Clone + Send + Sync + 'static> Custom<K, V>
    for Slot<Put<C>>
{
    fn key(&self) -> &dyn KeyContext<K> {
        &self.0
    }
    fn initial_size(&self) -> u32 {
        self.0.value_size()
    }
    unsafe fn stage(&self, _: Option<*const V>, limit: u32) -> Result<InlineValue<V>, u32> {
        let mut ctx = self.0.clone();
        InlineValue::new(ctx.value_size(), limit, |slot| ctx.put(slot))
    }
    unsafe fn try_atomic(&self, value: *const V) -> bool {
        // SAFETY: the caller protects a complete mutable record.
        unsafe { self.0.clone().put_atomic_ptr(value) }
    }
}

impl<K: Key, V: Value, C: DeleteContext<K> + Send + Sync + 'static> Custom<K, V>
    for Slot<Delete<C>>
{
    fn key(&self) -> &dyn KeyContext<K> {
        &self.0
    }
    fn initial_size(&self) -> u32 {
        self.0.value_size().unwrap_or(size_of::<V>() as u32)
    }
    unsafe fn stage(&self, _: Option<*const V>, _: u32) -> Result<InlineValue<V>, u32> {
        unreachable!("deletes have no live post-image")
    }
    unsafe fn try_atomic(&self, _: *const V) -> bool {
        unreachable!("deletes update the record header")
    }
}

impl<K: Key, V: Value, C: RmwContext<K, V> + Clone + Send + Sync + 'static> Custom<K, V>
    for Slot<Rmw<C>>
{
    fn key(&self) -> &dyn KeyContext<K> {
        &self.0
    }
    fn initial_size(&self) -> u32 {
        self.0.initial_value_size()
    }
    unsafe fn stage(&self, old: Option<*const V>, limit: u32) -> Result<InlineValue<V>, u32> {
        let mut ctx = self.0.clone();
        if let Some(old) = old {
            // SAFETY: the caller protects the complete source through both calls.
            let size = unsafe { ctx.copy_value_size_ptr(old) };
            InlineValue::new(size, limit, |slot| {
                // SAFETY: the slot matches the size reported for this source.
                unsafe { ctx.rmw_copy_ptr(old, slot) }
            })
        } else {
            InlineValue::new(ctx.initial_value_size(), limit, |slot| {
                ctx.rmw_initial(slot)
            })
        }
    }
    unsafe fn try_atomic(&self, value: *const V) -> bool {
        // SAFETY: the caller protects a complete mutable record.
        unsafe { self.0.clone().rmw_atomic_ptr(value) }
    }
}

/// Owned, full-provenance staging for types with arbitrary inline tails.
pub(crate) struct InlineValue<V> {
    words: Vec<AlignedUninitBlock>,
    size: u32,
    _type: PhantomData<V>,
}

impl<V: Value> InlineValue<V> {
    fn new(size: u32, limit: u32, write: impl FnOnce(ValueSlot<'_, V>)) -> Result<Self, u32> {
        if size > limit {
            return Err(size);
        }
        let mut words = AlignedUninitBlock::alloc_bytes(size as usize);
        // SAFETY: the 64-byte aligned allocation covers this exact value size.
        write(unsafe { ValueSlot::new(words.as_mut_ptr().cast(), size) });
        Ok(Self {
            words,
            size,
            _type: PhantomData,
        })
    }

    fn as_ptr(&mut self) -> *const V {
        self.words.as_mut_ptr().cast()
    }

    fn write(&self, mut slot: ValueSlot<'_, V>) {
        assert_eq!(slot.len(), self.size);
        // SAFETY: the complete, initialized value is relocatable by the Value
        // contract. The destination is exclusive and disjoint.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.words.as_ptr().cast::<u8>(),
                slot.as_mut_ptr().cast(),
                self.size as usize,
            );
        }
    }
}

/// The final value or one intermediate value of a same-key chain.
pub(crate) enum BatchValue<V> {
    Input(usize),
    Bytes(Vec<u8>, u32),
    Native(InlineValue<V>),
}

impl<K: Key, V: Value> WriteBatch<K, V> {
    pub(crate) fn key_size(&self, i: usize) -> u32 {
        self.custom(i).map_or_else(
            || self.ops[i].key_bytes.saturating_add(4),
            |c| c.key().key_size(),
        )
    }

    pub(crate) fn key_hash(&self, i: usize) -> u64 {
        self.custom(i).map_or_else(
            || faster_hash(self.byte_slices(i).0),
            |c| c.key().key_hash(),
        )
    }

    /// # Safety
    /// `dst` must be aligned and writable for `key_size(i)` bytes.
    pub(crate) unsafe fn write_key(&self, i: usize, dst: *mut K) {
        let () = Layout::<K, V>::ALIGN_OK;
        if let Some(c) = self.custom(i) {
            // SAFETY: the caller supplies the full aligned key allocation.
            unsafe { c.key().write_key(dst) }
        } else {
            // SAFETY: only the SpanByteKey API can add a byte descriptor.
            unsafe { (self.byte_api.unwrap().write_key)(self.byte_slices(i).0, dst) }
        }
    }

    pub(crate) fn initial_size(&self, i: usize) -> u32 {
        self.custom(i).map_or_else(
            || {
                let op = self.ops[i];
                (size_of::<V>() as u32).saturating_add(op.value_bytes.max(op.capacity))
            },
            Custom::initial_size,
        )
    }

    pub(crate) fn value_size(&self, value: &BatchValue<V>) -> u32 {
        match value {
            BatchValue::Input(i) => self.initial_size(*i),
            BatchValue::Bytes(bytes, cap) => (size_of::<V>() as u32)
                .saturating_add(u32::try_from(bytes.len()).unwrap_or(u32::MAX).max(*cap)),
            BatchValue::Native(v) => v.size,
        }
    }

    fn bytes_of<'a>(&'a self, value: &'a BatchValue<V>) -> (&'a [u8], u32) {
        match value {
            BatchValue::Input(i) => (self.byte_slices(*i).1, self.ops[*i].capacity),
            BatchValue::Bytes(bytes, cap) => (bytes, *cap),
            BatchValue::Native(_) => unreachable!("native values use their own layout"),
        }
    }

    pub(crate) fn write_value(&self, value: &BatchValue<V>, slot: ValueSlot<'_, V>) {
        if let BatchValue::Native(v) = value {
            v.write(slot);
        } else {
            let (bytes, capacity) = self.bytes_of(value);
            (self.byte_api.unwrap().write)(bytes, capacity as usize, slot)
        }
    }

    /// Stage one live output. An intra-batch value takes precedence over the
    /// protected external source. A put or an initial RMW has no source.
    ///
    /// # Safety
    /// Any external source must be complete and protected for this call.
    pub(crate) unsafe fn stage_value(
        &self,
        i: usize,
        old: Option<*const V>,
        previous: Option<&mut BatchValue<V>>,
        limit: u32,
    ) -> Result<BatchValue<V>, u32> {
        let op = self.ops[i];
        if let Some(ctx) = self.custom(i) {
            let mut inline;
            let source = match previous {
                Some(BatchValue::Native(v)) => Some(v.as_ptr()),
                Some(value) => {
                    inline = InlineValue::new(self.value_size(value), limit, |slot| {
                        self.write_value(value, slot)
                    })?;
                    Some(inline.as_ptr())
                }
                None => old,
            };
            // SAFETY: the external allocation or staged buffer stays live.
            return unsafe { ctx.stage(source, limit) }.map(BatchValue::Native);
        }
        if matches!(op.kind, Kind::Put) || (old.is_none() && previous.is_none()) {
            return Ok(BatchValue::Input(i));
        }
        let update = self.updates.get(op.update as usize);
        let transform = |bytes: &[u8]| update.apply(bytes);
        let mut capacity = op.capacity;
        let next = match previous {
            Some(BatchValue::Native(v)) => {
                // SAFETY: the typed operation initialized this full byte value.
                unsafe { (self.byte_api.unwrap().transform)(v.as_ptr(), &transform) }
            }
            Some(value) => {
                let (bytes, reserved) = self.bytes_of(value);
                capacity = capacity.max(reserved);
                transform(bytes)
            }
            None => {
                // SAFETY: the caller protects the complete external value.
                unsafe { (self.byte_api.unwrap().transform)(old.unwrap(), &transform) }
            }
        };
        Ok(BatchValue::Bytes(next, capacity))
    }

    pub(crate) fn is_custom(&self, index: usize) -> bool {
        self.ops[index].custom
    }

    /// # Safety
    /// The caller protects a complete mutable allocation for this single-key
    /// operation, with CPR and any necessary stripe guard held.
    pub(crate) unsafe fn try_atomic(
        &self,
        i: usize,
        value: *const V,
        staged: Option<(&BatchValue<V>, Option<u64>)>,
    ) -> bool {
        if let Some(c) = self.custom(i) {
            // SAFETY: the caller supplies a complete mutable allocation.
            return unsafe { c.try_atomic(value) };
        }
        let (image, generation) = staged.expect("staged byte update");
        let (bytes, cap) = self.bytes_of(image);
        // SAFETY: only matching byte types can install this private dispatch
        // table. The caller protects the entire record through the update.
        unsafe { (self.byte_api.unwrap().put_atomic)(value, bytes, cap as usize, generation) }
    }
}
