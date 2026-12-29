//! Ordered, reusable write batches for byte keys and typed contexts.
//!
//! Byte operands share an arena. The descriptor stream keeps the original
//! order for iteration and save points, even when submission folds duplicate
//! keys. Custom contexts are cloned for execution and never receive individual
//! completion callbacks.

mod bytes;
mod context;
mod slots;
mod submit;

pub use bytes::{SpanByteValue, WriteBatchHandler};
pub use submit::{BatchHandle, BatchSubmit, WalWriteMode, WriteBatchError, WriteOptions};

use super::{
    DeleteContext, DeleteOptions, Key, RmwContext, RmwOptions, SpanByte, SpanByteKey,
    UpsertContext, Value,
};
use bytes::{ByteApi, Update};
pub(crate) use context::BatchValue;
use context::{Custom, Delete, Put, Rmw};
use slots::{Slot, Slots};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Put,
    Delete(DeleteOptions),
    Rmw(RmwOptions),
}

#[derive(Clone, Copy)]
struct Descriptor {
    kind: Kind,
    // Byte operations store the starting offset in the arena. Custom
    // operations store an index in the context table instead.
    offset: usize,
    key_bytes: u32,
    value_bytes: u32,
    capacity: u32,
    update: u32,
    custom: bool,
}

#[derive(Clone, Copy)]
struct SavePoint {
    ops: usize,
    bytes: usize,
    updates: usize,
    custom: usize,
}

/// An ordered set of puts, deletes and read-modify-writes submitted with one
/// session serial number. The default types are [`SpanByteKey`] and [`SpanByte`].
///
/// A batch may be built on another thread. Submission leaves the input intact,
/// even on [`BatchSubmit::Pending`]. Use [`Self::clear`] to reuse its storage.
/// Both [`crate::Session::write`] and [`crate::F2Session::write`] report
/// one completion for the entire batch. An RMW transform may run again
/// under contention, so it should have no external effects.
///
/// ```
/// use rasterkv::prelude::*;
///
/// # fn main() -> Result<(), WriteBatchError> {
/// let store = FasterKv::<SpanByteKey, SpanByte>::new(StoreConfig {
///     index_buckets: 64,
///     log: LogConfig { page_bits: 12, memory_pages: 4, mutable_fraction: 0.5 },
///     ..StoreConfig::default()
/// });
/// let mut session = store.start_session();
/// let mut batch = WriteBatch::new();
/// batch.put("count", [2]);
/// batch.rmw("count", [1], |v| vec![v[0] + 1]);
/// batch.put("state", "ready");
/// let result = session.write(&mut batch, 1)?;
/// batch.clear();
/// if result.is_pending() {
///     session.complete_pending(true);
/// }
/// assert_eq!(result.status(), Status::Ok);
/// # Ok(())
/// # }
/// ```
pub struct WriteBatch<K: Key = SpanByteKey, V: Value = SpanByte> {
    arena: Vec<u8>,
    ops: Vec<Descriptor>,
    updates: Slots<dyn Update>,
    contexts: Slots<dyn Custom<K, V>>,
    save_points: Vec<SavePoint>,
    byte_api: Option<&'static ByteApi<K, V>>,
}

impl<K: Key, V: Value> Default for WriteBatch<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Key, V: Value> WriteBatch<K, V> {
    /// Create an empty batch without allocating.
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Reserve space for at least `bytes` bytes of key and value payloads.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            arena: Vec::with_capacity(bytes),
            ops: Vec::new(),
            updates: Slots::default(),
            contexts: Slots::default(),
            save_points: Vec::new(),
            byte_api: None,
        }
    }

    /// Number of operations in insertion order, before same-key folding.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether there are no operations to submit.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Bytes in the packed byte arena, excluding descriptors and custom contexts.
    pub fn data_size(&self) -> usize {
        self.arena.len()
    }

    /// Remove all operations and save points, retaining reusable capacity.
    pub fn clear(&mut self) {
        self.save_points.clear();
        self.ops.clear();
        self.arena.clear();
        self.contexts.truncate(0);
        self.updates.truncate(0);
    }

    /// Remember the current prefix in constant time.
    pub fn set_save_point(&mut self) {
        self.save_points.push(SavePoint {
            ops: self.ops.len(),
            bytes: self.arena.len(),
            updates: self.updates.len(),
            custom: self.contexts.len(),
        });
    }

    /// Restore and remove the most recent save point.
    pub fn rollback_to_save_point(&mut self) -> Result<(), WriteBatchError> {
        let point = self.save_points.pop().ok_or(WriteBatchError::NoSavePoint)?;
        self.ops.truncate(point.ops);
        self.arena.truncate(point.bytes);
        self.contexts.truncate(point.custom);
        self.updates.truncate(point.updates);
        Ok(())
    }

    /// Remove the latest save point without discarding operations.
    pub fn pop_save_point(&mut self) -> Result<(), WriteBatchError> {
        self.save_points
            .pop()
            .map(|_| ())
            .ok_or(WriteBatchError::NoSavePoint)
    }

    /// Add a typed upsert. Only the batch receives a completion result.
    pub fn upsert_context<C>(&mut self, ctx: C)
    where
        C: UpsertContext<K, V> + Send + Sync + Clone + 'static,
    {
        self.push_custom(Kind::Put, Put(ctx));
    }

    /// Add a typed delete with default options.
    pub fn delete_context<C>(&mut self, ctx: C)
    where
        C: DeleteContext<K> + Send + Sync + Clone + 'static,
    {
        self.delete_context_with_options(ctx, DeleteOptions::default());
    }

    /// Add a typed delete. F2 always forces the tombstone.
    pub fn delete_context_with_options<C>(&mut self, ctx: C, options: DeleteOptions)
    where
        C: DeleteContext<K> + Send + Sync + Clone + 'static,
    {
        self.push_custom(Kind::Delete(options), Delete(ctx));
    }

    /// Add a typed read-modify-write, creating a value on a miss.
    pub fn rmw_context<C>(&mut self, ctx: C)
    where
        C: RmwContext<K, V> + Send + Sync + Clone + 'static,
    {
        self.rmw_context_with_options(ctx, RmwOptions::default());
    }

    /// Add a typed read-modify-write with a configurable creation policy.
    pub fn rmw_context_with_options<C>(&mut self, ctx: C, options: RmwOptions)
    where
        C: RmwContext<K, V> + Send + Sync + Clone + 'static,
    {
        self.push_custom(Kind::Rmw(options), Rmw(ctx));
    }

    fn push_custom<C: 'static>(&mut self, kind: Kind, ctx: C)
    where
        Slot<C>: Custom<K, V>,
    {
        let offset = self.contexts.push(ctx, |slot| Arc::new(slot));
        self.ops.push(Descriptor {
            kind,
            offset,
            custom: true,
            key_bytes: 0,
            value_bytes: 0,
            capacity: 0,
            update: 0,
        });
    }

    /// Retain just the input needed to retry a suspended submission.
    pub(crate) fn pending_copy(&self) -> Self {
        Self {
            arena: self.arena.clone(),
            ops: self.ops.clone(),
            updates: self.updates.pending_copy(),
            contexts: self.contexts.pending_copy(),
            save_points: Vec::new(),
            byte_api: self.byte_api,
        }
    }

    pub(crate) fn kind(&self, index: usize) -> Kind {
        self.ops[index].kind
    }

    fn custom(&self, index: usize) -> Option<&dyn Custom<K, V>> {
        let op = self.ops[index];
        op.custom.then(|| self.contexts.get(op.offset))
    }

    fn byte_slices(&self, index: usize) -> (&[u8], &[u8]) {
        let op = self.ops[index];
        debug_assert!(!op.custom);
        let end = op.offset + op.key_bytes as usize;
        (
            &self.arena[op.offset..end],
            &self.arena[end..end + op.value_bytes as usize],
        )
    }
}

#[cfg(test)]
mod tests;
