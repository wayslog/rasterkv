//! Validate record layouts and reduce the ordered operation stream to one
//! chain per equal key. The input stays untouched for iteration and reuse.

use super::prefetch::Sources;
use crate::store::FasterKvCore;
use crate::store::wal_hook::WalStripeStamp;
use crate::types::batch::{BatchValue, Kind};
use crate::types::record::{AlignedUninitBlock, Layout};
use crate::types::{Address, AtomicSpanByte, Key, KeyContext, Value, WriteBatch, WriteBatchError};
use std::any::Any;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::rc::Rc;

/// A full inline key in the plan's shared, aligned arena. Pending reads only
/// clone the arena handle. No pointer into the caller's batch is retained.
pub(super) struct BatchKey<K> {
    words: Rc<Vec<AlignedUninitBlock>>,
    offset: usize,
    size: u32,
    pub(super) hash: u64,
    _type: PhantomData<K>,
}

impl<K> Clone for BatchKey<K> {
    fn clone(&self) -> Self {
        Self {
            words: self.words.clone(),
            offset: self.offset,
            size: self.size,
            hash: self.hash,
            _type: PhantomData,
        }
    }
}

impl<K> BatchKey<K> {
    fn ptr(&self) -> *const K {
        self.words
            .as_ptr()
            .cast::<u8>()
            .wrapping_add(self.offset)
            .cast()
    }
}

impl<K: Key> PartialEq for BatchKey<K> {
    fn eq(&self, other: &Self) -> bool {
        // SAFETY: both allocations contain complete immutable inline keys.
        unsafe { K::eq_ptr(self.ptr(), other.ptr()) }
    }
}

impl<K: Key> Eq for BatchKey<K> {}

impl<K> Hash for BatchKey<K> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

// SAFETY: the arena contains each key's full aligned allocation and never
// changes after construction. Comparisons and copies preserve tail provenance.
unsafe impl<K: Key> KeyContext<K> for BatchKey<K> {
    fn key(&self) -> &K {
        // SAFETY: this key's initialized header lives as long as the arena.
        unsafe { &*self.ptr() }
    }

    fn key_size(&self) -> u32 {
        self.size
    }

    fn key_hash(&self) -> u64 {
        self.hash
    }

    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: the engine provides the other complete allocation.
        unsafe { K::eq_ptr(self.ptr(), stored) }
    }

    unsafe fn write_key(&self, dst: *mut K) {
        // SAFETY: the destination is disjoint and sized for the whole key.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr().cast::<u8>(), dst.cast(), self.size as usize)
        }
    }
}

pub(super) struct Plan<K, V> {
    pub(super) items: Vec<Item<K, V>>,
    pub(super) single: bool,
    next: Vec<usize>,
    page: u32,
    limit: u64,
}

pub(super) struct Item<K, V> {
    pub(super) key: BatchKey<K>,
    pub(super) first: usize,
    pub(super) last: usize,
    /// An unforced delete without a later creating RMW needs a membership
    /// check. It never needs the previous value.
    pub(super) check_delete: bool,
    pub(super) sources: Sources<V>,
    pub(super) stamp: Option<WalStripeStamp>,
    pub(super) staged: Option<Staged<V>>,
    pub(super) published: bool,
}

pub(super) struct Staged<V> {
    pub(super) image: Option<BatchValue<V>>,
    pub(super) force: bool,
    pub(super) value_size: u32,
    pub(super) size: u32,
    pub(super) address: Option<Address>,
    pub(super) generation: Option<u64>,
}

impl<K, V> Item<K, V> {
    pub(super) fn invalidate(&mut self) {
        self.sources = Sources::default();
        self.staged = None;
    }
}

/// Page-end slack between records belongs to the batch footprint. An
/// initial partial page is covered by the log's two spare frames.
fn validate_window(
    sizes: impl Iterator<Item = u32>,
    page: u32,
    limit: u64,
) -> Result<(), WriteBatchError> {
    let mut bytes = 0u64;
    let page = u64::from(page);
    for size in sizes.map(u64::from) {
        if bytes % page + size > page {
            bytes = bytes.next_multiple_of(page);
        }
        bytes += size;
    }
    if bytes > limit {
        return Err(WriteBatchError::BatchTooLarge {
            batch_bytes: bytes,
            limit_bytes: limit,
        });
    }
    Ok(())
}

fn checked_size<K, V>(i: usize, key: u32, value: u32, page: u32) -> Result<u32, WriteBatchError> {
    let bytes = (Layout::<K, V>::value_offset(key) as u64 + u64::from(value))
        .next_multiple_of(Layout::<K, V>::RECORD_ALIGN as u64);
    if bytes > u64::from(page) {
        return Err(WriteBatchError::RecordTooLarge {
            op_index: i,
            record_bytes: u32::try_from(bytes).unwrap_or(u32::MAX),
            page_bytes: page,
        });
    }
    Ok(Layout::<K, V>::size(key, value))
}

impl<K: Key, V: Value> Plan<K, V> {
    pub(super) fn new(
        store: &FasterKvCore<K, V>,
        batch: &WriteBatch<K, V>,
        wal_limit: u64,
    ) -> Result<Self, WriteBatchError> {
        let page = store.hlog.page_size() as u32;
        let limit = (store.hlog.frames().saturating_sub(2).max(1) * u64::from(page)).min(wal_limit);
        let mut layout = Vec::with_capacity(batch.len());
        let mut bytes = 0;
        for i in 0..batch.len() {
            let key_size = batch.key_size(i);
            let size = checked_size::<K, V>(i, key_size, batch.initial_size(i), page)?;
            layout.push((bytes, key_size, size));
            bytes += (key_size as usize).next_multiple_of(align_of::<K>());
        }
        let mut words = AlignedUninitBlock::alloc_bytes(bytes);
        for (i, &(offset, _, _)) in layout.iter().enumerate() {
            // SAFETY: layout reserves this key's exact size and alignment in
            // the 64-byte aligned arena. No key is referenced until all exist.
            unsafe { batch.write_key(i, words.as_mut_ptr().cast::<u8>().add(offset).cast()) };
        }
        let words = Rc::new(words);
        let mut next = vec![usize::MAX; batch.len()];
        let mut keys = HashMap::with_capacity(batch.len());
        let mut items: Vec<Item<K, V>> = Vec::with_capacity(batch.len());
        for (i, &(offset, size, _)) in layout.iter().enumerate() {
            let key = BatchKey {
                words: words.clone(),
                offset,
                size,
                hash: batch.key_hash(i),
                _type: PhantomData,
            };
            let index = *keys.entry(key.clone()).or_insert(items.len());
            let check_delete = matches!(batch.kind(i), Kind::Delete(opts) if !opts.force_tombstone);
            if index == items.len() {
                items.push(Item {
                    key,
                    first: i,
                    last: i,
                    check_delete,
                    sources: Sources::default(),
                    stamp: None,
                    staged: None,
                    published: false,
                });
            } else {
                let item = &mut items[index];
                if let Kind::Rmw(options) = batch.kind(i) {
                    next[item.last] = i;
                    item.check_delete &= !options.create_if_not_exists;
                } else {
                    // Only RMW depends on the preceding value.
                    item.first = i;
                    item.check_delete = check_delete;
                }
                item.last = i;
            }
        }
        validate_window(items.iter().map(|it| layout[it.last].2), page, limit)?;
        Ok(Self {
            single: items.len() == 1,
            items,
            next,
            page,
            limit,
        })
    }

    pub(super) fn stage(
        &mut self,
        store: &FasterKvCore<K, V>,
        batch: &WriteBatch<K, V>,
        routed: bool,
    ) -> Result<(), WriteBatchError> {
        for item in &mut self.items {
            if item.published || item.staged.is_some() {
                continue;
            }
            let mut source = if matches!(batch.kind(item.first), Kind::Rmw(_)) {
                item.sources.value(store)
            } else {
                None
            };
            let generation = if store.active_wal().is_none() && item.sources.resident.is_some() {
                source.and_then(|value| {
                    // SAFETY: the epoch still protects the probed header.
                    let value = unsafe { &*value } as &dyn Any;
                    value
                        .downcast_ref::<AtomicSpanByte>()
                        .map(AtomicSpanByte::copy_generation)
                })
            } else {
                None
            };
            let mut image = None;
            let mut deletion = None;
            let mut index = item.first;
            let mut value_size = 0;
            let mut size = 0;
            let key_size = item.key.size;
            let limit = self.page - Layout::<K, V>::value_offset(key_size) as u32;
            while index != usize::MAX {
                match batch.kind(index) {
                    Kind::Delete(options) => {
                        let force = routed || options.force_tombstone;
                        if force || item.sources.present() {
                            deletion = Some(force);
                            value_size = batch.initial_size(index);
                            size = checked_size::<K, V>(index, key_size, value_size, self.page)?;
                        }
                    }
                    Kind::Rmw(options)
                        if !options.create_if_not_exists && image.is_none() && source.is_none() => {
                    }
                    _ => {
                        // SAFETY: the prefetch phase has resolved this complete
                        // value under the active epoch or in owned storage.
                        let staged = unsafe {
                            batch.stage_value(index, source.take(), image.as_mut(), limit)
                        }
                        .map_err(|bytes| {
                            checked_size::<K, V>(index, key_size, bytes, self.page).unwrap_err()
                        })?;
                        value_size = batch.value_size(&staged);
                        size = checked_size::<K, V>(index, key_size, value_size, self.page)?;
                        image = Some(staged);
                        deletion = None;
                    }
                }
                index = self.next[index];
            }
            if image.is_some() || deletion.is_some() {
                item.staged = Some(Staged {
                    image,
                    force: deletion.unwrap_or(false),
                    value_size,
                    size,
                    address: None,
                    generation,
                });
            }
        }
        validate_window(
            self.items
                .iter()
                .filter_map(|it| it.staged.as_ref().map(|s| s.size)),
            self.page,
            self.limit,
        )
    }
}
