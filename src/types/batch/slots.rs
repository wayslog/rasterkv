//! Reuse type-erased allocations across clear and rollback. A pending
//! submission can keep a shared slot alive while the builder is refilled.

use std::any::Any;
use std::ops::Deref;
use std::sync::Arc;

pub(super) trait Reusable: Send + Sync {
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn clear(&mut self);
}

pub(super) struct Slot<T> {
    value: Option<T>,
}

impl<T> Deref for Slot<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value.as_ref().expect("active batch operation")
    }
}

impl<T: Send + Sync + 'static> Reusable for Slot<T> {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn clear(&mut self) {
        self.value = None;
    }
}

pub(super) struct Slots<T: ?Sized> {
    slots: Vec<Option<Arc<T>>>,
    len: usize,
}

impl<T: ?Sized> Default for Slots<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
        }
    }
}

impl<T: Reusable + ?Sized> Slots<T> {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn push<C: 'static>(
        &mut self,
        value: C,
        erase: impl FnOnce(Slot<C>) -> Arc<T>,
    ) -> usize {
        let index = self.len;
        if self.slots.len() == index {
            self.slots.push(None);
        }
        let slot = &mut self.slots[index];
        if let Some(inner) = slot.as_mut().and_then(Arc::get_mut)
            && let Some(existing) = inner.as_any_mut().downcast_mut::<Slot<C>>()
        {
            existing.value = Some(value);
        } else {
            *slot = Some(erase(Slot { value: Some(value) }));
        }
        self.len += 1;
        index
    }

    pub(super) fn get(&self, index: usize) -> &T {
        self.slots[index].as_deref().expect("active batch slot")
    }

    pub(super) fn truncate(&mut self, len: usize) {
        for slot in &mut self.slots[len..self.len] {
            if let Some(operation) = slot.as_mut().and_then(Arc::get_mut) {
                operation.clear();
            } else {
                *slot = None;
            }
        }
        self.len = len;
    }

    pub(super) fn pending_copy(&self) -> Self {
        Self {
            slots: self.slots[..self.len].to_vec(),
            len: self.len,
        }
    }
}
