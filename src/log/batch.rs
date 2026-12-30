//! Reserve the whole batch with one tail CAS. An epoch refresh after an
//! individual reservation could otherwise flush that unpublished record
//! while a later allocation waits for a free frame.

use super::{HybridLog, NewPageResult, TAIL_OFFSET_BITS};
use crate::types::address::Address;
use std::sync::atomic::Ordering;

impl HybridLog {
    /// The caller has validated nonzero aligned sizes and a packed footprint
    /// of at most `frames - 2` pages, excluding the initial partial page.
    /// On `Wait` no bytes were reserved and the caller may refresh the epoch.
    pub(crate) fn reserve_batch(
        &self,
        records: &mut [(u32, Address)],
        before_evict: impl Fn(Address, Address),
    ) -> NewPageResult {
        let mut word = self.tail.0.load(Ordering::Acquire);
        loop {
            let start = word >> TAIL_OFFSET_BITS;
            let mut page = start;
            let mut offset = word & ((1 << TAIL_OFFSET_BITS) - 1);
            for (size, address) in records.iter_mut() {
                let size = u64::from(*size);
                debug_assert!(
                    size > 0 && size <= self.page_size && size.is_multiple_of(self.record_align)
                );
                if offset + size > self.page_limit(page) {
                    page += 1;
                    offset = 0;
                    if page > Address::MAX_PAGE || size > self.page_limit(page) {
                        return NewPageResult::Exhausted;
                    }
                }
                *address = Address::new(page, offset);
                offset += size;
            }
            if page >= self.safe_head().page() + self.frames() {
                // Make room before claiming any bytes. The initial tail page
                // may have active writers, so only retire complete older pages.
                let needed = Address::new(page + 1 - self.frames(), 0);
                debug_assert!(needed.page() <= start);
                self.shift_read_only_to(needed);
                self.shift_head(needed, &before_evict);
                return NewPageResult::Wait;
            }
            for next in start + 1..=page {
                self.storage.ensure_frame(next);
            }
            let next = (page << TAIL_OFFSET_BITS) | offset;
            match self
                .tail
                .0
                .compare_exchange_weak(word, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    if page != start {
                        self.shift_boundaries(page, &before_evict);
                    }
                    return NewPageResult::Opened;
                }
                Err(observed) => word = observed,
            }
        }
    }
}
