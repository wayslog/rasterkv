//! In-memory hybrid log (FASTER `persistent_memory_malloc.h`).
//!
//! Pages live in a power-of-two ring of frames allocated eagerly or lazily on
//! demand, so `get(address)` is one shift, mask, relaxed load, and add. The
//! tail is a packed `page:23 | offset:41` word advanced by bounded reservations.
//! Boundary shifts run as epoch actions so that no protected session can still
//! use a closed frame.

mod batch;
mod flusher;
pub mod read_cache;
mod storage;
#[cfg(test)]
mod tests;

pub(crate) use storage::HybridLogStorage;

use crate::common::epoch::LightEpoch;
use crate::device::Device;
use crate::device::buffer_pool::AlignedBufferPool;
use crate::types::address::{Address, AtomicAddress};
use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError};

const TAIL_OFFSET_BITS: u32 = 41;
pub use crate::types::record::FIRST_VALID_OFFSET;

#[derive(Clone, Copy, Debug)]
pub struct LogConfig {
    /// log2 of the page size; at most `Address::OFFSET_BITS`.
    pub page_bits: u32,
    /// In-memory page frames; rounded up to a power of two, at least 4.
    pub memory_pages: u64,
    /// Fraction of in-memory pages that stay mutable.
    pub mutable_fraction: f64,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            page_bits: Address::OFFSET_BITS,
            memory_pages: 8,
            mutable_fraction: 0.9,
        }
    }
}

impl LogConfig {
    /// Validates page geometry, frame ring capacity, and mutable fraction before
    /// constructing a hybrid log.
    pub fn validate(&self) -> std::io::Result<()> {
        if !(12..=Address::OFFSET_BITS).contains(&self.page_bits) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "page_bits must be between 12 and {}, got {}",
                    Address::OFFSET_BITS,
                    self.page_bits
                ),
            ));
        }
        if self.memory_pages < 4
            || self
                .memory_pages
                .checked_next_power_of_two()
                .is_none_or(|n| n > Address::MAX_PAGE + 1)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "memory_pages must be between 4 and {}, got {}",
                    Address::MAX_PAGE + 1,
                    self.memory_pages
                ),
            ));
        }
        if !self.mutable_fraction.is_finite() || !(0.0..=1.0).contains(&self.mutable_fraction) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "mutable_fraction must be finite and in 0.0..=1.0, got {}",
                    self.mutable_fraction
                ),
            ));
        }
        Ok(())
    }
}

/// Result of attempting to open the next page after `old_page`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NewPageResult {
    /// Page `old_page + 1` is open (or was already opened concurrently).
    Opened,
    /// Target frame is still in use (`safe_head` must advance before opening).
    Wait,
    /// Reached [`Address::MAX_PAGE`]; no further pages can be allocated.
    Exhausted,
}

pub(crate) enum Allocation {
    Ok(Address),
    /// The tail page is full; this caller must open `page + 1`.
    PageFull(u64),
    /// Another caller is opening `page + 1`.
    Retry(u64),
}

#[repr(align(128))]
struct Padded<T>(T);

/// An address-ordered log with epoch-protected page storage.
pub(crate) struct HybridLog {
    /// Inline pointer to `frame_mask + 1` atomic frame slots owned by `storage`.
    frames: NonNull<AtomicPtr<u8>>,
    frame_mask: u64,
    page_size: u64,
    mutable_pages: u64,
    tail: Padded<AtomicU64>,
    pub(crate) begin: AtomicAddress,
    pub(crate) head: AtomicAddress,
    pub(crate) read_only: AtomicAddress,
    page_bits: u32,
    record_align: u64,
    pub(crate) storage: Arc<HybridLogStorage>,
    pub(super) epoch: Arc<LightEpoch>,
    pub(super) device: Arc<dyn Device>,
}

// SAFETY: the inline frame pointers borrow pages owned by storage, which the
// handle retains. Moving the handle does not move pages or callback state.
// Page mutation uses the same epoch and publication protocol as storage.
unsafe impl Send for HybridLog {}
// SAFETY: shared page access follows that protocol; inline boundaries and the
// tail are atomic, and the frame table and page geometry are immutable.
unsafe impl Sync for HybridLog {}

impl HybridLog {
    /// Creates a hybrid log with lazy frame allocation (`pre_allocate = false`).
    #[cfg(test)]
    pub(crate) fn new(config: LogConfig, epoch: Arc<LightEpoch>, device: Arc<dyn Device>) -> Self {
        Self::with_pre_allocate(config, false, epoch, device)
    }

    /// Creates a hybrid log, allocating all frames upfront when `pre_allocate`
    /// is true or allocating pages 0 and 1 initially and remaining frames
    /// lazily as pages open or recover.
    #[cfg(test)]
    pub(crate) fn with_pre_allocate(
        config: LogConfig,
        pre_allocate: bool,
        epoch: Arc<LightEpoch>,
        device: Arc<dyn Device>,
    ) -> Self {
        Self::with_alignment(config, pre_allocate, 8, epoch, device)
    }

    /// Creates a hybrid log enforcing `record_align` (a power of two in `8..=64`).
    pub(crate) fn with_alignment(
        config: LogConfig,
        pre_allocate: bool,
        record_align: u64,
        epoch: Arc<LightEpoch>,
        device: Arc<dyn Device>,
    ) -> Self {
        assert!((12..=Address::OFFSET_BITS).contains(&config.page_bits));
        assert!(
            (8..=FIRST_VALID_OFFSET).contains(&record_align) && record_align.is_power_of_two(),
            "record_align must be a power of two in 8..=64"
        );
        let frames_len = config.memory_pages.max(4).next_power_of_two();
        let page_size = 1u64 << config.page_bits;
        let frames_box: Box<[AtomicPtr<u8>]> = (0..frames_len as usize)
            .map(|_| AtomicPtr::new(std::ptr::null_mut()))
            .collect();
        let frames = NonNull::new(Box::into_raw(frames_box).cast::<AtomicPtr<u8>>())
            .expect("non-empty frame table");
        // Opening page T+1 needs the head at T+2-frames, and the head never
        // passes the read-only boundary at T-mutable_pages, so at least two
        // frames must stay immutable.
        let mutable_pages =
            ((frames_len as f64 * config.mutable_fraction) as u64).clamp(1, frames_len - 2);
        let start = Address::new(0, FIRST_VALID_OFFSET);
        let storage = Arc::new(HybridLogStorage {
            frames,
            frame_mask: frames_len - 1,
            page_size,
            safe_head: AtomicAddress::new(start),
            safe_read_only: AtomicAddress::new(start),
            flushed_until: AtomicAddress::new(start),
            page_bits: config.page_bits,
            completed_flushes: Default::default(),
            flush_order: Default::default(),
            head_order: Default::default(),
            alloc_order: Default::default(),
            pending_flushes: AtomicU64::new(0),
            flush_failed: Default::default(),
            pool: AlignedBufferPool::new(),
            recovery_written: false,
        });
        // Allocate frames after constructing `storage` so an OOM panic drops
        // `storage` and frees every previously allocated frame.
        let initial_frames = if pre_allocate { frames_len } else { 2 };
        for page in 0..initial_frames {
            storage.ensure_frame(page);
        }
        Self {
            frames,
            frame_mask: frames_len - 1,
            page_size,
            mutable_pages,
            tail: Padded(AtomicU64::new(FIRST_VALID_OFFSET)),
            begin: AtomicAddress::new(start),
            head: AtomicAddress::new(start),
            read_only: AtomicAddress::new(start),
            page_bits: config.page_bits,
            record_align,
            storage,
            epoch,
            device,
        }
    }

    pub(super) fn frame_layout(page_size: u64) -> Layout {
        Layout::from_size_align(page_size as usize, 4096).expect("page layout")
    }

    #[inline(always)]
    pub(crate) fn page_size(&self) -> u64 {
        self.page_size
    }

    #[inline(always)]
    fn page_limit(&self, page: u64) -> u64 {
        if page >= Address::MAX_PAGE {
            self.page_size - self.record_align
        } else {
            self.page_size
        }
    }

    #[inline(always)]
    pub(crate) fn safe_head(&self) -> Address {
        self.storage.safe_head.load()
    }

    #[inline(always)]
    pub(crate) fn safe_read_only(&self) -> Address {
        self.storage.safe_read_only.load()
    }

    #[inline(always)]
    pub(crate) fn flushed_until(&self) -> Address {
        self.storage.flushed_until.load()
    }

    #[inline(always)]
    pub(crate) fn is_direct_device(&self) -> bool {
        self.device.is_direct()
    }

    /// Pointer to the bytes at `address`.
    ///
    /// Computing the pointer is safe for any address. Dereferencing it requires
    /// an in-page offset and epoch protection after checking `address >= head`;
    /// the frame then stays valid until the next refresh.
    #[inline(always)]
    pub(crate) fn get(&self, address: Address) -> *mut u8 {
        let idx = (address.page() & self.frame_mask) as usize;
        // SAFETY: `self.frames` points to `self.frame_mask + 1` initialized
        // `AtomicPtr<u8>` slots owned by `self.storage`, so `idx` is in bounds.
        // Every live address in `[head, tail)` was published after an Acquire/
        // Release synchronization chain from `ensure_frame` (via `tail`, index
        // entries, or read-only boundaries), so `Relaxed` observes the non-null
        // frame pointer and its initial zeroing by write-read coherence.
        // Non-dereferencing callers (such as `prefetch_for_write`) remain
        // race-free even when observing a slot being lazily initialized.
        let frame = unsafe { (&*self.frames.as_ptr().add(idx)).load(Ordering::Relaxed) };
        frame.wrapping_add(address.offset() as usize)
    }

    /// Bring a resident header closer while the index callback is queued.
    /// The eventual read still checks the log bounds under its own epoch.
    #[inline(always)]
    pub(crate) fn prefetch_for_read(&self, address: Address, min_size: usize) {
        let ptr = self.get(address);
        crate::common::prefetch_read(ptr);
        // A key or value can start on the next cache line. Overlap its
        // load with the deferred callback without scanning a large value.
        if (ptr.addr() & 63) + min_size > 64 {
            crate::common::prefetch_read(ptr.wrapping_add(64));
        }
    }

    /// Hints that the record at `address` is about to be updated, so its cache
    /// line is fetched once in exclusive state instead of shared then upgraded.
    /// Prefetches never fault, so any address is acceptable. A compiler fence
    /// keeps record loads after the hint without declaring that the hint
    /// modifies unrelated context memory.
    #[inline(always)]
    pub(crate) fn prefetch_for_write(&self, address: Address) {
        let ptr = self.get(address);
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        // SAFETY: PREFETCHW only hints the cache and never faults; it decodes
        // as a NOP on CPUs without PRFCHW.
        unsafe {
            std::arch::asm!("prefetchw [{0}]", in(reg) ptr, options(readonly, nostack, preserves_flags));
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: PRFM only hints the cache and never faults.
        unsafe {
            std::arch::asm!("prfm pstl1keep, [{0}]", in(reg) ptr, options(readonly, nostack, preserves_flags));
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
        let _ = ptr;
    }

    #[inline]
    /// Current tail. A full tail page reads as the start of the next page, so
    /// every position has a single representation; on [`Address::MAX_PAGE`] the
    /// usable limit is `page_size - record_align` so `tail()` never overflows
    /// `Address::MAX`.
    pub(crate) fn tail(&self) -> Address {
        let word = self.tail.0.load(Ordering::Acquire);
        let page = word >> TAIL_OFFSET_BITS;
        let offset = word & ((1 << TAIL_OFFSET_BITS) - 1);
        if page >= Address::MAX_PAGE {
            Address::new(
                Address::MAX_PAGE,
                offset.min(self.page_size - self.record_align),
            )
        } else if offset >= self.page_size {
            Address::new(page + 1, 0)
        } else {
            Address::new(page, offset)
        }
    }

    /// Reserves `size` bytes (a multiple of `record_align`) at the tail.
    #[inline]
    pub(crate) fn allocate(&self, size: u64) -> Allocation {
        debug_assert!(self.record_align.is_power_of_two());
        assert!(
            (size & (self.record_align - 1)) == 0 && size <= self.page_size,
            "record exceeds log page size or is unaligned"
        );
        let mut word = self.tail.0.load(Ordering::Acquire);
        loop {
            let page = word >> TAIL_OFFSET_BITS;
            let offset = word & ((1 << TAIL_OFFSET_BITS) - 1);
            let limit = self.page_limit(page);
            if offset > limit {
                return Allocation::Retry(page);
            }
            // Only the boundary-crossing reservation may exceed `limit`.
            // A failed frame wait never increments the packed offset again.
            let end = offset + size;
            match self.tail.0.compare_exchange_weak(
                word,
                word + size,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) if end <= limit => {
                    return Allocation::Ok(Address::new(page, offset));
                }
                Ok(_) => return Allocation::PageFull(page),
                Err(observed) => word = observed,
            }
        }
    }

    /// Reserves for the engine's bounded set of epoch participants using a
    /// compile-time-constant `align` (`Layout::<K, V>::RECORD_ALIGN as u64`)
    /// so alignment checks and `MAX_PAGE` limits constant-fold on the hot path.
    ///
    /// # Safety
    /// The caller must own a slot from this log's epoch and make at most one
    /// reservation at a time with that slot, keeping it reserved until this
    /// method returns. Rejected reservations are cancelled before returning,
    /// so unwinding or slot reuse cannot accumulate offsets on a closed page.
    /// Public callers without bounded slots must use the CAS in `allocate`.
    #[inline(always)]
    pub(crate) unsafe fn reserve_for_session_aligned(&self, size: u64, align: u64) -> Allocation {
        const {
            // Each of the bounded epoch slots (up to `MAX_CONFIGURABLE_SLOTS + HELPER_SLOTS`)
            // owns at most one outstanding reservation. Include the initial page and one
            // boundary-crossing public CAS: (4096 + 64 + 2) * 32 MiB << 2 TiB (41-bit offset).
            assert!(
                ((crate::common::epoch::MAX_CONFIGURABLE_SLOTS as u64
                    + crate::common::epoch::HELPER_SLOTS as u64
                    + 2)
                    << Address::OFFSET_BITS)
                    < (1 << TAIL_OFFSET_BITS)
            );
        }
        debug_assert_eq!(self.record_align, align);
        assert!(
            size > 0 && (size & (align - 1)) == 0 && size <= self.page_size,
            "record exceeds log page size or is unaligned"
        );
        let word = self.tail.0.fetch_add(size, Ordering::AcqRel);
        let page = word >> TAIL_OFFSET_BITS;
        let offset = word & ((1 << TAIL_OFFSET_BITS) - 1);
        let limit = if page >= Address::MAX_PAGE {
            self.page_size - align
        } else {
            self.page_size
        };
        if offset + size <= limit {
            Allocation::Ok(Address::new(page, offset))
        } else if offset <= limit {
            Allocation::PageFull(page)
        } else {
            self.cancel_rejected_reservation(page, size);
            Allocation::Retry(page)
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) unsafe fn reserve_for_session(&self, size: u64) -> Allocation {
        // SAFETY: forwarded to `reserve_for_session_aligned` with `self.record_align`.
        unsafe { self.reserve_for_session_aligned(size, self.record_align) }
    }

    #[cold]
    #[inline(never)]
    fn cancel_rejected_reservation(&self, page: u64, size: u64) {
        let mut current = self.tail.0.load(Ordering::Acquire);
        while current >> TAIL_OFFSET_BITS == page {
            // Keep the first boundary-crossing reservation as a closed-page
            // marker. Only this rejected reservation is removed. If another
            // caller opens a new page, its offset must never be decremented.
            match self.tail.0.compare_exchange_weak(
                current,
                current - size,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    /// Opens `old_page + 1` once its frame is free. Returns [`NewPageResult::Wait`]
    /// if the caller must refresh its epoch and try again, or
    /// [`NewPageResult::Exhausted`] when [`Address::MAX_PAGE`] has been reached.
    pub(crate) fn new_page(&self, old_page: u64) -> NewPageResult {
        self.new_page_with(old_page, |_, _| {})
    }

    /// [`HybridLog::new_page`] that calls `before_evict(from, to)` before the
    /// head moves from `from` to `to`, so the read cache can unlink records
    /// in the closing pages first. Idempotent for a page already opened.
    pub(crate) fn new_page_with(
        &self,
        old_page: u64,
        before_evict: impl Fn(Address, Address),
    ) -> NewPageResult {
        let Some(new_page) = old_page
            .checked_add(1)
            .filter(|&page| page <= Address::MAX_PAGE)
        else {
            return NewPageResult::Exhausted;
        };
        if new_page >= self.safe_head().page().saturating_add(self.frames()) {
            self.shift_boundaries(old_page, &before_evict);
            return NewPageResult::Wait;
        }
        let mut current = self.tail.0.load(Ordering::Acquire);
        if current >> TAIL_OFFSET_BITS != old_page {
            return NewPageResult::Opened;
        }
        // Guarantee `old_page + 1` is backed before publishing `tail = new_page`.
        self.storage.ensure_frame(new_page);
        // A concurrent reservation or page opener may win the CAS; retry
        // until this page is opened or the tail has already moved past it.
        let next = new_page << TAIL_OFFSET_BITS;
        while current >> TAIL_OFFSET_BITS == old_page {
            match self.tail.0.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.shift_boundaries(new_page, &before_evict);
                    if new_page < Address::MAX_PAGE {
                        self.storage.ensure_frame(new_page + 1);
                    }
                    break;
                }
                Err(observed) => current = observed,
            }
        }
        NewPageResult::Opened
    }

    #[cfg(test)]
    pub(crate) fn set_tail_page_for_test(&self, page: u64) {
        assert!(page <= Address::MAX_PAGE);
        let addr = Address::new(page, 0);
        self.storage.ensure_frame(page);
        let frame = self.storage.frame_slot(page).load(Ordering::Acquire);
        assert!(!frame.is_null());
        // SAFETY: test-only setup on an idle log; zero frame cleanly.
        unsafe { frame.write_bytes(0, self.page_size as usize) };
        self.begin.store(addr);
        self.head.store(addr);
        self.storage.safe_head.store(addr);
        self.read_only.store(addr);
        self.storage.safe_read_only.store(addr);
        self.storage.flushed_until.store(addr);
        self.tail.0.store(
            (addr.page() << TAIL_OFFSET_BITS) | addr.offset(),
            Ordering::Release,
        );
    }

    fn shift_boundaries(&self, tail_page: u64, before_evict: &impl Fn(Address, Address)) {
        self.shift_read_only_to(Address::new(
            tail_page.saturating_sub(self.mutable_pages),
            0,
        ));
        let frames = self.frames();
        let desired = Address::new((tail_page + 2).saturating_sub(frames), 0);
        self.shift_head(desired, before_evict);
    }

    fn shift_head(&self, desired: Address, before_evict: &impl Fn(Address, Address)) {
        // Only advance `head` across complete pages whose full `[0, page_size)`
        // range is durable on disk. Advancing `head` to a mid-page
        // `flushed_until` offset frees zero frames (reclamation keys on
        // `head.page()`) while causing page-granularity scanners that test
        // `start >= head` to read the unflushed tail of that page from disk.
        let flushed_pages = Address::new(self.flushed_until().page(), 0);
        let head = desired.min(flushed_pages);
        let current = self.head.load();
        if head > current {
            before_evict(current, head);
        }
        if self.head.monotonic_update(head) {
            let log = self.storage.clone();
            self.epoch.bump_with_action(move || {
                // Clear the frames before publishing safe_head: `new_page`
                // reuses a frame as soon as safe_head passes its old page.
                let _order = log
                    .head_order
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let previous = log.safe_head.load();
                for page in previous.page()..head.page() {
                    let frame = log.frame_slot(page).load(Ordering::Acquire);
                    if !frame.is_null() {
                        // SAFETY: every session has moved past the epoch in which
                        // `head` passed this page, so no reader holds the frame,
                        // and safe_head has not yet allowed its reuse.
                        unsafe { frame.write_bytes(0, log.page_size as usize) };
                    }
                }
                log.safe_head.monotonic_update(head);
            });
        }
    }
}

impl HybridLog {
    /// Number of in-memory page frames.
    #[inline(always)]
    pub(crate) fn frames(&self) -> u64 {
        self.frame_mask + 1
    }

    /// Number of page frames currently backed by allocated memory.
    pub(crate) fn allocated_frames(&self) -> u64 {
        (0..self.frames())
            .filter(|&page| {
                !self
                    .storage
                    .frame_slot(page)
                    .load(Ordering::Acquire)
                    .is_null()
            })
            .count() as u64
    }

    /// Whether a fresh log can be restored without readers, queued actions or
    /// I/O retaining its storage. The owning store is exclusively borrowed.
    pub(crate) fn recovery_ready(&mut self) -> bool {
        let start = Address::new(0, FIRST_VALID_OFFSET);
        if self.tail() != start
            || [
                &self.begin,
                &self.head,
                &self.storage.safe_head,
                &self.read_only,
                &self.storage.safe_read_only,
                &self.storage.flushed_until,
            ]
            .iter()
            .any(|boundary| boundary.load() != start)
        {
            return false;
        }
        Arc::get_mut(&mut self.storage).is_some_and(|storage| {
            !storage.recovery_written && !storage.flush_failed.load(Ordering::Acquire)
        })
    }

    /// Whether the address uses this log's page geometry and no cache tag.
    pub(crate) fn valid_address(&self, address: Address) -> bool {
        address.page() <= Address::MAX_PAGE && address.offset() < self.page_size
    }

    /// Checks page geometry and alignment, without inspecting record contents.
    pub(crate) fn valid_record_boundary(&self, address: Address) -> bool {
        self.valid_address(address) && (address.offset() & (self.record_align - 1)) == 0
    }

    /// Copies recovered bytes into exclusively owned page storage. Only the
    /// store's exclusive recovery path may overwrite initialized log records.
    pub(crate) fn load_page(&mut self, page: u64, bytes: &[u8]) {
        assert!(bytes.len() as u64 <= self.page_size);
        assert!(page <= Address::MAX_PAGE);
        let storage =
            Arc::get_mut(&mut self.storage).expect("recovery requires exclusive log storage");
        let frame = storage.ensure_frame(page);
        storage.recovery_written = true;
        // SAFETY: the store excludes sessions/scanners via &mut self, and the
        // unique Arc excludes deferred actions and I/O that could use frames.
        // The source is initialized, disjoint and bounded by the page size.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), frame, bytes.len()) };
    }

    /// Restores the in-memory window after recovery (FASTER `RecoveryReset`):
    /// everything below `tail` is durable and read-only.
    pub(crate) fn recovery_reset(&mut self, begin: Address, head: Address, tail: Address) {
        assert!(begin <= head && head <= tail);
        assert!(
            [begin, head, tail]
                .into_iter()
                .all(|address| self.valid_address(address))
        );
        let frames = self.frames();
        let storage =
            Arc::get_mut(&mut self.storage).expect("recovery requires exclusive log storage");
        if head < tail && tail.page() - head.page() < frames {
            for page in head.page()..tail.page() {
                storage.ensure_frame(page);
            }
        }
        storage.ensure_frame(tail.page());
        if tail.page() < Address::MAX_PAGE {
            storage.ensure_frame(tail.page() + 1);
        }
        storage.recovery_written = true;
        self.begin.store(begin);
        self.head.store(head);
        storage.safe_head.store(head);
        self.read_only.store(tail);
        for boundary in [&storage.safe_read_only, &storage.flushed_until] {
            boundary.store(tail);
        }
        self.tail.0.store(
            (tail.page() << TAIL_OFFSET_BITS) | tail.offset(),
            Ordering::Release,
        );
    }

    /// Writes raw bytes to the log device (recovery only).
    ///
    /// # Safety
    /// See [`Device::write_async`].
    pub(crate) unsafe fn write_async(
        &self,
        offset: u64,
        data: *const u8,
        len: usize,
        done: super::device::WriteCallback,
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { self.device.write_async(offset, data, len, done) };
    }

    pub(crate) fn sync_device(&self) -> std::io::Result<()> {
        self.device.sync()
    }

    #[cfg(feature = "stats")]
    pub(crate) fn device_io_stats(&self) -> Option<crate::stats::IoStats> {
        self.device.io_stats()
    }

    #[cfg(feature = "stats")]
    pub(crate) fn reset_device_io_stats(&self) {
        self.device.reset_io_stats();
    }

    /// Releases device storage below `begin` (FASTER `Truncate`).
    pub(crate) fn truncate(&self, begin: Address, done: Box<dyn FnOnce(u64) + Send>) {
        self.device.truncate(self.device_offset(begin), done);
    }

    /// Byte offset of `address` on the device.
    #[inline(always)]
    pub(crate) fn device_offset(&self, address: Address) -> u64 {
        (address.page() << self.page_bits) | address.offset()
    }

    /// Reads `len` bytes at `address` from the device.
    pub(crate) fn read_async(
        &self,
        address: Address,
        len: usize,
        done: super::device::ReadCallback,
    ) {
        self.device
            .read_async(self.device_offset(address), len, done);
    }

    pub(crate) fn read_slice_async(
        &self,
        address: Address,
        len: usize,
        done: crate::device::ReadSliceCallback,
    ) {
        self.device
            .read_slice_async(self.device_offset(address), len, done);
    }

    pub(crate) fn has_pending_flushes(&self) -> bool {
        self.storage.pending_flushes.load(Ordering::Acquire) != 0
    }

    /// Opportunistically reaps completed asynchronous I/Os from the device.
    #[inline]
    pub(crate) fn try_complete_device(&self) -> bool {
        self.device.try_complete()
    }
}

impl Drop for HybridLog {
    fn drop(&mut self) {
        while self.has_pending_flushes() {
            if !self.device.try_complete() {
                std::thread::yield_now();
            }
        }
    }
}
