//! Log compaction (FASTER `CompactWithLookup`, `ConditionalInsert`).
//!
//! Compaction scans `[begin, until)` and copies every record that is still
//! the newest version of its key to the tail, then optionally truncates the
//! log at `until`. Liveness is decided against the index: a copy is published
//! with a CAS on the entry observed while checking, so a concurrent update
//! wins and the copy is discarded.
#[cfg(test)]
use super::FasterKv;
use super::FasterKvCore;
use super::cpr_gate::{Gate, LockGuard, OpMode};
use super::maintenance::CompactionWork;
use super::ops::Outcome;
use super::session::Session;
use super::session::pending::{DiskError, DiskRecord, PendingOp, PendingRun, Step};
use super::state::Phase;
use crate::common::epoch::SlotId;
use crate::common::observe::{trace_info, trace_warn};
use crate::store::scan::LogScanner;
use crate::types::address::Address;
use crate::types::guid::Guid;
use crate::types::kv::{Key, KeyContext, Value};
use crate::types::record::{AlignedWords, Layout, RecordInfo, ReservationGuard};
use crate::types::status::Status;
use std::sync::PoisonError;

#[cfg(test)]
mod tests;

/// Completed compaction progress, independent of an optional checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct CompactionResult {
    pub until: Address,
    /// Begin address after this call's optional truncation.
    pub begin_address: Address,
    /// None when not requested; a failure does not undo compaction or truncation.
    pub checkpoint: Option<Result<Guid, Status>>,
}

/// A record being copied: its bytes and the chain range left to check.
pub(super) struct CopyRequest<'a, K, V> {
    pub words: &'a [u64],
    pub types: std::marker::PhantomData<(K, V)>,
    /// Records above this address may still hide a newer version of the key;
    /// it starts at the address of the record being copied.
    pub search_min: Address,
}

impl<K, V> CopyRequest<'_, K, V> {
    #[inline(always)]
    fn key_ptr(&self) -> *const K {
        // SAFETY: `words` is aligned to `Layout::<K, V>::RECORD_ALIGN` and
        // holds a complete scanned record.
        unsafe {
            self.words
                .as_ptr()
                .cast::<u8>()
                .add(Layout::<K, V>::KEY_OFFSET)
                .cast::<K>()
        }
    }
}

// SAFETY: The borrowed scan record is complete and immutable; suspension
// deep-copies its initialized words into 64-byte-aligned storage before the
// scanner can release it.
unsafe impl<K: Key, V> KeyContext<K> for CopyRequest<'_, K, V> {
    fn key(&self) -> &K {
        // SAFETY: words contains a complete aligned record copied from a scan.
        unsafe { &*self.key_ptr() }
    }

    fn key_hash(&self) -> u64 {
        // SAFETY: `key_ptr` preserves full-record provenance over `self.words`.
        unsafe { K::hash_ptr(self.key_ptr()) }
    }

    fn key_size(&self) -> u32 {
        // SAFETY: `key_ptr` points to the initialized key header.
        unsafe { K::size_ptr(self.key_ptr()) }
    }

    unsafe fn write_key(&self, dst: *mut K) {
        // SAFETY: source and destination hold `key_size()` bytes and do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.key_ptr().cast::<u8>(),
                dst.cast::<u8>(),
                self.key_size() as usize,
            );
        }
    }

    unsafe fn key_equals_ptr(&self, stored: *const K) -> bool {
        // SAFETY: both pointers reference complete, aligned, initialized keys.
        unsafe { K::eq_ptr(stored, self.key_ptr()) }
    }
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    /// Copies `request` to the tail if its source is still the newest record
    /// of its key (FASTER `InternalConditionalInsert`). `Done(Ok)` means
    /// copied, `Done(Aborted)` means a newer version exists or the source is
    /// no longer reachable.
    #[cfg_attr(feature = "stats", allow(dead_code))]
    pub(super) fn conditional_insert(
        &self,
        slot_id: &SlotId,
        request: &CopyRequest<'_, K, V>,
        mode: OpMode,
    ) -> Outcome {
        #[cfg(feature = "stats")]
        {
            let mut invalidations = 0u32;
            self.conditional_insert_tracked(slot_id, request, mode, &mut invalidations)
        }
        #[cfg(not(feature = "stats"))]
        {
            self.conditional_insert_inner(slot_id, request, mode)
        }
    }

    #[cfg(feature = "stats")]
    pub(super) fn conditional_insert_tracked(
        &self,
        slot_id: &SlotId,
        request: &CopyRequest<'_, K, V>,
        mode: OpMode,
        invalidations: &mut u32,
    ) -> Outcome {
        self.conditional_insert_inner(slot_id, request, mode, invalidations)
    }

    fn conditional_insert_inner(
        &self,
        slot_id: &SlotId,
        request: &CopyRequest<'_, K, V>,
        mode: OpMode,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Outcome {
        let hash = request.key_hash();
        loop {
            let slot = self.index.find_or_create(hash);
            let entry = self.skip_and_invalidate(slot.entry.address(), request);
            let head = self.hlog.head.load();
            let (gate, guard) = if mode.phase == Phase::Rest {
                (Gate::Normal, LockGuard::none())
            } else {
                self.cpr_gate(mode, hash, self.latest_version(entry, head))
            };
            match gate {
                Gate::Shift => return Outcome::Shift,
                Gate::RetryLater => {
                    return match self.mark_pending(mode, hash, guard) {
                        Some(marked) => Outcome::RetryLater { marked },
                        None => Outcome::Shift,
                    };
                }
                _ => {}
            }
            let mut address = entry;
            while address > request.search_min && address >= head {
                let record = self.record(address);
                // SAFETY: published, in-memory record under epoch protection.
                if unsafe { request.key_equals_ptr(record.key_ptr()) } {
                    return Outcome::Done(Status::Aborted);
                }
                let Some(prev) = self.prev_in_chain(record, address) else {
                    return Outcome::Done(Status::Corruption);
                };
                address = prev;
            }
            if address < request.search_min {
                // The source is not on the key's chain any more.
                return Outcome::Done(Status::Aborted);
            }
            if address > request.search_min {
                return match self.mark_pending(mode, hash, guard) {
                    Some(marked) => Outcome::Disk {
                        address,
                        observed: entry,
                        marked,
                    },
                    None => Outcome::Shift,
                };
            }
            let size = u32::try_from(request.words.len() * 8).expect("record size exceeds u32");
            let (new_address, refreshed) = match self.block_allocate_tracked(slot_id, size as u64) {
                Ok(alloc) => alloc,
                Err(status) => return Outcome::Done(status),
            };
            let record = self.record(new_address);
            let info = RecordInfo::new(entry, mode.version, false);
            // SAFETY: freshly allocated and not yet published.
            let guard = unsafe { ReservationGuard::new(record, size) };
            // SAFETY: freshly allocated and not yet published.
            unsafe { record.initialize_from(info, request.words) };
            guard.disarm();
            // A copy changes the logical head. Serialize its CAS with a
            // batch pre-check without logging a redundant mutation.
            let _stripe = self.wal_copy_guard(hash);
            if self.try_update_after_alloc(slot, new_address, refreshed, || hash) {
                return Outcome::Done(Status::Ok);
            }
            record.set_invalid();
            #[cfg(feature = "stats")]
            {
                *invalidations = invalidations.saturating_add(1);
            }
        }
    }
}

/// Continues a copy whose liveness check reached the device.
#[derive(Default)]
pub(super) struct CopyBatch {
    pub pending: std::cell::Cell<usize>,
    pub failure: std::cell::Cell<Option<Status>>,
}

pub(super) struct PendingCopy<K, V> {
    pub words: AlignedWords,
    pub search_min: Address,
    pub types: std::marker::PhantomData<(K, V)>,
    pub batch: std::rc::Rc<CopyBatch>,
    /// Index entry observed by the attempt that went to the device.
    pub observed: Address,
    #[cfg(feature = "stats")]
    pub track_stats: bool,
}

impl<K, V> Drop for PendingCopy<K, V> {
    fn drop(&mut self) {
        self.batch.pending.set(self.batch.pending.get() - 1);
    }
}

impl<K, V> PendingCopy<K, V> {
    fn request(&self) -> CopyRequest<'_, K, V> {
        CopyRequest {
            words: self.words.as_words(),
            search_min: self.search_min,
            types: std::marker::PhantomData,
        }
    }
}

impl<K: Key, V: Value> PendingOp<K, V> for PendingCopy<K, V> {
    fn hash(&self) -> u64 {
        self.request().key_hash()
    }

    fn resume(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        disk: Option<DiskRecord>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let mode = run.mode;
        let Some(mut disk) = disk else {
            self.batch.failure.set(Some(Status::IoError));
            return Step::Done;
        };
        let record = match disk.record::<K, V>(store.hlog.page_size()) {
            Ok(record) => record,
            Err(DiskError::NeedMore(len)) => {
                return Step::Read {
                    address: disk.address,
                    len,
                    marked: mode.holds_old,
                };
            }
            Err(DiskError::Corruption) => {
                self.batch.failure.set(Some(Status::Corruption));
                return Step::Done;
            }
        };
        // SAFETY: the record was fully written before it was flushed.
        if record.info().is_null() || unsafe { self.request().key_equals_ptr(record.key_ptr()) } {
            return Step::Done;
        }
        let previous = record.info().previous();
        if !store.valid_previous(previous, disk.address) {
            self.batch.failure.set(Some(Status::Corruption));
            return Step::Done;
        }
        if previous > self.search_min {
            return Step::Read {
                address: previous,
                len: Layout::<K, V>::min_io_size(),
                marked: mode.holds_old,
            };
        }
        if previous < self.search_min {
            return Step::Done;
        }
        // Everything older than `observed` is clean; only newer records need
        // checking from here on.
        self.search_min = self.observed;
        self.retry(
            store,
            run,
            #[cfg(feature = "stats")]
            invalidations,
        )
    }

    fn retry(
        &mut self,
        store: &FasterKvCore<K, V>,
        run: PendingRun<'_>,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> Step {
        let PendingRun { slot, mode, .. } = run;
        #[cfg(feature = "stats")]
        let outcome = store.conditional_insert_tracked(slot, &self.request(), mode, invalidations);
        #[cfg(not(feature = "stats"))]
        let outcome = store.conditional_insert(slot, &self.request(), mode);
        match outcome {
            Outcome::Done(status) => {
                if status != Status::Ok && status != Status::Aborted {
                    self.batch.failure.set(Some(status));
                }
                #[cfg(feature = "stats")]
                if self.track_stats && status == Status::Ok {
                    store.stats.record_ci_copied();
                }
                Step::Done
            }
            Outcome::Disk {
                address,
                observed,
                marked,
            } => {
                self.observed = observed;
                Step::Read {
                    address,
                    len: Layout::<K, V>::min_io_size(),
                    marked,
                }
            }
            Outcome::RetryLater { marked } => Step::RetryLater { marked },
            Outcome::Shift => Step::RetryLater { marked: false },
            Outcome::ColdMiss { .. } => {
                unreachable!("conditional inserts do not consult cold storage")
            }
        }
    }
}

impl<'a, K: Key, V: Value> Session<'a, K, V> {
    /// Copies live records below until, optionally truncating and checkpointing.
    /// Workers and budget-limited writers claim disjoint pages. Only one
    /// compaction may run at a time; the caller must start in REST.
    /// Err reports a failure before this call truncates the log. Once copying
    /// and optional truncation finish, checkpoint errors are returned inside
    /// CompactionResult and do not imply rollback of that completed work.
    pub fn compact(
        &mut self,
        until: Address,
        shift_begin: bool,
        threads: usize,
        checkpoint: bool,
    ) -> Result<CompactionResult, Status> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let store = self.store();
        if store.system_state().phase != Phase::Rest {
            return Err(Status::Aborted);
        }
        let _coordinator = store.maintenance.start().ok_or(Status::Aborted)?;
        let begin_before = store.hlog.begin.load();
        let until = until.min(store.hlog.safe_read_only()).max(begin_before);
        self.validate_compaction_boundary(until)?;
        trace_info!(
            begin = ?begin_before,
            until = ?until,
            shift_begin = shift_begin,
            threads = threads,
            "compaction started"
        );
        let work = std::sync::Arc::new(CompactionWork::new(store.hlog.begin.load(), until));
        {
            let mut active = store
                .maintenance
                .work
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if active.is_some() {
                return Err(Status::Aborted);
            }
            *active = Some(work.clone());
        }
        // Always clear `maintenance.work` on return or unwind so a panicked
        // coordinator cannot permanently block future compactions.
        struct WorkClearGuard<'a, K: Key, V: Value>(&'a FasterKvCore<K, V>);
        impl<K: Key, V: Value> Drop for WorkClearGuard<'_, K, V> {
            fn drop(&mut self) {
                self.0
                    .maintenance
                    .work
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
            }
        }
        let clear_work = WorkClearGuard(store);
        let helpers = threads.max(1) - 1;
        let finished = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            struct FinishGuard<'a>(&'a AtomicUsize);
            impl Drop for FinishGuard<'_> {
                fn drop(&mut self) {
                    self.0.fetch_add(1, Ordering::AcqRel);
                }
            }
            struct ScopeWaitGuard<'s, 'a, K: Key, V: Value> {
                session: &'s mut Session<'a, K, V>,
                finished: &'s AtomicUsize,
                helpers: usize,
            }
            impl<K: Key, V: Value> Drop for ScopeWaitGuard<'_, '_, K, V> {
                fn drop(&mut self) {
                    while self.finished.load(Ordering::Acquire) < self.helpers {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            self.session.refresh();
                        }));
                        std::thread::yield_now();
                    }
                }
            }
            let handles: Vec<_> = (0..helpers)
                .map(|_| {
                    let (work, finished) = (&work, &finished);
                    scope.spawn(move || {
                        let _finish = FinishGuard(finished);
                        // The coordinator can consume every unclaimed page.
                        // Never wait for a slot held by a persistent user session.
                        if let Some(mut session) = store.try_start_session()
                            && let Err(status) = copy_pages(&mut session, work, usize::MAX)
                        {
                            work.fail(status);
                        }
                    })
                })
                .collect();
            {
                let wait = ScopeWaitGuard {
                    session: self,
                    finished: &finished,
                    helpers,
                };
                if let Err(status) = copy_pages(wait.session, &work, usize::MAX) {
                    work.fail(status);
                }
            }
            for handle in handles {
                if handle.join().is_err() {
                    work.fail(Status::Aborted);
                }
            }
        });
        // Closing registration under this lock prevents a late assistant from
        // entering after the final wait and before truncation.
        drop(clear_work);
        while work.assistants.load(Ordering::Acquire) != 0 {
            self.refresh();
            std::thread::yield_now();
        }
        if let Some(status) = *work.failure.lock().unwrap_or_else(PoisonError::into_inner) {
            #[cfg(feature = "stats")]
            if store.stats.enabled() {
                store.stats.maintenance.record_compaction_finish(false, 0);
            }
            trace_warn!(status = ?status, "compaction failed");
            return Err(status);
        }
        if shift_begin {
            // Another caller may already have moved begin past `until`.
            while store.hlog.begin.load() < until && !store.shift_begin_address(until, None, None) {
                self.refresh();
                std::thread::yield_now();
            }
            self.complete_pending(true);
        }
        let checkpoint = if checkpoint {
            let failed = std::sync::Arc::new(AtomicBool::new(false));
            let index_failed = failed.clone();
            let log_failed = failed.clone();
            match store.checkpoint(
                Some(Box::new(move |status| {
                    if status != Status::Ok {
                        index_failed.store(true, Ordering::Release);
                    }
                })),
                Some(std::sync::Arc::new(move |status, _| {
                    if status != Status::Ok {
                        log_failed.store(true, Ordering::Release);
                    }
                })),
            ) {
                Some(token) => {
                    self.complete_pending(true);
                    Some(if failed.load(Ordering::Acquire) {
                        Err(Status::IoError)
                    } else {
                        Ok(token)
                    })
                }
                None => Some(Err(Status::Aborted)),
            }
        } else {
            None
        };
        let begin_after = store.hlog.begin.load();
        let reclaimed_bytes = store
            .hlog
            .device_offset(begin_after)
            .saturating_sub(store.hlog.device_offset(begin_before));
        #[cfg(feature = "stats")]
        if store.stats.enabled() {
            store
                .stats
                .maintenance
                .record_compaction_finish(true, reclaimed_bytes);
        }
        trace_info!(
            begin_before = ?begin_before,
            begin_after = ?begin_after,
            reclaimed_bytes = reclaimed_bytes,
            "compaction completed"
        );
        Ok(CompactionResult {
            until,
            begin_address: begin_after,
            checkpoint,
        })
    }

    /// Reject a caller-supplied partial record before copying any pages.
    pub(crate) fn validate_compaction_boundary(&self, until: Address) -> Result<(), Status> {
        let store = self.store();
        if until.offset() == 0 || until == store.hlog.begin.load() {
            return Ok(());
        }
        let scan_end = if until.page() < Address::MAX_PAGE {
            Address::new(until.page() + 1, 0)
        } else {
            store.hlog.tail()
        };
        let mut scanner = LogScanner::for_session(store, Address::new(until.page(), 0), scan_end);
        let Some(mut page) = self.copy_scan_page(&mut scanner)? else {
            return Err(Status::InvalidArgument);
        };
        if page.contains_record_boundary(until)? {
            Ok(())
        } else {
            Err(Status::InvalidArgument)
        }
    }

    /// Called only from configured maintenance paths, never the plain path.
    #[cold]
    pub(super) fn assist_compaction(&mut self) {
        use std::sync::atomic::Ordering;
        let store = self.store();
        if store.maintenance.budget == 0 || store.log_size() < store.maintenance.budget {
            return;
        }
        // User completions belong to complete_pending, not to an unrelated
        // write. They may also hold CPR locks needed by a new copy batch.
        if self.pending_count() != 0 {
            return;
        }
        let work = {
            let active = store
                .maintenance
                .work
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let Some(work) = active.as_ref() else {
                return;
            };
            work.assistants.fetch_add(1, Ordering::AcqRel);
            work.clone()
        };
        struct Assistant<'a> {
            work: &'a CompactionWork,
            completed: bool,
        }
        impl Drop for Assistant<'_> {
            fn drop(&mut self) {
                if !self.completed {
                    self.work.fail(Status::Aborted);
                }
                self.work.assistants.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let mut assistant = Assistant {
            work: &work,
            completed: false,
        };
        if let Err(status) = copy_pages(self, &work, 4) {
            work.fail(status);
        }
        assistant.completed = true;
    }
}

/// Copies a bounded batch of pages; completing pending copies before returning
/// is essential because truncation waits for page owners, not queued requests.
fn copy_pages<K: Key, V: Value>(
    session: &mut Session<'_, K, V>,
    work: &CompactionWork,
    limit: usize,
) -> Result<(), Status> {
    let Some(mut start) = work.claim() else {
        return Ok(());
    };
    let mut scanner = LogScanner::for_session(session.store(), work.begin, work.until);
    let batch = std::rc::Rc::new(CopyBatch::default());
    let mut copies = 0u64;
    let result = (|| {
        for index in 0..limit {
            if index != 0 {
                let Some(next) = work.claim() else { break };
                start = next;
            }
            scanner.seek(start);
            let Some(mut page) = session.copy_scan_page(&mut scanner)? else {
                break;
            };
            for record in page.records() {
                if record.info.invalid() || record.info.tombstone() {
                    continue;
                }
                let request = CopyRequest {
                    // SAFETY: this scan page belongs only to this copy batch;
                    // its typed key and value are never shared or mutated.
                    words: unsafe { record.raw_words() },
                    types: std::marker::PhantomData,
                    search_min: record.address,
                };
                match session.copy_record(request, &batch) {
                    Status::Ok | Status::Aborted | Status::Pending => {}
                    status => return Err(status),
                }
                copies += 1;
                if copies.is_multiple_of(512) {
                    session.complete_pending(false);
                }
            }
            if let Some(status) = page.error() {
                return Err(status);
            }
            session.refresh();
        }
        Ok(())
    })();
    // Even a later scan failure must not leave an earlier copy outstanding
    // when this page owner leaves and the coordinator considers truncation.
    while batch.pending.get() != 0 {
        session.complete_pending(false);
        std::thread::yield_now();
    }
    result?;
    match batch.failure.get() {
        Some(status) => Err(status),
        None => Ok(()),
    }
}
