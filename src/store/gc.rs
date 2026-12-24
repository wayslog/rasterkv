//! Log truncation and index garbage collection (FASTER `ShiftBeginAddress`,
//! `GcState`, Action::GC).
//!
//! The new begin address is published only after incrementing `truncations`,
//! so concurrent lookups retry instead of returning phantom `NotFound`.
//! Sessions then drain I/O issued before the shift (`GcIoPending`), the device
//! drops whole segments below the new begin, and sessions clear index entries
//! that point below it chunk by chunk (`GcInProgress`).
use super::state::{Action, Phase, SystemState};
use super::{FasterKv, FasterKvCore};
use crate::index::RetiredBuckets;
use crate::types::address::Address;
use crate::types::kv::{Key, Value};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, PoisonError};

pub type TruncateCallback = Box<dyn FnOnce(u64) + Send>;
pub type GcCompleteCallback = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub(super) struct GcTask {
    begin: Address,
    next_chunk: AtomicU64,
    active_workers: AtomicUsize,
}

#[derive(Default)]
pub(super) struct GcRun {
    pub begin: Address,
    pub task: Option<Arc<GcTask>>,
    pub truncate_callback: Option<TruncateCallback>,
    pub complete_callback: Option<GcCompleteCallback>,
}

impl<K: Key, V: Value> FasterKv<K, V> {
    /// Truncates the log below `address`, which must lie between the current
    /// begin address and the safe read-only address. `truncated` receives the
    /// device offset storage was released up to; `complete` runs once no
    /// index entry points below `address`. Returns false if another
    /// state-machine action is running, `address` is out of range, or its
    /// page geometry or eight-byte alignment is invalid.
    /// Sessions must keep refreshing for the truncation to finish.
    pub fn shift_begin_address(
        &self,
        address: Address,
        truncated: Option<TruncateCallback>,
        complete: Option<GcCompleteCallback>,
    ) -> bool {
        self.inner.shift_begin_address(address, truncated, complete)
    }
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    pub(crate) fn shift_begin_address(
        &self,
        address: Address,
        truncated: Option<TruncateCallback>,
        complete: Option<GcCompleteCallback>,
    ) -> bool {
        let rest = self.state.load();
        if rest.phase != Phase::Rest || rest.action != Action::None {
            return false;
        }
        if !self.hlog.valid_record_boundary(address)
            || address < self.hlog.begin.load()
            || address > self.hlog.safe_read_only()
        {
            return false;
        }
        let started = rest.start(Action::Gc);
        if !self.state.compare_exchange(rest, started) {
            return false;
        }
        // Bump truncations strictly before advancing `begin` so concurrent
        // lookups that read an old entry retry instead of returning NotFound.
        self.truncations.fetch_add(1, Ordering::AcqRel);
        self.hlog.begin.monotonic_update(address);
        self.epoch.reset_phase_finished();
        *self.gc.lock().unwrap_or_else(PoisonError::into_inner) = GcRun {
            begin: address,
            task: Some(Arc::new(GcTask {
                begin: address,
                next_chunk: AtomicU64::new(0),
                active_workers: AtomicUsize::new(0),
            })),
            truncate_callback: truncated,
            complete_callback: complete,
        };
        self.state.store(started.next());
        true
    }

    /// Atomically bumps `truncations` strictly before advancing `hlog.begin` to
    /// `until`, collects index entries below `until` across all chunks inside
    /// `with_epoch`, and returns emptied overflow buckets for the caller to
    /// retire via [`Self::retire_index_buckets`] (allowing callers holding an
    /// outer lock such as `F2::hot_cut` to drop it before epoch retirement).
    pub(crate) fn advance_begin_and_collect_index(
        &self,
        until: Address,
        with_epoch: impl FnOnce(&mut dyn FnMut()),
    ) -> RetiredBuckets {
        let mut retired = RetiredBuckets::default();
        if until > self.hlog.begin.load() {
            // Bump truncations strictly before advancing `begin` so concurrent
            // lookups that read an old entry retry instead of returning NotFound.
            self.truncations.fetch_add(1, Ordering::AcqRel);
            if self.hlog.begin.monotonic_update(until) {
                with_epoch(&mut || {
                    for chunk in 0..self.index.chunks() {
                        self.index.garbage_collect_chunk(
                            chunk,
                            until,
                            &|entry| self.skip_read_cache(entry),
                            &mut retired,
                        );
                    }
                });
            }
        }
        retired
    }

    pub(crate) fn retire_index_buckets(&self, retired: RetiredBuckets) {
        self.index.retire_buckets(&self.epoch, retired);
    }

    /// Advances `begin` to `until` (bumping `truncations` strictly before
    /// updating `begin`), garbage-collects all index chunks, retires emptied
    /// overflow buckets, and returns the resulting `begin` address.
    ///
    /// Callers must hold an active epoch scope on this store.
    pub(crate) fn advance_begin_and_gc_index(&self, until: Address) -> Address {
        let retired = self.advance_begin_and_collect_index(until, |collect| collect());
        self.retire_index_buckets(retired);
        self.hlog.begin.load()
    }

    /// Global work on entering GC_IN_PROGRESS: no I/O below the new begin
    /// address is in flight any more, so release storage up to any retained
    /// on-disk checkpoint floor.
    pub(super) fn gc_truncate(&self) {
        let (begin, callback) = {
            let mut run = self.gc.lock().unwrap_or_else(PoisonError::into_inner);
            (run.begin, run.truncate_callback.take())
        };
        self.pending_truncate_begin.monotonic_update(begin);
        let effective = begin.min(self.checkpoint_floor.load());
        self.hlog.truncate(
            effective,
            Box::new(move |offset| {
                if let Some(callback) = callback {
                    callback(offset);
                }
            }),
        );
    }

    /// Updates `checkpoint_floor` after a new checkpoint commits (or checkpoints
    /// are pruned) and releases any HLog segments deferred by an earlier
    /// `shift_begin_address` / compaction cycle.
    pub(in crate::store) fn release_deferred_truncation(&self, new_floor: Address) {
        self.checkpoint_floor.store(new_floor);
        let requested = self.pending_truncate_begin.load();
        if requested > Address::new(0, 0) {
            let target = requested
                .min(self.hlog.begin.load())
                .min(new_floor)
                .min(self.hlog.flushed_until());
            if target > Address::new(0, 0) {
                self.hlog.truncate(target, Box::new(|_| {}));
            }
        }
    }

    /// Clears index chunks until none are left (FASTER `GarbageCollect`) and
    /// schedules epoch-safe reclamation of any emptied overflow buckets.
    pub(super) fn gc_collect_all(&self) {
        self.gc_collect_all_for(None);
    }

    /// Generation-checked variant used by demoted unwind helpers so they never
    /// steal chunks from a subsequent GC generation or outlive teardown to `Rest`.
    pub(super) fn gc_collect_all_for(&self, expected: Option<SystemState>) {
        let task = {
            let run = self.gc.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(exp) = expected
                && self.state.load() != exp
            {
                return;
            }
            let Some(task) = run.task.clone() else {
                return;
            };
            task.active_workers.fetch_add(1, Ordering::AcqRel);
            task
        };
        struct WorkerGuard<'a>(&'a AtomicUsize);
        impl Drop for WorkerGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let worker = WorkerGuard(&task.active_workers);
        let chunks = self.index.chunks();
        let mut retired = RetiredBuckets::default();
        loop {
            let chunk = task.next_chunk.fetch_add(1, Ordering::AcqRel);
            if chunk >= chunks {
                break;
            }
            self.index.garbage_collect_chunk(
                chunk,
                task.begin,
                &|entry| self.skip_read_cache(entry),
                &mut retired,
            );
        }
        drop(worker);
        self.index.retire_buckets(&self.epoch, retired);
    }

    pub(super) fn take_gc_complete_callback(&self) -> Option<GcCompleteCallback> {
        let (task, callback) = {
            let mut run = self.gc.lock().unwrap_or_else(PoisonError::into_inner);
            (run.task.take(), run.complete_callback.take())
        };
        if let Some(task) = task {
            while task.active_workers.load(Ordering::Acquire) != 0 {
                std::thread::yield_now();
            }
        }
        callback
    }
}
