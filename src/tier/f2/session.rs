//! User and internal sessions routing across the hot and cold F2 stores.

use super::F2KvCore;
use super::checkpoint::session_history::SessionHistory;
use crate::common::notify::{
    __sealed::PendingDriver, CompletePendingFuture, ContinuationQueue, PendingNotifier,
    drive_pending_wait,
};
use crate::store::{Session, Status};
use crate::tier::cold_store::ColdStoreSession;
use crate::types::address::Address;
use crate::types::guid::Guid;
use crate::types::kv::{
    DeleteContext, Key, KeyContext, ReadContext, UpsertContext, Value, delegate_key_context,
};
use crate::types::options::DeleteOptions;
use crate::types::record::AlignedUninitBlock;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::task::Waker;
use std::time::Duration;

/// A paused F2 user session detached from hot/cold epoch tables, `ReclaimTracker`,
/// and joint-checkpoint barriers.
///
/// While paused, this handle consumes zero slots and cannot stall `checkpoint_async`
/// or log reclamation. Its `(guid, serial)` was already recorded into `SessionHistory`
/// upon [`F2Session::pause`], so dropping a `PausedF2Session` without resuming
/// loses no session history and never overwrites a newer session of the same `Guid`.
pub struct PausedF2Session<'a, K: Key, V: Value> {
    store: &'a F2KvCore<K, V>,
    guid: Guid,
    serial: u64,
}

impl<K: Key, V: Value> std::fmt::Debug for PausedF2Session<'_, K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PausedF2Session")
            .field("guid", &self.guid)
            .field("serial", &self.serial)
            .finish()
    }
}

impl<'a, K: Key, V: Value> PausedF2Session<'a, K, V> {
    pub fn guid(&self) -> Guid {
        self.guid
    }

    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// Attempts to resume immediately without waiting.
    pub fn resume(self) -> Result<F2Session<'a, K, V>, (Self, Status)> {
        self.resume_timeout(Duration::ZERO)
    }

    /// Attempts to resume, waiting up to `timeout` for any in-flight F2
    /// checkpoint or full session slots to clear.
    pub fn resume_timeout(self, timeout: Duration) -> Result<F2Session<'a, K, V>, (Self, Status)> {
        match self
            .store
            .start_session_timeout(self.guid, self.serial, timeout)
        {
            Ok(session) => Ok(session),
            Err(status) => Err((self, status)),
        }
    }
}

pub(super) type Continuation<K, V> = Box<dyn FnOnce(&mut F2Session<'_, K, V>)>;

pub struct F2Session<'a, K: Key, V: Value> {
    pub(super) store: &'a F2KvCore<K, V>,
    pub(super) guid: Guid,
    pub(super) user: bool,
    pub(super) buckets: crate::index::BucketHint,
    pub(super) hot: Option<Session<'a, K, V>>,
    pub(super) cold: Option<ColdStoreSession<'a, K, V>>,
    pub(super) hot_cut: &'a RwLock<()>,
    pub(super) pin_slot: Option<usize>,
    pub(super) in_complete_pending: bool,
    pub(super) history: Option<&'a Mutex<SessionHistory>>,
    pub(super) ready: ContinuationQueue<Continuation<K, V>>,
    pub(super) notifier: Arc<PendingNotifier>,
}

#[derive(Clone, Copy)]
struct HotReadSnapshot {
    /// Epoch-safe read-only boundary of the hot log, loaded BEFORE `expected`
    /// and BEFORE `hot.read_configured`. Any writer not yet visible to
    /// `raw_head` must allocate at `>= safe_read_only`, so `compact_hot`
    /// cannot migrate and GC it without advancing `hot.hlog.begin` past this
    /// boundary.
    safe_read_only: Address,
    /// Raw hot-index entry address (may be `Address::INVALID`, a hot-log
    /// address, or a read-cache address from a hash-tag collision), loaded
    /// AFTER `safe_read_only` and BEFORE `hot.read_configured`.
    expected: Address,
}

#[derive(Clone)]
struct ColdCacheRead<C, F> {
    ctx: Option<C>,
    words: Vec<AlignedUninitBlock>,
    complete: F,
}

delegate_key_context!([K: Key, C: KeyContext<K>, F] ColdCacheRead<C, F> => |self| self.ctx.as_ref().expect("live cold cache read"));

impl<K: Key, V: Value, C: ReadContext<K, V>, F: FnMut(C, Vec<AlignedUninitBlock>, Status)>
    ReadContext<K, V> for ColdCacheRead<C, F>
{
    fn get(&mut self, _: &V) {
        unreachable!("cold reads supply the complete record allocation");
    }

    unsafe fn get_from_log(&mut self, value: *const V, atomic: bool) {
        // SAFETY: The caller protects the complete initialized value.
        unsafe {
            self.ctx
                .as_mut()
                .expect("live cold cache read")
                .get_from_log(value, atomic);
        }
        // SAFETY: The caller protects the complete initialized value.
        let len = unsafe { V::size_ptr(value) } as usize;
        self.words = AlignedUninitBlock::alloc_bytes(len);
        if len > 0 {
            // SAFETY: The cold store only appends values. The complete immutable
            // allocation is readable during this callback and the buffers are disjoint.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    value.cast::<u8>(),
                    self.words.as_mut_ptr().cast::<u8>(),
                    len,
                );
            }
        }
    }

    fn on_complete(&mut self, status: Status) {
        let ctx = self.ctx.take().expect("cold cache read completed once");
        (self.complete)(ctx, std::mem::take(&mut self.words), status);
    }
}

impl<'a, K: Key, V: Value> F2Session<'a, K, V> {
    #[inline(always)]
    pub(super) fn hot(&self) -> &Session<'a, K, V> {
        self.hot.as_ref().expect("live F2 session")
    }

    #[inline(always)]
    pub(super) fn hot_mut(&mut self) -> &mut Session<'a, K, V> {
        self.hot.as_mut().expect("live F2 session")
    }

    #[inline(always)]
    pub(super) fn cold(&self) -> &ColdStoreSession<'a, K, V> {
        self.cold.as_ref().expect("live F2 session")
    }

    #[inline(always)]
    pub(super) fn cold_mut(&mut self) -> &mut ColdStoreSession<'a, K, V> {
        self.cold.as_mut().expect("live F2 session")
    }

    pub fn guid(&self) -> Guid {
        self.guid
    }

    pub fn serial(&self) -> u64 {
        self.hot().serial()
    }

    /// A hot tombstone completes the read without consulting the cold store.
    pub fn read<C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: ReadContext<K, V> + Clone + 'static,
    {
        let hash = ctx.key_hash();
        if self.buckets.may_contain(hash) {
            self.buckets.prefetch(hash);
        } else {
            self.cold().buckets.prefetch(hash);
        }
        let cache_cold = self.hot().store().has_read_cache();
        let ready = self.ready.clone();
        let (snapshot, status) = self.with_hot(|hot| {
            let snapshot = cache_cold.then(|| {
                // `safe_read_only` must precede `raw_head`, and both must
                // precede `read_configured`, so no unpublished writer can
                // sneak past the ABA boundary before being observed.
                let safe_read_only = hot.store().hlog().safe_read_only();
                let expected = hot.raw_head(hash);
                HotReadSnapshot {
                    safe_read_only,
                    expected,
                }
            });
            let status = hot.read_configured::<true, true, true, _, _>(
                ctx,
                serial,
                Some(hash),
                move |ctx, status| {
                    if status != Status::NotFound {
                        ctx.on_complete(if status == Status::Aborted {
                            Status::NotFound
                        } else {
                            status
                        });
                        return;
                    }
                    let mut pending = ctx.clone();
                    ready.push(Box::new(move |session| {
                        let status = match snapshot {
                            Some(snapshot) => {
                                session.read_cold_cached(&mut pending, serial, snapshot)
                            }
                            None => session.cold_mut().read(&mut pending, serial),
                        };
                        if status != Status::Pending {
                            pending.on_complete(status);
                        }
                    }));
                },
            );
            (snapshot, status)
        });
        let result = match status {
            Status::NotFound => match snapshot {
                Some(snapshot) => self.read_cold_cached(ctx, serial, snapshot),
                None => self.cold_mut().read(ctx, serial),
            },
            Status::Aborted => Status::NotFound,
            status => status,
        };
        self.unpin_if_idle();
        result
    }

    fn read_cold_cached<C>(&mut self, ctx: &mut C, serial: u64, snapshot: HotReadSnapshot) -> Status
    where
        C: ReadContext<K, V> + Clone + 'static,
    {
        let ready = self.ready.clone();
        let mut read = ColdCacheRead {
            ctx: Some(ctx.clone()),
            words: Vec::new(),
            complete: move |mut pending: C, mut words: Vec<AlignedUninitBlock>, status| {
                ready.push(Box::new(move |session| {
                    if status == Status::Ok {
                        session.cache_cold_value(&pending, &mut words, snapshot);
                    }
                    pending.on_complete(status);
                }));
            },
        };
        let status = self.cold_mut().read(&mut read, serial);
        if status != Status::Pending {
            let updated = read.ctx.take().expect("synchronous cold cache read");
            if status == Status::Ok {
                self.cache_cold_value(&updated, &mut read.words, snapshot);
            }
            *ctx = updated;
        }
        status
    }

    fn cache_cold_value<C: KeyContext<K>>(
        &mut self,
        ctx: &C,
        words: &mut [AlignedUninitBlock],
        snapshot: HotReadSnapshot,
    ) {
        if self.hot().growing() {
            return;
        }
        let _cut = self.hot_cut.read().unwrap_or_else(PoisonError::into_inner);
        self.with_hot(|hot| {
            // SAFETY: A successful cold read copied a complete `V` into
            // 64-byte-aligned mutable storage (`as_mut_ptr()` preserves
            // interior-mutability provenance for `V` with `UnsafeCell`) that
            // stays live for this call.
            unsafe {
                hot.store().insert_cold_cached(
                    ctx,
                    words.as_mut_ptr().cast::<V>(),
                    snapshot.expected,
                    snapshot.safe_read_only,
                );
            }
        });
    }

    pub fn upsert<C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: UpsertContext<K, V> + Clone + 'static,
    {
        self.with_hot(|hot| hot.upsert(ctx, serial))
    }

    pub fn delete<C>(&mut self, ctx: &C, serial: u64) -> Status
    where
        C: DeleteContext<K> + Clone + 'static,
    {
        self.with_hot(|hot| {
            hot.delete_with_options(
                ctx,
                serial,
                DeleteOptions {
                    force_tombstone: true,
                },
            )
        })
    }

    pub(super) fn with_hot<T>(&mut self, operation: impl FnOnce(&mut Session<'_, K, V>) -> T) -> T {
        let hot = self.hot.as_mut().expect("live F2 session");
        let _guard = hot.epoch_scope();
        operation(hot)
    }

    #[inline(always)]
    fn heavy_enter(&self) {
        if self.user {
            self.store.checkpoint.heavy_enter(self.guid);
        }
    }

    fn drain_ready(&mut self) -> bool {
        self.ready.clone().drain_with(|resume| resume(self))
    }

    pub fn refresh(&mut self) {
        self.with_hot(|hot| hot.refresh());
        self.cold_mut().refresh();
        self.heavy_enter();
    }

    fn has_pending(&self) -> bool {
        self.hot().pending_count() != 0 || self.cold().has_pending() || !self.ready.is_empty()
    }

    #[inline(always)]
    pub(super) fn unpin_if_idle(&mut self) {
        if let Some(idx) = self.pin_slot
            && self.store.reclaim.is_pinned(idx)
        {
            self.unpin_if_idle_slow(idx);
        }
    }

    #[cold]
    #[inline(never)]
    fn unpin_if_idle_slow(&mut self, idx: usize) {
        if !self.in_complete_pending && !self.has_pending() && self.store.reclaim.clear_pins(idx) {
            self.store.try_truncate_logs();
        }
    }

    pub fn complete_pending(&mut self, wait: bool) -> bool {
        const MAX_SPIN_ITERS: u32 = 32;
        const POLL_INTERVAL: Duration = Duration::from_micros(200);
        struct CompletePendingGuard<'s, 'a, K: Key, V: Value>(&'s mut F2Session<'a, K, V>);
        impl<K: Key, V: Value> Drop for CompletePendingGuard<'_, '_, K, V> {
            fn drop(&mut self) {
                self.0.in_complete_pending = false;
            }
        }
        self.in_complete_pending = true;
        let guard = CompletePendingGuard(self);
        let mut spins = 0u32;
        let done = loop {
            let ticket = (spins == MAX_SPIN_ITERS).then(|| guard.0.notifier.seq());
            let (hot_progress, hot_pending_before) =
                if guard.0.ready.is_empty() && guard.0.hot().idle_while_parked() {
                    (false, 0)
                } else {
                    // Drain hot disk responses and hand off any parked routed RMWs to
                    // `cold.read` BEFORE `hot.refresh_and_retry()` so `WaitPending`
                    // never observes a transiently empty `hot.pending`.
                    let hot_drained = guard.0.with_hot(|hot| hot.drain_responses());
                    let ready1 = guard.0.drain_ready();
                    let hot_pending_before = guard.0.hot().pending_count();
                    guard.0.with_hot(|hot| hot.refresh_and_retry());
                    let ready2 = guard.0.drain_ready();
                    (hot_drained || ready1 || ready2, hot_pending_before)
                };
            let cold_pending_before = guard.0.cold().has_pending();
            let cold_done = guard.0.cold_mut().complete_pending(false);
            let ready3 = guard.0.drain_ready();
            if guard.0.hot().has_pending_batches() {
                guard.0.resume_batches();
            }
            guard.0.heavy_enter();
            if guard.0.hot().pending_count() == 0
                && !guard.0.hot().in_checkpoint()
                && cold_done
                && guard.0.ready.is_empty()
                && (!guard.0.user || !guard.0.store.checkpoint.is_pending_for(guard.0.guid))
            {
                break true;
            }
            if !wait {
                break false;
            }
            let progressed = hot_progress
                || ready3
                || guard.0.hot().pending_count() != hot_pending_before
                || guard.0.cold().has_pending() != cold_pending_before;
            if progressed {
                spins = 0;
            }
            if spins < MAX_SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
            } else if let Some(seq) = ticket
                && !guard.0.should_yield_immediately()
                && !guard.0.in_phase_barrier()
                && guard.0.has_in_flight_disk_io()
            {
                guard.0.notifier.wait_timeout(seq, Some(POLL_INTERVAL));
            } else {
                std::thread::yield_now();
            }
        };
        drop(guard);
        if done {
            self.unpin_if_idle();
        }
        done
    }

    fn has_in_flight_disk_io(&self) -> bool {
        self.hot().has_in_flight_disk_io() || self.cold().has_in_flight_disk_io()
    }

    /// Non-busy-spin bounded wait for pending hot/cold operations and active
    /// joint checkpoints, releasing slow-path pins via `unpin_if_idle()` on completion.
    ///
    /// Returns `true` when all pending operations and checkpoint phases finish;
    /// returns `false` if `timeout` elapses first.
    pub fn complete_pending_wait(&mut self, timeout: Option<Duration>) -> bool {
        drive_pending_wait(self, timeout)
    }

    /// Returns a runtime-agnostic [`std::future::Future`] driving pending hot/cold
    /// operations to completion via [`std::task::Waker`] notifications from
    /// async device I/O callbacks.
    ///
    /// `F2Session` remains thread-pinned (`!Send`); use inside a single-threaded
    /// executor or Tokio `LocalSet`. Dropping the future before completion
    /// clears its registered waker cleanly.
    pub fn complete_pending_future(&mut self) -> CompletePendingFuture<'_, Self> {
        CompletePendingFuture::new(self)
    }

    /// Drives pending operations while an automatic background F2 compaction is running.
    pub fn complete_pending_compactions(&mut self) {
        while self.store.auto_compaction_scheduled() {
            self.complete_pending(false);
            std::thread::yield_now();
        }
    }

    /// Detaches an idle user `F2Session` from hot/cold epoch slots,
    /// `ReclaimTracker`, and checkpoint barriers so it cannot wedge future
    /// `checkpoint_async` runs while idle in a connection pool.
    ///
    /// Returns `Err((self, Status::Pending))` if pending operations remain
    /// (call `complete_pending(true)` first). If a checkpoint is already active,
    /// completes participation and records `(guid, serial)` into `SessionHistory`
    /// before detaching.
    #[allow(clippy::result_large_err)]
    pub fn pause(self) -> Result<PausedF2Session<'a, K, V>, (Self, Status)> {
        if self.has_pending() {
            return Err((self, Status::Pending));
        }
        let store = self.store;
        let guid = self.guid;
        let serial = self.serial();
        drop(self);
        Ok(PausedF2Session {
            store,
            guid,
            serial,
        })
    }
}

impl<K: Key, V: Value> Drop for F2Session<'_, K, V> {
    fn drop(&mut self) {
        struct CleanupGuard<'s, 'a, K: Key, V: Value> {
            session: &'s mut F2Session<'a, K, V>,
            finished: bool,
        }
        impl<K: Key, V: Value> Drop for CleanupGuard<'_, '_, K, V> {
            fn drop(&mut self) {
                if !self.finished {
                    self.session.ready.clear();
                }
                {
                    let _gate = self.session.user.then(|| {
                        self.session
                            .store
                            .session_gate
                            .read()
                            .unwrap_or_else(PoisonError::into_inner)
                    });
                    if self.session.user {
                        self.session
                            .store
                            .active_user_guids
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .remove(&self.session.guid);
                        if !self.finished {
                            // Mark this session abandoned under `session_gate.read()`
                            // before dropping `hot`/`cold` so no concurrent
                            // `checkpoint_async` can observe `guid` as active or
                            // re-add it to `pending_callbacks`.
                            self.session
                                .store
                                .checkpoint
                                .cancel_dropped_session_callback(self.session.guid);
                        }
                    }
                    self.session.hot.take();
                    self.session.cold.take();
                }
                if let Some(idx) = self.session.pin_slot.take()
                    && self.session.store.reclaim.release(idx)
                {
                    self.session.store.try_truncate_logs();
                }
                self.session.store.checkpoint.notify_admission_waiters();
            }
        }
        let mut guard = CleanupGuard {
            session: self,
            finished: false,
        };
        if std::thread::panicking() {
            // Abandon remaining user continuations and detach cleanly via
            // `CleanupGuard` without risking double-panic `SIGABRT` or deadlock.
            return;
        }
        if !guard.session.user {
            guard.session.complete_pending(true);
            guard.session.unpin_if_idle();
            guard.finished = true;
            return;
        }
        // User session: participate in any in-flight F2 checkpoint until the
        // session can detach cleanly under `session_gate.read()`.
        loop {
            guard.session.complete_pending(false);
            guard.session.refresh();
            let _gate = guard
                .session
                .store
                .session_gate
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            let ready_to_exit = !guard.session.has_pending()
                && !guard.session.hot().in_checkpoint()
                && !guard.session.cold().in_checkpoint()
                && !guard
                    .session
                    .store
                    .checkpoint
                    .is_pending_for(guard.session.guid);
            if ready_to_exit {
                let serial = guard.session.serial();
                let guid = guard.session.guid;
                // Drop `hot` and `cold` while holding `session_gate.read()` so
                // no new `checkpoint_async` can capture this dying session's
                // epoch slots after we stop refreshing.
                guard.session.hot.take();
                guard.session.cold.take();
                if let Some(history) = guard.session.history {
                    history
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .record(guid, serial);
                }
                guard
                    .session
                    .store
                    .active_user_guids
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .remove(&guid);
                guard.finished = true;
                break;
            }
            drop(_gate);
            std::thread::yield_now();
        }
    }
}

impl<K: Key, V: Value> PendingDriver for F2Session<'_, K, V> {
    fn register_waker(&self, waker: &Waker) {
        self.notifier.register_waker(waker);
    }

    fn clear_waker(&self) {
        self.notifier.clear_waker();
    }

    fn notifier_seq(&self) -> u64 {
        self.notifier.seq()
    }

    fn wait_notifier(&self, seen_seq: u64, timeout: Option<Duration>) {
        self.notifier.wait_timeout(seen_seq, timeout);
    }

    fn step_nonblocking(&mut self) -> bool {
        self.complete_pending(false)
    }

    fn should_yield_immediately(&self) -> bool {
        !self.ready.is_empty()
            || self.hot().has_retry()
            || self.cold().has_queued_ready_or_retry()
            || self.hot().growing()
    }

    fn in_phase_barrier(&self) -> bool {
        self.hot().in_checkpoint()
            || self.cold().in_checkpoint()
            || (self.user && self.store.checkpoint.is_pending_for(self.guid))
    }

    fn has_in_flight_disk_io(&self) -> bool {
        F2Session::has_in_flight_disk_io(self)
    }
}
