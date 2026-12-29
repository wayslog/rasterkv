//! Cross-tier routed RMW state machine for [`F2Session`].

use super::F2Session;
use crate::store::cpr_gate::OpMode;
use crate::store::ops::Outcome;
use crate::store::state::Phase;
use crate::store::{FasterKvCore, Status};
use crate::types::address::Address;
use crate::types::kv::{Key, KeyContext, ReadContext, RmwContext, Value, delegate_key_context};
use crate::types::record::AlignedUninitBlock;
use std::cell::{Cell, RefCell};
use std::ops::ControlFlow;
use std::rc::Rc;
use std::sync::PoisonError;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct HotSnapshot {
    head: Address,
    begin: Address,
}

enum AsyncRmwStep {
    AfterHot {
        expected: HotSnapshot,
        status: Status,
    },
    AfterCold {
        expected: HotSnapshot,
        cold_status: Status,
        words: Vec<AlignedUninitBlock>,
    },
    TryPublish {
        expected: HotSnapshot,
        words: Option<Vec<AlignedUninitBlock>>,
    },
    RestartHot,
}

#[derive(Clone)]
struct ColdValueRead<C, F> {
    ctx: C,
    spare: Rc<Cell<Vec<AlignedUninitBlock>>>,
    words: Vec<AlignedUninitBlock>,
    complete: F,
}

delegate_key_context!([K: Key, C: KeyContext<K>, F] ColdValueRead<C, F> => |self| self.ctx);

impl<K: Key, V: Value, C: KeyContext<K>, F: FnMut(&mut C, Vec<AlignedUninitBlock>, Status)>
    ReadContext<K, V> for ColdValueRead<C, F>
{
    fn get(&mut self, _: &V) {
        unreachable!("cold reads supply the complete record allocation");
    }

    unsafe fn get_from_log(&mut self, value: *const V, _: bool) {
        // SAFETY: The caller protects the complete initialized value.
        let len = unsafe { V::size_ptr(value) } as usize;
        self.words = self.spare.take();
        if self.words.len() != len.div_ceil(size_of::<AlignedUninitBlock>()) {
            self.words = AlignedUninitBlock::alloc_bytes(len);
        }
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
        (self.complete)(&mut self.ctx, std::mem::take(&mut self.words), status);
    }
}

/// Releases a held old-side hot checkpoint lock unless ownership is transferred
/// into a `Session::pending` entry.
struct OldLockGuard<'a, K: Key, V: Value> {
    store: &'a FasterKvCore<K, V>,
    hot_slot_index: usize,
    hash: u64,
    armed: bool,
}

impl<'a, K: Key, V: Value> OldLockGuard<'a, K, V> {
    fn new(store: &'a FasterKvCore<K, V>, hot_slot_index: usize, hash: u64, armed: bool) -> Self {
        Self {
            store,
            hot_slot_index,
            hash,
            armed,
        }
    }

    fn is_armed(&self) -> bool {
        self.armed
    }

    fn disarm(&mut self) -> bool {
        std::mem::replace(&mut self.armed, false)
    }
}

impl<K: Key, V: Value> Drop for OldLockGuard<'_, K, V> {
    fn drop(&mut self) {
        if self.armed {
            // Re-enter epoch protection on the session's exclusively owned hot
            // slot if currently parked so `self.store.locks()` never dereferences
            // `*mut CheckpointLocks` outside epoch protection.
            let _epoch = self
                .store
                .epoch()
                .ensure_slot_protected(self.hot_slot_index);
            if let Some(locks) = self.store.locks() {
                locks.unlock_old(self.hash);
            }
        }
    }
}

impl<'a, K: Key, V: Value> F2Session<'a, K, V> {
    /// Updates the hot value, or reads the cold value and conditionally
    /// publishes an updated copy in the hot log while maintaining CPR version
    /// and lock invariants across concurrent F2 checkpoints.
    pub fn rmw<C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        ctx.clear_write_status();
        #[cfg(feature = "stats")]
        let collect = self.hot().store().stats_counters().enabled();
        #[cfg(feature = "stats")]
        let started = collect.then(std::time::Instant::now);
        #[cfg(feature = "stats")]
        let mut invalidations = 0u32;
        let hash = ctx.key_hash();
        self.buckets.prefetch(hash);
        let prev_serial = self.hot().serial();
        loop {
            let ready = self.ready.clone();
            let (begin, head, status) = self.with_hot(|hot| {
                hot.rmw_routed(
                    ctx,
                    serial,
                    hash,
                    #[cfg(feature = "stats")]
                    collect,
                    #[cfg(feature = "stats")]
                    &mut invalidations,
                    move |entry_id, begin, head, ctx, status| {
                        let mut pending = ctx.clone();
                        let expected = HotSnapshot { begin, head };
                        ready.push(Box::new(move |session| {
                            session.continue_routed_rmw_after_hot(
                                entry_id,
                                &mut pending,
                                serial,
                                prev_serial,
                                expected,
                                status,
                            );
                        }));
                    },
                )
            });
            let expected = HotSnapshot { begin, head };
            match self.finish_hot_rmw_sync(
                ctx,
                serial,
                prev_serial,
                expected,
                status,
                #[cfg(feature = "stats")]
                collect,
                #[cfg(feature = "stats")]
                &mut invalidations,
            ) {
                ControlFlow::Break(status) => {
                    #[cfg(feature = "stats")]
                    if collect && status != Status::Pending {
                        self.hot().store().stats_counters().record_sync(
                            crate::stats::StatsOpKind::Rmw,
                            0,
                            invalidations,
                        );
                        if let Some(t) = started {
                            self.hot()
                                .store()
                                .stats_counters()
                                .latency
                                .record_us(t.elapsed().as_micros().min(u64::MAX as u128) as u64);
                        }
                    }
                    self.unpin_if_idle();
                    return status;
                }
                ControlFlow::Continue(()) => {
                    self.hot_mut().set_serial(prev_serial);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_hot_rmw_sync<C>(
        &mut self,
        ctx: &mut C,
        serial: u64,
        prev_serial: u64,
        expected: HotSnapshot,
        status: Status,
        #[cfg(feature = "stats")] collect: bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> ControlFlow<Status>
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        let hash = ctx.key_hash();
        match status {
            Status::Aborted => {
                let mut old_lock =
                    OldLockGuard::new(self.store.hot.core(), self.hot().slot_index(), hash, false);
                return self.try_publish_rmw_sync(
                    ctx,
                    serial,
                    prev_serial,
                    expected,
                    None,
                    &mut old_lock,
                    #[cfg(feature = "stats")]
                    collect,
                    #[cfg(feature = "stats")]
                    invalidations,
                );
            }
            Status::NotFound => {}
            status => return ControlFlow::Break(status),
        }

        let locked = if self.hot().phase() == Phase::Prepare {
            match self.with_hot(|hot| hot.try_lock_old_for_routed(hash)) {
                Ok(locked) => locked,
                Err(()) => {
                    self.with_hot(|hot| hot.shift(prev_serial, serial));
                    return ControlFlow::Continue(());
                }
            }
        } else {
            false
        };
        let mut old_lock =
            OldLockGuard::new(self.store.hot.core(), self.hot().slot_index(), hash, locked);

        let ready = self.ready.clone();
        let entry_id = self.hot_mut().reserve_pending_id();
        let mut read = ColdValueRead {
            spare: self.rmw_buffer.get_or_insert_default().clone(),
            ctx: ctx.clone(),
            words: Vec::new(),
            complete: move |ctx: &mut C, words: Vec<AlignedUninitBlock>, status| {
                let mut pending = ctx.clone();
                ready.push(Box::new(move |session| {
                    session.continue_routed_rmw_after_cold(
                        entry_id,
                        &mut pending,
                        serial,
                        prev_serial,
                        expected,
                        status,
                        words,
                    );
                }));
            },
        };
        let cold_status = self.cold_mut().read(&mut read, serial);
        let flow = match cold_status {
            Status::Pending => {
                let marked = old_lock.is_armed();
                self.with_hot(|hot| {
                    hot.park_external(
                        entry_id,
                        hash,
                        marked,
                        #[cfg(feature = "stats")]
                        collect.then_some((crate::stats::StatsOpKind::Rmw, *invalidations)),
                    )
                });
                old_lock.disarm();
                ControlFlow::Break(Status::Pending)
            }
            Status::Ok => self.try_publish_rmw_sync(
                ctx,
                serial,
                prev_serial,
                expected,
                Some(read.words),
                &mut old_lock,
                #[cfg(feature = "stats")]
                collect,
                #[cfg(feature = "stats")]
                invalidations,
            ),
            Status::NotFound => self.try_publish_rmw_sync(
                ctx,
                serial,
                prev_serial,
                expected,
                None,
                &mut old_lock,
                #[cfg(feature = "stats")]
                collect,
                #[cfg(feature = "stats")]
                invalidations,
            ),
            other => ControlFlow::Break(other),
        };
        if old_lock.disarm() {
            self.with_hot(|hot| hot.unlock_old_for_routed(hash));
        }
        flow
    }

    fn recycle_rmw_buffer(&self, words: Option<Vec<AlignedUninitBlock>>) {
        if let Some(words) = words
            && words.capacity() <= size_of::<V>().div_ceil(size_of::<AlignedUninitBlock>())
            && let Some(cache) = &self.rmw_buffer
        {
            cache.set(words);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_publish_rmw_sync<C>(
        &mut self,
        ctx: &mut C,
        serial: u64,
        prev_serial: u64,
        expected: HotSnapshot,
        mut words: Option<Vec<AlignedUninitBlock>>,
        old_lock: &mut OldLockGuard<'_, K, V>,
        #[cfg(feature = "stats")] collect: bool,
        #[cfg(feature = "stats")] invalidations: &mut u32,
    ) -> ControlFlow<Status>
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        if !old_lock.is_armed() && self.hot().growing() {
            self.with_hot(|hot| hot.heavy_enter());
        }
        let mode = OpMode {
            holds_old: old_lock.is_armed(),
            ..self.hot().mode()
        };
        let (outcome, wal_lsn) = {
            let _cut = self.hot_cut.read().unwrap_or_else(PoisonError::into_inner);
            self.with_hot(|hot| {
                if hot.store().hlog().begin.load() != expected.begin {
                    return (Outcome::Done(Status::Aborted), None);
                }
                let source = words
                    .as_mut()
                    .map(|w| w.as_mut_ptr().cast::<V>() as *const V);
                // SAFETY: A successful cold read copied a complete `V` into
                // 64-byte-aligned mutable storage (`as_mut_ptr()` preserves
                // provenance for `V` with `UnsafeCell` and inline tails) that
                // stays live through the append.
                unsafe {
                    hot.insert_rmw_if_head(
                        ctx,
                        mode,
                        expected.head,
                        source,
                        #[cfg(feature = "stats")]
                        invalidations,
                    )
                }
            })
        };
        // `_cut` and any `Phase::Prepare` old-side lock are released before
        // waiting on WAL `fdatasync`, shift, or suspension.
        let outcome = self.finish_routed_wal_sync(outcome, wal_lsn, |this| {
            if old_lock.disarm() {
                this.with_hot(|hot| hot.unlock_old_for_routed(ctx.key_hash()));
            }
        });
        if matches!(outcome, Outcome::Done(_)) {
            self.recycle_rmw_buffer(words.take());
        }
        match outcome {
            Outcome::Done(Status::Aborted) => ControlFlow::Continue(()),
            Outcome::Done(status) => ControlFlow::Break(status),
            Outcome::Shift => {
                // Release any old-side lock before shifting versions.
                if old_lock.disarm() {
                    self.with_hot(|hot| hot.unlock_old_for_routed(ctx.key_hash()));
                }
                self.with_hot(|hot| hot.shift(prev_serial, serial));
                ControlFlow::Continue(())
            }
            Outcome::RetryLater { marked } => {
                let hash = ctx.key_hash();
                let marked = old_lock.is_armed() || marked;
                let id = self.hot_mut().reserve_pending_id();
                self.with_hot(|hot| {
                    hot.park_external(
                        id,
                        hash,
                        marked,
                        #[cfg(feature = "stats")]
                        collect.then_some((crate::stats::StatsOpKind::Rmw, *invalidations)),
                    )
                });
                old_lock.disarm();
                self.schedule_publish_retry(
                    id,
                    ctx.clone(),
                    serial,
                    prev_serial,
                    expected,
                    words,
                    marked,
                );
                ControlFlow::Break(Status::Pending)
            }
            Outcome::Disk { .. } => unreachable!("insert_rmw_if_head never reads disk"),
        }
    }

    fn continue_routed_rmw_after_hot<C>(
        &mut self,
        entry_id: u64,
        ctx: &mut C,
        serial: u64,
        prev_serial: u64,
        expected: HotSnapshot,
        status: Status,
    ) where
        C: RmwContext<K, V> + Clone + 'static,
    {
        self.drive_routed_rmw_async(
            entry_id,
            ctx,
            serial,
            prev_serial,
            AsyncRmwStep::AfterHot { expected, status },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn continue_routed_rmw_after_cold<C>(
        &mut self,
        entry_id: u64,
        ctx: &mut C,
        serial: u64,
        prev_serial: u64,
        expected: HotSnapshot,
        cold_status: Status,
        words: Vec<AlignedUninitBlock>,
    ) where
        C: RmwContext<K, V> + Clone + 'static,
    {
        self.drive_routed_rmw_async(
            entry_id,
            ctx,
            serial,
            prev_serial,
            AsyncRmwStep::AfterCold {
                expected,
                cold_status,
                words,
            },
        );
    }

    fn try_publish_rmw_async<C>(
        &mut self,
        entry_id: u64,
        ctx: &mut C,
        serial: u64,
        prev_serial: u64,
        expected: HotSnapshot,
        words: Option<Vec<AlignedUninitBlock>>,
    ) where
        C: RmwContext<K, V> + Clone + 'static,
    {
        self.drive_routed_rmw_async(
            entry_id,
            ctx,
            serial,
            prev_serial,
            AsyncRmwStep::TryPublish { expected, words },
        );
    }

    /// Iterative state machine for asynchronous cross-tier RMW promotion so
    /// repeated CAS aborts or CPR shifts never recurse across stack frames.
    fn drive_routed_rmw_async<C>(
        &mut self,
        entry_id: u64,
        ctx: &mut C,
        serial: u64,
        prev_serial: u64,
        initial: AsyncRmwStep,
    ) where
        C: RmwContext<K, V> + Clone + 'static,
    {
        let mut next = Some(initial);
        while let Some(step) = next.take() {
            match step {
                AsyncRmwStep::AfterHot { expected, status } => match status {
                    Status::Aborted => {
                        next = Some(AsyncRmwStep::TryPublish {
                            expected,
                            words: None,
                        });
                    }
                    Status::NotFound => {
                        let hash = ctx.key_hash();
                        self.with_hot(|hot| hot.set_external_parked(entry_id, hash));
                        let ready = self.ready.clone();
                        let mut read = ColdValueRead {
                            spare: self.rmw_buffer.get_or_insert_default().clone(),
                            ctx: ctx.clone(),
                            words: Vec::new(),
                            complete: move |ctx: &mut C, words: Vec<AlignedUninitBlock>, status| {
                                let mut pending = ctx.clone();
                                ready.push(Box::new(move |session| {
                                    session.continue_routed_rmw_after_cold(
                                        entry_id,
                                        &mut pending,
                                        serial,
                                        prev_serial,
                                        expected,
                                        status,
                                        words,
                                    );
                                }));
                            },
                        };
                        let cold_status = self.cold_mut().read(&mut read, serial);
                        if cold_status != Status::Pending {
                            next = Some(AsyncRmwStep::AfterCold {
                                expected,
                                cold_status,
                                words: read.words,
                            });
                        }
                    }
                    other => {
                        self.with_hot(|hot| hot.finish_pending_entry(entry_id));
                        ctx.on_complete(other);
                    }
                },
                AsyncRmwStep::AfterCold {
                    expected,
                    cold_status,
                    words,
                } => match cold_status {
                    Status::Ok => {
                        next = Some(AsyncRmwStep::TryPublish {
                            expected,
                            words: Some(words),
                        });
                    }
                    Status::NotFound => {
                        next = Some(AsyncRmwStep::TryPublish {
                            expected,
                            words: None,
                        });
                    }
                    other => {
                        self.with_hot(|hot| hot.finish_pending_entry(entry_id));
                        ctx.on_complete(other);
                    }
                },
                AsyncRmwStep::TryPublish {
                    expected,
                    mut words,
                } => {
                    if self.hot().growing() {
                        self.schedule_publish_retry(
                            entry_id,
                            ctx.clone(),
                            serial,
                            prev_serial,
                            expected,
                            words,
                            false,
                        );
                        return;
                    }
                    struct FinishEntryOnUnwind<'s, 'a, K: Key, V: Value> {
                        session: &'s mut F2Session<'a, K, V>,
                        entry_id: u64,
                        armed: bool,
                    }
                    impl<K: Key, V: Value> Drop for FinishEntryOnUnwind<'_, '_, K, V> {
                        fn drop(&mut self) {
                            if self.armed {
                                self.session
                                    .with_hot(|hot| hot.finish_pending_entry(self.entry_id));
                            }
                        }
                    }
                    let (outcome, wal_lsn) = {
                        let mut guard = FinishEntryOnUnwind {
                            session: self,
                            entry_id,
                            armed: true,
                        };
                        let _cut = guard
                            .session
                            .hot_cut
                            .read()
                            .unwrap_or_else(PoisonError::into_inner);
                        let (outcome, wal_lsn) = guard.session.with_hot(|hot| {
                            if hot.store().hlog().begin.load() != expected.begin {
                                return (Outcome::Done(Status::Aborted), None);
                            }
                            let mode = hot.entry_mode_by_id(entry_id);
                            let source = words
                                .as_mut()
                                .map(|w| w.as_mut_ptr().cast::<V>() as *const V);
                            #[cfg(feature = "stats")]
                            let mut inv = 0u32;
                            // SAFETY: A successful cold read copied a complete `V` into
                            // 64-byte-aligned mutable storage (`as_mut_ptr()` preserves
                            // provenance for `V` with `UnsafeCell` and inline tails) that
                            // stays live through the append.
                            let res = unsafe {
                                hot.insert_rmw_if_head(
                                    ctx,
                                    mode,
                                    expected.head,
                                    source,
                                    #[cfg(feature = "stats")]
                                    &mut inv,
                                )
                            };
                            #[cfg(feature = "stats")]
                            if inv != 0 {
                                hot.add_entry_invalidations(entry_id, inv);
                            }
                            res
                        });
                        guard.armed = false;
                        (outcome, wal_lsn)
                    };
                    // `_cut` and any `Phase::Prepare` old-side lock are released
                    // before waiting on WAL `fdatasync`, retry, shift, or hot restart.
                    let outcome = self.finish_routed_wal_sync(outcome, wal_lsn, |this| {
                        this.with_hot(|hot| hot.release_pending_old_lock(entry_id));
                    });
                    if matches!(outcome, Outcome::Done(_)) {
                        self.recycle_rmw_buffer(words.take());
                    }
                    match outcome {
                        Outcome::Done(Status::Aborted) => {
                            next = Some(AsyncRmwStep::RestartHot);
                        }
                        Outcome::Done(status) => {
                            self.with_hot(|hot| hot.finish_pending_entry(entry_id));
                            ctx.on_complete(status);
                        }
                        Outcome::RetryLater { marked } => {
                            self.schedule_publish_retry(
                                entry_id,
                                ctx.clone(),
                                serial,
                                prev_serial,
                                expected,
                                words,
                                marked,
                            );
                        }
                        Outcome::Shift => {
                            // Restore `prev_serial` across the shift unless a newer
                            // operation has already advanced `self.hot.serial`.
                            self.with_hot(|hot| {
                                hot.shift_preserving_newer_serial(prev_serial, serial);
                                hot.reset_pending_version(entry_id);
                            });
                            next = Some(AsyncRmwStep::RestartHot);
                        }
                        Outcome::Disk { .. } => {
                            unreachable!("insert_rmw_if_head never reads disk")
                        }
                    }
                }
                AsyncRmwStep::RestartHot => {
                    let ready = self.ready.clone();
                    let (begin, head, outcome) = self.with_hot(|hot| {
                        hot.retry_hot_rmw_on_entry(
                            entry_id,
                            ctx,
                            move |id, begin, head, ctx, status| {
                                let mut pending = ctx.clone();
                                let expected = HotSnapshot { begin, head };
                                ready.push(Box::new(move |session| {
                                    session.continue_routed_rmw_after_hot(
                                        id,
                                        &mut pending,
                                        serial,
                                        prev_serial,
                                        expected,
                                        status,
                                    );
                                }));
                            },
                        )
                    });
                    let expected = HotSnapshot { begin, head };
                    match outcome {
                        Outcome::Done(Status::Pending) => {}
                        Outcome::Done(status @ (Status::NotFound | Status::Aborted)) => {
                            next = Some(AsyncRmwStep::AfterHot { expected, status });
                        }
                        Outcome::Done(status) => {
                            self.with_hot(|hot| hot.finish_pending_entry(entry_id));
                            ctx.on_complete(status);
                        }
                        Outcome::Shift => {
                            self.with_hot(|hot| {
                                hot.shift_preserving_newer_serial(prev_serial, serial);
                                hot.reset_pending_version(entry_id);
                            });
                            next = Some(AsyncRmwStep::RestartHot);
                        }
                        Outcome::Disk { .. } | Outcome::RetryLater { .. } => {
                            unreachable!("retry_hot_rmw_on_entry handles pending outcomes")
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn finish_routed_wal_sync(
        &mut self,
        outcome: Outcome,
        wal_lsn: Option<u64>,
        release_old: impl FnOnce(&mut Self),
    ) -> Outcome {
        if wal_lsn.is_some() && matches!(outcome, Outcome::Done(s) if s != Status::Aborted) {
            release_old(self);
        }
        match self.store.hot.wait_wal_lsn_parked(wal_lsn) {
            Ok(()) => outcome,
            Err(err) => Outcome::Done(err),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_publish_retry<C>(
        &mut self,
        entry_id: u64,
        ctx: C,
        serial: u64,
        prev_serial: u64,
        expected: HotSnapshot,
        words: Option<Vec<AlignedUninitBlock>>,
        marked: bool,
    ) where
        C: RmwContext<K, V> + Clone + 'static,
    {
        let hash = ctx.key_hash();
        let ready = self.ready.clone();
        let state = RefCell::new(Some((ctx, words)));
        self.with_hot(|hot| {
            hot.set_external_retry(
                entry_id,
                hash,
                marked,
                Box::new(move || {
                    if let Some((mut ctx, words)) = state.borrow_mut().take() {
                        ready.push(Box::new(move |session| {
                            session.try_publish_rmw_async(
                                entry_id,
                                &mut ctx,
                                serial,
                                prev_serial,
                                expected,
                                words,
                            );
                        }));
                    }
                }),
            );
        });
    }
}
