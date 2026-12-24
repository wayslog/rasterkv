//! Light-epoch protection (FASTER `light_epoch.h`).
//!
//! Sessions protect once and advance with `refresh`; operations never enter or
//! leave the epoch. Deferred actions run once every protected slot has moved
//! past the epoch in which they were registered.
use crate::types::guid::Guid;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

/// Default number of user session epoch slots (FASTER `kMaxNumThreads` parity).
pub const MAX_SLOTS: usize = 128;
/// Maximum configurable user session epoch slots (bounded well within the
/// 41-bit hybrid-log tail reservation offset limit).
pub const MAX_CONFIGURABLE_SLOTS: usize = 4096;
/// Dedicated internal helper slots (compaction assistants, scanners,
/// diagnostics) disjoint from user session slots.
pub(crate) const HELPER_SLOTS: usize = 64;
const DRAIN_SLOTS: usize = 256;
const UNPROTECTED: u64 = 0;
const FREE: u64 = u64::MAX;
const LOCKED: u64 = u64::MAX - 1;
const NO_PHASE: u8 = u8::MAX;

type Action = Box<dyn FnOnce() + Send>;

#[repr(align(128))]
struct Slot {
    local_epoch: AtomicU64,
    used: AtomicBool,
    /// Last state-machine phase this slot's session finished.
    phase_finished: AtomicU8,
    /// Sessions take part in phase barriers; internal helpers do not.
    session: AtomicBool,
    /// Seqlock counter protecting `guid_lo`/`guid_hi` for tear-free diagnostics
    /// (cold path only: never touched by `protect`/`unprotect`/`finish_thread_phase`).
    guid_seq: AtomicU64,
    guid_lo: AtomicU64,
    guid_hi: AtomicU64,
}

/// Snapshot of a single epoch slot lagging behind `current_epoch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaggingSession {
    pub guid: Guid,
    pub slot_index: usize,
    pub local_epoch: u64,
    pub epoch_lag: u64,
    pub is_helper: bool,
    pub phase_finished: u8,
}

/// Point-in-time diagnostic snapshot of a store's `LightEpoch` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochDiagnostics {
    pub current_epoch: u64,
    pub safe_to_reclaim_epoch: u64,
    pub user_slot_capacity: usize,
    pub active_user_sessions: usize,
    pub helper_slot_capacity: usize,
    pub active_helpers: usize,
    pub oldest_protected_epoch: Option<u64>,
    pub max_epoch_lag: u64,
    pub lagging_sessions: Vec<LaggingSession>,
}

#[repr(align(64))]
struct DrainEntry {
    epoch: AtomicU64,
    action: UnsafeCell<Option<Action>>,
}

#[repr(align(128))]
struct Padded<T>(T);

pub struct LightEpoch {
    current: Padded<AtomicU64>,
    safe_to_reclaim: Padded<AtomicU64>,
    drain_count: Padded<AtomicUsize>,
    overflow_count: Padded<AtomicUsize>,
    user_slots: usize,
    slots: Box<[Slot]>,
    drain: Box<[DrainEntry]>,
    overflow_drain: Mutex<Vec<(u64, Action)>>,
}

// SAFETY: `DrainEntry::action` is only accessed by the thread that moved the
// entry's `epoch` word to `LOCKED`, which grants exclusive access.
unsafe impl Sync for LightEpoch {}
// SAFETY: actions are `Send`; all other fields are atomics.
unsafe impl Send for LightEpoch {}

/// Index of a reserved epoch slot, owned by one session.
#[derive(Debug)]
pub struct SlotId(usize);

/// Protection for one operation of a session that is parked between calls.
pub(crate) struct EpochGuard<'a>(Option<&'a AtomicU64>);

impl Drop for EpochGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(slot) = self.0 {
            slot.store(UNPROTECTED, Ordering::Release);
        }
    }
}

impl Default for LightEpoch {
    fn default() -> Self {
        Self::new()
    }
}

impl LightEpoch {
    pub fn new() -> Self {
        Self::with_user_slots(MAX_SLOTS)
    }

    /// Creates an epoch table with `user_slots` user session slots (clamped/defaulted
    /// to `1..=MAX_CONFIGURABLE_SLOTS`) plus `HELPER_SLOTS` dedicated helper slots.
    pub fn with_user_slots(user_slots: usize) -> Self {
        let user_slots = if user_slots == 0 {
            MAX_SLOTS
        } else {
            user_slots
        };
        assert!(
            user_slots <= MAX_CONFIGURABLE_SLOTS,
            "max_sessions ({user_slots}) exceeds MAX_CONFIGURABLE_SLOTS ({MAX_CONFIGURABLE_SLOTS})"
        );
        Self::with_slots(user_slots, HELPER_SLOTS)
    }

    /// Creates an epoch table with explicit disjoint user and helper slot capacities.
    pub(crate) fn with_slots(user_slots: usize, helper_slots: usize) -> Self {
        let total = user_slots + helper_slots;
        let drain_cap = user_slots.saturating_mul(2).max(DRAIN_SLOTS);
        Self {
            current: Padded(AtomicU64::new(1)),
            safe_to_reclaim: Padded(AtomicU64::new(0)),
            drain_count: Padded(AtomicUsize::new(0)),
            overflow_count: Padded(AtomicUsize::new(0)),
            user_slots,
            slots: (0..total)
                .map(|_| Slot {
                    local_epoch: AtomicU64::new(UNPROTECTED),
                    used: AtomicBool::new(false),
                    phase_finished: AtomicU8::new(NO_PHASE),
                    session: AtomicBool::new(false),
                    guid_seq: AtomicU64::new(0),
                    guid_lo: AtomicU64::new(0),
                    guid_hi: AtomicU64::new(0),
                })
                .collect(),
            drain: (0..drain_cap)
                .map(|_| DrainEntry {
                    epoch: AtomicU64::new(FREE),
                    action: UnsafeCell::new(None),
                })
                .collect(),
            overflow_drain: Mutex::new(Vec::new()),
        }
    }

    /// Configured capacity of user session slots.
    #[inline]
    pub fn user_slot_capacity(&self) -> usize {
        self.user_slots
    }

    /// Reserves a slot for a session, which takes part in phase barriers.
    #[cfg(test)]
    pub fn reserve(&self) -> Option<SlotId> {
        self.reserve_slot(true, Guid(0))
    }

    /// Reserves a user session slot and records `guid` via seqlock before
    /// publishing `session = true`, so diagnostics never observe a half-written GUID.
    pub fn reserve_with_guid(&self, guid: Guid) -> Option<SlotId> {
        self.reserve_slot(true, guid)
    }

    /// Reserves a slot for an internal helper (e.g. a log scanner) from the
    /// dedicated helper partition so helpers never starve user sessions and
    /// user-session saturation never starves diagnostics or scanners.
    pub fn reserve_helper(&self) -> Option<SlotId> {
        self.reserve_slot(false, Guid(0))
    }

    /// A point-in-time count of user sessions, excluding internal helpers.
    pub fn num_active_sessions(&self) -> usize {
        self.slots[..self.user_slots]
            .iter()
            .filter(|slot| slot.used.load(Ordering::Acquire) && slot.session.load(Ordering::SeqCst))
            .count()
    }

    #[inline]
    fn write_slot_guid(slot: &Slot, guid: Guid) {
        let s = slot.guid_seq.load(Ordering::Relaxed);
        slot.guid_seq.store(s.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        slot.guid_lo.store(guid.0 as u64, Ordering::Release);
        slot.guid_hi.store((guid.0 >> 64) as u64, Ordering::Release);
        slot.guid_seq.store(s.wrapping_add(2), Ordering::Release);
    }

    fn read_slot_guid(slot: &Slot) -> Option<Guid> {
        for _ in 0..8 {
            let s1 = slot.guid_seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let lo = slot.guid_lo.load(Ordering::Acquire) as u128;
            let hi = slot.guid_hi.load(Ordering::Acquire) as u128;
            std::sync::atomic::fence(Ordering::SeqCst);
            let s2 = slot.guid_seq.load(Ordering::Acquire);
            if s1 == s2 {
                return Some(Guid(lo | (hi << 64)));
            }
        }
        None
    }

    fn reserve_slot(&self, session: bool, guid: Guid) -> Option<SlotId> {
        let range = if session {
            0..self.user_slots
        } else {
            self.user_slots..self.slots.len()
        };
        let rel = self.slots[range.clone()].iter().position(|slot| {
            slot.used
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        })?;
        let index = range.start + rel;
        if session {
            Self::write_slot_guid(&self.slots[index], guid);
        }
        // SeqCst orders session + GUID visibility before `Session::try_new`'s
        // subsequent state check so no state-machine barrier can miss an admitted session.
        self.slots[index].session.store(session, Ordering::SeqCst);
        Some(SlotId(index))
    }

    /// Demotes a reserved session slot to an internal helper slot without
    /// releasing it. Immediately excludes the slot from state-machine phase
    /// barriers while keeping it available for transient epoch protection during
    /// unwind teardown.
    pub fn demote_to_helper(&self, id: &SlotId) {
        self.unprotect(id);
        self.slots[id.0]
            .phase_finished
            .store(NO_PHASE, Ordering::Release);
        self.slots[id.0].session.store(false, Ordering::SeqCst);
    }

    pub fn release(&self, id: SlotId) {
        self.unprotect(&id);
        self.slots[id.0]
            .phase_finished
            .store(NO_PHASE, Ordering::Release);
        self.slots[id.0].session.store(false, Ordering::Release);
        if id.0 < self.user_slots {
            Self::write_slot_guid(&self.slots[id.0], Guid(0));
        }
        self.slots[id.0].used.store(false, Ordering::Release);
    }

    #[inline]
    pub fn current_epoch(&self) -> u64 {
        self.current.0.load(Ordering::Acquire)
    }

    /// Publishes the current epoch for this slot. The SeqCst store and fence
    /// order the publication before any later `Acquire` load of protected
    /// boundaries (preventing `STLR` -> `LDAR` reordering on Weak/ARMv8 memory models).
    #[inline]
    pub fn protect(&self, id: &SlotId) -> u64 {
        let epoch = self.current_epoch();
        self.slots[id.0].local_epoch.store(epoch, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        epoch
    }

    #[inline]
    pub fn protect_and_drain(&self, id: &SlotId) -> u64 {
        let epoch = self.protect(id);
        if self.drain_count.0.load(Ordering::Acquire) > 0 {
            self.drain(epoch);
        }
        epoch
    }

    #[inline]
    pub(crate) fn scoped_protection(&self, id: &SlotId) -> EpochGuard<'_> {
        let guard = EpochGuard(Some(&self.slots[id.0].local_epoch));
        self.protect_and_drain(id);
        guard
    }

    /// Returns the raw slot index for a reserved slot so same-thread unwind
    /// guards (such as F2's `OldLockGuard`) can temporarily re-enter epoch
    /// protection if the session is currently parked.
    #[inline]
    pub(crate) fn slot_index(&self, id: &SlotId) -> usize {
        id.0
    }

    /// Ensures the caller's exclusively owned slot `slot_index` is protected
    /// for the duration of the returned guard, restoring its prior parked state
    /// on drop.
    pub(crate) fn ensure_slot_protected(&self, slot_index: usize) -> EpochGuard<'_> {
        let id = SlotId(slot_index);
        let was_protected = self.is_protected(&id);
        if !was_protected {
            self.protect(&id);
        }
        EpochGuard((!was_protected).then_some(&self.slots[slot_index].local_epoch))
    }

    #[inline]
    pub fn unprotect(&self, id: &SlotId) {
        self.slots[id.0]
            .local_epoch
            .store(UNPROTECTED, Ordering::Release);
    }

    #[inline]
    pub fn is_protected(&self, id: &SlotId) -> bool {
        self.slots[id.0].local_epoch.load(Ordering::Relaxed) != UNPROTECTED
    }

    #[inline]
    pub(crate) fn has_deferred_actions(&self) -> bool {
        self.drain_count.0.load(Ordering::Acquire) != 0
    }

    pub fn bump_current_epoch(&self) -> u64 {
        let next = self.current.0.fetch_add(1, Ordering::SeqCst) + 1;
        if self.drain_count.0.load(Ordering::Acquire) > 0 {
            self.drain(next);
        }
        next
    }

    /// Bumps the epoch and runs `action` once every slot has left the prior epoch.
    pub fn bump_with_action(&self, action: impl FnOnce() + Send + 'static) -> u64 {
        let next = self.current.0.fetch_add(1, Ordering::SeqCst) + 1;
        let prior = next - 1;
        let mut action: Option<Action> = Some(Box::new(action));
        // Lock-free fast path: try to place into the fixed drain table. Make at
        // most two passes (reclaiming any expired entries once) before spilling
        // to `overflow_drain` so a lagging/unrefreshed session can never cause
        // a single-threaded self-deadlock or multi-session livelock.
        for pass in 0..2 {
            for entry in self.drain.iter() {
                let epoch = entry.epoch.load(Ordering::Acquire);
                if epoch == FREE
                    && entry
                        .epoch
                        .compare_exchange(FREE, LOCKED, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                {
                    // SAFETY: this thread holds the entry lock.
                    unsafe { *entry.action.get() = action.take() };
                    self.drain_count.0.fetch_add(1, Ordering::AcqRel);
                    entry.epoch.store(prior, Ordering::Release);
                    break;
                }
            }
            if action.is_none() {
                break;
            }
            if pass == 0 {
                self.drain(next);
            }
        }
        if let Some(overflow_action) = action.take() {
            let mut overflow = self
                .overflow_drain
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            overflow.push((prior, overflow_action));
            self.overflow_count.0.fetch_add(1, Ordering::AcqRel);
            self.drain_count.0.fetch_add(1, Ordering::AcqRel);
        }
        self.drain(next);
        next
    }

    /// Runs every registered action regardless of epochs. Only for teardown,
    /// when no session can still be protected.
    pub fn drain_all(&self) {
        loop {
            let mut ran_any = false;
            for entry in self.drain.iter() {
                let epoch = entry.epoch.load(Ordering::Acquire);
                if epoch < LOCKED
                    && entry
                        .epoch
                        .compare_exchange(epoch, LOCKED, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                {
                    // SAFETY: this thread holds the entry lock.
                    let action = unsafe { (*entry.action.get()).take() };
                    entry.epoch.store(FREE, Ordering::Release);
                    self.drain_count.0.fetch_sub(1, Ordering::AcqRel);
                    ran_any = true;
                    if let Some(action) = action {
                        action();
                    }
                }
            }
            let overflow_actions = {
                let mut overflow = self
                    .overflow_drain
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if overflow.is_empty() {
                    Vec::new()
                } else {
                    let taken = std::mem::take(&mut *overflow);
                    let count = taken.len();
                    self.overflow_count.0.fetch_sub(count, Ordering::AcqRel);
                    self.drain_count.0.fetch_sub(count, Ordering::AcqRel);
                    taken
                }
            };
            if !overflow_actions.is_empty() {
                ran_any = true;
                for (_, action) in overflow_actions {
                    action();
                }
            }
            if !ran_any {
                break;
            }
        }
    }

    /// Forgets every slot's finished phase before a new state-machine run.
    pub fn reset_phase_finished(&self) {
        for slot in &self.slots[..self.user_slots] {
            slot.phase_finished.store(NO_PHASE, Ordering::Release);
        }
    }

    /// Returns true if every active session slot (including parked F2/cold
    /// sessions) has finished `phase`.
    pub fn all_sessions_finished(&self, phase: u8) -> bool {
        self.slots[..self.user_slots].iter().all(|slot| {
            !slot.session.load(Ordering::SeqCst)
                || slot.phase_finished.load(Ordering::SeqCst) == phase
        })
    }

    /// Returns GUIDs of active user sessions that have not yet finished `phase`.
    pub fn pending_phase_guids(&self, phase: u8) -> Vec<Guid> {
        let mut pending = Vec::new();
        for slot in &self.slots[..self.user_slots] {
            if slot.used.load(Ordering::Acquire)
                && slot.session.load(Ordering::SeqCst)
                && slot.phase_finished.load(Ordering::SeqCst) != phase
                && let Some(guid) = Self::read_slot_guid(slot)
                && slot.used.load(Ordering::Acquire)
                && slot.session.load(Ordering::SeqCst)
            {
                pending.push(guid);
            }
        }
        pending
    }

    /// Captures a read-only point-in-time diagnostic snapshot of epoch lag and
    /// slot utilization. Protected slots with `current_epoch - local_epoch >= min_lag`
    /// are listed in `lagging_sessions`.
    pub fn diagnostics(&self, min_lag: u64) -> EpochDiagnostics {
        let current_epoch = self.current_epoch();
        let mut active_user_sessions = 0usize;
        let mut active_helpers = 0usize;
        let mut oldest_protected: Option<u64> = None;
        let mut max_epoch_lag = 0u64;
        let mut lagging_sessions = Vec::new();

        for (slot_index, slot) in self.slots.iter().enumerate() {
            if !slot.used.load(Ordering::Acquire) {
                continue;
            }
            let is_user_partition = slot_index < self.user_slots;
            let is_session = is_user_partition && slot.session.load(Ordering::Acquire);
            if is_session {
                active_user_sessions += 1;
            } else {
                active_helpers += 1;
            }
            let local_epoch = slot.local_epoch.load(Ordering::Acquire);
            if local_epoch == UNPROTECTED {
                continue;
            }
            oldest_protected = Some(match oldest_protected {
                Some(prev) => prev.min(local_epoch),
                None => local_epoch,
            });
            let epoch_lag = current_epoch.saturating_sub(local_epoch);
            max_epoch_lag = max_epoch_lag.max(epoch_lag);
            if epoch_lag >= min_lag {
                let guid = if is_session {
                    let Some(g) = Self::read_slot_guid(slot) else {
                        continue;
                    };
                    if !slot.used.load(Ordering::Acquire) || !slot.session.load(Ordering::Acquire) {
                        continue;
                    }
                    g
                } else {
                    Guid(0)
                };
                lagging_sessions.push(LaggingSession {
                    guid,
                    slot_index,
                    local_epoch,
                    epoch_lag,
                    is_helper: !is_session,
                    phase_finished: slot.phase_finished.load(Ordering::Acquire),
                });
            }
        }

        let oldest_or_current = oldest_protected.unwrap_or(current_epoch);
        let safe_to_reclaim_epoch = self
            .safe_to_reclaim
            .0
            .load(Ordering::Acquire)
            .max(oldest_or_current.saturating_sub(1));

        EpochDiagnostics {
            current_epoch,
            safe_to_reclaim_epoch,
            user_slot_capacity: self.user_slots,
            active_user_sessions,
            helper_slot_capacity: self.slots.len() - self.user_slots,
            active_helpers,
            oldest_protected_epoch: oldest_protected,
            max_epoch_lag,
            lagging_sessions,
        }
    }

    /// Marks `phase` finished for this slot; returns true if every active
    /// session slot has finished it, so the caller should advance the global state.
    pub fn finish_thread_phase(&self, id: &SlotId, phase: u8) -> bool {
        self.slots[id.0]
            .phase_finished
            .store(phase, Ordering::SeqCst);
        self.all_sessions_finished(phase)
    }

    pub fn has_thread_finished_phase(&self, id: &SlotId, phase: u8) -> bool {
        self.slots[id.0].phase_finished.load(Ordering::Acquire) == phase
    }

    /// Recomputes the safe-to-reclaim epoch from all protected slots.
    pub fn compute_safe_to_reclaim(&self, current: u64) -> u64 {
        std::sync::atomic::fence(Ordering::SeqCst);
        let oldest = self
            .slots
            .iter()
            .map(|slot| slot.local_epoch.load(Ordering::SeqCst))
            .filter(|&epoch| epoch != UNPROTECTED)
            .fold(current, u64::min);
        let safe = oldest - 1;
        let mut prev = self.safe_to_reclaim.0.load(Ordering::Acquire);
        while safe > prev {
            match self.safe_to_reclaim.0.compare_exchange_weak(
                prev,
                safe,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => prev = observed,
            }
        }
        safe
    }

    fn drain(&self, current: u64) {
        let safe = self.compute_safe_to_reclaim(current);
        for entry in self.drain.iter() {
            let epoch = entry.epoch.load(Ordering::Acquire);
            if epoch <= safe
                && entry
                    .epoch
                    .compare_exchange(epoch, LOCKED, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                // SAFETY: this thread holds the entry lock.
                let action = unsafe { (*entry.action.get()).take() };
                entry.epoch.store(FREE, Ordering::Release);
                if self.drain_count.0.fetch_sub(1, Ordering::AcqRel) == 1 {
                    if let Some(action) = action {
                        action();
                    }
                    return;
                }
                if let Some(action) = action {
                    action();
                }
            }
        }
        if self.overflow_count.0.load(Ordering::Acquire) > 0 {
            let ready: Vec<Action> = {
                let mut overflow = self
                    .overflow_drain
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let mut ready = Vec::new();
                let mut i = 0;
                while i < overflow.len() {
                    if overflow[i].0 <= safe {
                        ready.push(overflow.swap_remove(i).1);
                    } else {
                        i += 1;
                    }
                }
                if !ready.is_empty() {
                    let count = ready.len();
                    self.overflow_count.0.fetch_sub(count, Ordering::AcqRel);
                    self.drain_count.0.fetch_sub(count, Ordering::AcqRel);
                }
                ready
            };
            for action in ready {
                action();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn scoped_protection_parks_the_slot_after_unwind() {
        let epoch = LightEpoch::new();
        let slot = epoch.reserve().unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = epoch.scoped_protection(&slot);
            panic!("unwind");
        }));
        assert!(result.is_err());
        assert!(!epoch.is_protected(&slot));
        epoch.release(slot);
    }

    #[test]
    fn teardown_drains_overflow_once_after_the_last_protection_ends() {
        let epoch = LightEpoch::default();
        let slot = epoch.reserve().unwrap();
        let index = epoch.slot_index(&slot);
        let executed = Arc::new(AtomicU64::new(0));
        let total = epoch.drain.len() + 3;
        {
            let _outer = epoch.ensure_slot_protected(index);
            for _ in 0..total {
                let counter = executed.clone();
                epoch.bump_with_action(move || {
                    counter.fetch_add(1, Ordering::Relaxed);
                });
            }
            drop(epoch.ensure_slot_protected(index));
            assert!(epoch.is_protected(&slot));
            assert_eq!(epoch.overflow_count.0.load(Ordering::Relaxed), 3);
            assert_eq!(executed.load(Ordering::Relaxed), 0);
        }
        assert!(!epoch.is_protected(&slot));
        epoch.release(slot);
        epoch.drain_all();
        epoch.drain_all();
        assert_eq!(executed.load(Ordering::Relaxed), total as u64);
        assert_eq!(epoch.overflow_count.0.load(Ordering::Relaxed), 0);
        assert_eq!(epoch.drain_count.0.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn action_waits_for_protected_slot() {
        let epoch = LightEpoch::new();
        let reader = epoch.reserve().unwrap();
        let writer = epoch.reserve().unwrap();
        epoch.protect(&reader);
        epoch.protect(&writer);
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        epoch.bump_with_action(move || flag.store(true, Ordering::SeqCst));
        assert!(!ran.load(Ordering::SeqCst));
        epoch.protect_and_drain(&writer);
        assert!(
            !ran.load(Ordering::SeqCst),
            "reader still holds the old epoch"
        );
        epoch.protect_and_drain(&reader);
        assert!(ran.load(Ordering::SeqCst));
        epoch.release(reader);
        epoch.release(writer);
    }

    #[test]
    fn released_slots_are_reused() {
        let epoch = LightEpoch::new();
        let ids: Vec<_> = (0..MAX_SLOTS).map(|_| epoch.reserve().unwrap()).collect();
        assert!(epoch.reserve().is_none());
        ids.into_iter().for_each(|id| epoch.release(id));
        assert!(epoch.reserve().is_some());
    }

    #[test]
    fn phase_barrier_includes_parked_sessions_and_recovers_after_release() {
        let epoch = LightEpoch::new();
        let s1 = epoch.reserve().unwrap();
        let s2 = epoch.reserve().unwrap();
        let helper = epoch.reserve_helper().unwrap();
        epoch.protect(&s1);
        // s2 is parked (unprotected) like an idle F2/ColdStore session.
        epoch.unprotect(&s2);
        epoch.protect(&helper);

        epoch.reset_phase_finished();
        // s1 finishing must NOT complete the barrier while s2 is still active.
        assert!(!epoch.finish_thread_phase(&s1, 3));
        assert!(!epoch.all_sessions_finished(3));

        // Releasing s2 (e.g. an aborted try_new) allows the barrier to complete
        // on the next recheck without s1 having to re-run the phase.
        epoch.release(s2);
        assert!(epoch.all_sessions_finished(3));

        epoch.release(s1);
        epoch.release(helper);
    }

    #[test]
    fn disjoint_helpers_and_seqlock_diagnostics_report_lag_and_pending_phase() {
        let epoch = LightEpoch::with_user_slots(4);
        assert_eq!(epoch.user_slot_capacity(), 4);

        let g1 = Guid(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10);
        let g2 = Guid(0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20);
        let s1 = epoch.reserve_with_guid(g1).unwrap();
        let s2 = epoch.reserve_with_guid(g2).unwrap();
        let s3 = epoch.reserve_with_guid(Guid(3)).unwrap();
        let s4 = epoch.reserve_with_guid(Guid(4)).unwrap();
        assert!(epoch.reserve().is_none());

        // Dedicated helper slots remain available even when user slots are 100% full.
        let h1 = epoch.reserve_helper().unwrap();
        epoch.protect(&s1);
        epoch.protect(&s2);
        epoch.protect(&h1);

        // Advance current epoch 3 times while s1 stays pinned at epoch 1 and s2 refreshes.
        epoch.bump_current_epoch();
        epoch.bump_current_epoch();
        epoch.bump_current_epoch();
        epoch.protect(&s2);

        let diag = epoch.diagnostics(2);
        assert_eq!(diag.current_epoch, 4);
        assert_eq!(diag.user_slot_capacity, 4);
        assert_eq!(diag.active_user_sessions, 4);
        assert_eq!(diag.helper_slot_capacity, HELPER_SLOTS);
        assert_eq!(diag.active_helpers, 1);
        assert_eq!(diag.oldest_protected_epoch, Some(1));
        assert_eq!(diag.max_epoch_lag, 3);
        assert!(
            diag.lagging_sessions
                .iter()
                .any(|l| l.guid == g1 && l.epoch_lag == 3 && !l.is_helper)
        );
        assert!(
            diag.lagging_sessions
                .iter()
                .any(|l| l.is_helper && l.epoch_lag == 3)
        );
        assert!(!diag.lagging_sessions.iter().any(|l| l.guid == g2));

        // Phase barrier pending GUIDs exclude sessions that already finished `phase = 3`.
        epoch.reset_phase_finished();
        assert!(!epoch.finish_thread_phase(&s2, 3));
        let pending = epoch.pending_phase_guids(3);
        assert!(pending.contains(&g1));
        assert!(!pending.contains(&g2));

        for s in [s1, s2, s3, s4, h1] {
            epoch.release(s);
        }
    }
}
