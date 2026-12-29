//! Session admission, timeout wait, pause, and resume (`PausedSession`).
use super::Session;
use crate::common::notify::PendingEntries;
use crate::store::FasterKvCore;
use crate::store::state::{Action, Phase};
use crate::types::guid::Guid;
use crate::types::kv::{Key, Value};
use crate::types::status::Status;
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdmitErr {
    /// Non-retryable: duplicate active GUID or `Action::Recover`.
    Permanent(Status),
    /// Transient: store is executing a non-Recover state-machine action.
    Busy,
    /// Transient: all user session slots are currently occupied.
    SlotsFull,
}

/// A paused single-store session detached from the store's epoch table and
/// phase barriers.
///
/// While paused, this handle consumes zero epoch slots and cannot stall
/// reclamation, checkpoints, GC, or index growth. Call [`Self::resume`] or
/// [`Self::resume_timeout`] to re-attach with the preserved `(guid, serial)`.
pub struct PausedSession<'a, K: Key, V: Value> {
    store: &'a FasterKvCore<K, V>,
    guid: Guid,
    serial: u64,
}

impl<K: Key, V: Value> std::fmt::Debug for PausedSession<'_, K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PausedSession")
            .field("guid", &self.guid)
            .field("serial", &self.serial)
            .finish()
    }
}

impl<'a, K: Key, V: Value> PausedSession<'a, K, V> {
    pub fn guid(&self) -> Guid {
        self.guid
    }

    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// Attempts to resume immediately without waiting. Returns `Err((self, status))`
    /// if the store is busy, slots are full, or `guid` is already active.
    pub fn resume(self) -> Result<Session<'a, K, V>, (Self, Status)> {
        self.resume_timeout(std::time::Duration::ZERO)
    }

    /// Attempts to resume, waiting up to `timeout` for transient checkpoints,
    /// GC, index growth, or full session slots to clear.
    pub fn resume_timeout(
        self,
        timeout: std::time::Duration,
    ) -> Result<Session<'a, K, V>, (Self, Status)> {
        match Session::try_new_timeout(self.store, self.guid, self.serial, timeout) {
            Ok(session) => Ok(session),
            Err(status) => Err((self, status)),
        }
    }
}

impl<'a, K: Key, V: Value> Session<'a, K, V> {
    pub(crate) fn new(store: &'a FasterKvCore<K, V>, guid: Guid, serial: u64) -> Self {
        Self::try_new(store, guid, serial)
            .expect("sessions start only in REST with a unique GUID and available epoch slot")
    }

    /// Starts a session if the store is in REST and `guid` is not already active.
    /// The slot is protected before the state is checked, so an action that starts
    /// afterwards waits for this session like any other.
    pub(crate) fn try_new(store: &'a FasterKvCore<K, V>, guid: Guid, serial: u64) -> Option<Self> {
        Self::try_new_result(store, guid, serial).ok()
    }

    pub(crate) fn try_new_result(
        store: &'a FasterKvCore<K, V>,
        guid: Guid,
        serial: u64,
    ) -> Result<Self, AdmitErr> {
        let initial = store.state.load();
        if initial.phase != Phase::Rest || initial.action != Action::None {
            if initial.action == Action::Recover {
                return Err(AdmitErr::Permanent(Status::Aborted));
            }
            return Err(AdmitErr::Busy);
        }
        {
            if store
                .active_guids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&guid)
            {
                return Err(AdmitErr::Permanent(Status::Aborted));
            }
        }
        let Some(slot) = store.epoch.reserve_with_guid(guid) else {
            return Err(AdmitErr::SlotsFull);
        };
        store.epoch.protect(&slot);
        // Pair with `AtomicSystemState::store/compare_exchange` (`SeqCst`) so any
        // action that starts after this slot is reserved sees `slot.session == true`.
        std::sync::atomic::fence(Ordering::SeqCst);
        let state = store.state.load();
        // Reject while any state-machine action is starting, running, or tearing down.
        if state.phase != Phase::Rest || state.action != Action::None {
            store.epoch.demote_to_helper(&slot);
            if store.state.load().phase != Phase::Rest {
                store.advance_abandoned_barriers(&slot);
            }
            store.epoch.release(slot);
            store.notify_admission_waiters();
            return Err(if state.action == Action::Recover {
                AdmitErr::Permanent(Status::Aborted)
            } else {
                AdmitErr::Busy
            });
        }
        store.epoch.protect_and_drain(&slot);
        if !store
            .active_guids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(guid)
        {
            store.epoch.demote_to_helper(&slot);
            if store.state.load().phase != Phase::Rest {
                store.advance_abandoned_barriers(&slot);
            }
            store.epoch.release(slot);
            store.notify_admission_waiters();
            return Err(AdmitErr::Permanent(Status::Aborted));
        }
        Ok(Self {
            store,
            slot: Some(slot),
            guid,
            serial,
            phase: Phase::Rest,
            plain: store.read_cache.is_none()
                && store.maintenance.budget == 0
                && store.active_wal().is_none(),
            version: state.version,
            checkpoint_serial: serial,
            next_id: 0,
            read_pattern: Default::default(),
            pending: PendingEntries::new(),
            reservations: Default::default(),
            batches: Vec::new(),
            responses: Arc::default(),
            ready_response: None,
            retry: Vec::new(),
            gc_barrier: 0,
            generation: state.generation,
            disk_pin: None,
            persistence_callback_done_for: None,
            registered_checkpoint: None,
            session_persisted_generation: None,
            notifier: Arc::default(),
        })
    }

    pub(crate) fn try_new_timeout(
        store: &'a FasterKvCore<K, V>,
        guid: Guid,
        serial: u64,
        timeout: std::time::Duration,
    ) -> Result<Self, Status> {
        let deadline = std::time::Instant::now().checked_add(timeout);
        loop {
            let seq = *store
                .admission_wait
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let err = match Self::try_new_result(store, guid, serial) {
                Ok(session) => return Ok(session),
                Err(AdmitErr::Permanent(status)) => return Err(status),
                Err(AdmitErr::Busy) => Status::Aborted,
                Err(AdmitErr::SlotsFull) => Status::OutOfMemory,
            };
            let wait = match deadline {
                Some(dl) => {
                    let Some(rem) = dl.checked_duration_since(std::time::Instant::now()) else {
                        return Err(err);
                    };
                    if rem.is_zero() {
                        return Err(err);
                    }
                    rem.min(std::time::Duration::from_millis(5))
                }
                None => std::time::Duration::from_millis(5),
            };
            let guard = store
                .admission_wait
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if *guard == seq {
                let _ = store
                    .admission_wait
                    .1
                    .wait_timeout(guard, wait)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    /// Detaches an idle session from the store's epoch table and phase barriers
    /// so it cannot stall reclamation or future checkpoints while parked in a
    /// connection pool.
    ///
    /// Returns `Err((self, Status::Pending))` if the session still has pending
    /// operations (call `complete_pending(true)` first). If a checkpoint, GC, or
    /// index growth is already active, completes barrier participation before
    /// detaching.
    #[allow(clippy::result_large_err)]
    pub fn pause(self) -> Result<PausedSession<'a, K, V>, (Self, Status)> {
        if self.pending_count() != 0 || !self.retry.is_empty() {
            return Err((self, Status::Pending));
        }
        let store = self.store;
        let guid = self.guid;
        let serial = self.serial;
        // Cleanly finishes any in-flight barrier, releases epoch slot + GUID,
        // and wakes admission waiters.
        drop(self);
        Ok(PausedSession {
            store,
            guid,
            serial,
        })
    }
}
