//! Session epoch refresh and cooperative CPR / GC / index-growth phase transitions.
use super::{Entry, Session};
use crate::codec::SessionRecord;
use crate::common::notify::PendingEntries;
use crate::store::FasterKvCore;
use crate::store::state::{Action, Phase, SystemState};
use crate::types::kv::{Key, Value};
use std::sync::atomic::Ordering;

impl<K: Key, V: Value> Session<'_, K, V> {
    /// Waits out index growth, during which no session may use the index
    /// (FASTER `HeavyEnter`); refreshing also helps split the table.
    #[cold]
    pub(crate) fn heavy_enter(&mut self) {
        while self.growing() {
            self.refresh();
            if self.growing() {
                std::thread::yield_now();
            }
        }
    }

    #[inline(always)]
    pub(crate) fn growing(&self) -> bool {
        matches!(self.phase, Phase::GrowPrepare | Phase::GrowInProgress)
    }

    /// A CPR shift means the global state already reached v+1: catch up.
    #[cold]
    pub(crate) fn shift(&mut self, previous: u64, serial: u64) {
        self.serial = previous;
        let version = self.version;
        while self.version == version {
            self.refresh();
            if self.version == version {
                std::thread::yield_now();
            }
        }
        self.serial = serial;
    }

    /// Advances this session to `v + 1` on an asynchronous pending shift.
    /// If no newer operation has advanced `self.serial` past `op_serial`,
    /// temporarily restores `previous` so `Phase::InProgress` latches the
    /// last `v`-era serial into `self.checkpoint_serial` rather than the
    /// shifted `v + 1` operation's serial.
    #[cold]
    pub(in crate::store) fn shift_preserving_newer_serial(
        &mut self,
        previous: u64,
        op_serial: u64,
    ) {
        if self.serial == op_serial {
            self.shift(previous, op_serial);
        } else {
            let version = self.version;
            while self.version == version {
                self.refresh();
                if self.version == version {
                    std::thread::yield_now();
                }
            }
        }
    }

    /// Advances this session's epoch, runs ready deferred actions, and takes
    /// part in any checkpoint state machine in progress.
    #[inline]
    pub fn refresh(&mut self) {
        #[cfg(feature = "stats")]
        let _timer = self.store.stats.time_refresh();
        self.store.epoch.protect_and_drain(self.slot());
        self.reap_reservations();
        if self.phase != Phase::Rest || self.store.state.load().phase != Phase::Rest {
            self.handle_special_phases();
        }
        if self.store.has_refresh_callback.load(Ordering::Relaxed) {
            self.store.invoke_refresh_callback();
        }
    }

    #[cold]
    fn handle_special_phases(&mut self) {
        #[cfg(feature = "stats")]
        let _timer = self.store.stats.time_special_phases();
        self.follow_state_machine();
        self.plain = matches!(
            self.phase,
            Phase::Rest | Phase::PrepIndexCheckpoint | Phase::IndexCheckpoint
        ) && self.store.read_cache.is_none()
            && self.store.maintenance.budget == 0
            && self.store.active_wal().is_none();
    }

    fn follow_state_machine(&mut self) {
        let store = self.store;
        let final_state = store.state.load();
        if final_state.phase == Phase::Rest {
            if final_state.action == Action::None {
                self.phase = Phase::Rest;
                self.version = final_state.version;
                self.generation = final_state.generation;
                self.persistence_callback_done_for = None;
                self.registered_checkpoint = None;
                self.session_persisted_generation = None;
            }
            return;
        }
        if self.phase != Phase::Rest && self.generation != final_state.generation {
            // This session missed the REST between the previous action, whose
            // last phase it still shows, and the current one.
            self.phase = Phase::Rest;
            self.persistence_callback_done_for = None;
            self.registered_checkpoint = None;
            self.session_persisted_generation = None;
        }
        self.generation = final_state.generation;
        let mut previous = SystemState {
            action: final_state.action,
            phase: self.phase,
            version: self.version,
            generation: final_state.generation,
        };
        loop {
            let current = if previous == final_state {
                final_state
            } else {
                previous.next()
            };
            let entering = self.phase != current.phase || self.version != current.version;
            let phase_id = current.phase as u8;
            let slot = self.slot.as_ref().expect("live session");
            let finished = store.epoch.has_thread_finished_phase(slot, phase_id);
            let finish = |store: &FasterKvCore<K, V>| {
                if store.epoch.finish_thread_phase(slot, phase_id) {
                    store.global_move_to_next_state(current);
                }
            };
            match current.phase {
                Phase::PrepIndexCheckpoint | Phase::InProgress if !finished => {
                    if current.phase == Phase::InProgress && entering {
                        // The v-era requests stay tagged with version v.
                        self.checkpoint_serial = self.serial;
                    }
                    finish(store);
                }
                Phase::IndexCheckpoint if store.index_checkpoint_complete() => {
                    if current.action == Action::CheckpointIndex {
                        if !finished {
                            finish(store);
                        }
                    } else {
                        store.global_move_to_next_state(current);
                    }
                }
                Phase::Prepare if !finished => {
                    if entering {
                        Self::mark_all_pending(store, &mut self.pending);
                        for batch in &mut self.batches {
                            batch.mark_old(store);
                        }
                        store.register_session(self.guid);
                        self.registered_checkpoint = Some((current.generation, current.version));
                    }
                    finish(store);
                }
                Phase::WaitPending if !finished => {
                    if !self.pending.values().any(|e| e.version != current.version)
                        && !self.batches.iter().any(|b| b.version() != current.version)
                    {
                        finish(store);
                    }
                }
                Phase::WaitFlush if !finished && store.log_flushed() => {
                    if self.session_persisted_generation != Some(current.generation) {
                        store.persist_session(SessionRecord {
                            guid: self.guid,
                            serial: self.checkpoint_serial,
                            version: current.version.wrapping_sub(1),
                        });
                        self.session_persisted_generation = Some(current.generation);
                    }
                    finish(store);
                }
                Phase::GcIoPending if !finished => {
                    if entering {
                        self.gc_barrier = self.next_id;
                    }
                    // No I/O issued before the shift may still be in flight.
                    if !self.pending.keys().any(|&id| id < self.gc_barrier) {
                        finish(store);
                    }
                }
                Phase::GcInProgress if !finished => {
                    store.gc_collect_all();
                    finish(store);
                }
                Phase::GrowPrepare if !finished => finish(store),
                Phase::GrowInProgress if !finished => {
                    store.grow_split_all();
                    finish(store);
                }
                Phase::PersistenceCallback if !finished && store.log_checkpoint_committed() => {
                    let key = (current.generation, current.version);
                    if self.persistence_callback_done_for != Some(key) {
                        self.persistence_callback_done_for = Some(key);
                        store.persistence_callback(self.guid, self.checkpoint_serial);
                    }
                    finish(store);
                }
                _ => {}
            }
            if finished && current == final_state {
                // Recheck barrier completion in case a concurrently aborting
                // `Session::try_new` released its slot after our initial finish.
                let barrier_gated = match current.phase {
                    Phase::IndexCheckpoint => {
                        current.action == Action::CheckpointIndex
                            && store.index_checkpoint_complete()
                    }
                    Phase::PrepIndexCheckpoint
                    | Phase::Prepare
                    | Phase::InProgress
                    | Phase::WaitPending
                    | Phase::WaitFlush
                    | Phase::GcIoPending
                    | Phase::GcInProgress
                    | Phase::GrowPrepare
                    | Phase::GrowInProgress
                    | Phase::PersistenceCallback => true,
                    Phase::Rest => false,
                };
                if barrier_gated && store.epoch.all_sessions_finished(phase_id) {
                    store.global_move_to_next_state(current);
                }
            }
            self.phase = current.phase;
            self.version = current.version;
            if current == final_state {
                break;
            }
            previous = current;
        }
    }

    /// Takes the old-side lock for every request issued before PREPARE.
    fn mark_all_pending(store: &FasterKvCore<K, V>, pending: &mut PendingEntries<Entry<K, V>>) {
        let locks = store.locks().expect("checkpoint locks exist in PREPARE");
        for entry in pending.values_mut().filter(|e| !e.marked) {
            assert!(
                locks.try_lock_old(entry.op.hash()),
                "no new-side locks exist before IN_PROGRESS"
            );
            entry.marked = true;
        }
    }
}
