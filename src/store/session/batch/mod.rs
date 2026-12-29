//! One serial, checkpoint version and completion unit for a write batch.
//! The optional route supplies cold reads without a store-to-tier dependency.

mod plan;
mod prefetch;
mod publish;

use super::Session;
use crate::store::FasterKvCore;
use crate::store::checkpoint_locks::CheckpointLocks;
use crate::store::cpr_gate::OpMode;
use crate::store::state::Phase;
use crate::types::{
    BatchHandle, BatchSubmit, Key, Status, Value, WriteBatch, WriteBatchError, WriteOptions,
};
use plan::Plan;
pub(crate) use prefetch::BatchRead;
use std::sync::RwLock;

pub(crate) struct BatchRoute<'r, K, V> {
    pub(crate) hot_cut: &'r RwLock<()>,
    pub(crate) read: &'r mut dyn FnMut(&mut BatchRead<K, V>, u64) -> Status,
}

/// Old marks survive both prefetch phases. New marks are only held for the
/// current attempt. The checkpoint cannot retire its table until every
/// session has passed WaitPending and left the checkpoint.
struct Marks<'a> {
    locks: &'a CheckpointLocks,
    buckets: Vec<u64>,
    old: bool,
}

impl Drop for Marks<'_> {
    fn drop(&mut self) {
        for &bucket in &self.buckets {
            if self.old {
                self.locks.unlock_old(bucket);
            } else {
                self.locks.unlock_new(bucket);
            }
        }
    }
}

impl<K: Key, V: Value> Plan<K, V> {
    fn mark<'a>(&self, store: &'a FasterKvCore<K, V>, old: bool) -> Option<Marks<'a>> {
        let locks = store.locks().expect("batch checkpoint locks");
        let mask = store.index.buckets() - 1;
        let mut buckets: Vec<_> = self.items.iter().map(|it| it.key.hash & mask).collect();
        buckets.sort_unstable();
        buckets.dedup();
        let mut marks = Marks {
            locks,
            buckets: Vec::with_capacity(buckets.len()),
            old,
        };
        for bucket in buckets {
            let locked = if old {
                locks.try_lock_old(bucket)
            } else {
                locks.try_lock_new(bucket)
            };
            if !locked {
                return None;
            }
            marks.buckets.push(bucket);
        }
        Some(marks)
    }

    fn admit_old<'a>(&self, store: &'a FasterKvCore<K, V>, version: u32) -> Option<Marks<'a>> {
        let marks = self.mark(store, true)?;
        // Distinct tags may share a checkpoint bucket. Check each chain
        // after the final mark, before changing any record or cache entry.
        if self
            .items
            .iter()
            .any(|it| store.entry_requires_shift(store.locked_latest_version(it.key.hash), version))
        {
            return None;
        }
        Some(marks)
    }
}

struct BatchReservation<'a, K, V> {
    plan: Plan<K, V>,
    version: u32,
    serial: u64,
    options: WriteOptions,
    old: Option<Marks<'a>>,
}

pub(super) struct PendingBatch<'a, K: Key, V: Value> {
    reservation: BatchReservation<'a, K, V>,
    input: WriteBatch<K, V>,
    handle: BatchHandle,
}

impl<'a, K: Key, V: Value> PendingBatch<'a, K, V> {
    pub(super) fn mark_old(&mut self, store: &'a FasterKvCore<K, V>) {
        let reservation = &mut self.reservation;
        reservation.old = Some(
            reservation
                .plan
                .mark(store, true)
                .expect("no new writers before InProgress"),
        );
    }

    pub(super) fn marked(&self) -> bool {
        self.reservation.old.is_some()
    }

    pub(super) fn version(&self) -> u32 {
        self.reservation.version
    }

    pub(super) fn hot_reads(&self) -> usize {
        self.reservation
            .plan
            .items
            .iter()
            .filter(|it| it.sources.pending_hot())
            .count()
    }

    pub(super) fn ready(&self) -> bool {
        !self
            .reservation
            .plan
            .items
            .iter()
            .any(|it| it.sources.pending())
    }
}

impl<K: Key, V: Value> Drop for PendingBatch<'_, K, V> {
    fn drop(&mut self) {
        if self.handle.is_pending() {
            self.handle.finish(Status::Aborted);
        }
    }
}

impl<'a, K: Key, V: Value> Session<'a, K, V> {
    /// Submit one write batch at `serial` using the store's durability policy.
    /// Drive a pending result with [`Self::complete_pending`]. The batch may
    /// be cleared or dropped as soon as this call returns.
    pub fn write(
        &mut self,
        batch: &mut WriteBatch<K, V>,
        serial: u64,
    ) -> Result<BatchSubmit, WriteBatchError> {
        self.write_with_options(batch, serial, WriteOptions::default())
    }

    /// Submit with a per-batch WAL policy. Recovery and CPR checkpoints
    /// include the entire batch or none of it. Concurrent readers may
    /// observe individual keys as they are published (Read Committed).
    pub fn write_with_options(
        &mut self,
        batch: &mut WriteBatch<K, V>,
        serial: u64,
        options: WriteOptions,
    ) -> Result<BatchSubmit, WriteBatchError> {
        self.submit_batch(batch, serial, options, None)
    }

    pub(crate) fn submit_batch(
        &mut self,
        batch: &WriteBatch<K, V>,
        serial: u64,
        options: WriteOptions,
        mut route: Option<BatchRoute<'_, K, V>>,
    ) -> Result<BatchSubmit, WriteBatchError> {
        let wal_limit = self.store.check_batch_wal(options.wal_mode)?;
        if batch.is_empty() {
            self.serial = serial;
            return Ok(BatchSubmit::Done(Status::Ok));
        }
        let plan = Plan::new(self.store, batch, wal_limit)?;
        self.heavy_enter();
        self.assist_compaction();
        let previous = self.serial;
        let mut old = None;
        if self.phase == Phase::Prepare {
            old = plan.admit_old(self.store, self.version);
            if old.is_none() {
                self.shift(previous, serial);
                // Commit the new serial only once dynamic validation has
                // succeeded or a pending reservation owns the submission.
                self.serial = previous;
            }
        }
        let mut reservation = BatchReservation {
            plan,
            version: self.version,
            serial,
            options,
            old,
        };
        let outcome = self.drive_batch(&mut reservation, batch, &mut route)?;
        self.serial = serial;
        if let Some(status) = outcome {
            return Ok(BatchSubmit::Done(status));
        }
        let handle = BatchHandle::pending();
        self.batches.push(PendingBatch {
            reservation,
            input: batch.pending_copy(),
            handle: handle.clone(),
        });
        Ok(BatchSubmit::Pending(handle))
    }

    fn drive_batch(
        &mut self,
        reservation: &mut BatchReservation<'a, K, V>,
        batch: &WriteBatch<K, V>,
        route: &mut Option<BatchRoute<'_, K, V>>,
    ) -> Result<Option<Status>, WriteBatchError> {
        let store = self.store;
        let plan = &mut reservation.plan;
        let mode = if reservation.old.is_some() {
            OpMode {
                phase: Phase::Prepare,
                plain: false,
                version: reservation.version,
                holds_old: true,
            }
        } else {
            self.mode()
        };
        let new = match mode.phase {
            Phase::InProgress => {
                let Some(marks) = plan.mark(store, false) else {
                    return Ok(None);
                };
                Some(marks)
            }
            Phase::WaitPending
                if plan
                    .items
                    .iter()
                    .any(|it| store.locks().unwrap().old_locked(it.key.hash)) =>
            {
                return Ok(None);
            }
            _ => None,
        };
        let wal_mode = reservation.options.wal_mode;
        let ticket = loop {
            store.check_batch_wal(wal_mode)?;
            if !plan.prefetch(self, batch, route, mode.version, reservation.serial)? {
                return Ok(None);
            }
            if let Some(ticket) = plan.execute(self, batch, route.as_ref(), mode, wal_mode)? {
                break ticket;
            }
        };
        drop(new);
        reservation.old.take();
        Ok(Some(ticket.wait(store, self.slot(), 0, None)))
    }

    pub(crate) fn has_pending_batches(&self) -> bool {
        !self.batches.is_empty()
    }

    pub(crate) fn resume_batches(&mut self, mut route: Option<BatchRoute<'_, K, V>>) {
        if self.growing() {
            return;
        }
        for i in (0..self.batches.len()).rev() {
            if !self.batches[i].ready() {
                continue;
            }
            let mut pending = self.batches.swap_remove(i);
            match self.drive_batch(&mut pending.reservation, &pending.input, &mut route) {
                Ok(None) => self.batches.push(pending),
                Ok(Some(status)) => pending.handle.finish(status),
                Err(error) => pending.handle.finish(error.to_status()),
            }
        }
    }
}

#[cfg(test)]
mod tests;
