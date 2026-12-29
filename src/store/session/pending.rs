//! Pending operations (FASTER `AsyncIOContext`, retry requests and
//! `InternalContinuePending*`) and session pending-I/O driving.
//!
//! Pending operations run only on the owning session thread.
mod ops;

pub(super) use ops::{PendingDelete, PendingRead, PendingRmw, PendingUpsert};
pub(crate) use ops::{PendingOp, PendingRun};

#[cfg(feature = "stats")]
use super::EntryStats;
use super::{Entry, MarkedLockGuard, PendingIoGuard, Response, Session};
use crate::common::notify::{CompletePendingFuture, drive_pending_wait};
use crate::common::reclaim::{DiskPin, pin_for_disk};
use crate::device::SECTOR;
use crate::device::aligned_buf::{AlignedBuf, UninitAlignedBuf};
use crate::store::FasterKvCore;
use crate::store::cold_blocks::{BlockRead, Fill, ReadMode, SPAN_READS, WaitingRead};
use crate::store::cpr_gate::OpMode;
use crate::store::ops::Outcome;
use crate::store::state::{Action, Phase};
use crate::types::address::Address;
use crate::types::kv::{Key, KeyContext, Value};
use crate::types::record::{Layout, Record};
use crate::types::status::Status;
use std::borrow::Cow;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
#[cfg(feature = "stats")]
use std::time::Instant;

/// Releases an old-side checkpoint lock freshly acquired during `Phase::Prepare`
/// when an `Outcome::Disk` attempt is discarded to retry after `pin_for_disk` / `pin_log`.
#[cold]
#[inline(never)]
pub(super) fn unlock_discarded_old_lock<K: Key, V: Value>(
    store: &FasterKvCore<K, V>,
    hash: u64,
    marked: bool,
    mode: OpMode,
) {
    if marked && !mode.holds_old {
        store
            .locks()
            .expect("checkpoint locks exist outside REST")
            .unlock_old(hash);
    }
}

impl Outcome {
    pub(super) fn pin_disk<K: Key, V: Value>(
        &self,
        store: &FasterKvCore<K, V>,
        disk_pin: Option<DiskPin<'_>>,
        mode: OpMode,
        ctx: &impl KeyContext<K>,
    ) -> bool {
        let Self::Disk {
            address, marked, ..
        } = *self
        else {
            return true;
        };
        if pin_for_disk(disk_pin, &store.hlog.begin, address) {
            return true;
        }
        unlock_discarded_old_lock(store, ctx.key_hash(), marked, mode);
        false
    }

    pub(super) fn observed_address(&self) -> Address {
        match self {
            Self::Disk { observed, .. } => *observed,
            _ => Address::default(),
        }
    }
}

/// A record read from the device, owned in record-aligned, padded memory.
pub(crate) struct DiskRecord {
    buffer: UninitAlignedBuf,
    len: usize,
    pub address: Address,
}

impl DiskRecord {
    #[cfg(test)]
    pub fn new(bytes: Vec<u8>, address: Address) -> Self {
        Self::new_aligned(bytes, address, 8)
    }

    pub fn new_aligned(bytes: Vec<u8>, address: Address, align: usize) -> Self {
        let len = bytes.len();
        Self {
            buffer: AlignedBuf::from_bytes_padded(&bytes, align).into(),
            len,
            address,
        }
    }

    pub(crate) fn record<K: Key, V: Value>(
        &mut self,
        page_size: u64,
    ) -> Result<Record<K, V>, DiskError> {
        self.prefix::<K, V, false>(page_size)
    }

    /// Only a full record permits dereferencing the value pointer. A key
    /// prefix is sufficient to follow collisions and test for tombstones.
    fn prefix<K: Key, V: Value, const KEY_ONLY: bool>(
        &mut self,
        page_size: u64,
    ) -> Result<Record<K, V>, DiskError> {
        debug_assert!(self.buffer.align() >= Layout::<K, V>::RECORD_ALIGN);
        let limit = page_size.saturating_sub(self.address.offset()) as usize;
        if self.len < 8 {
            return Err(DiskError::Corruption);
        }
        // SAFETY: the aligned buffer owns len bytes; subsequent access is staged.
        let record = unsafe { Record::<K, V>::from_ptr(self.buffer.as_raw_ptr()) };
        let info = record.info();
        if info.is_null() || info.is_skip() {
            return Err(DiskError::Corruption);
        }
        // SAFETY: required_bytes accesses only headers present in len bytes.
        let needed = unsafe { record.required_bytes::<KEY_ONLY>(self.len, limit) }
            .map_err(|_| DiskError::Corruption)?;
        if needed > self.len {
            return Err(DiskError::NeedMore(needed));
        }
        if KEY_ONLY || info.tombstone() {
            return Ok(record);
        }
        // SAFETY: the full lookup checked the complete allocation. Only a
        // live, non-tombstone value reaches this call.
        if !unsafe { V::validate_persisted_ptr(record.value_ptr()) } {
            return Err(DiskError::Corruption);
        }
        Ok(record)
    }
}

pub(crate) enum DiskError {
    NeedMore(usize),
    Corruption,
}

enum IndexPrefetch {
    Adjacent,
    Predicted,
    Recovered(usize),
}

pub(crate) enum Step {
    Done,
    /// Read the record at this address next.
    Read {
        address: Address,
        len: usize,
        marked: bool,
    },
    /// Re-run the operation after the session refreshes.
    RetryLater {
        marked: bool,
    },
    /// Keep the pending entry (and any held old-side lock) alive in
    /// `Session::pending` while an external tier (e.g. F2 cold read) completes.
    Park {
        marked: bool,
    },
}

impl Step {
    pub(super) fn from_pending<K, V>(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Disk {
                address, marked, ..
            } => Step::Read {
                address,
                len: Layout::<K, V>::min_io_size(),
                marked,
            },
            Outcome::RetryLater { marked } => Step::RetryLater { marked },
            Outcome::Done(_) | Outcome::Shift | Outcome::ColdMiss { .. } => {
                unreachable!("not a pending outcome")
            }
        }
    }

    fn from_outcome<K, V>(outcome: Outcome, done: impl FnOnce(Status)) -> Self {
        match outcome {
            Outcome::Done(status) => {
                done(status);
                Step::Done
            }
            pending @ (Outcome::Disk { .. } | Outcome::RetryLater { .. }) => {
                Self::from_pending::<K, V>(pending)
            }
            Outcome::ColdMiss { .. } => unreachable!("cross-tier RMW owns the cold lookup"),
            // Marked requests never shift; be conservative if one does.
            Outcome::Shift => Step::RetryLater { marked: false },
        }
    }
}

impl<'a, K: Key, V: Value> Session<'a, K, V> {
    #[cold]
    pub(super) fn suspend_tracked(
        &mut self,
        outcome: Outcome,
        op: impl PendingOp<K, V> + 'static,
        lock_guard: MarkedLockGuard<'_, K, V>,
        #[cfg(feature = "stats")] tracked: Option<(crate::stats::StatsOpKind, u32)>,
    ) -> Status {
        #[cfg(feature = "stats")]
        let entry_stats = tracked.map(|(kind, invalidations)| {
            self.store.stats.record_pending_start(kind);
            EntryStats::Local {
                kind,
                iops: 0,
                invalidations,
                started: Instant::now(),
            }
        });
        self.suspend_with_entry_stats(
            outcome,
            op,
            lock_guard,
            #[cfg(feature = "stats")]
            entry_stats,
        )
    }

    pub(super) fn reserve_pending_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        id
    }

    #[cold]
    pub(super) fn suspend_with_entry_stats(
        &mut self,
        outcome: Outcome,
        op: impl PendingOp<K, V> + 'static,
        lock_guard: MarkedLockGuard<'_, K, V>,
        #[cfg(feature = "stats")] tracked: Option<EntryStats>,
    ) -> Status {
        let id = self.reserve_pending_id();
        let step = Step::from_pending::<K, V>(outcome);
        let entry = Entry {
            op: Box::new(op),
            version: self.version,
            marked: lock_guard.armed,
            awaiting_io: false,
            parked: false,
            #[cfg(feature = "stats")]
            tracked,
        };
        lock_guard.disarm();
        self.advance(id, entry, step);
        Status::Pending
    }

    #[cold]
    fn throttle_pending_io(&self) {
        let limit = self.store.max_pending_ios;
        if limit == 0 {
            return;
        }
        #[cfg(feature = "stats")]
        let _timer = self.store.stats.time_throttling();
        while self.store.pending_ios.load(Ordering::Acquire) >= limit {
            if !self.store.hlog.try_complete_device() {
                std::thread::yield_now();
            }
            if self.is_epoch_protected() {
                self.store.epoch.protect_and_drain(self.slot());
            }
        }
    }

    fn acquire_pending_io_guard(&self) -> PendingIoGuard {
        let limit = self.store.max_pending_ios;
        if limit == 0 {
            self.store.pending_ios.fetch_add(1, Ordering::AcqRel);
            return PendingIoGuard(self.store.pending_ios.clone());
        }
        let mut cur = self.store.pending_ios.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                self.throttle_pending_io();
                cur = self.store.pending_ios.load(Ordering::Acquire);
                continue;
            }
            match self.store.pending_ios.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return PendingIoGuard(self.store.pending_ios.clone()),
                Err(observed) => cur = observed,
            }
        }
    }

    #[cfg(feature = "stats")]
    fn record_io(&mut self, id: u64) {
        if let Some(entry) = self.pending.get_mut(id) {
            match entry.tracked.as_mut() {
                Some(EntryStats::Local { kind, iops, .. }) => {
                    *iops = iops.saturating_add(1);
                    self.store.stats.record_io(*kind);
                }
                Some(EntryStats::External(tracker)) => {
                    tracker.record_io(&self.store.stats);
                }
                None => {}
            }
        }
    }

    fn prefetch_index(&mut self, offset: u64, mode: IndexPrefetch) {
        let Some(blocks) = self.store.cold_blocks.as_ref() else {
            return;
        };
        let log = &self.store.hlog;
        let busy = self.store.pending_ios.load(Ordering::Acquire);
        let limit = self.store.max_pending_ios;
        let split = matches!(mode, IndexPrefetch::Recovered(len) if len as u64 > log.page_size())
            && (limit == 0 || busy + 2 < limit);
        let slots = 1 + usize::from(split);
        if (limit != 0 && busy + slots >= limit)
            || self
                .store
                .pending_ios
                .compare_exchange(busy, busy + slots, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return;
        }
        let guard = PendingIoGuard(self.store.pending_ios.clone());
        let second = split.then(|| PendingIoGuard(self.store.pending_ios.clone()));
        let reserved = match mode {
            IndexPrefetch::Adjacent => blocks.reserve_adjacent(offset, &log.begin, false),
            IndexPrefetch::Predicted => blocks.reserve_adjacent(offset, &log.begin, true),
            IndexPrefetch::Recovered(len) => blocks
                .reserve_recovered_neighbor(offset, len, &log.begin)
                .map(|(fill, start)| (fill, start, len)),
        };
        let Some((fill, start, len)) = reserved else {
            return;
        };
        #[cfg(feature = "stats")]
        {
            self.store.stats.record_io(crate::stats::StatsOpKind::Read);
            if split {
                self.store.stats.record_io(crate::stats::StatsOpKind::Read);
            }
        }
        let span = fill.is_span();
        if matches!(mode, IndexPrefetch::Recovered(_)) {
            return fill.read_pages(log, len, false, [Some(guard), second, None, None]);
        }
        let finish = move |bytes: Option<Cow<'_, [u8]>>| {
            drop(guard);
            if let Some(bytes) = bytes
                && bytes.len() == len
            {
                fill.complete(bytes, None);
            }
        };
        if span {
            log.read_slice_async(
                start,
                len,
                Box::new(move |r| finish(r.ok().map(Cow::Borrowed))),
            );
        } else {
            log.read_async(
                start,
                len,
                Box::new(move |r| finish(r.ok().map(Cow::Owned))),
            );
        }
    }

    fn deliver_read(&self, id: u64) -> impl Fn(Option<DiskRecord>) + Send + use<K, V> {
        let responses = self.responses.clone();
        let notifier = self.notifier.clone();
        move |disk| {
            responses
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((id, disk));
            notifier.notify();
        }
    }

    fn queue_cached_read(&mut self, id: u64, disk: DiskRecord) {
        if self.pending.len() == 1 && self.ready_response.is_none() {
            if let Some(entry) = self.pending.get_mut(id) {
                entry.awaiting_io = false;
            }
            self.ready_response = Some((id, Some(disk)));
        } else {
            self.deliver_read(id)(Some(disk));
        }
    }

    fn issue(&mut self, id: u64, address: Address, len: usize) -> [Option<u64>; 2] {
        let mut targets = [None; 2];
        let store = self.store;
        let log = &store.hlog;
        let direct = log.is_direct_device();
        let read_len = if direct {
            let page_rem = usize::try_from(log.page_size().saturating_sub(address.offset()))
                .unwrap_or(usize::MAX);
            let sector_end = (address.offset() + len as u64).next_multiple_of(SECTOR);
            usize::try_from(sector_end - address.offset())
                .unwrap_or(usize::MAX)
                .min(page_rem)
                .max(len)
        } else {
            len
        };
        let align = Layout::<K, V>::RECORD_ALIGN;
        let record = move |buffer: AlignedBuf| DiskRecord {
            buffer: buffer.into(),
            len: read_len,
            address,
        };
        let mut start = address;
        let mut size = read_len;
        let mut record_offset = 0;
        let mut fill = None;
        let mut whole_pages = false;
        if let Some(blocks) = &store.cold_blocks
            && address.page() < log.head.load().page()
        {
            let offset = log.device_offset(address);
            let sequential = self.read_pattern.observe(offset, direct);
            let begin = log.begin.load();
            let page_read = blocks.needs_index_page(address, begin);
            let distant = !page_read && self.read_pattern.distant_run(blocks);
            let cached = blocks.find_index(address, len, align);
            let targeted = distant && !self.read_pattern.revisiting();
            let repeated = distant && !targeted;
            if targeted {
                targets = self.read_pattern.targets(log.page_size());
            } else if (repeated || (cached.is_some() && sequential))
                && let Some(offsets) = self.read_pattern.adjacent(log.page_size())
            {
                for next in offsets.into_iter().flatten() {
                    self.prefetch_index(next, IndexPrefetch::Adjacent);
                }
            }
            if let Some(buffer) = cached {
                self.queue_cached_read(
                    id,
                    DiskRecord {
                        buffer: buffer.into(),
                        len,
                        address,
                    },
                );
                return targets;
            }
            let mode = if targeted {
                ReadMode::Predicted
            } else if sequential || repeated {
                ReadMode::Sequential
            } else {
                ReadMode::Adaptive
            };
            let read = if page_read {
                blocks.index_page_read(address, begin, store.num_active_sessions() > 1)
            } else {
                blocks.lookup(offset, len, align, mode)
            };
            match read {
                BlockRead::Hit(buffer) => {
                    self.queue_cached_read(
                        id,
                        DiskRecord {
                            buffer: buffer.into(),
                            len,
                            address,
                        },
                    );
                    return targets;
                }
                BlockRead::Flushed(buffer) => {
                    self.queue_cached_read(
                        id,
                        DiskRecord {
                            buffer,
                            len,
                            address,
                        },
                    );
                    return targets;
                }
                BlockRead::Read { prefix, len } if direct || sequential => {
                    let skip = (offset % SECTOR) as usize;
                    let (prefix, len) = if targeted {
                        (skip, read_len + skip)
                    } else {
                        // Only a device request needs the trailing sector bytes.
                        (prefix, len.max(prefix + read_len))
                    };
                    let expanded = targeted || len > read_len + skip;
                    let subscribe = || {
                        let deliver = self.deliver_read(id);
                        WaitingRead {
                            buffer: None,
                            range: prefix..prefix + read_len,
                            align,
                            deliver: Box::new(move |buffer| deliver(buffer.map(record))),
                        }
                    };
                    let base = offset - prefix as u64;
                    match blocks.fill(base, expanded.then_some(len), subscribe) {
                        Fill::Joined => {
                            if page_read {
                                self.prefetch_index(base, IndexPrefetch::Recovered(len));
                            }
                            return targets;
                        }
                        Fill::Bypass => {}
                        Fill::Submit(request) => {
                            fill = Some(request);
                            whole_pages = page_read;
                            start = Address::new(base / log.page_size(), base % log.page_size());
                            record_offset = prefix;
                            size = len;
                        }
                    }
                }
                BlockRead::Read { .. } | BlockRead::Bypass => {}
            }
        }
        #[cfg(feature = "stats")]
        self.record_io(id);
        let guard = self.acquire_pending_io_guard();
        let deliver = self.deliver_read(id);
        if whole_pages {
            let owner = WaitingRead {
                range: record_offset..record_offset + read_len,
                align,
                buffer: None,
                deliver: Box::new(move |buf| deliver(buf.map(record))),
            };
            let pages = fill.expect("reserved index range");
            let shared = pages.register_pages(owner);
            // Leave room for a demand read on every independent range.
            // A competing submission can always take priority over this lane.
            let busy = store.pending_ios.load(Ordering::Acquire);
            let limit = store.max_pending_ios;
            let extra = if size as u64 == log.page_size() || store.num_active_sessions() == 1 {
                3
            } else {
                1
            };
            let split = (limit == 0 || busy + SPAN_READS + extra <= limit)
                && store
                    .pending_ios
                    .compare_exchange(busy, busy + extra, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok();
            let mut guards = [Some(guard), None, None, None];
            if split {
                for item in &mut guards[1..=extra] {
                    *item = Some(PendingIoGuard(store.pending_ios.clone()));
                    #[cfg(feature = "stats")]
                    self.record_io(id);
                }
            }
            pages.read_pages(log, size, true, guards);
            let single =
                split && size as u64 == log.page_size() && store.num_active_sessions() == 1;
            if let Some(offset) = shared.or_else(|| single.then(|| log.device_offset(start))) {
                self.prefetch_index(offset, IndexPrefetch::Recovered(size));
            }
            return targets;
        }
        let span = fill.as_ref().is_some_and(|f| f.is_span());
        let start_time = fill.as_ref().and_then(|f| f.sample_start(size));
        let finish = move |result: Option<Cow<'_, [u8]>>| {
            drop(guard);
            let disk = result.filter(|bytes| bytes.len() == size).map(|bytes| {
                let buffer = AlignedBuf::from_bytes_padded(
                    &bytes[record_offset..record_offset + read_len],
                    align,
                );
                if let Some(fill) = fill {
                    fill.complete(bytes, start_time);
                }
                record(buffer)
            });
            deliver(disk);
        };
        if span {
            log.read_slice_async(
                start,
                size,
                Box::new(move |r| finish(r.ok().map(Cow::Borrowed))),
            );
        } else {
            log.read_async(
                start,
                size,
                Box::new(move |r| finish(r.ok().map(Cow::Owned))),
            );
        }
        targets
    }

    fn issue_guarded(&mut self, id: u64, address: Address, len: usize) {
        struct IssueGuard<'s, 'a, K: Key, V: Value> {
            session: &'s mut Session<'a, K, V>,
            id: u64,
            armed: bool,
        }
        impl<K: Key, V: Value> Drop for IssueGuard<'_, '_, K, V> {
            fn drop(&mut self) {
                if self.armed
                    && let Some(entry) = self.session.pending.remove(self.id)
                    && entry.marked
                    && let Some(locks) = self.session.store.locks()
                {
                    locks.unlock_old(entry.op.hash());
                }
            }
        }
        let mut guard = IssueGuard {
            session: self,
            id,
            armed: true,
        };
        let targets = guard.session.issue(id, address, len);
        for at in targets.into_iter().flatten() {
            guard.session.prefetch_index(at, IndexPrefetch::Predicted);
        }
        guard.armed = false;
    }

    pub(super) fn advance(&mut self, id: u64, mut entry: Entry<K, V>, step: Step) {
        entry.parked = matches!(step, Step::Park { .. });
        match step {
            Step::Done => {
                #[cfg(feature = "stats")]
                if let Some(EntryStats::Local {
                    kind,
                    iops,
                    invalidations,
                    started,
                }) = entry.tracked
                {
                    self.store
                        .stats
                        .record_pending_finish(kind, iops, invalidations);
                    self.store
                        .stats
                        .latency
                        .record_us(started.elapsed().as_micros().min(u64::MAX as u128) as u64);
                }
                if entry.marked {
                    let locks = self
                        .store
                        .locks()
                        .expect("marked requests outlive the checkpoint");
                    locks.unlock_old(entry.op.hash());
                }
            }
            Step::Read {
                address,
                len,
                marked,
            } => {
                entry.marked |= marked;
                entry.awaiting_io = true;
                self.pending.insert(id, entry);
                self.issue_guarded(id, address, len);
            }
            Step::RetryLater { marked } => {
                entry.marked |= marked;
                self.pending.insert(id, entry);
                self.retry.push(id);
            }
            Step::Park { marked } => {
                entry.marked |= marked;
                self.pending.insert(id, entry);
            }
        }
    }

    /// Mode for continuing `entry`: requests from the previous version keep
    /// running as version-v operations under their old-side lock.
    pub(super) fn entry_mode(&self, entry: &Entry<K, V>) -> OpMode {
        if entry.version == self.version {
            OpMode {
                holds_old: entry.marked,
                ..self.mode()
            }
        } else {
            OpMode {
                phase: Phase::Prepare,
                plain: false,
                version: entry.version,
                holds_old: entry.marked,
            }
        }
    }

    /// Runs one pending entry while removing it from `self.pending` up front so
    /// a panic inside a user completion callback never leaves a stranded entry
    /// or leaked old-side checkpoint lock behind for `Session::drop`.
    fn run_pending_entry(&mut self, id: u64, resume_disk: Option<Option<DiskRecord>>) {
        let Some(mut entry) = self.pending.remove(id) else {
            return;
        };
        entry.awaiting_io = false;
        struct UnwindLockGuard<'a, K: Key, V: Value> {
            store: &'a FasterKvCore<K, V>,
            hash: u64,
            marked: bool,
        }
        impl<K: Key, V: Value> Drop for UnwindLockGuard<'_, K, V> {
            fn drop(&mut self) {
                if self.marked
                    && let Some(locks) = self.store.locks()
                {
                    locks.unlock_old(self.hash);
                }
            }
        }
        let mode = self.entry_mode(&entry);
        let slot = self.slot.as_ref().expect("live session");
        let disk_pin = self.disk_pin;
        let mut unwind = UnwindLockGuard {
            store: self.store,
            hash: entry.op.hash(),
            marked: entry.marked,
        };
        #[cfg(feature = "stats")]
        let mut invalidations = 0u32;
        let run = PendingRun {
            slot,
            mode,
            disk_pin,
            marked: &mut unwind.marked,
        };
        let step = match resume_disk {
            Some(disk) => entry.op.resume(
                self.store,
                run,
                disk,
                #[cfg(feature = "stats")]
                &mut invalidations,
            ),
            None => entry.op.retry(
                self.store,
                run,
                #[cfg(feature = "stats")]
                &mut invalidations,
            ),
        };
        #[cfg(feature = "stats")]
        if invalidations != 0
            && let Some(EntryStats::Local {
                invalidations: inv, ..
            }) = entry.tracked.as_mut()
        {
            *inv = inv.saturating_add(invalidations);
        }
        entry.marked = unwind.marked;
        unwind.marked = false;
        self.advance(id, entry, step);
    }

    /// Drains ready asynchronous disk responses without refreshing the state
    /// machine or running queued retries. Returns `true` if at least one
    /// response was processed. Used by `F2Session::complete_pending` so parked
    /// routed RMWs hand off to cold reads before `WaitPending` checks
    /// `self.pending`.
    pub(crate) fn drain_responses(&mut self) -> bool {
        if self.growing() {
            return false;
        }
        struct RemainingResponses<'a> {
            responses: &'a Mutex<Vec<Response>>,
            remaining: std::vec::IntoIter<Response>,
        }
        impl Drop for RemainingResponses<'_> {
            fn drop(&mut self) {
                if self.remaining.len() > 0 {
                    self.responses
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .extend(&mut self.remaining);
                }
            }
        }
        let mut progressed = false;
        while !self.pending.is_empty()
            || self.ready_response.is_some()
            || self.in_checkpoint()
            || self.store.hlog.has_pending_flushes()
            || self.store.has_background_reads()
        {
            if let Some(response) = self.ready_response.take() {
                progressed = true;
                self.process_response(response);
                continue;
            }
            self.store.hlog.try_complete_device();
            let mut responses = self
                .responses
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if responses.is_empty() {
                break;
            }
            progressed = true;
            if responses.len() == 1 {
                let response = responses.pop().unwrap();
                drop(responses);
                self.process_response(response);
                continue;
            }
            let batch = std::mem::take(&mut *responses);
            drop(responses);
            let responses = self.responses.clone();
            let mut cursor = RemainingResponses {
                responses: &responses,
                remaining: batch.into_iter(),
            };
            // Staged record reads can complete synchronously. Drain their
            // ready continuations before returning to the caller's work.
            for response in cursor.remaining.by_ref() {
                self.process_response(response);
            }
        }
        progressed
    }

    fn process_response(&mut self, (id, disk): Response) {
        self.run_pending_entry(id, Some(disk));
    }

    /// Refreshes the epoch/state machine and runs any queued `RetryLater` entries.
    /// Returns true if no pending entries remain and the store is cleanly at REST.
    pub(crate) fn refresh_and_retry(&mut self) -> bool {
        let was_growing = self.growing();
        self.refresh();
        if self.growing() {
            return false;
        }
        if was_growing && !self.pending.is_empty() {
            self.drain_responses();
        }
        let mut remaining = std::mem::take(&mut self.retry).into_iter();
        while let Some(id) = remaining.next() {
            struct RestoreRetry<'a, 's, K: Key, V: Value> {
                session: &'s mut Session<'a, K, V>,
                remaining: &'s mut std::vec::IntoIter<u64>,
                armed: bool,
            }
            impl<K: Key, V: Value> Drop for RestoreRetry<'_, '_, K, V> {
                fn drop(&mut self) {
                    if self.armed {
                        self.session.retry.extend(&mut *self.remaining);
                    }
                }
            }
            let mut guard = RestoreRetry {
                session: self,
                remaining: &mut remaining,
                armed: true,
            };
            guard.session.run_pending_entry(id, None);
            guard.armed = false;
        }
        let global = self.store.state.load();
        self.pending.is_empty()
            && self.phase == Phase::Rest
            && global.phase == Phase::Rest
            && global.action == Action::None
    }

    /// Completes pending operations on this thread. With `wait`, blocks until
    /// none remain and the session is back in REST. Returns true in that case.
    pub fn complete_pending(&mut self, wait: bool) -> bool {
        const MAX_SPIN_ITERS: u32 = 32;
        let mut spins = 0u32;
        loop {
            let drained = self.drain_responses();
            let pending_before = self.pending.len();
            let phase_before = self.phase;
            let idle = self.refresh_and_retry();
            if !self.batches.is_empty() {
                self.resume_batches(None);
            }
            if idle && self.batches.is_empty() && self.pending.is_empty() {
                return true;
            }
            if !wait {
                return false;
            }
            if drained || self.pending.len() != pending_before || self.phase != phase_before {
                spins = 0;
            }
            if spins < MAX_SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Completes pending operations without CPU-spinning when waiting on
    /// asynchronous device I/O, optionally bounding total wait time by `timeout`.
    ///
    /// Returns `true` when all pending operations have finished and the store
    /// is at `Phase::Rest`; returns `false` if `timeout` elapsed first.
    ///
    /// Note: unlike [`Self::complete_pending`], this parks on a condition
    /// variable when purely awaiting device I/O and therefore assumes the
    /// configured [`crate::device::Device`] completes callbacks from an I/O thread
    /// (as `FileDevice`, `IoUringDevice`, and `NullDevice` do) rather than
    /// requiring continuous `try_complete()` polling.
    pub fn complete_pending_wait(&mut self, timeout: Option<Duration>) -> bool {
        drive_pending_wait(self, timeout)
    }

    /// Returns a runtime-agnostic [`std::future::Future`] that drives pending
    /// operations to completion using [`std::task::Waker`] notifications from
    /// async device I/O callbacks.
    ///
    /// `Session` remains thread-pinned (`!Send`), matching ADR-0001; use this
    /// inside a single-threaded executor or Tokio `LocalSet` (or a dedicated
    /// worker thread for multi-threaded runtimes). Dropping the future before
    /// completion clears its registered waker cleanly.
    pub fn complete_pending_future(&mut self) -> CompletePendingFuture<'_, Self> {
        CompletePendingFuture::new(self)
    }

    /// Drives pending operations and epoch/phase refreshes while an automatic
    /// background compaction is running.
    pub fn complete_pending_compactions(&mut self) {
        while self.store.auto_compaction_scheduled() {
            self.complete_pending(false);
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
mod disk_record_tests {
    use super::*;

    fn short_record() -> Vec<u8> {
        let mut bytes = vec![0xff; 24];
        bytes[..8].copy_from_slice(&(1u64 << 48).to_le_bytes());
        bytes[8..16].copy_from_slice(&42u64.to_le_bytes());
        bytes[16] = 7;
        bytes.truncate(17);
        bytes
    }

    #[test]
    fn owned_device_bytes_zero_padding_before_full_record_copy() {
        let mut disk = DiskRecord::new(short_record(), Address::new(0, 64));
        let record = match disk.record::<u64, u8>(4096) {
            Ok(record) => record,
            Err(_) => panic!("complete device record must be accepted"),
        };
        // SAFETY: record() verified all headers and payload, with initialized padding.
        unsafe {
            assert_eq!(*record.key(), 42);
            assert_eq!(*record.value(), 7);
            assert_eq!(record.size(), 24);
            assert_eq!(*disk.buffer.as_raw_ptr().cast::<u64>().add(2), 7);
        }
    }

    #[test]
    fn initialized_padding_does_not_count_as_received_device_bytes() {
        let mut disk = DiskRecord::new(short_record(), Address::new(0, 64));
        assert!(matches!(
            disk.record::<u64, u32>(4096),
            Err(DiskError::NeedMore(20))
        ));
        let mut empty = DiskRecord::new(Vec::new(), Address::new(0, 64));
        assert!(matches!(
            empty.record::<u64, u8>(4096),
            Err(DiskError::Corruption)
        ));
    }
}

#[cfg(test)]
mod prefetch_tests;
