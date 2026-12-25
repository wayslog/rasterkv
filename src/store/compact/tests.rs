use super::*;
use crate::common::epoch::MAX_SLOTS;
use crate::device::{Device, NullDevice, ReadCallback, WriteCallback};
use crate::log::LogConfig;
use crate::store::StoreConfig;
use crate::store::maintenance::CompactionWork;
use crate::store::state::Phase;
use crate::types::kv::{ReadContext, UpsertContext, ValueSlot};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone)]
struct Put(u64);
// SAFETY: The context owns a fixed-size integer key with stable bytes;
// default hashing, equality and copying use that complete field.
unsafe impl KeyContext<u64> for Put {
    fn key(&self) -> &u64 {
        &self.0
    }
}
// SAFETY: New values are fully initialized in their fixed-size slots;
// in-place updates use atomics or decline mutation of shared values.
unsafe impl UpsertContext<u64, AtomicU64> for Put {
    fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(7));
    }
    fn put_atomic(&mut self, value: &AtomicU64) -> bool {
        value.store(7, Ordering::Relaxed);
        true
    }
}

fn store(name: &str) -> FasterKv<u64, AtomicU64> {
    store_with_device(name, Arc::new(NullDevice))
}

fn store_with_device(name: &str, device: Arc<dyn Device>) -> FasterKv<u64, AtomicU64> {
    FasterKv::with_device(
        StoreConfig {
            index_buckets: 16,
            log_size_budget: 1,
            checkpoint_dir: Some(
                std::env::temp_dir().join(format!("raster-review-{name}-{}", std::process::id())),
            ),
            log: LogConfig {
                page_bits: 12,
                memory_pages: 8,
                mutable_fraction: 0.5,
            },
            ..Default::default()
        },
        device,
    )
}

#[derive(Default)]
struct BytesDevice(std::sync::Mutex<Vec<u8>>);
impl Device for BytesDevice {
    unsafe fn write_async(&self, offset: u64, ptr: *const u8, len: usize, done: WriteCallback) {
        let start = offset as usize;
        {
            let mut data = self.0.lock().unwrap();
            if data.len() < start + len {
                data.resize(start + len, 0);
            }
            // SAFETY: the caller keeps the source readable through this callback.
            data[start..start + len]
                .copy_from_slice(unsafe { std::slice::from_raw_parts(ptr, len) });
        }
        done(Ok(()));
    }
    fn read_async(&self, offset: u64, len: usize, done: ReadCallback) {
        let start = offset as usize;
        let result = self
            .0
            .lock()
            .unwrap()
            .get(start..start + len)
            .map(|bytes| bytes.to_vec())
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
        done(result);
    }
    fn sync(&self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn failed_disk_liveness_check_blocks_compaction_until_the_chain_is_readable() {
    let device = Arc::new(BytesDevice::default());
    let store = store_with_device("copy-chain", device.clone());
    let mut session = store.start_session();
    let mask = (0x3fff << 48) | 15;
    let bucket = 1u64.hash() & mask;
    let other = (3000u64..).find(|key| key.hash() & mask == bucket).unwrap();
    let begin = store.begin_address();
    assert_eq!(session.upsert(&mut Put(1), 1), Status::Ok);
    let until = store.tail_address();
    assert_eq!(session.upsert(&mut Put(other), 2), Status::Ok);
    for key in 3u64..2000 {
        if key.hash() & mask != bucket {
            assert_eq!(session.upsert(&mut Put(key), key), Status::Ok);
        }
    }
    assert!(store.head_address() > until);
    let tail = store.tail_address();
    let saved = device.0.lock().unwrap().clone();
    let offset = until.offset() as usize;
    let mut rejected = |expected| {
        assert_eq!(session.compact(until, true, 1, false), Err(expected));
        assert_eq!(store.begin_address(), begin);
        assert_eq!(store.tail_address(), tail);
        assert_eq!(store.pending_ios(), 0);
        assert_eq!(session.pending_count(), 0);
    };
    device.0.lock().unwrap().truncate(offset);
    rejected(Status::IoError);
    *device.0.lock().unwrap() = saved.clone();
    device.0.lock().unwrap()[offset..offset + 8].fill(0);
    rejected(Status::Corruption);
    let mut header = [0; 8];
    header.copy_from_slice(&saved[offset..offset + 8]);
    header[..6].copy_from_slice(&until.control().to_le_bytes()[..6]);
    device.0.lock().unwrap()[offset..offset + 8].copy_from_slice(&header);
    rejected(Status::Corruption);
    *device.0.lock().unwrap() = saved;
    assert_eq!(
        session
            .compact(until, true, 1, false)
            .unwrap()
            .begin_address,
        until
    );
    assert_eq!(
        session.read(
            &mut Read {
                key: 1,
                ..Default::default()
            },
            2000
        ),
        Status::Ok
    );
    let mut collision = Read {
        key: other,
        ..Default::default()
    };
    assert_eq!(session.read(&mut collision, 2001), Status::Pending);
    assert!(session.complete_pending(true));
    assert_eq!(collision.status.get(), Some(Status::Ok));
}

#[test]
fn prepare_copy_transfers_old_lock_to_pending() {
    let store = store("prepare-copy");
    let slot = store.inner.epoch.reserve_helper().unwrap();
    store.inner.epoch.protect_and_drain(&slot);
    let key = 7u64;
    let source = Address::new(0, 64);
    let newer = Address::new(0, 88);
    assert!(
        store
            .inner
            .index
            .find_or_create(key.hash())
            .try_update(newer)
    );
    store.inner.hlog.head.store(Address::new(1, 0));
    store.checkpoint_hybrid_log(None).unwrap();
    let state = store.system_state();
    assert_eq!(state.phase, Phase::Prepare);
    let words = [0, key, 7];
    let request = CopyRequest {
        words: &words,
        types: std::marker::PhantomData,
        search_min: source,
    };
    assert_eq!(*request.key(), key);
    assert_eq!(request.key_size(), 8);
    let mut copied_key = 0u64;
    // SAFETY: The destination is a separate, aligned u64 matching the scanned key.
    unsafe { request.write_key(&mut copied_key) };
    assert_eq!(copied_key, key);
    let prepare = OpMode {
        phase: Phase::Prepare,
        version: state.version,
        plain: false,
        holds_old: false,
    };
    let next = OpMode {
        phase: Phase::InProgress,
        version: state.version.wrapping_add(1),
        ..prepare
    };
    let result = store.inner.conditional_insert(&slot, &request, prepare);
    let marked = matches!(result, Outcome::Disk { marked: true, .. });
    let locks = store.inner.locks().unwrap();
    assert!(marked && locks.old_locked(key.hash()));
    assert!(!locks.try_lock_new(key.hash()));
    let batch = std::rc::Rc::new(CopyBatch::default());
    batch.pending.set(1);
    let mut pending = PendingCopy {
        words: AlignedWords::from_words(&words),
        search_min: source,
        observed: Address::INVALID,
        batch: batch.clone(),
        types: std::marker::PhantomData,
        #[cfg(feature = "stats")]
        track_stats: false,
    };
    let mut retry = |mode| {
        let mut marked = false;
        pending.retry(
            &store.inner,
            PendingRun {
                slot: &slot,
                mode,
                disk_pin: None,
                marked: &mut marked,
            },
            #[cfg(feature = "stats")]
            &mut 0,
        )
    };
    assert!(matches!(retry(next), Step::RetryLater { marked: false }));
    locks.unlock_old(key.hash());
    assert!(locks.try_lock_new(key.hash()));
    assert!(matches!(retry(prepare), Step::RetryLater { marked: false }));
    locks.unlock_new(key.hash());
    assert!(matches!(retry(next), Step::Read { address, marked: false, .. } if address == newer));
    assert_eq!(pending.observed, newer);
    let mut marked = false;
    assert!(matches!(
        pending.resume(
            &store.inner,
            PendingRun {
                slot: &slot,
                mode: next,
                disk_pin: None,
                marked: &mut marked,
            },
            None,
            #[cfg(feature = "stats")]
            &mut 0,
        ),
        Step::Done
    ));
    drop(pending);
    assert_eq!(batch.failure.get(), Some(Status::IoError));
    assert_eq!(batch.pending.get(), 0);
    store.inner.epoch.release(slot);
}

#[test]
fn exhausted_assistance_does_not_wait_for_checkpoint() {
    assistance_during_checkpoint(true);
}

#[test]
fn completed_copy_batch_does_not_wait_for_checkpoint() {
    assistance_during_checkpoint(false);
}

fn assistance_during_checkpoint(exhausted: bool) {
    let store = store(if exhausted {
        "empty-assistance"
    } else {
        "copy-assistance"
    });
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (start_tx, start_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let returned_early = std::thread::scope(|scope| {
        let mut blocker = store.start_session();
        assert_eq!(blocker.upsert(&mut Put(0), 0), Status::Ok);
        let until = store.inner.hlog.tail();
        store.inner.hlog.shift_read_only_to(until);
        while store.inner.hlog.safe_read_only() < until {
            blocker.refresh();
        }
        let worker_store = &store;
        let worker = scope.spawn(move || {
            let mut writer = worker_store.start_session();
            ready_tx.send(()).unwrap();
            start_rx.recv().unwrap();
            writer.refresh();
            let result = writer.upsert(&mut Put(1), 1);
            done_tx.send(result).unwrap();
            writer.complete_pending(true);
        });
        ready_rx.recv().unwrap();
        let begin = store.inner.hlog.begin.load();
        *store.inner.maintenance.work.lock().unwrap() = Some(Arc::new(CompactionWork::new(
            begin,
            if exhausted { begin } else { until },
        )));
        store.checkpoint_hybrid_log(None).unwrap();
        start_tx.send(()).unwrap();
        let early = done_rx.recv_timeout(Duration::from_millis(200));
        let deadline = Instant::now() + Duration::from_secs(30);
        while store.system_state().phase != Phase::Rest {
            blocker.complete_pending(false);
            assert!(
                Instant::now() < deadline,
                "checkpoint did not finish after release"
            );
            std::thread::yield_now();
        }
        drop(blocker);
        worker.join().unwrap();
        store.inner.maintenance.work.lock().unwrap().take();
        early
    });
    assert_eq!(returned_early.unwrap(), Status::Ok);
}

#[derive(Clone, Default)]
struct Read {
    key: u64,
    completed: std::rc::Rc<std::cell::Cell<bool>>,
    status: std::rc::Rc<std::cell::Cell<Option<Status>>>,
}
// SAFETY: The context owns a fixed-size integer key with stable bytes;
// default hashing, equality and copying use that complete field.
unsafe impl KeyContext<u64> for Read {
    fn key(&self) -> &u64 {
        &self.key
    }
}
impl ReadContext<u64, AtomicU64> for Read {
    fn get(&mut self, _: &AtomicU64) {}
    fn on_complete(&mut self, status: Status) {
        self.completed.set(true);
        self.status.set(Some(status));
    }
}

#[test]
fn assistance_does_not_complete_user_requests() {
    let store = store_with_device("callback-isolation", Arc::new(BytesDevice::default()));
    let mut writer = store.start_session();
    for key in 0..600 {
        assert_eq!(writer.upsert(&mut Put(key), key), Status::Ok);
    }
    let until = store.inner.hlog.tail();
    store.inner.hlog.shift_read_only_to(until);
    while store.inner.hlog.safe_read_only() < until {
        writer.refresh();
    }
    // Keep a completed device read queued while enough real records are
    // available to hit copy_pages' periodic completion call.
    store.inner.hlog.head.store(until);
    let completed = std::rc::Rc::new(std::cell::Cell::new(false));
    let mut read = Read {
        key: 0,
        completed: completed.clone(),
        ..Default::default()
    };
    assert_eq!(writer.read(&mut read, 600), Status::Pending);
    let begin = store.inner.hlog.begin.load();
    *store.inner.maintenance.work.lock().unwrap() =
        Some(Arc::new(CompactionWork::new(begin, until)));
    assert_eq!(writer.upsert(&mut Put(1000), 601), Status::Ok);
    assert!(
        !completed.get(),
        "upsert must not invoke a user's read callback"
    );
    assert_eq!(writer.pending_count(), 1);
    assert!(writer.complete_pending(true));
    assert!(completed.get());
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
struct CollidingKey(u64);
// SAFETY: This integer header has a fixed, resource-free, relocatable layout.
unsafe impl Key for CollidingKey {
    fn hash(&self) -> u64 {
        0
    }
}
#[derive(Clone)]
struct CollidingPut(CollidingKey);
// SAFETY: The context owns a fixed-size integer key with stable bytes;
// default hashing, equality and copying use that complete field.
unsafe impl KeyContext<CollidingKey> for CollidingPut {
    fn key(&self) -> &CollidingKey {
        &self.0
    }
}
// SAFETY: New values are fully initialized in their fixed-size slots;
// in-place updates use atomics or decline mutation of shared values.
unsafe impl UpsertContext<CollidingKey, u64> for CollidingPut {
    fn put(&mut self, slot: ValueSlot<'_, u64>) {
        slot.write(7);
    }
    fn put_atomic(&mut self, _: &u64) -> bool {
        false
    }
}

#[test]
fn prepare_pending_copy_and_new_version_writer_finish_checkpoint() {
    let store = FasterKv::<CollidingKey, u64>::with_device(
        StoreConfig {
            index_buckets: 16,
            checkpoint_dir: Some(
                std::env::temp_dir()
                    .join(format!("raster-pending-copy-cpr-{}", std::process::id())),
            ),
            log: LogConfig {
                page_bits: 12,
                memory_pages: 8,
                mutable_fraction: 0.5,
            },
            ..Default::default()
        },
        Arc::new(BytesDevice::default()),
    );
    let mut copier = store.start_session();
    let source = store.inner.hlog.tail();
    assert_eq!(
        copier.upsert(&mut CollidingPut(CollidingKey(0)), 0),
        Status::Ok
    );
    assert_eq!(
        copier.upsert(&mut CollidingPut(CollidingKey(1)), 1),
        Status::Ok
    );
    let observed = store.inner.index.find(0).unwrap().entry.address();
    let until = store.inner.hlog.tail();
    store.inner.hlog.shift_read_only_to(until);
    while store.inner.hlog.safe_read_only() < until {
        copier.refresh();
    }
    let words = {
        let mut scanner = store.scan(source, until);
        let mut page = scanner.next_page().unwrap().unwrap();
        let record = page.records().next().unwrap();
        // SAFETY: this scan page is private and its typed fields are neither
        // shared nor mutated while copying the record.
        unsafe { record.raw_words() }.to_vec()
    };
    store.inner.hlog.head.store(until);
    let mut writer = store.start_session();
    store.checkpoint_hybrid_log(None).unwrap();
    copier.refresh();
    assert_eq!(store.system_state().phase, Phase::Prepare);
    let batch = std::rc::Rc::new(CopyBatch::default());
    assert_eq!(
        copier.copy_record(
            CopyRequest {
                words: &words,
                search_min: source,
                types: std::marker::PhantomData,
            },
            &batch
        ),
        Status::Pending
    );
    writer.refresh();
    assert_eq!(store.system_state().phase, Phase::InProgress);
    // The refresh that advances the global state still leaves its caller in
    // PREPARE; enter IN_PROGRESS locally before issuing the v+1 operation.
    writer.refresh();
    let update = writer.upsert(&mut CollidingPut(CollidingKey(1)), 2);
    assert!(matches!(update, Status::Ok | Status::Pending));
    // BytesDevice completes every request inline. Bound state-machine passes
    // instead of including filesystem metadata persistence in a wall-clock gate.
    for _ in 0..64 {
        if store.system_state().phase == Phase::Rest {
            break;
        }
        copier.complete_pending(false);
        writer.complete_pending(false);
    }
    let final_phase = store.system_state().phase;
    let pending_copies = batch.pending.get();
    let finished = final_phase == Phase::Rest;
    if !finished {
        // Restore the old chain only to release both sessions after a red run;
        // the verdict above still records the original checkpoint livelock.
        assert!(store.inner.index.find(0).unwrap().try_update(observed));
        while store.system_state().phase != Phase::Rest {
            copier.complete_pending(false);
            writer.complete_pending(false);
        }
    }
    assert_eq!(batch.pending.get(), 0);
    assert_eq!(batch.failure.get(), None);
    assert!(
        finished,
        "PREPARE copy did not finish after 64 passes: phase={final_phase:?}, pending_copies={pending_copies}"
    );
}

#[test]
fn assistance_uses_existing_epoch_protection_when_slots_are_full() {
    let store = store("full-slots-assistance");
    let mut writer = store.start_session();
    assert_eq!(writer.upsert(&mut Put(0), 0), Status::Ok);
    let until = store.inner.hlog.tail();
    store.inner.hlog.shift_read_only_to(until);
    while store.inner.hlog.safe_read_only() < until {
        writer.refresh();
    }
    let _others: Vec<_> = (1..MAX_SLOTS).map(|_| store.start_session()).collect();
    *store.inner.maintenance.work.lock().unwrap() = Some(Arc::new(CompactionWork::new(
        store.inner.hlog.begin.load(),
        until,
    )));
    assert_eq!(writer.upsert(&mut Put(1), 1), Status::Ok);
    let active = store.inner.maintenance.work.lock().unwrap().take().unwrap();
    assert_eq!(*active.failure.lock().unwrap(), None);
    assert_eq!(active.assistants.load(Ordering::Acquire), 0);
}

#[test]
fn session_capacity_is_reported_without_panicking() {
    let store = store("session-capacity");
    let _sessions: Vec<_> = (0..MAX_SLOTS).map(|_| store.start_session()).collect();
    assert!(store.try_start_session().is_none());
    // Dedicated helper slots keep diagnostics working even when all user slots are full.
    assert!(store.index_distribution().is_ok());

    // Exhausting the dedicated helper partition reports OutOfMemory cleanly.
    let mut helpers = Vec::new();
    while let Some(slot) = store.inner.epoch.reserve_helper() {
        helpers.push(slot);
    }
    assert_eq!(store.index_distribution(), Err(Status::OutOfMemory));
    for slot in helpers {
        store.inner.epoch.release(slot);
    }
    assert!(store.index_distribution().is_ok());
}

#[test]
fn compaction_falls_back_to_coordinator_when_sessions_are_full() {
    let store = store("full-slots-coordinator");
    let mut coordinator = store.start_session();
    assert_eq!(coordinator.upsert(&mut Put(0), 0), Status::Ok);
    let until = store.inner.hlog.tail();
    store.inner.hlog.shift_read_only_to(until);
    while store.inner.hlog.safe_read_only() < until {
        coordinator.refresh();
    }
    let _others: Vec<_> = (1..MAX_SLOTS).map(|_| store.start_session()).collect();
    // Exhaust dedicated helper slots so external scanners hit OutOfMemory while
    // compaction still falls back cleanly to the coordinator session.
    let mut helpers = Vec::new();
    while let Some(slot) = store.inner.epoch.reserve_helper() {
        helpers.push(slot);
    }
    let mut scan = store.scan(store.inner.hlog.begin.load(), until);
    assert!(matches!(scan.next_page(), Err(Status::OutOfMemory)));
    assert_eq!(
        coordinator.compact(until, false, 4, false).unwrap().until,
        until
    );
    store.inner.epoch.release(helpers.pop().unwrap());
    assert!(
        scan.next_page().unwrap().is_some(),
        "scanner can retry after a helper slot is released"
    );
    for slot in helpers {
        store.inner.epoch.release(slot);
    }
}

#[derive(Default)]
struct ShortReads(std::sync::atomic::AtomicUsize);
impl Device for ShortReads {
    unsafe fn write_async(&self, _: u64, _: *const u8, _: usize, done: WriteCallback) {
        done(Ok(()));
    }
    fn read_async(&self, _: u64, len: usize, done: ReadCallback) {
        if self.0.fetch_add(1, Ordering::Relaxed) < 5 {
            let mut bytes = vec![0; len - 1];
            bytes[0] = 1;
            done(Ok(bytes));
        } else {
            // Bound the original infinite reread so the regression exits red.
            done(Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)));
        }
    }
}

#[test]
fn short_device_read_finishes_without_reissuing_the_same_prefix() {
    let device = Arc::new(ShortReads::default());
    let store = store_with_device("short-device-read", device.clone());
    let mut session = store.start_session();
    assert_eq!(session.upsert(&mut Put(0), 0), Status::Ok);
    store.inner.hlog.head.store(store.inner.hlog.tail());
    let completed = std::rc::Rc::new(std::cell::Cell::new(false));
    let mut read = Read {
        key: 0,
        completed: completed.clone(),
        ..Default::default()
    };
    assert_eq!(session.read(&mut read, 1), Status::Pending);
    assert!(session.complete_pending(true));
    assert!(completed.get());
    assert_eq!(
        device.0.load(Ordering::Relaxed),
        1,
        "short reads must be terminal I/O errors"
    );
    assert_eq!(read.status.get(), Some(Status::IoError));
}

#[test]
fn checkpoint_start_failure_reports_completed_compaction() {
    let store = store("checkpoint-start-failure");
    let root = &store.inner.dirs.as_ref().unwrap().root;
    let _ = std::fs::remove_dir_all(root);
    std::fs::write(root, b"block checkpoint directories").unwrap();
    let mut session = store.start_session();
    assert_eq!(session.upsert(&mut Put(0), 0), Status::Ok);
    let until = store.inner.hlog.tail();
    store.inner.hlog.shift_read_only_to(until);
    while store.inner.hlog.safe_read_only() < until {
        session.refresh();
    }
    let result = session.compact(until, true, 1, true);
    std::fs::remove_file(root).unwrap();
    assert_eq!(
        store.inner.hlog.begin.load(),
        until,
        "truncation already happened"
    );
    assert!(
        result.is_ok(),
        "completed compaction must be reported separately from checkpoint failure"
    );
    let progress = result.unwrap();
    assert_eq!(progress.until, until);
    assert_eq!(progress.begin_address, until);
    assert_eq!(progress.checkpoint, Some(Err(Status::Aborted)));
}

#[test]
fn compaction_finishes_index_growth_before_truncating_the_copied_page() {
    let store = Arc::new(store("compaction-growth"));
    let mut session = store.start_session();
    assert_eq!(session.upsert(&mut Put(0), 1), Status::Ok);
    let until = store.tail_address();
    store.shift_read_only_to(until);
    session.refresh();
    assert_eq!(store.safe_read_only_address(), until);
    let buckets = store.inner.index.buckets();
    let weak = Arc::downgrade(&store);
    store.set_refresh_callback(Some(Arc::new(move || {
        let store = weak.upgrade().unwrap();
        store.set_refresh_callback(None);
        assert!(store.grow_index(None));
    })));
    let result = session.compact(until, true, 1, false).unwrap();
    assert_eq!(result.begin_address, until);
    assert_eq!(store.inner.index.buckets(), buckets * 2);
    assert_eq!(store.system_state().phase, Phase::Rest);
    assert_eq!(session.read(&mut Read::default(), 2), Status::Ok);
}

#[test]
fn failed_index_metadata_write_preserves_the_compacted_copy_for_retry() {
    let store = store_with_device("compact-index-error", Arc::new(BytesDevice::default()));
    let mut blocker = store.start_session();
    assert_eq!(blocker.upsert(&mut Put(0), 1), Status::Ok);
    let until = store.tail_address();
    store.shift_read_only_to(until);
    blocker.refresh();
    let begin = store.begin_address();
    let dirs = store.inner.dirs.as_ref().unwrap();
    let progress = std::thread::scope(|scope| {
        let blocker = blocker;
        let worker = scope.spawn(|| store.start_session().compact(until, false, 1, true));
        let deadline = Instant::now() + Duration::from_secs(5);
        while store.system_state().phase != Phase::PrepIndexCheckpoint {
            assert!(!worker.is_finished() && Instant::now() < deadline);
            std::thread::yield_now();
        }
        let token = store.inner.cpr.lock().unwrap().token;
        std::fs::create_dir(dirs.index(token).join("info.dat")).unwrap();
        drop(blocker);
        worker.join().unwrap().unwrap()
    });
    assert_eq!(progress.begin_address, begin);
    assert_eq!(progress.until, until);
    assert_eq!(progress.checkpoint, Some(Err(Status::IoError)));
    assert!(store.find_index_address(0u64.hash()).unwrap() >= until);
    let mut retry = store.start_session();
    let result = retry.compact(until, true, 1, true).unwrap();
    assert_eq!(result.begin_address, until);
    assert!(matches!(result.checkpoint, Some(Ok(_))));
    assert_eq!(retry.read(&mut Read::default(), 1), Status::Ok);
    drop(retry);
    std::fs::remove_dir_all(&dirs.root).unwrap();
}

#[test]
fn checkpoint_callback_failure_preserves_compaction_progress() {
    let store = store_with_device(
        "checkpoint-callback-failure",
        Arc::new(BytesDevice::default()),
    );
    let mut blocker = store.start_session();
    assert_eq!(blocker.upsert(&mut Put(0), 0), Status::Ok);
    let until = store.inner.hlog.tail();
    store.inner.hlog.shift_read_only_to(until);
    while store.inner.hlog.safe_read_only() < until {
        blocker.refresh();
    }
    let done = std::sync::atomic::AtomicBool::new(false);
    let progress = std::thread::scope(|scope| {
        // Move `blocker` into the scope so any panic unwind drops its epoch
        // slot before `std::thread::scope` joins `worker` (preventing deadlock).
        let mut blocker = blocker;
        let worker = scope.spawn(|| {
            let mut session = store.start_session();
            let result = session.compact(until, true, 1, true);
            done.store(true, Ordering::Release);
            result
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut injected = false;
        while !done.load(Ordering::Acquire) {
            // Install the fault before this session acknowledges the earliest
            // checkpoint barrier. A refresh can enter and finish PREPARE in
            // one call, so polling only that phase can miss the injection.
            if !injected
                && matches!(
                    store.system_state().phase,
                    Phase::PrepIndexCheckpoint | Phase::IndexCheckpoint | Phase::Prepare
                )
            {
                let token = store.inner.cpr.lock().unwrap().token;
                let path = store
                    .inner
                    .dirs
                    .as_ref()
                    .unwrap()
                    .log(token)
                    .join("info.dat");
                std::fs::create_dir_all(path).unwrap();
                injected = true;
            }
            blocker.complete_pending(false);
            assert!(
                Instant::now() < deadline,
                "checkpoint did not report failure"
            );
            std::thread::yield_now();
        }
        drop(blocker);
        let result = worker.join().unwrap().unwrap();
        assert!(
            injected,
            "checkpoint must reach the injected metadata failure"
        );
        result
    });
    assert_eq!(progress.until, until);
    assert_eq!(progress.begin_address, until);
    assert_eq!(progress.checkpoint, Some(Err(Status::IoError)));
    assert_eq!(store.inner.hlog.begin.load(), until);
}

#[test]
fn compaction_rejects_partial_record_boundary_before_copying() {
    let store = store("partial-compaction-boundary");
    let mut session = store.start_session();
    assert_eq!(session.upsert(&mut Put(0), 0), Status::Ok);
    assert_eq!(session.upsert(&mut Put(1), 1), Status::Ok);
    let begin = store.inner.hlog.begin.load();
    let tail = store.inner.hlog.tail();
    store.inner.hlog.shift_read_only_to(tail);
    while store.inner.hlog.safe_read_only() < tail {
        session.refresh();
    }
    let result = session.compact(begin.add(40), true, 1, false);
    assert_eq!(result, Err(Status::InvalidArgument));
    assert_eq!(store.inner.hlog.begin.load(), begin);
    assert_eq!(store.inner.hlog.tail(), tail);
}
