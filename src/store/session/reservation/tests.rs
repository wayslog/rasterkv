use super::*;
use crate::log::LogConfig;
use crate::store::state::Phase;
use crate::store::{FasterKv, StoreConfig};
use crate::types::bytes::{BytesDelete, BytesRead, BytesRmw, BytesUpsert, SpanByte, SpanByteKey};
use crate::types::guid::Guid;
use crate::types::kv::{UpsertContext, ValueSlot};
use crate::types::options::DeleteOptions;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

type Store = FasterKv<SpanByteKey, SpanByte>;
type Hot<'a> = Session<'a, SpanByteKey, SpanByte>;
type Op = BytesRmw<SpanByte>;
type Handle = HotRmwReservation<Parked<SpanByteKey, SpanByte>>;
const EXISTING: RmwOptions = RmwOptions {
    create_if_not_exists: false,
};

fn config() -> StoreConfig {
    StoreConfig {
        index_buckets: 64,
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    }
}

fn with_checkpoint(test: impl FnOnce(&Store, &mut Hot<'_>, &mut Hot<'_>)) {
    let path = std::env::temp_dir().join(format!("raster-reservation-{}", Guid::new()));
    let store = Store::new(StoreConfig {
        checkpoint_dir: Some(path.clone()),
        ..config()
    });
    let mut old = store.start_session();
    let mut next = store.start_session();
    store.checkpoint_hybrid_log(None).unwrap();
    old.refresh();
    assert_eq!(old.phase(), Phase::Prepare);
    test(&store, &mut old, &mut next);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !old.complete_pending(false) | !next.complete_pending(false) {
        assert!(Instant::now() < deadline);
    }
    drop((old, next));
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

fn op() -> Op {
    Op::new(b"key", [1], |old| vec![old[0] + 1])
}

fn sync_only(_: Handle, _: Op, _: Option<ColdSource<SpanByte>>) {
    panic!("unexpected suspension")
}

fn miss<'a>(
    hot: &mut Hot<'a>,
    op: &mut Op,
    serial: u64,
    options: RmwOptions,
) -> HotRmwReservation<Inline<'a, SpanByteKey, SpanByte>> {
    let RoutedRmwProbe::NeedCold(reservation) =
        hot.begin_routed_rmw(op, serial, options, sync_only)
    else {
        panic!("expected a cold lookup")
    };
    assert!(!hot.is_epoch_protected());
    reservation
}

fn cold_value(bytes: &[u8], pool: Option<Pool>) -> ColdValueBuf<SpanByte> {
    let mut put = BytesUpsert::<SpanByte>::new(b"key", bytes);
    let size = put.value_size();
    let mut storage = AlignedUninitBlock::alloc_bytes(size as usize);
    let ptr = storage.as_mut_ptr().cast();
    // SAFETY: The exclusive allocation is aligned and sized for this context.
    put.put(unsafe { ValueSlot::new(ptr, size) });
    // SAFETY: put initialized the full value, which stays live for the copy.
    unsafe { ColdValueBuf::copy(ptr, pool) }
}

#[test]
fn cold_buffers_reuse_small_aligned_values_and_discard_large_tails() {
    let pool = Pool::default();
    for len in [11, 3, 193, 7] {
        let bytes = vec![33; len];
        let mut value = cold_value(&bytes, Some(pool.clone()));
        let ptr = value.as_ptr();
        assert!(ptr.cast::<AlignedUninitBlock>().is_aligned());
        // SAFETY: The owned copy includes the initialized inline payload.
        assert_eq!(unsafe { SpanByte::as_bytes_ptr(ptr) }, bytes);
        drop(value);
        let saved = pool.take();
        assert_eq!(saved.len(), usize::from(len <= 60));
        pool.set(saved);
    }
}

#[test]
fn inline_cold_miss_neither_waits_for_the_cut_nor_creates_a_slot() {
    let store = Store::new(config());
    let mut hot = store.start_session();
    let mut op = op();
    let before = store.tail_address();
    let reservation = miss(&mut hot, &mut op, 4, EXISTING);
    let cut = RwLock::new(());
    let _writer = cut.write().unwrap();
    assert!(matches!(
        reservation.publish(&mut hot, &cut, &mut op, ColdSource::None, sync_only),
        PublishOutcome::Done(Status::NotFound)
    ));
    assert_eq!(store.tail_address(), before);
    assert_eq!(store.find_index_address(op.key_hash()), None);
    assert_eq!((hot.pending_count(), hot.next_id, hot.serial()), (0, 0, 4));
    assert!(hot.reservations.abandoned.is_none());
    assert_eq!(op.status(), None);
}

#[test]
fn inline_promotion_rechecks_hot_values_and_resolves_tombstones_without_cold_fallback() {
    let store = Store::new(config());
    let mut hot = store.start_session();
    let mut writer = store.start_session();
    let mut op = op();
    let reservation = miss(&mut hot, &mut op, 1, EXISTING);
    assert_eq!(
        writer.upsert(&mut BytesUpsert::<SpanByte>::new(b"key", [12]), 1),
        Status::Ok
    );
    let cut = RwLock::new(());
    assert!(matches!(
        reservation.publish(
            &mut hot,
            &cut,
            &mut op,
            ColdSource::Value(cold_value(&[3], None)),
            sync_only
        ),
        PublishOutcome::Done(Status::Ok)
    ));
    let mut read = BytesRead::new(b"key");
    assert_eq!(writer.read(&mut read, 2), Status::Ok);
    assert_eq!(read.bytes(), Some([13].as_slice()));
    assert_eq!(
        writer.delete_with_options(
            &BytesDelete::new(b"key"),
            3,
            DeleteOptions {
                force_tombstone: true
            }
        ),
        Status::Ok
    );
    let tail = store.tail_address();
    assert!(matches!(
        hot.begin_routed_rmw(&mut op, 2, EXISTING, sync_only),
        RoutedRmwProbe::Done(Status::NotFound)
    ));
    assert_eq!(store.tail_address(), tail);
    assert!(matches!(
        hot.begin_routed_rmw(&mut op, 3, RmwOptions::default(), sync_only),
        RoutedRmwProbe::Done(Status::Ok)
    ));
    assert_eq!(writer.read(&mut read, 4), Status::Ok);
    assert_eq!(read.bytes(), Some([1].as_slice()));
    assert_eq!(hot.next_id, 0);
}

#[test]
fn prepare_releases_inline_and_parked_reservations_even_on_unwind() {
    with_checkpoint(|store, old, _| {
        let mut op = op();
        let hash = op.key_hash();
        let slot = old.slot_index();
        let held = || {
            let _epoch = store.core().epoch.ensure_slot_protected(slot);
            store.core().locks().unwrap().old_locked(hash)
        };
        let inline = miss(old, &mut op, 1, EXISTING);
        assert!(held());
        drop(inline);
        assert!(!held());
        let parked = miss(old, &mut op, 2, EXISTING)
            .into_parked(old)
            .into_parked(old);
        assert_eq!(old.pending_count(), 1);
        assert!(held());
        drop(parked);
        old.refresh();
        assert_eq!(old.pending_count(), 0);
        assert!(!held());
        for parked in [false, true] {
            let mut panic_op = Op::new(b"key", [0], |_| panic!("copy interrupted"));
            let token = miss(old, &mut panic_op, 3 + u64::from(parked), EXISTING);
            let source = ColdSource::Value(cold_value(&[8], None));
            let cut = RwLock::new(());
            let result = catch_unwind(AssertUnwindSafe(|| {
                if parked {
                    let _ =
                        token
                            .into_parked(old)
                            .publish(old, &cut, &mut panic_op, source, sync_only);
                } else {
                    let _ = token.publish(old, &cut, &mut panic_op, source, sync_only);
                }
            }));
            assert!(result.is_err());
            assert_eq!(old.pending_count(), 0);
            assert!(!held());
        }
    });
}

#[test]
fn parked_prepare_promotion_reprobes_a_same_version_winner_without_leaking_its_lock() {
    with_checkpoint(|store, old, writer| {
        let mut op = op();
        let hash = op.key_hash();
        let token = miss(old, &mut op, 5, EXISTING).into_parked(old);
        // Both writers still operate at v. The other session can publish a
        // new head while the cold read is pending and the old side is held.
        assert_eq!(
            writer.upsert(&mut BytesUpsert::<SpanByte>::new(b"key", [20]), 1),
            Status::Ok
        );
        let cut = RwLock::new(());
        assert!(matches!(
            token.publish(
                old,
                &cut,
                &mut op,
                ColdSource::Value(cold_value(&[2], None)),
                sync_only
            ),
            PublishOutcome::Done(Status::Ok)
        ));
        assert_eq!((old.pending_count(), old.serial()), (0, 5));
        let _epoch = store.core().epoch.ensure_slot_protected(old.slot_index());
        assert!(!store.core().locks().unwrap().old_locked(hash));
        let mut read = BytesRead::new(b"key");
        assert_eq!(writer.read(&mut read, 2), Status::Ok);
        assert_eq!(read.bytes(), Some([21].as_slice()));
    });
}

#[test]
fn outstanding_parked_handle_does_not_prevent_session_drop() {
    let store = Store::new(config());
    let mut hot = store.start_session();
    let handle = miss(&mut hot, &mut op(), 1, EXISTING).into_parked(&mut hot);
    drop(hot);
    assert_eq!(store.num_active_sessions(), 0);
    drop(handle);
}

#[test]
fn new_version_hot_write_shifts_the_probe_and_preserves_the_checkpoint_serial() {
    with_checkpoint(|_, old, next| {
        old.set_serial(5);
        next.refresh();
        next.refresh();
        assert_eq!(next.phase(), Phase::InProgress);
        assert_eq!(
            next.upsert(&mut BytesUpsert::<SpanByte>::new(b"key", [8]), 1),
            Status::Ok
        );
        assert!(matches!(
            old.begin_routed_rmw(&mut op(), 6, EXISTING, sync_only),
            RoutedRmwProbe::Done(Status::Ok)
        ));
        assert_eq!((old.checkpoint_serial, old.serial()), (5, 6));
        let mut read = BytesRead::new(b"key");
        assert_eq!(next.read(&mut read, 2), Status::Ok);
        assert_eq!(read.bytes(), Some([9].as_slice()));
    });
}

#[test]
fn deferred_promotion_keeps_one_entry_and_resumes_with_the_original_cold_value() {
    with_checkpoint(|_, old, next| {
        let hold = miss(old, &mut op(), 1, EXISTING);
        next.refresh();
        next.refresh();
        let mut op = op();
        let token = miss(next, &mut op, 1, EXISTING);
        let cut = RwLock::new(());
        let resumed = Rc::new(Cell::new(None));
        let slot = resumed.clone();
        let status = token.publish(
            next,
            &cut,
            &mut op,
            ColdSource::Value(cold_value(&[10], None)),
            move |handle, ctx, source| slot.set(Some((handle, ctx, source))),
        );
        assert!(matches!(status, PublishOutcome::Done(Status::Pending)));
        assert_eq!(next.pending_count(), 1);
        drop(hold);
        assert!(!next.complete_pending(false));
        let (token, mut ctx, source) = resumed.take().unwrap();
        assert!(matches!(
            token.publish(next, &cut, &mut ctx, source.unwrap(), sync_only),
            PublishOutcome::Done(Status::Ok)
        ));
        assert_eq!(next.pending_count(), 0);
        let mut read = BytesRead::new(b"key");
        let _epoch = next.epoch_scope();
        assert_eq!(next.read(&mut read, 2), Status::Ok);
        assert_eq!(read.bytes(), Some([11].as_slice()));
    });
}
