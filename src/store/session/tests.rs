use super::*;
use crate::common::reclaim::ReclaimTracker;
use crate::log::LogConfig;
use crate::store::{FasterKv, StoreConfig};
use crate::types::address::Address;
use crate::types::bytes::{BytesRead, BytesRmw, BytesUpsert, SpanByte, SpanByteKey};

#[test]
fn cold_checkpoint_commits_when_the_last_session_leaves_before_start() {
    use crate::codec::{IndexMetadata, LogMetadata};
    type Store = FasterKv<u64, u64>;
    let root = std::env::temp_dir().join(format!("raster-cold-drain-{}", Guid::new()));
    let config = || StoreConfig {
        index_buckets: 16,
        max_sessions: 1,
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..Default::default()
    };
    for data in [false, true] {
        let open = |config| {
            if data {
                Store::open_cold_data_store(config, 64)
            } else {
                Store::open_cold_index_store(config)
            }
        };
        let mut bad_log = config();
        bad_log.log.page_bits = 0;
        let mut bad_device = config();
        bad_device.device.segment_bits = 0;
        for invalid in [bad_log, bad_device] {
            assert_eq!(
                open(invalid).err().unwrap().kind(),
                std::io::ErrorKind::InvalidInput
            );
        }
        let memory = open(config()).unwrap();
        assert!(memory.checkpoint_dirs().is_none());
        assert!(memory.checkpoint(None, None).is_none());
        assert_eq!(memory.prune_checkpoints_except(&[]).unwrap(), 0);

        let path = root.join(if data { "data" } else { "cold-index" });
        let store = open(StoreConfig {
            filepath: Some(path.clone()),
            ..config()
        })
        .unwrap();
        let dirs = store.checkpoint_dirs().unwrap();
        assert_eq!(dirs.root, path);
        let last = store.start_session();
        let token = store
            .run_cpr_checkpoint_blocking(
                |driver| {
                    assert!(driver.is_none());
                    None
                },
                |driver, start| {
                    assert!(driver.is_none());
                    drop(last);
                    start()
                },
            )
            .unwrap();
        assert_eq!(store.system_state().phase, Phase::Rest);
        assert_eq!(store.num_active_sessions(), 0);
        let meta = IndexMetadata::read(&dirs.index(token)).unwrap();
        assert_eq!(meta.table_size, if data { 64 } else { 16 });
        assert_eq!(dirs.index(token).join("ht.dat").is_file(), !data);
        assert_eq!(dirs.index(token).join("ofb.dat").is_file(), !data);
        assert!(
            LogMetadata::read(&dirs.log(token))
                .unwrap()
                .sessions
                .is_empty()
        );
        assert!(store.try_start_session().is_some());
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn short_disk_prefixes_request_only_bytes_that_fit_on_the_page() {
    use super::pending::{DiskError, DiskRecord};
    let mut bytes = (1u64 << 48).to_ne_bytes().to_vec();
    bytes.extend(42u64.to_ne_bytes());
    bytes.extend(5u32.to_ne_bytes());
    bytes.extend(b"value");
    for (received, next) in [(8, 16), (15, 16), (16, 20), (19, 20), (20, 25), (24, 25)] {
        let mut disk = DiskRecord::new(bytes[..received].to_vec(), Address::new(0, 4064));
        assert!(matches!(
            disk.record::<u64, SpanByte>(4096),
            Err(DiskError::NeedMore(len)) if len == next
        ));
    }
    let mut disk = DiskRecord::new(bytes.clone(), Address::new(0, 4064));
    assert!(disk.record::<u64, SpanByte>(4096).is_ok());
    for remaining in [8, 16, 24] {
        let mut disk = DiskRecord::new(
            bytes[..remaining].to_vec(),
            Address::new(0, 4096 - remaining as u64),
        );
        assert!(matches!(
            disk.record::<u64, SpanByte>(4096),
            Err(DiskError::Corruption)
        ));
    }
    bytes[16..20].copy_from_slice(&u32::MAX.to_ne_bytes());
    let mut disk = DiskRecord::new(bytes, Address::new(0, 64));
    assert!(matches!(
        disk.record::<u64, SpanByte>(4096),
        Err(DiskError::Corruption)
    ));
}

#[test]
fn advancing_begin_before_the_first_disk_pin_releases_each_prepare_lock() {
    let root = std::env::temp_dir().join(format!("raster-session-pin-{}", Guid::new()));
    let store = FasterKv::<SpanByteKey, SpanByte>::new(StoreConfig {
        index_buckets: 64,
        checkpoint_dir: Some(root.clone()),
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..Default::default()
    });
    let pins = ReclaimTracker::new(1);
    let pin = pins.reserve().unwrap();
    let mut session = store.start_session();
    session.set_disk_pin(pins.slot(pin).hot_pin());
    let mut read = BytesRead::<SpanByte>::new(b"counter");
    let mut rmw = BytesRmw::<SpanByte>::new(b"counter", [0], |value| vec![value[0] + 1]);
    let mut put = BytesUpsert::<SpanByte>::new(b"counter", [1]);
    assert_eq!(session.upsert(&mut put, 1), Status::Ok);
    let until = store.tail_address();
    for i in 2u64..100 {
        let mut fill = BytesUpsert::<SpanByte>::new(i.to_le_bytes(), [0; 256]);
        assert_eq!(session.upsert(&mut fill, i), Status::Ok);
    }
    assert!(store.head_address() > until);
    store.checkpoint_hybrid_log(None).unwrap();
    session.refresh();
    assert_eq!(session.phase(), Phase::Prepare);
    let first =
        session
            .store
            .internal_read::<false, false, _>(read.key_hash(), &mut read, session.mode());
    let second = session.store.internal_rmw::<true, false, _>(
        session.slot(),
        &mut rmw,
        session.mode(),
        #[cfg(feature = "stats")]
        &mut 0,
    );
    for outcome in [&first, &second] {
        assert!(matches!(outcome, Outcome::Disk { marked: true, address, .. } if *address < until));
    }
    let mut replacement = BytesUpsert::<SpanByte>::new(b"counter", [5]);
    assert_eq!(session.upsert(&mut replacement, 100), Status::Ok);
    assert!(store.advance_begin_monotonic(until));
    let hash = read.key_hash();
    let locks = store.core().locks().unwrap();
    assert!(
        session
            .suspend_read::<false, true, false, _, _>(
                first,
                &read,
                BytesRead::on_complete,
                0,
                #[cfg(feature = "stats")]
                false,
            )
            .is_continue()
    );
    assert!(locks.old_locked(hash));
    assert!(
        session
            .suspend_rmw::<true, false, _, _>(
                second,
                &rmw,
                BytesRmw::on_complete,
                #[cfg(feature = "stats")]
                false,
                #[cfg(feature = "stats")]
                0,
            )
            .is_continue()
    );
    assert!(!locks.old_locked(hash));
    assert_eq!(pins.min_pins()[0], until);
    assert_eq!(session.pending_count(), 0);
    assert_eq!(store.pending_ios(), 0);
    assert_eq!(session.rmw(&mut rmw, 101), Status::Ok);
    assert_eq!(session.read(&mut read, 102), Status::Ok);
    assert_eq!(read.bytes(), Some([6].as_slice()));
    assert!(session.complete_pending(true));
    drop(session);
    pins.release(pin);
    drop(store);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn shift_preserving_newer_serial_guards_uncommitted_async_serial_and_keeps_pipelined_serial() {
    use crate::codec::SessionRecord;
    for pipelined in [false, true] {
        let base = std::env::temp_dir().join(format!("raster-shift-serial-{}", Guid::new()));
        let root = base.join("checkpoints");
        std::fs::create_dir_all(&base).unwrap();
        let store = FasterKv::<u64, u64>::open(StoreConfig {
            index_buckets: 64,
            filepath: Some(base.join("log")),
            checkpoint_dir: Some(root.clone()),
            log: LogConfig {
                page_bits: 12,
                memory_pages: 4,
                mutable_fraction: 0.5,
            },
            ..Default::default()
        })
        .unwrap();
        let mut s1 = store.start_session();
        let mut s2 = store.start_session();
        let guid1 = s1.guid();
        s1.set_serial(9);
        // Simulate an async routed RMW setting `s1.serial = 10` before parking.
        s1.set_serial(10);
        if pipelined {
            // Simulate a subsequent synchronous v-era operation advancing `s1.serial = 15`.
            s1.set_serial(15);
        }

        let token = store.checkpoint_hybrid_log(None).unwrap();
        s1.refresh();
        assert_eq!(s1.phase(), Phase::Prepare);
        s2.refresh();
        // Both sessions finished `Prepare`, so global state is now `InProgress(v + 1)`.
        assert_eq!(store.system_state().phase, Phase::InProgress);

        s1.shift_preserving_newer_serial(9, 10);
        assert_eq!(s1.serial(), if pipelined { 15 } else { 10 });

        // Drive the checkpoint to completion across both sessions.
        while store.system_state().phase != Phase::Rest {
            s1.refresh();
            s2.refresh();
            std::thread::yield_now();
        }
        let dirs = store.checkpoint_dirs().unwrap();
        let persisted = SessionRecord::read(&dirs.log(token), guid1).unwrap();
        assert_eq!(
            persisted.serial,
            if pipelined { 15 } else { 9 },
            "pipelined={pipelined}"
        );
        drop(s1);
        drop(s2);
        drop(store);
        std::fs::remove_dir_all(base).unwrap();
    }
}
