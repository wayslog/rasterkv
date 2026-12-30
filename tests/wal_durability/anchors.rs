//! Rollback and adoption are distinguished by the manifest anchor's own
//! metadata, never by assuming a missing generation must have been pruned.
use super::*;
use rasterkv::Address;
use rasterkv::inspect::LogMetadata;
use std::io;
use std::path::Path;

type Single = FasterKv<SpanByteKey, SpanByte>;
type Joint = F2Kv<SpanByteKey, SpanByte>;
const LOG: LogConfig = LogConfig {
    page_bits: 12,
    memory_pages: 4,
    mutable_fraction: 0.5,
};

pub(super) fn wal() -> WalConfig {
    WalConfig {
        segment_bytes: 64 * 1024,
        pre_allocate: false,
        ..WalConfig::default()
    }
}

pub(super) fn single(path: &Path) -> StoreConfig {
    StoreConfig {
        filepath: Some(path.to_owned()),
        index_buckets: 64,
        log: LOG,
        ..StoreConfig::default()
    }
}

pub(super) fn joint(path: &Path) -> F2Config {
    F2Config {
        hot_index_buckets: 64,
        cold_index_buckets: 64,
        hot_log: LOG,
        cold_log: LOG,
        cold_index_log: LOG,
        ..F2Config::new(path)
    }
}

fn write(value: &[u8]) -> BytesUpsert<SpanByte> {
    BytesUpsert::<SpanByte>::new(b"ledger", value)
}

pub(super) fn assert_manifest(dir: &Path, index: Guid, log: Guid, version: u32, cut: u64) {
    let bytes = fs::read(dir.join("manifest")).unwrap();
    assert_eq!(bytes.len(), 80 + 8);
    assert_eq!(&bytes[..8], b"RASTERW1");
    assert_eq!(&bytes[8..16], &1u64.to_le_bytes());
    assert_eq!(&bytes[32..48], &index.0.to_le_bytes());
    assert_eq!(&bytes[48..64], &log.0.to_le_bytes());
    assert_eq!(&bytes[64..72], &u64::from(version).to_le_bytes());
    assert_eq!(&bytes[72..80], &cut.to_le_bytes());
}

fn reject_bad_anchor(info: &Path, manifest: &Path, mut open: impl FnMut() -> io::Result<()>) {
    let complete = fs::read(info).unwrap();
    let original = fs::read(manifest).unwrap();
    for missing in [true, false] {
        if missing {
            fs::remove_file(info).unwrap();
        } else {
            fs::write(info, b"truncated").unwrap();
        }
        let error =
            open().expect_err("a different disk checkpoint cannot replace an unreadable anchor");
        assert!(
            matches!(
                error.kind(),
                io::ErrorKind::InvalidData | io::ErrorKind::NotFound
            ),
            "{error}"
        );
        assert_eq!(fs::read(manifest).unwrap(), original);
        fs::write(info, &complete).unwrap();
    }
}

#[test]
fn single_tier_requires_the_exact_anchor_before_adopting_any_other_pair() {
    let root = TempDir::new("single-rollback");
    let manifest = root.0.join("wal/manifest");
    let open = || Single::open_with_wal(single(&root.0), wal());
    let (store, _) = open().unwrap();
    let mut s = store.start_session();
    assert_eq!(s.upsert(&mut write(b"first"), 1), Status::Ok);
    let first = store.checkpoint(None, None).unwrap();
    assert!(s.complete_pending(true));
    let previous = fs::read(&manifest).unwrap();
    assert_eq!(s.upsert(&mut write(b"second"), 2), Status::Ok);
    let second = store.checkpoint(None, None).unwrap();
    assert!(s.complete_pending(true));
    assert_eq!(s.upsert(&mut write(b"tail"), 3), Status::Ok);
    drop(s);
    drop(store);

    // A rollback leaves only the earlier complete pair. A stale manifest
    // with a damaged old anchor is equally ambiguous in the other direction.
    for (id, parent) in [(second, "cpr-checkpoints"), (first, "index-checkpoints")] {
        if id == first {
            fs::write(&manifest, &previous).unwrap();
        }
        let path = root.0.join(parent).join(id.to_string()).join("info.dat");
        reject_bad_anchor(&path, &manifest, || open().map(drop));
    }
    // This still decodes, but its end is not a valid record boundary.
    let log_dir = root.0.join("cpr-checkpoints").join(first.to_string());
    let original = LogMetadata::read(&log_dir).unwrap();
    let mut bad = original.clone();
    bad.final_address = Address::from_control(original.final_address.control() + 1);
    bad.write(&log_dir).unwrap();
    assert_eq!(open().err().unwrap().kind(), io::ErrorKind::InvalidData);
    assert_eq!(fs::read(&manifest).unwrap(), previous);
    original.write(&log_dir).unwrap();
    let (store, summary) = open().unwrap();
    assert_eq!(summary.checkpoint_log_token, Some(second));
    assert_eq!(summary.replayed_records, 1);
    let mut read = BytesRead::new(b"ledger");
    assert_eq!(store.start_session().read(&mut read, 1), Status::Ok);
    assert_eq!(read.bytes(), Some(b"tail".as_slice()));
    let version = LogMetadata::read(&root.0.join("cpr-checkpoints").join(second.to_string()))
        .unwrap()
        .version;
    assert_manifest(&root.0.join("wal"), second, second, version, 1);
}

#[test]
fn f2_checks_all_three_anchor_components_before_recovery_and_manifest_writeback() {
    let root = TempDir::new("f2-rollback");
    let manifest = root.0.join("wal/manifest");
    let catalog = root.0.join("f2-checkpoints");
    let open = || Joint::open_with_wal(joint(&root.0), wal());
    let (mut store, _) = open().unwrap();
    assert_eq!(
        store.start_session().upsert(&mut write(b"first"), 1),
        Status::Ok
    );
    let first = store.checkpoint().unwrap();
    let previous = fs::read(&manifest).unwrap();
    let old_catalog = fs::read(&catalog).unwrap();
    assert_eq!(
        store.start_session().upsert(&mut write(b"second"), 2),
        Status::Ok
    );
    let second = store.checkpoint().unwrap();
    let new_catalog = fs::read(&catalog).unwrap();
    assert_eq!(
        store.start_session().upsert(&mut write(b"tail"), 3),
        Status::Ok
    );
    drop(store);
    // Reverting the catalog alone must not make the older checkpoint trusted.
    fs::write(&catalog, &old_catalog).unwrap();
    for (id, expected_catalog) in [(second, old_catalog), (first, new_catalog)] {
        if id == first {
            fs::write(&manifest, &previous).unwrap();
            fs::write(&catalog, &expected_catalog).unwrap();
        }
        for layer in ["hot", "cold", "cold/cold-index"] {
            let path = root
                .0
                .join(layer)
                .join("cpr-checkpoints")
                .join(id.to_string())
                .join("info.dat");
            reject_bad_anchor(&path, &manifest, || open().map(drop));
            assert_eq!(fs::read(&catalog).unwrap(), expected_catalog);
        }
    }
    let (store, summary) = open().unwrap();
    assert_eq!(summary.checkpoint_log_token, Some(second));
    assert_eq!(summary.replayed_records, 1);
    let mut read = BytesRead::new(b"ledger");
    assert_eq!(store.start_session().read(&mut read, 1), Status::Ok);
    assert_eq!(read.bytes(), Some(b"tail".as_slice()));
    let version = LogMetadata::read(&root.0.join("hot/cpr-checkpoints").join(second.to_string()))
        .unwrap()
        .version;
    assert_manifest(&root.0.join("wal"), second, second, version, 1);
}

#[test]
fn direct_hot_replay_does_not_displace_a_real_f2_session() {
    let root = TempDir::new("replay-history");
    let open = || {
        let mut config = joint(&root.0);
        config.max_sessions = 1;
        config.max_completed_sessions = 1;
        Joint::open_with_wal(config, wal()).unwrap()
    };
    let (mut store, _) = open();
    let real = {
        let mut user = store.start_session();
        assert_eq!(user.upsert(&mut write(b"committed"), 42), Status::Ok);
        user.guid()
    };
    store.checkpoint().unwrap();
    assert_eq!(
        store.start_session().upsert(&mut write(b"tail"), 1),
        Status::Ok
    );
    drop(store);

    let (mut store, summary) = open();
    assert_eq!(summary.replayed_records, 1);
    assert_eq!(store.num_active_sessions(), 0);
    let token = store.checkpoint().unwrap();
    let log = root.0.join("hot/cpr-checkpoints").join(token.to_string());
    assert_eq!(LogMetadata::read(&log).unwrap().sessions, [real]);
    assert_eq!(store.session_history_evictions(), 0);
    drop(store);
    let (store, summary) = open();
    assert_eq!(summary.replayed_records, 0);
    assert_eq!(store.continue_session(real).unwrap().1, 42);
}

#[test]
fn custom_device_publication_error_poisoning_blocks_writes_and_new_cuts() {
    let root = TempDir::new("custom-manifest-write-error");
    let config = StoreConfig {
        index_buckets: 64,
        checkpoint_dir: Some(root.0.clone()),
        log: LOG,
        ..StoreConfig::default()
    };
    let open = || {
        let device = Arc::new(FileDevice::open(root.0.join("device"), 16, 2).unwrap());
        Single::with_device_and_wal(config.clone(), device, wal()).unwrap()
    };
    let (store, _) = open();
    let mut s = store.start_session();
    assert_eq!(s.upsert(&mut write(b"input"), 1), Status::Ok);
    let (send, receive) = std::sync::mpsc::channel();
    fs::create_dir(root.0.join("wal/manifest.tmp")).unwrap();
    let token = store
        .checkpoint(
            None,
            Some(Arc::new(move |status, serial| {
                send.send((status, serial)).unwrap();
            })),
        )
        .unwrap();
    assert!(s.complete_pending(true));
    assert_eq!(
        receive.recv_timeout(Duration::from_secs(3)).unwrap(),
        (Status::IoError, 1)
    );
    assert!(
        root.0
            .join("cpr-checkpoints")
            .join(token.to_string())
            .join("info.dat")
            .exists()
    );
    assert_eq!(store.checkpoint(None, None), None);
    assert_eq!(store.checkpoint_index(None), None);
    let tail = store.tail_address();
    assert_eq!(s.upsert(&mut write(b"rejected"), 2), Status::IoError);
    assert_eq!(store.tail_address(), tail);
    drop(s);
    drop(store);
    fs::remove_dir(root.0.join("wal/manifest.tmp")).unwrap();
    let (store, summary) = open();
    assert_eq!(summary.checkpoint_log_token, Some(token));
    let mut read = BytesRead::new(b"ledger");
    assert_eq!(store.start_session().read(&mut read, 1), Status::Ok);
    assert_eq!(read.bytes(), Some(b"input".as_slice()));
}

#[test]
fn failed_device_sync_abandons_the_prepared_cut_without_poisoning_the_wal() {
    let root = TempDir::new("unsupported-device-sync");
    let config = StoreConfig {
        index_buckets: 64,
        checkpoint_dir: Some(root.0.clone()),
        log: LOG,
        ..StoreConfig::default()
    };
    let (store, _) = Single::with_device_and_wal(config, Arc::new(NullDevice), wal()).unwrap();
    let mut s = store.start_session();
    assert_eq!(s.upsert(&mut write(b"before"), 1), Status::Ok);
    let manifest = root.0.join("wal/manifest");
    let before = fs::read(&manifest).ok();
    let token = store.checkpoint(None, None).unwrap();
    assert!(s.complete_pending(true));
    assert!(
        !root
            .0
            .join("cpr-checkpoints")
            .join(token.to_string())
            .exists()
    );
    assert_eq!(fs::read(&manifest).ok(), before);
    assert_eq!(s.upsert(&mut write(b"after"), 2), Status::Ok);
    assert_eq!(store.wal_durable_lsn(), Some(2));
}

#[test]
fn f2_manifest_failure_preserves_the_previous_anchor_and_published_catalog() {
    for concurrent in [false, true] {
        let root = TempDir::new("joint-manifest-write-error");
        let open = || Joint::open_with_wal(joint(&root.0), wal()).unwrap();
        let (mut store, _) = open();
        assert_eq!(
            store.start_session().upsert(&mut write(b"first"), 1),
            Status::Ok
        );
        let first = store.checkpoint().unwrap();
        let manifest = root.0.join("wal/manifest");
        let saved = fs::read(&manifest).unwrap();
        assert_eq!(
            store.start_session().upsert(&mut write(b"second"), 2),
            Status::Ok
        );
        let obstruction = root.0.join("wal/manifest.tmp");
        fs::create_dir(&obstruction).unwrap();
        if concurrent {
            store.checkpoint_async(false, None).unwrap();
            assert_eq!(store.wait_for_checkpoint(), Err(Status::IoError));
        } else {
            assert_eq!(store.checkpoint(), Err(Status::IoError));
        }
        let published = store.latest_checkpoint().unwrap();
        assert_ne!(published, first);
        assert_eq!(fs::read(&manifest).unwrap(), saved);
        assert_eq!(store.checkpoint(), Err(Status::IoError));
        assert_eq!(store.checkpoint_async(false, None), Err(Status::IoError));
        drop(store);
        fs::remove_dir(obstruction).unwrap();
        let (restored, summary) = open();
        assert_eq!(summary.checkpoint_log_token, Some(published));
        let mut read = BytesRead::new(b"ledger");
        assert_eq!(restored.start_session().read(&mut read, 1), Status::Ok);
        assert_eq!(read.bytes(), Some(b"second".as_slice()));
    }
}

#[test]
fn equal_rank_catalog_does_not_supersede_a_readable_anchor_or_skip_its_tail() {
    let root = TempDir::new("equal-rank");
    let other = TempDir::new("unrelated-catalog");
    let open = || Joint::open_with_wal(joint(&root.0), wal()).unwrap();
    let (mut store, _) = open();
    let anchor = store.checkpoint().unwrap();
    assert_eq!(
        store.start_session().upsert(&mut write(b"tail"), 1),
        Status::Ok
    );
    drop(store);

    // Two independent empty checkpoints share address progress and version.
    // A different catalog at the same rank cannot invalidate a durable write.
    let mut candidate = Joint::open(joint(&other.0)).unwrap();
    let token = candidate.checkpoint().unwrap();
    drop(candidate);
    for layer in ["hot", "cold", "cold/cold-index"] {
        for kind in ["index-checkpoints", "cpr-checkpoints"] {
            let dir = Path::new(layer).join(kind).join(token.to_string());
            fs::rename(other.0.join(&dir), root.0.join(&dir)).unwrap();
        }
    }
    fs::copy(
        other.0.join("f2-checkpoints"),
        root.0.join("f2-checkpoints"),
    )
    .unwrap();
    let candidate = Joint::open(joint(&root.0)).unwrap();
    assert_eq!(candidate.latest_checkpoint(), Ok(token));
    drop(candidate);
    let (store, summary) = open();
    assert_eq!(summary.checkpoint_log_token, Some(anchor));
    assert_eq!(summary.replayed_records, 1);
    assert_eq!(store.latest_checkpoint(), Ok(anchor));
    let mut read = BytesRead::new(b"ledger");
    assert_eq!(store.start_session().read(&mut read, 1), Status::Ok);
    assert_eq!(read.bytes(), Some(b"tail".as_slice()));
}

#[test]
fn f2_adopts_an_existing_non_wal_checkpoint_without_inventing_a_cut() {
    let root = TempDir::new("existing-checkpoint");
    let mut store = Joint::open(joint(&root.0)).unwrap();
    assert_eq!(
        store.start_session().upsert(&mut write(b"base"), 1),
        Status::Ok
    );
    let token = store.checkpoint().unwrap();
    drop(store);
    let (store, summary) = Joint::open_with_wal(joint(&root.0), wal()).unwrap();
    assert_eq!(summary.durable_lsn, 0);
    assert_eq!(summary.replayed_records, 0);
    assert_eq!(summary.checkpoint_log_token, Some(token));
    let version = LogMetadata::read(&root.0.join("hot/cpr-checkpoints").join(token.to_string()))
        .unwrap()
        .version;
    assert_manifest(&root.0.join("wal"), token, token, version, 0);
    let mut read = BytesRead::new(b"ledger");
    assert_eq!(store.start_session().read(&mut read, 1), Status::Ok);
    assert_eq!(read.bytes(), Some(b"base".as_slice()));
}

#[test]
fn forced_copy_and_in_place_rmw_share_one_stripe_across_consecutive_checkpoints() {
    check_forced_copy(false);
}

#[test]
fn forced_copy_restarts_when_a_tombstone_races_the_size_query() {
    check_forced_copy(true);
}

fn check_forced_copy(delete: bool) {
    use std::sync::mpsc;
    #[derive(Clone)]
    struct CopyProbe {
        delete: bool,
        copied: mpsc::Sender<()>,
        updated: Rc<mpsc::Receiver<()>>,
    }

    // SAFETY: The key is constant and has the fixed u64 representation.
    unsafe impl KeyContext<u64> for CopyProbe {
        fn key(&self) -> &u64 {
            &0
        }
    }
    // SAFETY: All initializers write one complete atomic value. The mutable
    // path synchronizes increments with every other in-place writer.
    unsafe impl RmwContext<u64, AtomicU64> for CopyProbe {
        fn copy_value_size(&self, _: &AtomicU64) -> u32 {
            if self.delete {
                // Pause before allocation and force a tombstone without a
                // chain-head change. Reusing the live source would lose it.
                self.copied.send(()).unwrap();
                self.updated.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            size_of::<AtomicU64>() as u32
        }
        fn rmw_initial(&mut self, slot: ValueSlot<'_, AtomicU64>) {
            slot.write(AtomicU64::new(1));
        }
        fn rmw_copy(&mut self, old: &AtomicU64, slot: ValueSlot<'_, AtomicU64>) {
            assert!(!self.delete, "the source was deleted before publication");
            let next = old.load(Ordering::Acquire) + 1;
            self.copied.send(()).unwrap();
            // Give the competing in-place writer a chance to enter. It may
            // only finish after this copy has published its own post-image.
            let _ = self.updated.recv_timeout(Duration::from_millis(250));
            slot.write(AtomicU64::new(next));
        }
        fn rmw_atomic(&mut self, value: &AtomicU64) -> bool {
            value.fetch_add(1, Ordering::AcqRel);
            true
        }
    }

    let root = TempDir::new("wal-copy-vs-in-place");
    let open = || FasterKv::<u64, AtomicU64>::open_with_wal(single(&root.0), wal()).unwrap();
    let (store, _) = open();
    let mut first = store.start_session();
    store.checkpoint(None, None).unwrap();
    // The final refresh moves global CPR to Rest while the session still
    // holds its local PersistenceCallback mode.
    while store.system_state().phase != rasterkv::Phase::Rest {
        first.refresh();
        std::thread::yield_now();
    }
    std::thread::scope(|scope| {
        let (ready, start) = mpsc::channel();
        let (copied, copy) = mpsc::channel();
        let (updated, update) = mpsc::channel();
        let kv = &store;
        scope.spawn(move || {
            let mut second = kv.start_session();
            assert_eq!(second.upsert(&mut CounterOp::new(0, 1), 1), Status::Ok);
            kv.checkpoint(None, None).unwrap();
            ready.send(()).unwrap();
            copy.recv_timeout(Duration::from_secs(5)).unwrap();
            let mut op = CounterOp::new(0, 1);
            let status = if delete {
                second.delete_with_options(
                    &op,
                    2,
                    DeleteOptions {
                        force_tombstone: true,
                    },
                )
            } else {
                second.rmw(&mut op, 2)
            };
            assert_eq!(status, Status::Ok);
            updated.send(()).unwrap();
            assert!(second.complete_pending(true));
        });
        start.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut ctx = CopyProbe {
            delete,
            copied,
            updated: Rc::new(update),
        };
        assert_eq!(first.rmw(&mut ctx, 1), Status::Ok);
        assert!(first.complete_pending(true));
    });
    let expected = if delete { 1 } else { 3 };
    let mut read = CounterOp::new(0, 0);
    assert_eq!(first.read(&mut read, 2), Status::Ok);
    assert_eq!(read.val, expected);
    assert_eq!(store.wal_durable_lsn(), Some(3));
    drop(first);
    drop(store);
    let (store, _) = open();
    let mut read = CounterOp::new(0, 0);
    assert_eq!(store.start_session().read(&mut read, 1), Status::Ok);
    assert_eq!(read.val, expected);
}
