use super::super::F2Session;
use super::*;
use crate::codec::{
    Encoder, F2_CATALOG_FORMAT as FORMAT, F2_CATALOG_MAGIC as MAGIC, SessionRecord,
    write_cold_index_token, write_durable,
};
use crate::device::DeviceOptions;
use crate::log::read_cache::ReadCacheConfig;
use crate::log::{FIRST_VALID_OFFSET, LogConfig};
use crate::store::state::SystemState;
use crate::types::kv::{KeyContext, ReadContext, RmwContext, UpsertContext, ValueSlot};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::AtomicU64;

const MAX_COMPLETED_SESSIONS: usize = DEFAULT_MAX_COMPLETED_SESSIONS;

#[test]
fn forged_huge_session_count_in_catalog_returns_corruption_without_oom() {
    let dir = std::env::temp_dir().join(format!("raster-f2-forged-count-{}", Guid::new()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("f2-checkpoints");
    let comp = Component {
        token: Guid::new(),
        version: 1,
        page_bits: 12,
        begin: Address::new(0, 64),
        end: Address::new(0, 64),
    };
    let output = Encoder::new(MAGIC).u64(FORMAT).u64(1).u128(Guid::new().0);
    let output = comp.encode(output);
    let output = comp.encode(output);
    let output = comp.encode(output).u64(u64::MAX / 24);
    write_durable(&path, &output.into_checked_bytes()).unwrap();
    assert_eq!(Catalog::read(&path).err(), Some(Status::Corruption));
    fs::remove_dir_all(&dir).unwrap();
}

type Store = F2Kv<u64, u64>;

struct Fixture {
    config: F2Config,
}

impl Fixture {
    fn new() -> Self {
        let log = LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        };
        Self {
            config: F2Config {
                hot_index_buckets: 256,
                cold_index_buckets: 256,
                hot_log: log,
                cold_log: log,
                cold_index_log: log,
                ..F2Config::new(std::env::temp_dir().join(format!("raster-f2-{}", Guid::new())))
            },
        }
    }

    fn open(&self) -> Store {
        Store::open(self.config.clone()).unwrap()
    }

    fn catalog_less_config(&self) -> F2Config {
        F2Config {
            root: PathBuf::new(),
            hot_dir: self.config.root.join("cpp-hot"),
            cold_dir: self.config.root.join("cpp-cold"),
            ..self.config.clone()
        }
    }

    fn two_catalog_less_checkpoints(&self) -> (F2Config, Guid, Guid, Guid) {
        let config = self.catalog_less_config();
        let mut store = Store::open(config.clone()).unwrap();
        let first = store.checkpoint().unwrap();
        let guid = {
            let mut session = store.start_session();
            assert_eq!(session.upsert(&mut Put(7), 1), Status::Ok);
            session.guid()
        };
        let second = store.checkpoint().unwrap();
        (config, first, second, guid)
    }

    fn open_with_short_segments(&self) -> Store {
        let mut cfg = self.config.clone();
        cfg.device = DeviceOptions {
            segment_bits: 12,
            io_threads: 2,
            ..cfg.device
        };
        Store::open(cfg).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.config.root);
    }
}

#[derive(Clone)]
struct Put(u64);

// SAFETY: The context owns a complete fixed-size key.
unsafe impl KeyContext<u64> for Put {
    fn key(&self) -> &u64 {
        &self.0
    }
}

// SAFETY: put initializes the fixed-size destination, and in-place
// mutation is declined.
unsafe impl UpsertContext<u64, u64> for Put {
    fn put(&mut self, slot: ValueSlot<'_, u64>) {
        slot.write(self.0);
    }

    fn put_atomic(&mut self, _: &u64) -> bool {
        false
    }
}

#[test]
fn retains_the_previous_generation_until_the_next_publication() {
    let fixture = Fixture::new();
    let mut store = fixture.open_with_short_segments();
    {
        let mut session = store.try_start_session().unwrap();
        for key in 0..1024 {
            assert_eq!(session.upsert(&mut Put(key), key + 1), Status::Ok);
        }
    }
    let first = store.checkpoint().unwrap();
    let segment = fixture.config.root.join("hot/log.log0");
    assert!(segment.is_file());

    let cutoff = store.hot_compaction_limit();
    assert!(cutoff.page() > 0);
    let result = store.compact_hot_with_checkpoint(cutoff, 2).unwrap();
    assert_eq!(result.begin_address, cutoff);
    let second = result.checkpoint.unwrap().unwrap();
    assert!(segment.is_file());
    let third = store.checkpoint().unwrap();
    assert!(!segment.exists());
    drop(store);

    let mut reopened = fixture.open_with_short_segments();
    assert_eq!(reopened.latest_checkpoint(), Ok(third));
    assert_eq!(reopened.recover(first), Err(Status::NotFound));
    reopened.recover(second).unwrap();
    assert_eq!(reopened.latest_checkpoint(), Ok(second));
}

fn fail_catalog_sync(store: &mut Store) {
    let persistence = store.core_mut().persistent.as_mut().unwrap();
    persistence.sync_catalog_dir = |_| Err(io::Error::other("catalog directory sync failed"));
}

#[test]
fn catalog_sync_failure_keeps_the_first_checkpoint_recoverable_after_compaction() {
    for concurrent in [false, true] {
        let fixture = Fixture::new();
        let mut store = fixture.open_with_short_segments();
        fail_catalog_sync(&mut store);
        let mut session = store.start_session();
        let guid = session.guid();
        for key in 1..=1024 {
            assert_eq!(session.upsert(&mut Put(key), key), Status::Ok);
        }
        let token = if concurrent {
            let (tx, rx) = std::sync::mpsc::channel();
            let token = store
                .checkpoint_async(
                    false,
                    Some(Arc::new(move |status, serial| {
                        tx.send((status, serial)).unwrap();
                    })),
                )
                .unwrap();
            assert!(session.complete_pending_wait(Some(Duration::from_secs(10))));
            drop(session);
            assert_eq!(store.wait_for_checkpoint(), Err(Status::IoError));
            assert_eq!(rx.try_iter().collect::<Vec<_>>(), [(Status::IoError, 1024)]);
            token
        } else {
            drop(session);
            assert_eq!(store.checkpoint(), Err(Status::IoError));
            store.latest_checkpoint().unwrap()
        };
        assert_eq!(store.checkpoint_phase(), F2CheckpointPhase::Rest);
        assert_eq!(store.latest_checkpoint(), Ok(token));
        for component in ["hot", "cold", "cold/cold-index"] {
            let root = fixture.config.root.join(component);
            for kind in ["index-checkpoints", "cpr-checkpoints"] {
                let dir = root.join(kind).join(token.to_string());
                assert!(dir.is_dir(), "{dir:?}");
            }
        }
        let cutoff = store.hot_compaction_limit();
        assert!(cutoff.page() > 0);
        assert_eq!(store.compact_hot(cutoff, 1).unwrap().begin_address, cutoff);
        assert!(fixture.config.root.join("hot/log.log0").is_file());
        drop(store);

        let mut blocked = fixture.open_with_short_segments();
        fail_catalog_sync(&mut blocked);
        assert_eq!(blocked.recover(token), Err(Status::IoError));
        assert!(blocked.try_start_session().is_none());
        drop(blocked);

        let mut reopened = fixture.open_with_short_segments();
        assert_eq!(reopened.latest_checkpoint(), Ok(token));
        assert_eq!(reopened.recover(token).unwrap(), [guid]);
        let (mut session, serial) = reopened.continue_session(guid).unwrap();
        assert_eq!(serial, 1024);
        assert_eq!(read_key(&mut session, 1, 1025), 1);
    }
}

#[test]
fn catalog_sync_failure_delays_retirement_until_a_durable_retry() {
    let fixture = Fixture::new();
    let mut store = fixture.open_with_short_segments();
    seed_hot_log(&store);
    let first = store.checkpoint().unwrap();
    let cutoff = store.hot_compaction_limit();
    assert!(cutoff.page() > 0);
    let compacted = store.compact_hot_with_checkpoint(cutoff, 2).unwrap();
    let second = compacted.checkpoint.unwrap().unwrap();
    let first_dir = fixture
        .config
        .root
        .join("hot/cpr-checkpoints")
        .join(first.to_string());
    let segment = fixture.config.root.join("hot/log.log0");
    let floors = store.inner.checkpoint_floor();
    fail_catalog_sync(&mut store);
    let visible = store.checkpoint_async(false, None).unwrap();
    assert_eq!(store.wait_for_checkpoint(), Err(Status::IoError));
    let persistence = store.inner.persistent.as_ref().unwrap();
    let catalog = persistence.read_catalog().unwrap().unwrap();
    assert_eq!(catalog.current.token, visible);
    assert_eq!(catalog.previous.unwrap().token, second);
    assert_eq!(store.inner.checkpoint_floor(), floors);
    assert!(first_dir.is_dir());
    assert!(segment.is_file());

    let persistence = store.core_mut().persistent.as_mut().unwrap();
    persistence.sync_catalog_dir = segment_cache::sync_dir;
    let retry = store.checkpoint().unwrap();
    assert!(!first_dir.exists());
    assert!(!segment.exists());
    drop(store);
    let mut reopened = fixture.open_with_short_segments();
    assert_eq!(reopened.latest_checkpoint(), Ok(retry));
    reopened.recover(visible).unwrap();
    assert_eq!(read_key(&mut reopened.start_session(), 1, 1), 1);
}

#[test]
fn component_checkpoint_failures_leave_the_catalog_visible() {
    let fixture = Fixture::new();
    let mut store = fixture.open();
    let previous = store.checkpoint().unwrap();
    for relative in [
        "hot/index-checkpoints",
        "cold/cold-index/index-checkpoints",
        "cold/index-checkpoints",
    ] {
        let target = fixture.config.root.join(relative);
        let saved = target.with_extension("saved");
        fs::rename(&target, &saved).unwrap();
        fs::write(&target, []).unwrap();
        assert_eq!(store.checkpoint(), Err(Status::IoError));
        fs::remove_file(&target).unwrap();
        fs::rename(saved, target).unwrap();
        assert_eq!(store.latest_checkpoint(), Ok(previous));
    }
    drop(store);
    fixture.open().recover(previous).unwrap();
}

#[test]
fn shared_checkpoint_discovery_ranks_uncatalogued_tokens_before_adoption() {
    let fixture = Fixture::new();
    let mut writer = fixture.open();
    let path = writer.inner.persistent.as_ref().unwrap().catalog();
    let first = writer.checkpoint().unwrap();
    let catalog = || Catalog::read(&path).unwrap().unwrap();
    let earlier = catalog();
    let guid = {
        let mut session = writer.start_session();
        assert_eq!(session.upsert(&mut Put(42), 71), Status::Ok);
        session.guid()
    };
    let latest = writer.checkpoint().unwrap();
    drop(writer);
    let mut newer = catalog();
    assert_eq!(newer.previous.take().unwrap().token, first);
    newer.write(&path).unwrap();
    assert_eq!(fixture.open().latest_checkpoint(), Ok(latest));

    earlier.write(&path).unwrap();
    let mut reopened = fixture.open();
    assert_eq!(reopened.latest_checkpoint(), Ok(latest));
    assert_eq!(catalog().current.token, first);
    assert_eq!(reopened.recover(latest).unwrap(), [guid]);
    assert_eq!(catalog().current.token, latest);
    let (mut session, serial) = reopened.continue_session(guid).unwrap();
    assert_eq!(serial, 71);
    assert_eq!(read_key(&mut session, 42, 72), 42);
}

#[test]
fn incomplete_catalog_fields_block_discovery_and_recovery_until_repaired() {
    let fixture = Fixture::new();
    let mut writer = fixture.open();
    let path = writer.inner.persistent.as_ref().unwrap().catalog();
    let first = writer.checkpoint().unwrap();
    let guid = {
        let mut session = writer.start_session();
        assert_eq!(session.upsert(&mut Put(5), 73), Status::Ok);
        session.guid()
    };
    let latest = writer.checkpoint().unwrap();
    drop(writer);
    let original = fs::read(&path).unwrap();
    let catalog = Catalog::decode_bytes(&original).unwrap();
    assert_eq!(catalog.previous.as_ref().unwrap().token, first);
    let mut store = fixture.open();
    let mut reject = |encoded: Encoder, expected: &[&str]| {
        let bytes = encoded.into_checked_bytes();
        fs::write(&path, &bytes).unwrap();
        let report = crate::inspect_path(&fixture.config.root).unwrap();
        assert!(!report.valid);
        let error = report.artifacts[0].error.as_deref().unwrap();
        assert!(
            expected.iter().any(|&message| error.contains(message)),
            "{error}"
        );
        assert_eq!(store.latest_checkpoint(), Err(Status::Corruption));
        assert_eq!(store.recover(latest), Err(Status::Corruption));
        assert!(store.try_start_session().is_none());
    };
    let words = original[8..original.len() - 8].as_chunks::<8>().0;
    for len in 0..words.len() {
        let prefix = words[..len].iter().fold(Encoder::new(MAGIC), |output, w| {
            output.u64(u64::from_le_bytes(*w))
        });
        reject(prefix, &["truncated checkpoint", "session count"]);
    }
    for count in [0, 3] {
        reject(
            Encoder::new(MAGIC).u64(FORMAT).u64(count),
            &["generation count"],
        );
    }
    let current = &catalog.current;
    let start = || Encoder::new(MAGIC).u64(FORMAT).u64(1);
    reject(current.encode(start()).u64(1), &["trailing bytes"]);
    let out = current.hot.encode(start().u128(latest.0));
    let out = current.cold.encode(out);
    let out = current.index.encode(out).u64(2);
    reject(
        out.u128(guid.0).u64(73).u128(guid.0).u64(74),
        &["duplicate session GUID"],
    );
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    assert_eq!(
        Catalog::read_optional(&path).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(store.latest_checkpoint(), Err(Status::Corruption));
    assert_eq!(store.recover(latest), Err(Status::Corruption));
    fs::remove_dir(&path).unwrap();
    fs::write(&path, original).unwrap();
    assert_eq!(store.latest_checkpoint(), Ok(latest));
    assert_eq!(store.recover(latest).unwrap(), [guid]);
    let (mut session, serial) = store.continue_session(guid).unwrap();
    assert_eq!(serial, 73);
    assert_eq!(read_key(&mut session, 5, 74), 5);
}

#[test]
fn retained_generations_validate_each_layer_before_resuming_sessions() {
    let fixture = Fixture::new();
    let mut store = fixture.open();
    let previous = store.checkpoint().unwrap();
    let latest = store.checkpoint().unwrap();
    let hot = store.inner.hot.checkpoint_dirs().unwrap().clone();
    let cold = store
        .inner
        .cold
        .data_store()
        .checkpoint_dirs()
        .unwrap()
        .clone();
    let index = store.inner.cold.cold_index().checkpoint_dirs().clone();
    drop(store);
    let mut restored = fixture.open();
    for (token, other) in [(previous, latest), (latest, previous)] {
        for dirs in [&hot, &cold, &index] {
            let path = dirs.log(token).join("info.dat");
            let original = fs::read(&path).unwrap();
            fs::write(&path, &original[..8]).unwrap();
            assert!(!crate::inspect_path(&fixture.config.root).unwrap().valid);
            assert_eq!(restored.recover(token), Err(Status::Corruption));
            assert!(restored.try_start_session().is_none());
            fs::write(&path, original).unwrap();
        }
        let pair = cold.index(token).join("cold-index-token");
        write_cold_index_token(&pair, other).unwrap();
        assert_eq!(restored.recover(token), Err(Status::Corruption));
        write_cold_index_token(&pair, token).unwrap();
    }
    assert!(crate::inspect_path(&fixture.config.root).unwrap().valid);
    assert_eq!(restored.latest_checkpoint(), Ok(latest));
    assert!(restored.recover(previous).unwrap().is_empty());
    assert_eq!(restored.latest_checkpoint(), Ok(previous));
}

#[test]
fn mixed_cold_index_token_rejects_the_generation() {
    let fixture = Fixture::new();
    let mut store = fixture.open();
    let previous = store.checkpoint().unwrap();
    let latest = store.checkpoint().unwrap();
    let catalog = Catalog::read(&store.inner.persistent.as_ref().unwrap().catalog())
        .unwrap()
        .unwrap();
    let cold_dir = store.inner.cold.data_store().checkpoint_dirs().unwrap();
    let path = cold_dir
        .index(catalog.current.cold.token)
        .join("cold-index-token");
    write_cold_index_token(&path, catalog.current.index.token).unwrap();
    for target in [&path, &cold_dir.root, &fixture.config.root] {
        assert!(crate::inspect_path(target).unwrap().valid);
    }
    write_cold_index_token(&path, catalog.previous.unwrap().index.token).unwrap();
    let report = crate::inspect_path(&fixture.config.root).unwrap();
    assert!(!report.valid);
    assert!(report.artifacts.iter().any(|a| {
        a.error
            .as_deref()
            .is_some_and(|e| e.contains("!= catalog index token"))
    }));
    drop(store);

    let mut reopened = fixture.open();
    assert_eq!(reopened.recover(latest), Err(Status::Corruption));
    assert!(reopened.try_start_session().is_none());
    reopened.recover(previous).unwrap();
}

#[test]
fn component_load_failure_poisons_the_recovery_instance() {
    let fixture = Fixture::new();
    let mut store = fixture.open();
    let latest = store.checkpoint().unwrap();
    let catalog = Catalog::read(&store.inner.persistent.as_ref().unwrap().catalog())
        .unwrap()
        .unwrap();
    let path = store
        .inner
        .cold
        .cold_index()
        .checkpoint_dirs()
        .index(catalog.current.index.token)
        .join("ht.dat");
    let original = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();
    drop(store);

    let mut reopened = fixture.open();
    assert!(reopened.recover(latest).is_err());
    assert!(reopened.try_start_session().is_none());
    fs::write(path, original).unwrap();
    assert_eq!(reopened.recover(latest), Err(Status::Aborted));
    fixture.open().recover(latest).unwrap();
}

#[test]
fn rejects_overlapping_layer_directories() {
    let fixture = Fixture::new();
    for path in [
        "cold/cold-index",
        "f2-checkpoints",
        "f2-checkpoints.tmp/hot",
        "../hot",
    ] {
        let mut config = fixture.config.clone();
        config.hot_dir = path.into();
        assert!(
            matches!(Store::open(config), Err(error) if error.kind() == io::ErrorKind::InvalidInput)
        );
    }
    let mut config = fixture.catalog_less_config();
    config.hot_dir = config.cold_dir.join("hot");
    assert!(
        matches!(Store::open(config.clone()), Err(error) if error.kind() == io::ErrorKind::InvalidInput)
    );
    config.cold_dir.clear();
    assert!(
        matches!(Store::open(config), Err(error) if error.kind() == io::ErrorKind::InvalidInput)
    );
}

#[test]
fn standalone_cold_directory_with_memory_hot_accepts_sessions_without_a_catalog() {
    let fixture = Fixture::new();
    let mut config = fixture.catalog_less_config();
    config.hot_dir.clear();
    config.max_sessions = 0;
    let mut store = Store::open(config).unwrap();
    assert_eq!(store.checkpoint(), Err(Status::InvalidArgument));
    assert_eq!(store.latest_checkpoint(), Err(Status::InvalidArgument));
    let store = Arc::new(store);
    assert!(store.spawn_configured_compaction().is_none());
    let mut session = store.start_session();
    assert_eq!(session.upsert(&mut Put(7), 1), Status::Ok);
    assert_eq!(read_key(&mut session, 7, 2), 7);
}

#[test]
fn changed_page_geometry_rejects_checkpoint_before_loading() {
    let fixture = Fixture::new();
    let latest = fixture.open().checkpoint().unwrap();
    let mut config = fixture.config.clone();
    config.cold_index_log.page_bits += 1;
    let mut reopened = Store::open(config).unwrap();
    assert_eq!(reopened.recover(latest), Err(Status::Corruption));
    assert!(reopened.try_start_session().is_none());
}

#[derive(Clone)]
struct Get {
    key: u64,
    value: u64,
    done: Rc<Cell<Option<(Status, u64)>>>,
}

impl Get {
    fn new(key: u64) -> Self {
        Self {
            key,
            value: 0,
            done: Rc::new(Cell::new(None)),
        }
    }
}

// SAFETY: The context owns a complete fixed-size key.
unsafe impl KeyContext<u64> for Get {
    fn key(&self) -> &u64 {
        &self.key
    }
}

impl ReadContext<u64, u64> for Get {
    fn get(&mut self, value: &u64) {
        self.value = *value;
    }

    fn on_complete(&mut self, status: Status) {
        self.done.set(Some((status, self.value)));
    }
}

fn read_key(session: &mut F2Session<'_, u64, u64>, key: u64, serial: u64) -> u64 {
    let mut req = Get::new(key);
    let status = session.read(&mut req, serial);
    if status == Status::Pending {
        assert!(session.complete_pending(true));
        let (done_status, value) = req.done.take().expect("completed read");
        assert_eq!(done_status, Status::Ok);
        value
    } else {
        assert_eq!(status, Status::Ok);
        req.value
    }
}

#[test]
fn uncheckpointed_compaction_deletes_hot_cold_data_and_cold_index_segments() {
    let fixture = Fixture::new();
    let store = fixture.open_with_short_segments();
    {
        let mut session = store.try_start_session().unwrap();
        for key in 0..2048u64 {
            assert_eq!(session.upsert(&mut Put(key), key + 1), Status::Ok);
        }
    }
    let hot_seg0 = fixture.config.root.join("hot/log.log0");
    assert!(hot_seg0.is_file());
    let hot_cut = store.hot_compaction_limit();
    assert!(hot_cut.page() > 0);
    assert_eq!(
        store.compact_hot(hot_cut, 2).unwrap().begin_address,
        hot_cut
    );
    assert!(
        !hot_seg0.exists(),
        "uncheckpointed hot log.0 must be deleted"
    );

    // Push more keys into cold to spill both cold/data and cold/index past segment 0.
    for round in 1..=3u64 {
        let base = round * 2048;
        {
            let mut session = store.try_start_session().unwrap();
            for key in base..base + 2048 {
                assert_eq!(session.upsert(&mut Put(key), key + 1), Status::Ok);
            }
        }
        let cut = store.hot_compaction_limit();
        if cut > store.inner.hot.begin_address() {
            let _ = store.compact_hot(cut, 2).unwrap();
        }
    }
    let cold_cut = store.cold_compaction_limit();
    assert!(cold_cut.page() > 0);
    assert_eq!(
        store.compact_cold(cold_cut, 2).unwrap().begin_address,
        cold_cut
    );
    assert!(
        !fixture.config.root.join("cold/log.log0").exists(),
        "uncheckpointed cold/data log.0 must be deleted"
    );
    assert!(
        !fixture
            .config
            .root
            .join("cold/cold-index/log.log0")
            .exists(),
        "uncheckpointed cold/cold-index log.log0 must be deleted"
    );

    let mut session = store.try_start_session().unwrap();
    for key in [0u64, 1, 500, 2048, 4096, 6143] {
        assert_eq!(read_key(&mut session, key, key + 1), key);
    }
}

#[test]
fn deferred_truncation_preserves_segments_for_pending_reads_and_reclaims_on_drain_and_drop() {
    let fixture = Fixture::new();
    let store = fixture.open_with_short_segments();
    {
        let mut session = store.try_start_session().unwrap();
        for key in 0..2048u64 {
            assert_eq!(session.upsert(&mut Put(key), key + 1), Status::Ok);
        }
    }
    let hot_seg0 = fixture.config.root.join("hot/log.log0");
    assert!(hot_seg0.is_file());

    // Part A: Pending read on hot/log/log.0 defers truncation until complete_pending drains.
    let mut reader = store.try_start_session().unwrap();
    let mut pending1 = Get::new(0);
    assert_eq!(reader.read(&mut pending1, 1), Status::Pending);
    let hot_cut = store.hot_compaction_limit();
    assert!(hot_cut.page() > 0);
    assert_eq!(
        store.compact_hot(hot_cut, 2).unwrap().begin_address,
        hot_cut
    );
    assert!(
        hot_seg0.is_file(),
        "hot log.0 must stay alive while pending read holds pin"
    );

    // Part B: Pipelined second read on the same session while still pinned.
    let mut pending2 = Get::new(1);
    let status2 = reader.read(&mut pending2, 2);
    assert!(reader.complete_pending(true));
    assert_eq!(pending1.done.take(), Some((Status::Ok, 0)));
    if status2 == Status::Pending {
        assert_eq!(pending2.done.take(), Some((Status::Ok, 1)));
    } else {
        assert_eq!(status2, Status::Ok);
        assert_eq!(pending2.value, 1);
    }
    assert!(
        !hot_seg0.exists(),
        "hot log.0 must be deleted immediately after pinning session drains"
    );
    drop(reader);

    // Part C: Drop-triggered deferred truncation on cold/data/log/log.0.
    for round in 1..=2u64 {
        let base = round * 2048;
        {
            let mut session = store.try_start_session().unwrap();
            for key in base..base + 2048 {
                assert_eq!(session.upsert(&mut Put(key), key + 1), Status::Ok);
            }
        }
        let cut = store.hot_compaction_limit();
        if cut > store.inner.hot.begin_address() {
            let _ = store.compact_hot(cut, 2).unwrap();
        }
    }
    let cold_seg0 = fixture.config.root.join("cold/log.log0");
    assert!(cold_seg0.is_file());
    {
        let mut drop_reader = store.try_start_session().unwrap();
        let mut pending = Get::new(0);
        assert_eq!(drop_reader.read(&mut pending, 1), Status::Pending);
        let cold_cut = store.cold_compaction_limit();
        assert!(cold_cut.page() > 0);
        assert_eq!(
            store.compact_cold(cold_cut, 2).unwrap().begin_address,
            cold_cut
        );
        assert!(
            cold_seg0.is_file(),
            "cold/data log.0 must stay alive until pinning session drops"
        );
    }
    assert!(
        !cold_seg0.exists(),
        "cold/data log.0 must be deleted when pinning session drops"
    );
}

#[test]
fn retired_and_abandoned_checkpoint_directories_are_removed() {
    let fixture = Fixture::new();
    let mut store = fixture.open();

    let first = store.checkpoint().unwrap();
    let cat1 = Catalog::read(&store.inner.persistent.as_ref().unwrap().catalog())
        .unwrap()
        .unwrap();
    let g1 = cat1.current;

    let second = store.checkpoint().unwrap();
    let cat2 = Catalog::read(&store.inner.persistent.as_ref().unwrap().catalog())
        .unwrap()
        .unwrap();
    let g2 = cat2.current;

    // Plant orphan directories simulating a prior crashed checkpoint.
    let orphan = Guid::new();
    let component_dirs = [
        fixture.config.root.join("hot"),
        fixture.config.root.join("cold"),
        fixture.config.root.join("cold/cold-index"),
    ];
    for root in &component_dirs {
        for kind in ["index-checkpoints", "cpr-checkpoints"] {
            fs::create_dir_all(root.join(kind).join(orphan.to_string())).unwrap();
        }
    }

    // G1 and G2 must both exist after G2.
    for (root, token) in component_dirs
        .iter()
        .zip([g1.hot.token, g1.cold.token, g1.index.token])
    {
        for kind in ["index-checkpoints", "cpr-checkpoints"] {
            assert!(root.join(kind).join(token.to_string()).is_dir());
        }
    }

    let third = store.checkpoint().unwrap();
    let cat3 = Catalog::read(&store.inner.persistent.as_ref().unwrap().catalog())
        .unwrap()
        .unwrap();
    let g3 = cat3.current;

    // After G3, G1 and orphan dirs must be removed; G2 and G3 must remain.
    for (root, (t1, t2, t3)) in component_dirs.iter().zip([
        (g1.hot.token, g2.hot.token, g3.hot.token),
        (g1.cold.token, g2.cold.token, g3.cold.token),
        (g1.index.token, g2.index.token, g3.index.token),
    ]) {
        for kind in ["index-checkpoints", "cpr-checkpoints"] {
            assert!(!root.join(kind).join(t1.to_string()).exists());
            assert!(!root.join(kind).join(orphan.to_string()).exists());
            assert!(root.join(kind).join(t2.to_string()).is_dir());
            assert!(root.join(kind).join(t3.to_string()).is_dir());
        }
    }
    drop(store);

    // Recovering current generation G3 (older == false) must preserve both G2
    // and G3 while cleaning any newly planted orphan directories.
    let orphan_after_g3 = Guid::new();
    for root in &component_dirs {
        for kind in ["index-checkpoints", "cpr-checkpoints"] {
            fs::create_dir_all(root.join(kind).join(orphan_after_g3.to_string())).unwrap();
        }
    }
    {
        let mut reopened_current = fixture.open();
        reopened_current.recover(third).unwrap();
        for (root, (t2, t3)) in component_dirs.iter().zip([
            (g2.hot.token, g3.hot.token),
            (g2.cold.token, g3.cold.token),
            (g2.index.token, g3.index.token),
        ]) {
            for kind in ["index-checkpoints", "cpr-checkpoints"] {
                assert!(
                    !root.join(kind).join(orphan_after_g3.to_string()).exists(),
                    "orphan dir must be removed on recover(current)"
                );
                assert!(root.join(kind).join(t2.to_string()).is_dir());
                assert!(root.join(kind).join(t3.to_string()).is_dir());
            }
        }
    }

    // Recovering older generation G2 must remove abandoned G3 directories.
    let mut reopened = fixture.open();
    assert_eq!(reopened.recover(first), Err(Status::NotFound));
    reopened.recover(second).unwrap();
    for (root, (t2, t3)) in component_dirs.iter().zip([
        (g2.hot.token, g3.hot.token),
        (g2.cold.token, g3.cold.token),
        (g2.index.token, g3.index.token),
    ]) {
        for kind in ["index-checkpoints", "cpr-checkpoints"] {
            assert!(root.join(kind).join(t2.to_string()).is_dir());
            assert!(
                !root.join(kind).join(t3.to_string()).exists(),
                "abandoned current checkpoint dir must be removed on recover(older)"
            );
        }
    }
}

#[test]
fn failed_layer_admission_releases_the_f2_pin_and_preceding_session_slots() {
    let mut fixture = Fixture::new();
    fixture.config.max_sessions = 1;
    let store = fixture.open();
    let guid = Guid::new();
    let blocked = || {
        assert_eq!(
            store
                .try_start_session_with_guid_timeout(guid, Duration::ZERO)
                .err(),
            Some(Status::OutOfMemory)
        );
        assert!(store.try_start_session().is_none());
    };
    let hot = store.hot_store().start_session();
    blocked();
    assert_eq!(store.cold_store().num_active_sessions(), 0);
    drop(hot);
    let cold = store.cold_store().start_session();
    blocked();
    assert_eq!(store.hot_store().num_active_sessions(), 0);
    drop(cold);
    let data = store.inner.cold.data_store().start_session();
    blocked();
    assert_eq!(store.hot_store().num_active_sessions(), 0);
    drop(data);
    let session = store.try_start_session_with_guid(guid).unwrap();
    assert_eq!(
        store
            .try_start_session_with_guid_timeout(guid, Duration::MAX)
            .err(),
        Some(Status::Aborted)
    );
    assert_eq!(store.num_active_sessions(), 1);
    drop(session);
    assert_eq!(
        store.try_start_session_with_guid(guid).unwrap().guid(),
        guid
    );
}

#[test]
fn pin_slot_exhaustion_returns_none_and_recovers_after_drop() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let mut sessions = Vec::with_capacity(MAX_SLOTS);
    for _ in 0..MAX_SLOTS {
        sessions.push(
            store
                .try_start_session()
                .expect("session within MAX_SLOTS capacity"),
        );
    }
    assert!(
        store.try_start_session().is_none(),
        "129th session must return None without panicking"
    );
    sessions.pop();
    assert!(
        store.try_start_session().is_some(),
        "releasing one session must free a PinSlot"
    );
}

#[test]
fn session_history_bounds_intra_epoch_completed_sessions_by_recency() {
    let mut history = SessionHistory::default();
    let total = MAX_COMPLETED_SESSIONS + 50;
    let guids: Vec<Guid> = (0..total).map(|_| Guid::new()).collect();
    for (i, &guid) in guids.iter().enumerate() {
        history.record(guid, i as u64 + 1);
    }
    let snapshot = history.snapshot_completed();
    assert_eq!(snapshot.len(), MAX_COMPLETED_SESSIONS);
    for &evicted in &guids[..50] {
        assert!(!snapshot.contains_key(&evicted));
    }
    for (offset, &kept) in guids[50..].iter().enumerate() {
        assert_eq!(snapshot.get(&kept), Some(&((50 + offset) as u64 + 1)));
    }

    let seq_before_clear = history.next_seq;
    history.clear_completed();
    assert!(history.completed.is_empty());
    assert!(history.order.is_empty());
    assert_eq!(history.next_seq, seq_before_clear);
}

#[test]
fn session_history_merge_priority_zero_default_and_rollback() {
    // `0` falls back to DEFAULT_MAX_COMPLETED_SESSIONS.
    let default_h = SessionHistory::with_max_completed(0);
    assert_eq!(default_h.max_completed, DEFAULT_MAX_COMPLETED_SESSIONS);

    let mut h = SessionHistory::with_max_completed(3);
    let g_res1 = Guid::new();
    let g_res2 = Guid::new();
    let g_superseded = Guid::new();
    let g_comp1 = Guid::new();
    let g_comp2 = Guid::new();
    let g_active = Guid::new();
    h.resumable.insert(g_res1, 10);
    h.resumable.insert(g_res2, 20);
    h.resumable.insert(g_superseded, 30);
    h.record(g_comp1, 40);
    h.record(g_comp2, 50);

    let snap = h.snapshot_for_checkpoint();
    // Priority: participating (g_active, g_superseded) > newest completed (g_comp2) > older completed (g_comp1) > resumable (g_res1, g_res2).
    let merged = snap.merge([(g_active, 60), (g_superseded, 99)]);
    assert_eq!(merged.sessions.len(), 3);
    assert_eq!(merged.sessions.get(&g_active), Some(&60));
    assert_eq!(merged.sessions.get(&g_superseded), Some(&99));
    assert_eq!(merged.sessions.get(&g_comp2), Some(&50));
    // g_comp1, g_res1, g_res2 were evicted (3 total); g_superseded was superseded, NOT evicted.
    assert_eq!(merged.evicted, 3);

    // Before commit (simulating catalog.write failure): history stays completely untouched.
    assert_eq!(h.evicted_count(), 0);
    assert_eq!(h.resumable.len(), 3);
    assert_eq!(h.completed.len(), 2);

    // After commit: completed cleared, evicted & superseded resumable removed, eviction count updated.
    h.commit_checkpoint(snap.snapshot_seq, &merged, false);
    assert_eq!(h.evicted_count(), 3);
    assert!(h.resumable.is_empty());
    assert!(h.completed.is_empty());
}

#[derive(Clone)]
struct AddRmw {
    key: u64,
    delta: u64,
    done: Rc<Cell<Option<Status>>>,
    interrupt: bool,
}

impl AddRmw {
    fn new(key: u64, delta: u64) -> Self {
        Self {
            key,
            delta,
            done: Rc::new(Cell::new(None)),
            interrupt: false,
        }
    }
}

// SAFETY: The context owns a complete fixed-size key.
unsafe impl KeyContext<u64> for AddRmw {
    fn key(&self) -> &u64 {
        &self.key
    }
}

// SAFETY: Both initialization paths write the complete fixed-size value;
// in-place updates are declined so disk reads follow the copy path.
unsafe impl RmwContext<u64, u64> for AddRmw {
    fn rmw_initial(&mut self, slot: ValueSlot<'_, u64>) {
        assert!(!self.interrupt, "interrupted initial update");
        slot.write(self.delta);
    }

    fn rmw_copy(&mut self, old: &u64, slot: ValueSlot<'_, u64>) {
        assert!(!self.interrupt, "interrupted copy");
        slot.write(old + self.delta);
    }

    fn rmw_atomic(&mut self, _: &u64) -> bool {
        false
    }

    fn on_complete(&mut self, status: Status) {
        self.done.set(Some(status));
    }
}

#[test]
fn deferred_truncation_under_pending_rmw_and_read_cache() {
    // Part A: Deferred truncation under PendingRmw on evicted hot/log/log.0.
    let fixture = Fixture::new();
    let store = fixture.open_with_short_segments();
    {
        let mut session = store.try_start_session().unwrap();
        for key in 0..2048u64 {
            assert_eq!(session.upsert(&mut Put(key), key + 1), Status::Ok);
        }
    }
    let hot_seg0 = fixture.config.root.join("hot/log.log0");
    assert!(hot_seg0.is_file());
    {
        let mut session = store.try_start_session().unwrap();
        let mut rmw = AddRmw::new(0, 100);
        assert_eq!(session.rmw(&mut rmw, 1), Status::Pending);
        let hot_cut = store.hot_compaction_limit();
        assert!(hot_cut.page() > 0);
        assert_eq!(
            store.compact_hot(hot_cut, 2).unwrap().begin_address,
            hot_cut
        );
        assert!(
            hot_seg0.is_file(),
            "hot log.0 must stay alive while PendingRmw holds pin"
        );
        assert!(session.complete_pending(true));
        assert_eq!(rmw.done.take(), Some(Status::Ok));
        assert!(
            !hot_seg0.exists(),
            "hot log.0 must be deleted once PendingRmw drains"
        );
        assert_eq!(read_key(&mut session, 0, 2), 100);
    }
    drop(store);

    // Part B: Short-segment #8 + #9 interaction (hot_read_cache + pending cold read + compact_cold).
    let mut rc_fixture = Fixture::new();
    rc_fixture.config.hot_read_cache = Some(ReadCacheConfig {
        pre_allocate: false,
        log: rc_fixture.config.hot_log,
    });
    let rc_store = rc_fixture.open_with_short_segments();

    for round in 0..3u64 {
        let base = round * 2048;
        {
            let mut session = rc_store.try_start_session().unwrap();
            for key in base..base + 2048 {
                assert_eq!(session.upsert(&mut Put(key), key + 1), Status::Ok);
            }
        }
        let cut = rc_store.hot_compaction_limit();
        if cut > rc_store.inner.hot.begin_address() {
            let _ = rc_store.compact_hot(cut, 2).unwrap();
        }
    }
    let cold_seg0 = rc_fixture.config.root.join("cold/log.log0");
    assert!(cold_seg0.is_file());
    {
        let mut session = rc_store.try_start_session().unwrap();
        let mut pending = Get::new(0);
        assert_eq!(session.read(&mut pending, 1), Status::Pending);
        let cold_cut = rc_store.cold_compaction_limit();
        assert!(cold_cut.page() > 0);
        assert_eq!(
            rc_store.compact_cold(cold_cut, 2).unwrap().begin_address,
            cold_cut
        );
        assert!(
            cold_seg0.is_file(),
            "cold/data log.0 must stay alive while cached cold read is pending"
        );
        assert!(session.complete_pending(true));
        assert_eq!(pending.done.take(), Some((Status::Ok, 0)));
        assert!(
            !cold_seg0.exists(),
            "cold/data log.0 must be deleted once cached cold read drains"
        );
        // The completed cold read populated hot_read_cache, so the next read hits synchronously.
        let mut cached = Get::new(0);
        assert_eq!(session.read(&mut cached, 2), Status::Ok);
        assert_eq!(cached.value, 0);
    }
}

#[test]
fn f2_open_wires_pre_allocate_to_all_logs() {
    let log = LogConfig {
        page_bits: 12,
        memory_pages: 8,
        mutable_fraction: 0.5,
    };
    let lazy_root = std::env::temp_dir().join(format!("raster-f2-lazy-{}", Guid::new()));
    let lazy = F2Kv::<u64, u64>::open(F2Config {
        hot_index_buckets: 16,
        cold_index_buckets: 16,
        hot_log: log,
        cold_log: log,
        cold_index_log: log,
        hot_pre_allocate: false,
        cold_pre_allocate: false,
        cold_index_pre_allocate: false,
        hot_read_cache: Some(ReadCacheConfig {
            pre_allocate: false,
            log,
        }),
        ..F2Config::new(&lazy_root)
    })
    .unwrap();
    assert_eq!(lazy.inner.hot.log_allocated_frames(), 2);
    assert_eq!(lazy.inner.hot.read_cache_allocated_frames(), Some(2));
    assert_eq!(lazy.inner.cold.data_store().log_allocated_frames(), 2);
    assert_eq!(lazy.inner.cold.cold_index().log().allocated_frames(), 2);
    drop(lazy);
    let _ = fs::remove_dir_all(&lazy_root);

    let eager_root = std::env::temp_dir().join(format!("raster-f2-eager-{}", Guid::new()));
    let eager = F2Kv::<u64, u64>::open(F2Config {
        hot_index_buckets: 16,
        cold_index_buckets: 16,
        hot_log: log,
        cold_log: log,
        cold_index_log: log,
        hot_pre_allocate: true,
        cold_pre_allocate: true,
        cold_index_pre_allocate: true,
        hot_read_cache: Some(ReadCacheConfig {
            pre_allocate: true,
            log,
        }),
        ..F2Config::new(&eager_root)
    })
    .unwrap();
    assert_eq!(eager.inner.hot.log_allocated_frames(), 8);
    assert_eq!(eager.inner.hot.read_cache_allocated_frames(), Some(8));
    assert_eq!(eager.inner.cold.data_store().log_allocated_frames(), 8);
    assert_eq!(eager.inner.cold.cold_index().log().allocated_frames(), 8);
    drop(eager);
    let _ = fs::remove_dir_all(&eager_root);
}

#[test]
fn concurrent_f2_routed_rmw_and_checkpoint_across_4096_and_8191() {
    #[derive(Clone)]
    struct Counter {
        key: u64,
        delta: u64,
        out: Rc<Cell<Option<(Status, u64)>>>,
    }
    // SAFETY: fixed-size u64 key.
    unsafe impl KeyContext<u64> for Counter {
        fn key(&self) -> &u64 {
            &self.key
        }
    }
    impl ReadContext<u64, AtomicU64> for Counter {
        fn get(&mut self, value: &AtomicU64) {
            self.delta = value.load(Ordering::Relaxed);
        }
        fn on_complete(&mut self, status: Status) {
            self.out.set(Some((status, self.delta)));
        }
    }
    // SAFETY: fixed-size AtomicU64 value.
    unsafe impl UpsertContext<u64, AtomicU64> for Counter {
        fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
            slot.write(AtomicU64::new(self.delta));
        }
        fn put_atomic(&mut self, value: &AtomicU64) -> bool {
            value.store(self.delta, Ordering::Relaxed);
            true
        }
    }
    // SAFETY: fixed-size AtomicU64 value with atomic fetch_add.
    unsafe impl RmwContext<u64, AtomicU64> for Counter {
        fn rmw_initial(&mut self, slot: ValueSlot<'_, AtomicU64>) {
            slot.write(AtomicU64::new(self.delta));
        }
        fn rmw_copy(&mut self, old: &AtomicU64, slot: ValueSlot<'_, AtomicU64>) {
            slot.write(AtomicU64::new(old.load(Ordering::Relaxed) + self.delta));
        }
        fn rmw_atomic(&mut self, value: &AtomicU64) -> bool {
            value.fetch_add(self.delta, Ordering::Relaxed);
            true
        }
        fn on_complete(&mut self, status: Status) {
            self.out.set(Some((status, self.delta)));
        }
    }

    let log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };
    for base_version in [4096u32, 8191u32] {
        let root =
            std::env::temp_dir().join(format!("raster-f2-wrap-{base_version}-{}", Guid::new()));
        let cfg = || F2Config {
            hot_index_buckets: 64,
            cold_index_buckets: 64,
            hot_log: log,
            cold_log: log,
            cold_index_log: log,
            ..F2Config::new(&root)
        };
        let store = F2Kv::<u64, AtomicU64>::open(cfg()).unwrap();
        // Populate enough records to spill to cold store via compact_hot.
        {
            let mut s = store.start_session();
            for k in 1..=1200u64 {
                let mut op = Counter {
                    key: k,
                    delta: 10,
                    out: Rc::default(),
                };
                assert_eq!(s.upsert(&mut op, k), Status::Ok);
                if k % 64 == 0 {
                    s.refresh();
                }
            }
            s.complete_pending(true);
        }
        store.wait_for_flushes().unwrap();
        let limit = store.hot_compaction_limit();
        assert!(limit > Address::new(0, FIRST_VALID_OFFSET));
        let compacted = store.compact_hot(limit, 1).unwrap();
        assert_eq!(compacted.begin_address, limit);

        // Jump hot store version past 4096 / 8191 and run concurrent routed F2 RMWs
        // against cold-resident keys across two consecutive concurrent checkpoints.
        store
            .inner
            .hot
            .set_state_for_test(SystemState::rest(base_version));
        let mut token = Guid(0);
        for step in 0..2u32 {
            let mut s = store.start_session();
            token = store.checkpoint_async(false, None).unwrap();
            for k in 1..=32u64 {
                let mut op = Counter {
                    key: k,
                    delta: 1,
                    out: Rc::default(),
                };
                let st = s.rmw(&mut op, (step as u64) * 100 + k);
                assert!(matches!(st, Status::Ok | Status::Pending));
                s.complete_pending(false);
            }
            while store.checkpoint_phase() != F2CheckpointPhase::Rest {
                s.complete_pending(false);
                std::thread::yield_now();
            }
            s.complete_pending(true);
            assert_eq!(
                store.inner.hot.system_state().version,
                base_version.wrapping_add(step + 1)
            );
        }
        drop(store);

        let mut reopened = F2Kv::<u64, AtomicU64>::open(cfg()).unwrap();
        let _sessions = reopened.recover(token).unwrap();
        assert_eq!(
            reopened.inner.hot.system_state().version,
            base_version.wrapping_add(2)
        );
        let mut s = reopened.start_session();
        for k in 1..=32u64 {
            let mut op = Counter {
                key: k,
                delta: 0,
                out: Rc::default(),
            };
            let st = s.read(&mut op, k);
            let val = if st == Status::Pending {
                assert!(s.complete_pending(true));
                let (cst, v) = op.out.get().unwrap();
                assert_eq!(cst, Status::Ok);
                v
            } else {
                assert_eq!(st, Status::Ok);
                op.delta
            };
            assert!(
                (11..=12).contains(&val),
                "base={base_version} key={k} unexpected recovered value {val}"
            );
        }
        drop(s);
        drop(reopened);
        let _ = fs::remove_dir_all(&root);
    }
}

type DeferredReadCompletion = Box<dyn FnOnce() + Send>;
type DeferredReadHook = Box<dyn FnOnce(DeferredReadCompletion) + Send>;

struct InMemF2Device {
    data: Mutex<Vec<u8>>,
    on_read: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    defer_read: Mutex<Option<DeferredReadHook>>,
    fail_reads: std::sync::atomic::AtomicBool,
    fail_writes: std::sync::atomic::AtomicBool,
    fail_sync_on: AtomicU64,
    on_sync: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl InMemF2Device {
    fn new() -> Self {
        Self {
            data: Mutex::new(Vec::new()),
            on_read: Mutex::new(None),
            defer_read: Mutex::new(None),
            fail_reads: std::sync::atomic::AtomicBool::new(false),
            fail_writes: std::sync::atomic::AtomicBool::new(false),
            fail_sync_on: AtomicU64::new(0),
            on_sync: Mutex::new(None),
        }
    }
}

impl crate::device::Device for InMemF2Device {
    unsafe fn write_async(
        &self,
        offset: u64,
        data: *const u8,
        len: usize,
        done: crate::device::WriteCallback,
    ) {
        if self.fail_writes.load(Ordering::Acquire) {
            done(Err(io::Error::other("injected f2 write failure")));
            return;
        }
        // SAFETY: caller keeps `data..data + len` valid through callback.
        let src = unsafe { std::slice::from_raw_parts(data, len) };
        let mut buf = self.data.lock().unwrap();
        let end = offset as usize + len;
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[offset as usize..end].copy_from_slice(src);
        drop(buf);
        done(Ok(()));
    }

    fn read_async(&self, offset: u64, len: usize, done: crate::device::ReadCallback) {
        let on_read = self.on_read.lock().unwrap().take();
        if let Some(action) = on_read {
            action();
        }
        if self.fail_reads.load(Ordering::Acquire) {
            done(Err(io::Error::other("injected f2 read failure")));
            return;
        }
        let buf = self.data.lock().unwrap();
        let start = offset as usize;
        let end = start + len;
        let mut out = vec![0u8; len];
        if start < buf.len() {
            let copy_end = end.min(buf.len());
            out[..copy_end - start].copy_from_slice(&buf[start..copy_end]);
        }
        drop(buf);
        let defer_read = self.defer_read.lock().unwrap().take();
        if let Some(defer) = defer_read {
            defer(Box::new(move || done(Ok(out))));
        } else {
            done(Ok(out));
        }
    }

    fn sync(&self) -> io::Result<()> {
        let on_sync = self.on_sync.lock().unwrap().take();
        if let Some(action) = on_sync {
            action();
        }
        if self
            .fail_sync_on
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            == Ok(1)
        {
            Err(io::Error::other("injected f2 sync failure"))
        } else {
            Ok(())
        }
    }
}

#[test]
fn latest_checkpoint_ignores_complete_components_awaiting_publication() {
    let fixture = Fixture::new();
    let hot = Arc::new(InMemF2Device::new());
    let mut store = Store::open_with_devices(
        fixture.config.clone(),
        hot.clone(),
        Arc::new(InMemF2Device::new()),
        Arc::new(InMemF2Device::new()),
    )
    .unwrap();
    let previous = store.checkpoint().unwrap();
    let (entered, wait) = std::sync::mpsc::channel();
    let (release, resume) = std::sync::mpsc::channel();
    let device = Arc::downgrade(&hot);
    *hot.on_sync.lock().unwrap() = Some(Box::new(move || {
        *device.upgrade().unwrap().on_sync.lock().unwrap() = Some(Box::new(move || {
            entered.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(10)).unwrap();
        }));
    }));
    let next = store.checkpoint_async(false, None).unwrap();
    wait.recv_timeout(Duration::from_secs(10)).unwrap();
    let visible = store.latest_checkpoint();
    release.send(()).unwrap();
    store.wait_for_checkpoint().unwrap();
    assert_eq!(visible, Ok(previous));
    assert_eq!(store.latest_checkpoint(), Ok(next));
}

#[test]
fn panicking_device_never_leaves_an_unpublished_generation_after_wakeup() {
    let fixture = Fixture::new();
    let hot = Arc::new(InMemF2Device::new());
    let mut store = Store::open_with_devices(
        fixture.config.clone(),
        hot.clone(),
        Arc::new(InMemF2Device::new()),
        Arc::new(InMemF2Device::new()),
    )
    .unwrap();
    let previous = store.checkpoint().unwrap();
    for concurrent in [true, false] {
        let device = Arc::downgrade(&hot);
        *hot.on_sync.lock().unwrap() = Some(Box::new(move || {
            *device.upgrade().unwrap().on_sync.lock().unwrap() =
                Some(Box::new(|| panic!("device sync interrupted")));
        }));
        if concurrent {
            store.checkpoint_async(false, None).unwrap();
            assert_eq!(store.wait_for_checkpoint(), Err(Status::IoError));
        } else {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.checkpoint()))
                    .is_err()
            );
        }
        assert_eq!(store.checkpoint_phase(), F2CheckpointPhase::Rest);
        assert_eq!(store.latest_checkpoint(), Ok(previous));
        for component in ["hot", "cold", "cold/cold-index"] {
            for parent in ["index-checkpoints", "cpr-checkpoints"] {
                let dir = fixture.config.root.join(component).join(parent);
                assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "{dir:?}");
                assert!(dir.join(previous.to_string()).is_dir());
            }
        }
    }
    let next = store.checkpoint_async(false, None).unwrap();
    store.wait_for_checkpoint().unwrap();
    assert_eq!(store.latest_checkpoint(), Ok(next));
}

#[test]
fn damaged_component_before_publication_rolls_back_only_the_new_token() {
    #[derive(Debug, Clone, Copy)]
    enum Damage {
        Truncated,
        WrongBegin,
        InvalidPair,
        PreviousPair,
    }
    let fixture = Fixture::new();
    let hot = Arc::new(InMemF2Device::new());
    let index = Arc::new(InMemF2Device::new());
    let data = Arc::new(InMemF2Device::new());
    let open = || {
        Store::open_with_devices(
            fixture.config.clone(),
            hot.clone(),
            index.clone(),
            data.clone(),
        )
        .unwrap()
    };
    let mut store = open();
    seed_hot_log(&store);
    let limit = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(limit, 1).unwrap().begin_address, limit);
    let previous = store.checkpoint().unwrap();
    for (component, device) in [("hot", &hot), ("cold/cold-index", &index), ("cold", &data)] {
        let mut cases = vec![Damage::Truncated, Damage::WrongBegin];
        if component == "cold" {
            cases.extend([Damage::InvalidPair, Damage::PreviousPair]);
        }
        for damage in cases {
            for concurrent in [true, false] {
                let parent = fixture
                    .config
                    .root
                    .join(component)
                    .join("index-checkpoints");
                *device.on_sync.lock().unwrap() = Some(Box::new(move || {
                    let dir = fs::read_dir(parent)
                        .unwrap()
                        .map(|e| e.unwrap().path())
                        .find(|path| !path.ends_with(previous.to_string()))
                        .unwrap();
                    match damage {
                        Damage::Truncated => fs::write(dir.join("info.dat"), [0; 8]).unwrap(),
                        Damage::WrongBegin => {
                            let mut meta = IndexMetadata::read(&dir).unwrap();
                            let first = Address::new(0, FIRST_VALID_OFFSET);
                            assert!(meta.checkpoint_start_address > first);
                            meta.log_begin_address = if meta.log_begin_address == first {
                                meta.checkpoint_start_address
                            } else {
                                first
                            };
                            meta.write(&dir).unwrap();
                        }
                        Damage::InvalidPair => fs::write(dir.join("cold-index-token"), []).unwrap(),
                        Damage::PreviousPair => {
                            write_cold_index_token(&dir.join("cold-index-token"), previous).unwrap()
                        }
                    }
                }));
                let result = if concurrent {
                    store.checkpoint_async(false, None).unwrap();
                    store.wait_for_checkpoint()
                } else {
                    store.checkpoint().map(drop)
                };
                assert_eq!(
                    result,
                    Err(Status::Corruption),
                    "{component} {damage:?} {concurrent}"
                );
                assert_eq!(store.latest_checkpoint(), Ok(previous));
                for layer in ["hot", "cold", "cold/cold-index"] {
                    for kind in ["index-checkpoints", "cpr-checkpoints"] {
                        let parent = fixture.config.root.join(layer).join(kind);
                        assert!(parent.join(previous.to_string()).is_dir());
                        assert_eq!(
                            fs::read_dir(&parent).unwrap().count(),
                            1,
                            "{parent:?} {damage:?} {concurrent}"
                        );
                    }
                }
            }
        }
    }
    let next = store.checkpoint().unwrap();
    drop(store);
    let mut reopened = open();
    reopened.recover(next).unwrap();
    assert_eq!(read_key(&mut reopened.start_session(), 1, 1), 1);
}

#[test]
fn joint_checkpoint_sync_failures_preserve_the_published_generation() {
    let fixture = Fixture::new();
    let hot = Arc::new(InMemF2Device::new());
    let index = Arc::new(InMemF2Device::new());
    let data = Arc::new(InMemF2Device::new());
    let open = || {
        Store::open_with_devices(
            fixture.config.clone(),
            hot.clone(),
            index.clone(),
            data.clone(),
        )
        .unwrap()
    };
    let mut store = open();
    let previous = store.checkpoint().unwrap();
    {
        let mut session = store.start_session();
        assert_eq!(session.upsert(&mut Put(7), 1), Status::Ok);
    }
    for device in [&hot, &index, &data] {
        for sync in [1, 2] {
            device.fail_sync_on.store(sync, Ordering::Release);
            assert_eq!(store.checkpoint(), Err(Status::IoError));
            assert_eq!(store.latest_checkpoint(), Ok(previous));
            device.fail_sync_on.store(sync, Ordering::Release);
            let failed = store.checkpoint_async(false, None).unwrap();
            assert_eq!(store.wait_for_checkpoint(), Err(Status::IoError));
            assert_eq!(store.latest_checkpoint(), Ok(previous));
            for component in ["hot", "cold", "cold/cold-index"] {
                for parent in ["index-checkpoints", "cpr-checkpoints"] {
                    let dir = fixture.config.root.join(component).join(parent);
                    assert!(!dir.join(failed.to_string()).exists());
                    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "{dir:?}");
                }
            }
        }
    }
    let current = store.checkpoint().unwrap();
    drop(store);
    let mut reopened = open();
    reopened.recover(current).unwrap();
    assert_eq!(read_key(&mut reopened.start_session(), 7, 1), 7);
}

fn seed_hot_log(store: &Store) {
    let mut session = store.start_session();
    for key in 1..=2048 {
        assert_eq!(session.upsert(&mut Put(key), key), Status::Ok);
    }
}

#[test]
fn read_and_routed_rmw_report_each_tier_failure_without_promoting_a_value() {
    let fixture = Fixture::new();
    let mut cfg = fixture.config.clone();
    cfg.root.clear();
    cfg.cold_index_buckets = 2048;
    cfg.max_sessions = 1;
    let hot = Arc::new(InMemF2Device::new());
    let index = Arc::new(InMemF2Device::new());
    let data = Arc::new(InMemF2Device::new());
    let store = Store::open_with_devices(cfg, hot.clone(), index.clone(), data.clone()).unwrap();
    seed_hot_log(&store);
    let verify_failure = |layer: &str, device: &InMemF2Device| {
        let before = store.hot_log_size();
        let mut session = store.start_session();
        let guid = session.guid();
        device.fail_reads.store(true, Ordering::Release);
        let mut read = Get::new(1);
        assert_eq!(session.read(&mut read, 1), Status::Pending, "{layer}");
        let (mut session, reason) = session.pause().unwrap_err();
        assert_eq!(reason, Status::Pending);
        let mut rmw = AddRmw::new(1, 10);
        assert_eq!(session.rmw(&mut rmw, 2), Status::Pending, "{layer}");
        assert_eq!(read.done.get(), None);
        assert_eq!(rmw.done.get(), None);
        assert!(session.complete_pending(true));
        assert_eq!(read.done.take(), Some((Status::IoError, 0)), "{layer}");
        assert_eq!(rmw.done.take(), Some(Status::IoError), "{layer}");
        assert_eq!(store.hot_log_size(), before);
        assert_eq!(store.pending_ios(), 0);
        device.fail_reads.store(false, Ordering::Release);

        let paused = session.pause().ok().unwrap();
        let blocker = store.start_session();
        let (paused, reason) = paused.resume().err().unwrap();
        assert_eq!(reason, Status::OutOfMemory);
        drop(blocker);
        let mut session = paused.resume().unwrap();
        assert_eq!((session.guid(), session.serial()), (guid, 2));
        assert_eq!(read_key(&mut session, 1, 3), 1);
        assert_eq!((read.done.get(), rmw.done.get()), (None, None));
    };
    verify_failure("hot", &hot);
    let until = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
    assert!(store.cold_compaction_limit().page() > 0);
    verify_failure("index", &index);
    verify_failure("data", &data);

    let mut session = store.start_session();
    let mut retry = AddRmw::new(1, 10);
    assert_eq!(session.rmw(&mut retry, 1), Status::Pending);
    assert!(session.complete_pending(true));
    assert_eq!(retry.done.take(), Some(Status::Ok));
    assert_eq!(read_key(&mut session, 1, 2), 11);
}

#[test]
fn interrupted_promotion_during_prepare_releases_the_old_lock() {
    use crate::store::state::Phase;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let mut fixture = Fixture::new();
    fixture.config.cold_index_log.memory_pages = 256;
    let store = fixture.open();
    seed_hot_log(&store);
    let until = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
    let mut old = store.start_session();
    let mut next = store.start_session();
    let deadline = Instant::now() + Duration::from_secs(10);
    store.inner.hot.checkpoint(None, None).unwrap();
    next.refresh();
    while store.inner.hot.system_state().phase != Phase::Prepare {
        old.refresh();
        assert!(Instant::now() < deadline);
    }
    old.refresh();
    assert_eq!(old.hot().phase(), Phase::Prepare);
    for (key, serial) in [(10_000, 1), (1, 2)] {
        let mut op = AddRmw::new(key, 1);
        op.interrupt = true;
        let result = catch_unwind(AssertUnwindSafe(|| {
            if old.rmw(&mut op, serial) == Status::Pending {
                while old.hot().pending_count() != 0 {
                    old.complete_pending(false);
                    assert!(Instant::now() < deadline);
                }
            }
        }));
        let reason = result.unwrap_err();
        assert_eq!(
            reason.downcast_ref::<&str>().copied(),
            Some(if key == 1 {
                "interrupted copy"
            } else {
                "interrupted initial update"
            })
        );
        assert_eq!(old.hot().pending_count(), 0);
        assert!(op.done.get().is_none());
        old.with_hot(|hot| assert!(!hot.store().locks().unwrap().old_locked(key.hash())));
    }
    let mut retry = AddRmw::new(1, 9);
    assert_eq!(old.rmw(&mut retry, 3), Status::Pending);
    while store.inner.hot.system_state().phase == Phase::Prepare {
        next.refresh();
        assert!(Instant::now() < deadline);
    }
    next.refresh();
    let mut update = AddRmw::new(1, 100);
    assert_eq!(next.rmw(&mut update, 1), Status::Pending);
    assert!(!next.complete_pending(false));
    while !old.complete_pending(false) | !next.complete_pending(false) {
        assert!(Instant::now() < deadline);
    }
    assert_eq!(retry.done.take(), Some(Status::Ok));
    assert_eq!(update.done.take(), Some(Status::Ok));
    assert_eq!(read_key(&mut next, 1, 2), 110);
}

#[test]
fn cold_checkpoint_reports_blocking_sessions_in_each_log_without_the_driver() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let mut index = store.inner.cold.cold_index().try_start_session().unwrap();
    let mut data = store.inner.cold.data_store().start_session();
    let token = store.checkpoint_async(false, None).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    for guid in [index.guid(), data.guid()] {
        while !store.checkpoint_pending_sessions().contains(&guid) {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(
            store.checkpoint_phase(),
            F2CheckpointPhase::ColdStoreCheckpoint
        );
        assert_eq!(store.checkpoint_pending_sessions(), vec![guid]);
        if guid == index.guid() {
            assert!(index.complete_pending(true));
        } else {
            assert!(data.complete_pending(true));
        }
    }
    drop(index);
    drop(data);
    assert_eq!(store.wait_for_checkpoint(), Ok(()));
    assert!(store.checkpoint_pending_sessions().is_empty());
    assert_eq!(store.latest_checkpoint(), Ok(token));
}

#[test]
fn compaction_wakes_an_unbounded_lazy_checkpoint_and_preserves_both_layers() {
    use super::super::F2CompactionOptions;
    let fixture = Fixture::new();
    let store = fixture.open();
    seed_hot_log(&store);
    let until = store.hot_compaction_limit();
    let token = store
        .checkpoint_async_with_wait(Duration::MAX, None)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while store.checkpoint_phase() != F2CheckpointPhase::ColdStoreCheckpoint {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let result = store
        .compact_hot_with_options(until, F2CompactionOptions::default())
        .unwrap();
    assert_eq!(result.begin_address, until);
    while store.checkpoint_phase() != F2CheckpointPhase::Rest {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert_eq!(store.wait_for_checkpoint(), Ok(()));
    drop(store);
    let mut reopened = fixture.open();
    reopened.recover(token).unwrap();
    let mut session = reopened.start_session();
    assert_eq!(read_key(&mut session, 1, 1), 1);
    assert_eq!(read_key(&mut session, 2048, 2), 2048);
}

#[test]
fn cold_promotion_retries_after_an_old_writer_changes_or_holds_the_hot_head() {
    use crate::store::state::Phase;
    for replace in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.hot_index_buckets = 16;
        fixture.config.cold_index_log.memory_pages = 256;
        let store = fixture.open();
        seed_hot_log(&store);
        let until = store.hot_compaction_limit();
        assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
        let mut next = store.start_session();
        let mut old = store.start_session();
        let key = 1u64;
        next.with_hot(|hot| assert_eq!(hot.try_lock_old_for_routed(key.hash()), Ok(false)));
        store.inner.hot.checkpoint_hybrid_log(None).unwrap();
        old.refresh();
        next.refresh();
        next.refresh();
        assert_eq!(old.hot().phase(), Phase::Prepare);
        assert_eq!(next.hot().phase(), Phase::InProgress);

        let published = 3000u64;
        old.with_hot(|hot| {
            let locks = hot.store().locks().unwrap();
            assert!(locks.try_lock_new(published.hash()));
            assert_eq!(hot.try_lock_old_for_routed(published.hash()), Err(()));
            locks.unlock_new(published.hash());
        });
        assert_eq!(next.upsert(&mut Put(published), 1), Status::Ok);
        old.with_hot(|hot| {
            assert_eq!(hot.try_lock_old_for_routed(published.hash()), Err(()));
            assert!(!hot.store().locks().unwrap().old_locked(published.hash()));
        });
        let mut promote = AddRmw::new(key, 10);
        assert_eq!(next.rmw(&mut promote, 2), Status::Pending);
        assert!(next.cold().has_pending());
        let writer_key = if replace {
            assert_eq!(old.upsert(&mut Put(key), 1), Status::Ok);
            (2u64..512)
                .find(|k| k.hash() & 15 == key.hash() & 15)
                .unwrap()
        } else {
            key
        };
        let mut writer = AddRmw::new(writer_key, 100);
        assert_eq!(old.rmw(&mut writer, 2), Status::Pending);
        old.with_hot(|hot| assert!(hot.store().locks().unwrap().old_locked(key.hash())));
        let deadline = Instant::now() + Duration::from_secs(10);
        while next.cold().has_pending() {
            assert!(!next.complete_pending(false));
            assert!(Instant::now() < deadline);
        }
        assert!(next.hot().has_retry());
        assert_eq!(promote.done.get(), None);
        assert!(!next.complete_pending(false));
        assert_eq!(promote.done.get(), None);
        while !old.complete_pending(false) | !next.complete_pending(false) {
            assert!(Instant::now() < deadline);
        }
        assert_eq!(writer.done.take(), Some(Status::Ok));
        assert_eq!(promote.done.take(), Some(Status::Ok));
        assert_eq!(read_key(&mut next, key, 3), if replace { 11 } else { 111 });
        if replace {
            assert_eq!(read_key(&mut next, writer_key, 4), writer_key + 100);
        }
        assert_eq!(store.pending_ios(), 0);
    }
}

#[test]
fn cold_promotion_restarts_through_an_evicted_hot_collision() {
    let mut fixture = Fixture::new();
    fixture.config.hot_index_buckets = 16;
    let store = fixture.open();
    seed_hot_log(&store);
    let until = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
    let mut reader = store.start_session();
    let mut op = AddRmw::new(1, 33);
    assert_eq!(reader.rmw(&mut op, 1), Status::Pending);
    let mask = (0x3fff << 48) | 15;
    let collision = (3000u64..)
        .find(|key| key.hash() & mask == 1u64.hash() & mask)
        .unwrap();
    let mut writer = store.start_session();
    assert_eq!(writer.upsert(&mut Put(collision), 1), Status::Ok);
    let inserted = store.inner.hot.tail_address();
    for key in 5000..6200 {
        assert_eq!(writer.upsert(&mut Put(key), key), Status::Ok);
    }
    assert!(store.inner.hot.head_address() > inserted);
    assert!(reader.complete_pending(true));
    assert_eq!(op.done.take(), Some(Status::Ok));
    assert_eq!(read_key(&mut reader, 1, 2), 34);
    assert_eq!(read_key(&mut reader, collision, 3), collision);
    assert_eq!(store.pending_ios(), 0);
}

#[test]
fn cold_promotion_waits_for_hot_index_growth_and_preserves_later_serials() {
    let fixture = Fixture::new();
    let store = fixture.open();
    seed_hot_log(&store);
    let until = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
    let mut session = store.start_session();
    let mut blocker = store.start_session();
    let mut promote = AddRmw::new(1, 33);
    assert_eq!(session.rmw(&mut promote, 1), Status::Pending);
    assert_eq!(session.upsert(&mut Put(3000), 2), Status::Ok);
    let before = store.hot_log_size();
    assert!(store.inner.hot.grow_index(None));
    let deadline = Instant::now() + Duration::from_secs(5);
    while session.cold().has_pending() {
        assert!(!session.complete_pending(false));
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert_eq!(store.pending_ios(), 0);
    assert_eq!(promote.done.get(), None);
    assert_eq!(store.hot_log_size(), before);
    while !session.complete_pending(false) {
        blocker.refresh();
        assert!(Instant::now() < deadline);
    }
    assert_eq!(promote.done.take(), Some(Status::Ok));
    assert_eq!(session.serial(), 2);
    assert_eq!(read_key(&mut session, 1, 3), 34);
    assert_eq!(read_key(&mut session, 3000, 4), 3000);
}

#[test]
fn failed_hot_flush_reaches_disk_rmw_and_cold_promotion_callbacks() {
    let fixture = Fixture::new();
    let hot = Arc::new(InMemF2Device::new());
    let mut store = Store::open_with_devices(
        fixture.config.clone(),
        hot.clone(),
        Arc::new(InMemF2Device::new()),
        Arc::new(InMemF2Device::new()),
    )
    .unwrap();
    seed_hot_log(&store);
    let cutoff = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(cutoff, 1).unwrap().begin_address, cutoff);
    let previous = store.checkpoint().unwrap();
    let mut session = store.start_session();
    for key in 2049..=4096 {
        assert_eq!(session.upsert(&mut Put(key), key), Status::Ok);
    }
    hot.fail_writes.store(true, Ordering::Release);
    let mut serial = 4097;
    loop {
        let status = session.upsert(&mut Put(serial), serial);
        if status == Status::IoError {
            break;
        }
        assert_eq!(status, Status::Ok);
        serial += 1;
        assert!(serial <= 6144);
    }
    assert_eq!(store.wait_for_flushes(), Err(Status::IoError));
    for key in [2049, 1] {
        let mut update = AddRmw::new(key, 17);
        serial += 1;
        assert_eq!(session.rmw(&mut update, serial), Status::Pending);
        assert!(session.complete_pending(true));
        assert_eq!(update.done.take(), Some(Status::IoError));
        serial += 1;
        assert_eq!(read_key(&mut session, key, serial), key);
        assert_eq!(store.pending_ios(), 0);
    }
    drop(session);
    assert_eq!(store.checkpoint(), Err(Status::IoError));
    assert_eq!(store.latest_checkpoint(), Ok(previous));
}

#[test]
fn waiting_for_background_compaction_drains_the_session_before_truncation() {
    let fixture = Fixture::new();
    let hot = Arc::new(InMemF2Device::new());
    let store = Store::open_with_devices(
        fixture.config.clone(),
        hot.clone(),
        Arc::new(InMemF2Device::new()),
        Arc::new(InMemF2Device::new()),
    )
    .unwrap();
    seed_hot_log(&store);
    let begin = store.hot_store().begin_address();
    let mut session = store.start_session();
    let mut read = Get::new(1);
    assert_eq!(session.read(&mut read, 1), Status::Pending);
    let (entered, ready) = std::sync::mpsc::channel();
    let (resume, blocked) = std::sync::mpsc::sync_channel(1);
    let timeout = std::time::Duration::from_secs(5);
    *hot.on_read.lock().unwrap() = Some(Box::new(move || {
        entered.send(()).unwrap();
        blocked.recv_timeout(timeout).unwrap();
    }));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let config = crate::AutoCompactionConfig {
                threads: 1,
                ..crate::AutoCompactionConfig::with_budget(16 << 10)
            };
            store.inner.auto_compact_layer(&config, true);
        });
        ready.recv_timeout(timeout).unwrap();
        assert!(store.auto_compaction_scheduled());
        assert_eq!(read.done.get(), None);
        store.set_refresh_callback(Some(Arc::new(move || {
            let _ = resume.try_send(());
        })));
        session.complete_pending_compactions();
        store.set_refresh_callback(None);
    });
    assert_eq!(read.done.take(), Some((Status::Ok, 1)));
    assert!(!store.auto_compaction_scheduled());
    assert!(store.hot_store().begin_address() > begin);
    assert_eq!(read_key(&mut session, 1, 2), 1);
    assert_eq!(read.done.get(), None);
    assert_eq!(store.pending_ios(), 0);
}

#[test]
fn compaction_read_errors_preserve_both_source_boundaries_until_retry() {
    let fixture = Fixture::new();
    let mut cfg = fixture.config.clone();
    cfg.root.clear();
    cfg.max_sessions = 0;
    cfg.max_completed_sessions = 0;
    let hot = Arc::new(InMemF2Device::new());
    let data = Arc::new(InMemF2Device::new());
    let store = Store::open_with_devices(
        cfg,
        hot.clone(),
        Arc::new(InMemF2Device::new()),
        data.clone(),
    )
    .unwrap();
    seed_hot_log(&store);
    for hot_source in [true, false] {
        let (device, source, until) = if hot_source {
            (&hot, store.hot_store(), store.hot_compaction_limit())
        } else {
            (
                &data,
                store.cold_store().data_store(),
                store.cold_compaction_limit(),
            )
        };
        let compact = |threads| {
            if hot_source {
                store.compact_hot(until, threads)
            } else {
                store.compact_cold(until, threads)
            }
        };
        let begin = source.begin_address();
        assert!(until.page() > begin.page());
        let misaligned = Address::new(begin.page(), begin.offset() + 8);
        let invalid = if hot_source {
            store.compact_hot(misaligned, 1)
        } else {
            store.compact_cold(misaligned, 1)
        };
        assert_eq!(invalid.unwrap_err(), Status::InvalidArgument);
        assert_eq!(source.begin_address(), begin);
        device.fail_reads.store(true, Ordering::Release);
        for threads in [1, 3] {
            assert_eq!(compact(threads).unwrap_err(), Status::IoError);
            assert_eq!(source.begin_address(), begin);
            assert_eq!(store.pending_ios(), 0);
        }
        device.fail_reads.store(false, Ordering::Release);
        assert_eq!(read_key(&mut store.start_session(), 1, 1), 1);
        assert_eq!(compact(2).unwrap().begin_address, until);
        assert_eq!(read_key(&mut store.start_session(), 1, 1), 1);
    }
}

#[test]
fn pure_in_memory_f2_open_with_devices_compacts_hot_and_cold_without_tempdir() {
    let log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };
    let mut cfg = F2Config::new("");
    cfg.hot_index_buckets = 64;
    cfg.cold_index_buckets = 64;
    cfg.hot_log = log;
    cfg.cold_log = log;
    cfg.cold_index_log = log;

    let store = F2Kv::<u64, u64>::open_with_devices(
        cfg,
        Arc::new(InMemF2Device::new()),
        Arc::new(InMemF2Device::new()),
        Arc::new(InMemF2Device::new()),
    )
    .unwrap();

    // Write until hot actually has at least one compactable read-only page (works identically under Miri).
    let mut count = 0u64;
    {
        let mut s = store.start_session();
        while store.hot_compaction_limit().page() == 0 {
            for _ in 0..64 {
                assert_eq!(s.upsert(&mut Put(count), count + 1), Status::Ok);
                count += 1;
            }
            s.refresh();
            assert!(count < 4096, "hot log must advance past page 0");
        }
    }
    let hot_cut = store.hot_compaction_limit();
    assert!(
        hot_cut.page() > 0,
        "expected hot read-only compaction limit past page 0, got {hot_cut:?}"
    );
    assert_eq!(
        store.compact_hot(hot_cut, 1).unwrap().begin_address,
        hot_cut
    );

    // Overwrite and compact hot again until cold accumulates at least one compactable page,
    // then exercise `compact_cold`.
    let mut round = 1u64;
    while store.cold_compaction_limit().page() == 0 {
        {
            let mut s = store.start_session();
            for k in 0..count {
                assert_eq!(s.upsert(&mut Put(k), round * count + k + 1), Status::Ok);
            }
            s.refresh();
        }
        let next_hot = store.hot_compaction_limit();
        if next_hot > store.inner.hot.begin_address() {
            assert_eq!(
                store.compact_hot(next_hot, 1).unwrap().begin_address,
                next_hot
            );
        }
        round += 1;
        assert!(round <= 8, "cold log must advance past page 0");
    }

    let cold_cut = store.cold_compaction_limit();
    assert!(
        cold_cut.page() > 0,
        "expected cold compaction limit past page 0, got {cold_cut:?}"
    );
    assert_eq!(
        store.compact_cold(cold_cut, 1).unwrap().begin_address,
        cold_cut
    );

    let mut s = store.start_session();
    assert_eq!(read_key(&mut s, 0, 1), 0);
    assert_eq!(read_key(&mut s, count - 1, 2), count - 1);
    let mut rmw = AddRmw::new(0, 50);
    let st = s.rmw(&mut rmw, 3);
    if st == Status::Pending {
        assert!(s.complete_pending(true));
        assert_eq!(rmw.done.take(), Some(Status::Ok));
    } else {
        assert_eq!(st, Status::Ok);
    }
    assert_eq!(read_key(&mut s, 0, 4), 50);
}

#[test]
fn f2_compact_hot_and_checkpoint_async_rollback_cleanly_on_cold_index_fault() {
    let root = std::env::temp_dir().join(format!("raster-f2-fault-seam-{}", Guid::new()));
    let log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };
    let mut cfg = F2Config::new(&root);
    cfg.hot_index_buckets = 64;
    cfg.cold_index_buckets = 64;
    cfg.hot_log = log;
    cfg.cold_log = log;
    cfg.cold_index_log = log;

    let hot_dev = Arc::new(InMemF2Device::new());
    let cold_idx_dev = Arc::new(InMemF2Device::new());
    let cold_data_dev = Arc::new(InMemF2Device::new());

    let store =
        F2Kv::<u64, u64>::open_with_devices(cfg, hot_dev, cold_idx_dev.clone(), cold_data_dev)
            .unwrap();

    // 1. Seed cold index past page 0 via an initial compact_hot, then inject
    // ColdIndex read failure during the next compact_hot -> source begin stays intact and retry succeeds.
    {
        let mut s = store.start_session();
        for k in 0..1024u64 {
            assert_eq!(s.upsert(&mut Put(k), k + 1), Status::Ok);
        }
    }
    let cut1 = store.hot_compaction_limit();
    assert!(cut1.page() > 0);
    assert_eq!(store.compact_hot(cut1, 1).unwrap().begin_address, cut1);

    {
        let mut s = store.start_session();
        for k in 1024..2048u64 {
            assert_eq!(s.upsert(&mut Put(k), k + 1), Status::Ok);
        }
    }
    let begin_before = store.inner.hot.begin_address();
    let hot_cut = store.hot_compaction_limit();
    assert!(hot_cut > begin_before);

    cold_idx_dev.fail_reads.store(true, Ordering::Release);
    assert_eq!(store.compact_hot(hot_cut, 1), Err(Status::IoError));
    assert_eq!(
        store.inner.hot.begin_address(),
        begin_before,
        "compact_hot failure must preserve hot begin_address"
    );

    // Clearing the transient read fault lets compact_hot retry and succeed cleanly.
    cold_idx_dev.fail_reads.store(false, Ordering::Release);
    assert_eq!(
        store.compact_hot(hot_cut, 1).unwrap().begin_address,
        hot_cut
    );

    // 2. Inject ColdIndex sync failure during concurrent checkpoint_async -> state resets to Rest and orphan dirs cleaned.
    cold_idx_dev.fail_sync_on.store(1, Ordering::Release);
    let _tok = store.checkpoint_async(false, None).unwrap();
    assert_eq!(store.wait_for_checkpoint(), Err(Status::IoError));
    assert_eq!(store.checkpoint_phase(), F2CheckpointPhase::Rest);
    for dir in [
        root.join("hot/index-checkpoints"),
        root.join("hot/cpr-checkpoints"),
        root.join("cold/index-checkpoints"),
        root.join("cold/cpr-checkpoints"),
        root.join("cold/cold-index/index-checkpoints"),
        root.join("cold/cold-index/cpr-checkpoints"),
    ] {
        let count = fs::read_dir(&dir)
            .map(|it| it.flatten().count())
            .unwrap_or(0);
        assert_eq!(count, 0, "expected zero orphan dirs in {dir:?}");
    }

    // Clearing sync fault allows subsequent checkpoint_async to succeed.
    cold_idx_dev.fail_sync_on.store(0, Ordering::Release);
    let good_tok = store.checkpoint_async(false, None).unwrap();
    assert_eq!(store.wait_for_checkpoint(), Ok(()));
    assert_eq!(store.latest_checkpoint(), Ok(good_tok));

    drop(store);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn f2_config_rejects_excess_max_completed_sessions_and_cpr_caps_extra_sessions() {
    use crate::common::epoch::MAX_CONFIGURABLE_SLOTS;

    let fixture = Fixture::new();
    let root = fixture.config.root.clone();
    let mut bad_cfg = fixture.config.clone();
    bad_cfg.max_completed_sessions = MAX_CONFIGURABLE_SLOTS + 1;
    let err = match F2Kv::<u64, u64>::open(bad_cfg) {
        Ok(_) => {
            panic!("expected InvalidInput for max_completed_sessions > MAX_CONFIGURABLE_SLOTS")
        }
        Err(err) => err,
    };
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    // Priority order in `SessionSnapshot::merge`: active participating -> newest completed -> resumable.
    let mut history = SessionHistory::with_max_completed(4);
    let g_resumable = Guid::new();
    let g_old_done = Guid::new();
    let g_new_done = Guid::new();
    let g_active = Guid::new();
    history.resumable.insert(g_resumable, 10);
    history.record(g_old_done, 20);
    history.record(g_new_done, 30);
    let snap = history.snapshot_for_checkpoint();
    let merged = snap.merge([(g_active, 40)]);
    assert_eq!(
        merged.priority_ordered,
        vec![
            (g_active, 40),
            (g_new_done, 30),
            (g_old_done, 20),
            (g_resumable, 10),
        ]
    );

    // 1. Verify exact MAX_CONFIGURABLE_SLOTS (4096) boundary truncation in priority order.
    let active_guid = Guid::new();
    let extra_4104: Vec<(Guid, u64)> = (0..MAX_CONFIGURABLE_SLOTS + 8)
        .map(|i| (Guid::new(), (i + 1) as u64))
        .collect();
    let mut meta = LogMetadata {
        use_snapshot_file: false,
        version: 3,
        flushed_address: Address::INVALID,
        final_address: Address::new(0, 128),
        sessions: vec![active_guid],
    };
    let mut persisted_count = 0usize;
    let extra_sessions = ExtraSessions {
        entries: extra_4104.clone(),
        max_total: MAX_CONFIGURABLE_SLOTS,
    };
    assert!(extra_sessions.append_to(&mut meta, |_rec| {
        persisted_count += 1;
        Ok(())
    }));
    assert_eq!(persisted_count, MAX_CONFIGURABLE_SLOTS - 1);
    assert_eq!(meta.sessions.len(), MAX_CONFIGURABLE_SLOTS);
    assert_eq!(meta.sessions[0], active_guid);
    assert_eq!(meta.sessions[1], extra_4104[0].0);
    assert_eq!(
        meta.sessions[MAX_CONFIGURABLE_SLOTS - 1],
        extra_4104[MAX_CONFIGURABLE_SLOTS - 2].0
    );
    assert!(
        !meta
            .sessions
            .contains(&extra_4104[MAX_CONFIGURABLE_SLOTS - 1].0)
    );

    // 2. End-to-end FasterKv CPR checkpoint + recovery with extra_sessions persisted to disk.
    let store_dir = root.join("single-cap");
    fs::create_dir_all(&store_dir).unwrap();
    let store_cfg = || StoreConfig {
        filepath: Some(store_dir.clone()),
        checkpoint_dir: Some(store_dir.clone()),
        index_buckets: 64,
        log: LogConfig {
            page_bits: 12,
            memory_pages: 4,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    };
    let extra_disk: Vec<(Guid, u64)> = (0..16).map(|i| (Guid::new(), 500 + i as u64)).collect();
    let (tok, disk_active_guid) = {
        let store = FasterKv::<u64, u64>::open(store_cfg()).unwrap();
        let mut session = store.start_session();
        let active_guid = session.guid();
        assert_eq!(session.upsert(&mut Put(777), 99), Status::Ok);
        let tok = store
            .start_checkpoint_with_token(Some(Guid::new()), None, extra_disk.clone(), None, None)
            .unwrap();
        assert!(session.complete_pending(true));
        (tok, active_guid)
    };

    let mut recovered = FasterKv::<u64, u64>::open(store_cfg()).unwrap();
    let info = recovered.recover(tok, tok).unwrap();
    assert_eq!(info.sessions.len(), 1 + extra_disk.len());
    assert!(info.sessions.contains(&disk_active_guid));
    for &(g, expected_serial) in &extra_disk {
        let (_s, serial) = recovered.continue_session(g).unwrap();
        assert_eq!(serial, expected_serial);
    }
}

#[test]
fn catalog_less_checkpoint_reserves_history_space_for_participants() {
    for (limit, active_count) in [(3, 1), (1, 2)] {
        let fixture = Fixture::new();
        let mut config = fixture.catalog_less_config();
        config.max_completed_sessions = limit;
        let store = Store::open(config.clone()).unwrap();
        let mut expected = Vec::new();
        let mut active = Vec::new();
        for i in 0..limit + active_count {
            let mut session = store.start_session();
            let serial = (i + 1) as u64;
            assert_eq!(session.upsert(&mut Put(serial), serial), Status::Ok);
            expected.push((session.guid(), serial));
            if i >= limit {
                active.push(session);
            }
        }
        let token = store.checkpoint_async(false, None).unwrap();
        while store.checkpoint_phase() != F2CheckpointPhase::Rest {
            for session in &mut active {
                session.complete_pending(false);
            }
            std::thread::yield_now();
        }
        assert_eq!(store.session_history_evictions(), 1);
        drop(active);
        store.wait_for_checkpoint().unwrap();
        drop(store);

        let mut reopened = Store::open(config.clone()).unwrap();
        let recovered = reopened.recover(token).unwrap();
        let (oldest, retained) = expected.split_first().unwrap();
        assert_eq!(recovered.len(), retained.len());
        assert!(reopened.continue_session(oldest.0).is_none());
        for &(guid, serial) in retained {
            assert_eq!(reopened.continue_session(guid).unwrap().1, serial);
        }
        for layer in [&config.hot_dir, &config.cold_dir] {
            let dir = layer.join("cpr-checkpoints").join(token.to_string());
            let mut persisted = LogMetadata::read(&dir).unwrap().sessions;
            persisted.sort_unstable();
            assert_eq!(persisted, recovered);
        }
    }
}

#[test]
fn catalog_less_open_rejects_a_file_at_the_checkpoint_root() {
    let fixture = Fixture::new();
    let config = fixture.catalog_less_config();
    let mut store = Store::open(config.clone()).unwrap();
    assert_eq!(store.start_session().upsert(&mut Put(7), 1), Status::Ok);
    let token = store.checkpoint().unwrap();
    drop(store);

    let root = config.hot_dir.join("cpr-checkpoints");
    let saved = root.with_extension("saved");
    fs::rename(&root, &saved).unwrap();
    fs::write(&root, []).unwrap();
    assert!(Store::open(config.clone()).is_err());

    fs::remove_file(&root).unwrap();
    fs::rename(saved, root).unwrap();
    let mut reopened = Store::open(config).unwrap();
    reopened.recover(token).unwrap();
    assert_eq!(read_key(&mut reopened.start_session(), 7, 1), 7);
}

#[test]
fn catalog_less_discovery_distinguishes_an_empty_store_from_a_corrupt_checkpoint() {
    let fixture = Fixture::new();
    let config = fixture.catalog_less_config();
    let mut store = Store::open(config.clone()).unwrap();
    let parent = config.hot_dir.join("cpr-checkpoints");
    fs::create_dir_all(parent.join("notes")).unwrap();
    fs::write(
        parent.join(Guid::new().to_string()),
        b"not a checkpoint directory",
    )
    .unwrap();
    assert_eq!(store.latest_checkpoint(), Err(Status::NotFound));
    assert_eq!(store.start_session().upsert(&mut Put(42), 1), Status::Ok);
    let token = store.checkpoint().unwrap();
    drop(store);

    let info = config
        .hot_dir
        .join("cpr-checkpoints")
        .join(token.to_string())
        .join("info.dat");
    fs::write(&info, b"truncated").unwrap();
    let check_corrupt = || {
        let reopened = Store::open(config.clone()).unwrap();
        assert_eq!(reopened.latest_checkpoint(), Err(Status::Corruption));
        assert!(reopened.try_start_session().is_none());
    };
    check_corrupt();
    fs::remove_file(info).unwrap();
    check_corrupt();
}

#[test]
fn catalog_less_discovery_checks_component_boundaries_and_snapshot_mode() {
    let fixture = Fixture::new();
    let (config, first, second, _) = fixture.two_catalog_less_checkpoints();
    let dir = config
        .cold_dir
        .join("cold-index/cpr-checkpoints")
        .join(second.to_string());
    let mut log = LogMetadata::read(&dir).unwrap();
    let mut reopened = Store::open(config).unwrap();
    assert_eq!(reopened.latest_checkpoint(), Ok(second));
    for (end, snapshot) in [
        (Address::new(0, FIRST_VALID_OFFSET + 1), false),
        (log.final_address, true),
    ] {
        log.final_address = end;
        log.use_snapshot_file = snapshot;
        log.write(&dir).unwrap();
        assert_eq!(reopened.latest_checkpoint(), Ok(first));
        assert_eq!(reopened.recover(second), Err(Status::Corruption));
    }
    reopened.recover(first).unwrap();
}

#[test]
fn catalog_less_discovery_requires_complete_session_files() {
    let fixture = Fixture::new();
    let (config, first, second, guid) = fixture.two_catalog_less_checkpoints();
    let dir = config
        .cold_dir
        .join("cpr-checkpoints")
        .join(second.to_string());
    let path = dir.join(format!("{guid}.dat"));
    let record = SessionRecord::read(&dir, guid).unwrap();
    let mut reopened = Store::open(config).unwrap();

    fs::remove_file(&path).unwrap();
    assert_eq!(reopened.latest_checkpoint(), Ok(first));
    SessionRecord {
        version: record.version + 1,
        ..record
    }
    .write(&dir)
    .unwrap();
    assert_eq!(reopened.latest_checkpoint(), Ok(first));
    fs::write(
        &path,
        SessionRecord {
            guid: Guid::new(),
            ..record
        }
        .encode_bytes(),
    )
    .unwrap();
    assert_eq!(reopened.latest_checkpoint(), Ok(first));

    record.write(&dir).unwrap();
    assert_eq!(reopened.latest_checkpoint(), Ok(second));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let original = fs::metadata(&path).unwrap().permissions();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read(&path).is_err() {
            assert_eq!(reopened.latest_checkpoint(), Err(Status::IoError));
        }
        fs::set_permissions(&path, original).unwrap();
    }
    reopened.recover(second).unwrap();
    assert_eq!(reopened.continue_session(guid).unwrap().1, 1);
}

#[test]
fn catalog_less_latest_checkpoint_skips_corrupt_or_truncated_tokens() {
    let fixture = Fixture::new();
    let root = fixture.config.root.clone();
    let config = fixture.catalog_less_config();
    let hot_dir = config.hot_dir.clone();
    let cold_dir = config.cold_dir.clone();

    let tok_valid = {
        let mut f2 = Store::open(config.clone()).unwrap();
        {
            let mut s = f2.start_session();
            for k in 0..20u64 {
                assert_eq!(s.upsert(&mut Put(k), k + 1), Status::Ok);
            }
        }
        let tok = f2.checkpoint().unwrap();
        assert!(!root.join("f2-checkpoints").exists());
        tok
    };

    // Simulate two half-written C++ crash tokens:
    // 1. `tok_half_hot`: truncated `hot/cpr-checkpoints/<tok>/info.dat`.
    let tok_half_hot = Guid::new();
    for base in [&hot_dir, &cold_dir, &cold_dir.join("cold-index")] {
        for sub in ["index-checkpoints", "cpr-checkpoints"] {
            let d = base.join(sub).join(tok_half_hot.to_string());
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("info.dat"), b"truncated").unwrap();
        }
    }

    // 2. `tok_half_cold_idx`: valid `hot` and `cold` metadata with a HIGHER `final_address`,
    //    but truncated `cold/cold-index/cpr-checkpoints/<tok>/info.dat`.
    let tok_half_cold_idx = Guid::new();
    for base in [&hot_dir, &cold_dir] {
        for sub in ["index-checkpoints", "cpr-checkpoints"] {
            let src = base.join(sub).join(tok_valid.to_string()).join("info.dat");
            let dst_dir = base.join(sub).join(tok_half_cold_idx.to_string());
            fs::create_dir_all(&dst_dir).unwrap();
            fs::copy(src, dst_dir.join("info.dat")).unwrap();
        }
    }
    {
        let p = hot_dir
            .join("cpr-checkpoints")
            .join(tok_half_cold_idx.to_string())
            .join("info.dat");
        let mut meta = LogMetadata::read(p.parent().unwrap()).unwrap();
        meta.final_address = Address::new(9, 128);
        meta.write(p.parent().unwrap()).unwrap();
    }
    {
        let ci_idx = cold_dir
            .join("cold-index/index-checkpoints")
            .join(tok_half_cold_idx.to_string());
        let ci_cpr = cold_dir
            .join("cold-index/cpr-checkpoints")
            .join(tok_half_cold_idx.to_string());
        fs::create_dir_all(&ci_idx).unwrap();
        fs::create_dir_all(&ci_cpr).unwrap();
        fs::copy(
            cold_dir
                .join("cold-index/index-checkpoints")
                .join(tok_valid.to_string())
                .join("info.dat"),
            ci_idx.join("info.dat"),
        )
        .unwrap();
        fs::write(ci_cpr.join("info.dat"), [0u8; 17]).unwrap();
    }

    let mut reopened = Store::open(config).unwrap();
    assert_eq!(reopened.latest_checkpoint(), Ok(tok_valid));

    // Real I/O failures (e.g. `EACCES` permission error on a newer checkpoint's
    // `info.dat` or checkpoint directory) must propagate `Err(Status::IoError)`
    // rather than silently falling back to an older checkpoint (`tok_valid`).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Skip permission assertion only when running as root (UID 0 bypasses `0o000`).
        let probe = root.join("perm-probe");
        fs::write(&probe, b"x").unwrap();
        fs::set_permissions(&probe, fs::Permissions::from_mode(0o000)).unwrap();
        let root_bypasses_dac = fs::read(&probe).is_ok();
        fs::set_permissions(&probe, fs::Permissions::from_mode(0o600)).unwrap();
        let _ = fs::remove_file(&probe);

        if !root_bypasses_dac {
            let tok_newer_io_err = Guid::new();
            for base in [&hot_dir, &cold_dir, &cold_dir.join("cold-index")] {
                for sub in ["index-checkpoints", "cpr-checkpoints"] {
                    let src = base.join(sub).join(tok_valid.to_string()).join("info.dat");
                    let dst_dir = base.join(sub).join(tok_newer_io_err.to_string());
                    fs::create_dir_all(&dst_dir).unwrap();
                    fs::copy(src, dst_dir.join("info.dat")).unwrap();
                }
            }
            let unreadable_info = hot_dir
                .join("cpr-checkpoints")
                .join(tok_newer_io_err.to_string())
                .join("info.dat");
            fs::set_permissions(&unreadable_info, fs::Permissions::from_mode(0o000)).unwrap();
            assert_eq!(reopened.latest_checkpoint(), Err(Status::IoError));

            fs::set_permissions(&unreadable_info, fs::Permissions::from_mode(0o644)).unwrap();
            let unreadable_dir = cold_dir
                .join("index-checkpoints")
                .join(tok_newer_io_err.to_string());
            fs::set_permissions(&unreadable_dir, fs::Permissions::from_mode(0o000)).unwrap();
            assert_eq!(reopened.latest_checkpoint(), Err(Status::IoError));

            // Clean up `tok_newer_io_err` so recovery of `tok_valid` proceeds.
            fs::set_permissions(&unreadable_dir, fs::Permissions::from_mode(0o755)).unwrap();
            for base in [&hot_dir, &cold_dir, &cold_dir.join("cold-index")] {
                for sub in ["index-checkpoints", "cpr-checkpoints"] {
                    let _ = fs::remove_dir_all(base.join(sub).join(tok_newer_io_err.to_string()));
                }
            }
            assert_eq!(reopened.latest_checkpoint(), Ok(tok_valid));
        }
    }

    reopened.recover(tok_valid).unwrap();
    {
        let mut s = reopened.start_session();
        for k in 0..20u64 {
            let mut get = Get::new(k);
            let st = s.read(&mut get, 1);
            let val = if st == Status::Pending {
                assert!(s.complete_pending(true));
                get.done.get().unwrap().1
            } else {
                assert_eq!(st, Status::Ok);
                get.value
            };
            assert_eq!(val, k);
        }
    }
}

#[test]
fn idle_tier_polls_preserve_refresh_callbacks_and_deferred_reclamation() {
    let fixture = Fixture::new();
    let store = fixture.open();
    let mut session = store.start_session();
    let observed = Arc::new(AtomicU64::new(0));
    let callback = observed.clone();
    store.set_refresh_callback(Some(Arc::new(move || {
        callback.fetch_add(1, Ordering::Relaxed);
    })));
    assert!(session.complete_pending(false));
    assert_eq!(observed.load(Ordering::Relaxed), 1);
    store.set_refresh_callback(None);
    let epoch = store.hot_store().epoch();
    let slot = epoch.reserve_helper().unwrap();
    epoch.protect(&slot);
    let deferred = observed.clone();
    epoch.bump_with_action(move || {
        deferred.fetch_add(1, Ordering::Relaxed);
    });
    assert!(session.complete_pending(false));
    assert_eq!(observed.load(Ordering::Relaxed), 1);
    epoch.release(slot);
    assert!(session.complete_pending(false));
    assert_eq!(observed.load(Ordering::Relaxed), 2);
    assert!(!session.hot().is_epoch_protected());
    #[cfg(feature = "stats")]
    store.disable_stats_collection();
    assert!(session.hot().idle_while_parked());
    assert!(session.complete_pending(false));
    drop(session);
    drop(store);

    let mut cfg = fixture.config.clone();
    cfg.root.clear();
    cfg.cold_index_buckets = 2048;
    let hot = Arc::new(InMemF2Device::new());
    let index = Arc::new(InMemF2Device::new());
    let data = Arc::new(InMemF2Device::new());
    let store = Store::open_with_devices(cfg, hot, index, data.clone()).unwrap();
    seed_hot_log(&store);
    let until = store.hot_compaction_limit();
    assert_eq!(store.compact_hot(until, 1).unwrap().begin_address, until);
    #[cfg(feature = "stats")]
    store.disable_stats_collection();
    let mut reader = store.start_session();
    let notifier = reader.notifier.clone();
    let notifier_at_issue = notifier.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    *data.defer_read.lock().unwrap() = Some(Box::new(move |complete| {
        tx.send((notifier_at_issue.wait_count(), complete)).unwrap();
    }));
    let releaser = std::thread::spawn(move || {
        let (waits_at_issue, complete) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while notifier.wait_count() == waits_at_issue {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for F2Session::complete_pending to park on PendingNotifier"
            );
            std::thread::yield_now();
        }
        complete();
    });
    let mut read = Get::new(1);
    assert_eq!(reader.read(&mut read, 1), Status::Pending);
    assert!(reader.hot().idle_while_parked());
    assert!(reader.complete_pending(true));
    releaser.join().unwrap();
    assert_eq!(read.done.take(), Some((Status::Ok, 1)));
}

#[test]
fn aborted_first_checkpoint_cleans_up_orphans_on_reopen_without_masking_corruption() {
    for catalog_less in [false, true] {
        let fixture = Fixture::new();
        let config = if catalog_less {
            fixture.catalog_less_config()
        } else {
            fixture.config.clone()
        };
        let hot_dir = if catalog_less {
            config.hot_dir.clone()
        } else {
            config.root.join("hot")
        };
        let cold_dir = if catalog_less {
            config.cold_dir.clone()
        } else {
            config.root.join("cold")
        };

        // 1. Crash right after creating empty `<tok>` directories on `hot`.
        {
            let _init = Store::open(config.clone()).unwrap();
        }
        let orphan1 = Guid::new();
        fs::create_dir_all(hot_dir.join("index-checkpoints").join(orphan1.to_string())).unwrap();
        fs::create_dir_all(hot_dir.join("cpr-checkpoints").join(orphan1.to_string())).unwrap();

        let mut reopened = Store::open(config.clone()).unwrap();
        assert_eq!(reopened.latest_checkpoint(), Err(Status::NotFound));
        assert!(
            !hot_dir
                .join("cpr-checkpoints")
                .join(orphan1.to_string())
                .exists()
        );

        // 2. Crash after `hot` and `cold-index` wrote valid `info.dat`, before Phase-2 `cold` CPR finished.
        assert_eq!(reopened.start_session().upsert(&mut Put(7), 1), Status::Ok);
        let tok_ref = reopened.checkpoint().unwrap();
        drop(reopened);

        if !catalog_less {
            fs::remove_file(config.root.join("f2-checkpoints")).unwrap();
        }
        fs::remove_file(
            cold_dir
                .join("cpr-checkpoints")
                .join(tok_ref.to_string())
                .join("info.dat"),
        )
        .unwrap();

        let mut clean = Store::open(config.clone()).unwrap();
        assert_eq!(clean.latest_checkpoint(), Err(Status::NotFound));
        assert_eq!(clean.start_session().upsert(&mut Put(99), 1), Status::Ok);
        let committed = clean.checkpoint().unwrap();
        drop(clean);

        let mut recovered = Store::open(config.clone()).unwrap();
        assert_eq!(recovered.latest_checkpoint(), Ok(committed));
        recovered.recover(committed).unwrap();
        assert_eq!(read_key(&mut recovered.start_session(), 99, 2), 99);
        drop(recovered);

        // 3. Corrupt `info.dat` bytes on a catalog-less / pre-catalog store still fail closed.
        let fixture_corrupt = Fixture::new();
        let cfg_corrupt = if catalog_less {
            fixture_corrupt.catalog_less_config()
        } else {
            fixture_corrupt.config.clone()
        };
        let hot_corrupt = if catalog_less {
            cfg_corrupt.hot_dir.clone()
        } else {
            cfg_corrupt.root.join("hot")
        };
        {
            let _init = Store::open(cfg_corrupt.clone()).unwrap();
        }
        let bad_tok = Guid::new();
        let bad_dir = hot_corrupt
            .join("cpr-checkpoints")
            .join(bad_tok.to_string());
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join("info.dat"), b"corrupt-bytes").unwrap();

        let damaged = Store::open(cfg_corrupt).unwrap();
        assert_eq!(damaged.latest_checkpoint(), Err(Status::Corruption));
        assert!(damaged.try_start_session().is_none());
    }
}

#[test]
fn f2_open_with_wal_durably_syncs_all_missing_ancestors() {
    use crate::device::segment_cache::capture_synced_dirs;
    use crate::log::LogConfig;
    use crate::wal::WalConfig;

    let root = std::env::temp_dir().join(format!("raster-f2-wal-ancestors-{}", Guid::new()));
    fs::create_dir_all(&root).unwrap();
    let root_canon = root.canonicalize().unwrap();
    let small_log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };

    // 1) Multi-level missing `F2Config::root` with nested relative child directories AND separate
    //    `WalConfig::dir` must durably sync every missing ancestor + existing parent before open.
    let f2_root = root.join("f1/f2/f2_store");
    let f2_wal = root.join("fw1/fw2/wal");
    let mut f2_cfg = F2Config::new(&f2_root);
    f2_cfg.hot_dir = PathBuf::from("nested_hot/hot");
    f2_cfg.cold_dir = PathBuf::from("nested_cold/cold");
    f2_cfg.hot_index_buckets = 64;
    f2_cfg.cold_index_buckets = 64;
    f2_cfg.hot_log = small_log;
    f2_cfg.cold_log = small_log;
    f2_cfg.cold_index_log = small_log;
    let (f2_res, synced_f2) = capture_synced_dirs(|| {
        F2Kv::<u64, u64>::open_with_wal(
            f2_cfg,
            WalConfig {
                dir: Some(f2_wal.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
            },
        )
    });
    let (f2_store, _) = f2_res.unwrap();
    for expected in [
        root_canon.clone(),
        root.join("f1").canonicalize().unwrap(),
        root.join("f1/f2").canonicalize().unwrap(),
        f2_root.canonicalize().unwrap(),
        f2_root.join("nested_cold").canonicalize().unwrap(),
        f2_root.join("nested_cold/cold").canonicalize().unwrap(),
        f2_root
            .join("nested_cold/cold/cold-index")
            .canonicalize()
            .unwrap(),
        f2_root.join("nested_hot").canonicalize().unwrap(),
        f2_root.join("nested_hot/hot").canonicalize().unwrap(),
        root.join("fw1").canonicalize().unwrap(),
        root.join("fw1/fw2").canonicalize().unwrap(),
        f2_wal.canonicalize().unwrap(),
    ] {
        assert!(
            synced_f2.contains(&expected),
            "missing durable F2 sync for {}",
            expected.display()
        );
    }
    drop(f2_store);

    // 2) Standalone C++ FASTER mode (`root == ""`) with default `wal_dir` under `hot_dir` and `cold_dir`.
    let sh_hot = root.join("sh1/sh2/hot");
    let sc_cold = root.join("sc1/sc2/cold");
    let mut standalone_f2 = F2Config::new("");
    standalone_f2.hot_dir = sh_hot.clone();
    standalone_f2.cold_dir = sc_cold.clone();
    standalone_f2.hot_index_buckets = 64;
    standalone_f2.cold_index_buckets = 64;
    standalone_f2.hot_log = small_log;
    standalone_f2.cold_log = small_log;
    standalone_f2.cold_index_log = small_log;
    let (st_res, synced_st) = capture_synced_dirs(|| {
        F2Kv::<u64, u64>::open_with_wal(
            standalone_f2,
            WalConfig {
                dir: None,
                segment_bytes: 64 * 1024,
                pre_allocate: false,
            },
        )
    });
    let (st_store, _) = st_res.unwrap();
    for expected in [
        root_canon,
        root.join("sh1").canonicalize().unwrap(),
        root.join("sh1/sh2").canonicalize().unwrap(),
        sh_hot.canonicalize().unwrap(),
        sh_hot.join("wal").canonicalize().unwrap(),
        root.join("sc1").canonicalize().unwrap(),
        root.join("sc1/sc2").canonicalize().unwrap(),
        sc_cold.canonicalize().unwrap(),
        sc_cold.join("cold-index").canonicalize().unwrap(),
    ] {
        assert!(
            synced_st.contains(&expected),
            "missing standalone F2 sync for {}",
            expected.display()
        );
    }
    drop(st_store);

    // 3) Memory-hot standalone mode (`root == ""` and `hot_dir == ""`) defaults `wal_dir` to `cold_dir/wal`.
    let mc_cold = root.join("mc1/cold");
    let mut mem_hot_standalone = F2Config::new("");
    mem_hot_standalone.hot_dir = PathBuf::new();
    mem_hot_standalone.cold_dir = mc_cold.clone();
    mem_hot_standalone.hot_index_buckets = 64;
    mem_hot_standalone.cold_index_buckets = 64;
    mem_hot_standalone.hot_log = small_log;
    mem_hot_standalone.cold_log = small_log;
    mem_hot_standalone.cold_index_log = small_log;
    let (mh_store, _) = F2Kv::<u64, u64>::open_with_wal(
        mem_hot_standalone,
        WalConfig {
            dir: None,
            segment_bytes: 64 * 1024,
            pre_allocate: false,
        },
    )
    .unwrap();
    assert!(mc_cold.join("wal").is_dir());
    drop(mh_store);

    fs::remove_dir_all(&root).unwrap();
}
