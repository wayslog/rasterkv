//! Exercise the same damaged sidecar through each public recovery entry point.
use super::*;
use WalRecoveryMode::{PointInTime, Strict};
use WalRecoveryOutcome::{CheckpointOnly, Clean, Repaired};
use std::collections::BTreeMap;
use std::io;

#[derive(Clone, Copy, Debug)]
enum Entry {
    File,
    Custom,
    F2,
}
const ENTRIES: [Entry; 3] = [Entry::File, Entry::Custom, Entry::F2];

struct Case {
    root: TempDir,
    entry: Entry,
}

enum Store {
    Single(FasterKv<SpanByteKey, AtomicSpanByte>),
    Joint(F2Kv<SpanByteKey, AtomicSpanByte>),
}

impl Store {
    fn put(&self, key: u8, value: u8) {
        let mut op = BytesUpsert::<AtomicSpanByte>::new([key], [value]);
        let status = match self {
            Self::Single(db) => db.start_session().upsert(&mut op, 1),
            Self::Joint(db) => db.start_session().upsert(&mut op, 1),
        };
        assert_eq!(status, Status::Ok);
    }

    fn read(&self, key: u8) -> Option<u8> {
        let mut op = BytesRead::<AtomicSpanByte>::new([key]);
        let status = match self {
            Self::Single(db) => db.start_session().read(&mut op, 1),
            Self::Joint(db) => db.start_session().read(&mut op, 1),
        };
        match status {
            Status::Ok => Some(op.bytes().unwrap()[0]),
            Status::NotFound => None,
            _ => panic!("unexpected read {status:?}"),
        }
    }

    fn checkpoint(&mut self) -> Guid {
        match self {
            Self::Single(db) => {
                let mut session = db.start_session();
                let token = db.checkpoint(None, None).unwrap();
                assert!(session.complete_pending(true));
                token
            }
            Self::Joint(db) => db.checkpoint().unwrap(),
        }
    }

    fn sync(&self) -> u64 {
        match self {
            Self::Single(db) => db.sync_wal().unwrap(),
            Self::Joint(db) => db.sync_wal().unwrap(),
        }
    }
}

impl Case {
    fn new(entry: Entry) -> Self {
        Self {
            root: TempDir::new("recovery"),
            entry,
        }
    }

    fn wal(&self) -> PathBuf {
        self.root.0.join("wal")
    }

    fn segment(&self, seq: u64) -> PathBuf {
        self.wal().join(format!("wal.{seq:016x}.log"))
    }

    fn open(&self, mode: WalRecoveryMode) -> io::Result<(Store, WalRecoverySummary)> {
        self.open_with(WalConfig {
            recovery_mode: mode,
            ..anchors::wal()
        })
    }

    fn open_with(&self, wal: WalConfig) -> io::Result<(Store, WalRecoverySummary)> {
        let path = &self.root.0;
        let (db, summary) = match self.entry {
            Entry::File => FasterKv::open_with_wal(anchors::single(path), wal)
                .map(|(s, r)| (Store::Single(s), r))?,
            Entry::Custom => {
                let device = Arc::new(FileDevice::open(path.join("device"), 16, 2)?);
                let config = StoreConfig {
                    checkpoint_dir: Some(path.clone()),
                    filepath: None,
                    ..anchors::single(path)
                };
                let (store, report) = FasterKv::with_device_and_wal(config, device, wal)?;
                (Store::Single(store), report)
            }
            Entry::F2 => {
                F2Kv::open_with_wal(anchors::joint(path), wal).map(|(s, r)| (Store::Joint(s), r))?
            }
        };
        assert_eq!(db.sync(), summary.durable_lsn);
        Ok((db, summary))
    }

    fn seed(&self, count: u8, cut: Option<u8>) -> Option<Guid> {
        let (mut store, report) = self.open(Strict).unwrap();
        assert_eq!(report, WalRecoverySummary::default());
        let mut token = None;
        for n in 0..=count {
            if n != 0 {
                store.put(0, n);
            }
            if cut == Some(n) {
                token = Some(store.checkpoint());
            }
        }
        assert_eq!(store.sync(), u64::from(count));
        token
    }

    fn snapshot(&self) -> BTreeMap<PathBuf, Vec<u8>> {
        fs::read_dir(self.wal())
            .unwrap()
            .map(|e| {
                let p = e.unwrap().path();
                (p.clone(), fs::read(p).unwrap())
            })
            .collect()
    }

    fn reject(&self, mode: WalRecoveryMode) {
        let before = self.snapshot();
        self.open(mode).map(drop).expect_err("opened damaged WAL");
        assert_eq!(self.snapshot(), before, "{:?} {mode:?}", self.entry);
    }

    fn restart(&self, lsn: u64, replayed: u64) -> Store {
        let (db, report) = self.open(Strict).unwrap();
        assert_eq!((report.outcome, report.truncated_from_lsn), (Clean, None));
        assert_eq!(
            (report.durable_lsn, report.replayed_records),
            (lsn, replayed)
        );
        db
    }

    // Split real frames into deterministic segment boundaries without padding
    // records or relying on the writer's group-commit scheduling.
    fn frames(&self) -> Vec<Vec<u8>> {
        let bytes = fs::read(self.segment(0)).unwrap();
        let mut tail = &bytes[32..];
        let mut frames = Vec::new();
        while !tail.is_empty() {
            let key = u32::from_le_bytes(tail[16..20].try_into().unwrap());
            let val = u32::from_le_bytes(tail[20..24].try_into().unwrap());
            let (frame, rest) = tail.split_at(32 + (key + val) as usize);
            frames.push(frame.to_vec());
            tail = rest;
        }
        frames
    }

    fn write_segment(&self, seq: u64, frames: &[Vec<u8>]) {
        let mut bytes = [0; 32];
        bytes[..8].copy_from_slice(b"RASTWSEG");
        bytes[8] = 1;
        bytes[16..24].copy_from_slice(&seq.to_le_bytes());
        reseal(&mut bytes);
        let mut bytes = bytes.to_vec();
        for frame in frames {
            bytes.extend_from_slice(frame);
        }
        fs::write(self.segment(seq), bytes).unwrap();
    }
}

// Independent CRC32C calculation for deliberately malformed checksummed input.
fn reseal(bytes: &mut [u8]) {
    let (body, trailer) = bytes.split_at_mut(bytes.len() - 8);
    let mut crc = u32::MAX;
    for &byte in &*body {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0x82f6_3b78 };
        }
    }
    trailer[..4].copy_from_slice(&(!crc).to_le_bytes());
    trailer[4..].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn final_crc_failure_discards_lsn_five_and_six_in_both_modes() {
    assert_eq!(WalConfig::default().recovery_mode, Strict);
    for entry in ENTRIES {
        for mode in [Strict, PointInTime] {
            let case = Case::new(entry);
            case.seed(6, None);
            let mut frames = case.frames();
            frames[4][24] ^= 1;
            case.write_segment(0, &frames);
            let (db, report) = case.open(mode).unwrap();
            assert_eq!(
                (report.outcome, report.truncated_from_lsn),
                (Repaired, Some(5))
            );
            assert_eq!((report.durable_lsn, report.replayed_records), (4, 4));
            assert_eq!(db.read(0), Some(4));
            drop(db);
            assert_eq!(case.frames(), frames[..4]);
            let db = case.restart(4, 4);
            db.put(0, 99);
            assert_eq!(db.sync(), 5);
            drop(db);
            assert_eq!(case.restart(5, 5).read(0), Some(99));
        }
    }
}

#[test]
fn interior_compound_frame_and_every_later_post_image_are_discarded_together() {
    for entry in ENTRIES {
        let case = Case::new(entry);
        let (db, _) = case.open(Strict).unwrap();
        let write = |batch: &mut WriteBatch<SpanByteKey, AtomicSpanByte>| {
            let submit = match &db {
                Store::Single(db) => db.start_session().write(batch, 1),
                Store::Joint(db) => db.start_session().write(batch, 1),
            };
            assert_eq!(submit.unwrap().status(), Status::Ok);
            batch.clear();
        };
        let mut batch = WriteBatch::new();
        batch.put([0], [10]);
        batch.put([1], [20]);
        write(&mut batch);
        batch.put([2], [30]);
        batch.put([3], [40]);
        write(&mut batch);
        let mut rmw = BytesRmw::<AtomicSpanByte>::new([0], [], |_| vec![99]);
        let del = BytesDelete::new([1]);
        let (rmw, del) = match &db {
            Store::Single(db) => {
                let mut s = db.start_session();
                (s.rmw(&mut rmw, 1), s.delete(&del, 2))
            }
            Store::Joint(db) => {
                let mut s = db.start_session();
                (s.rmw(&mut rmw, 1), s.delete(&del, 2))
            }
        };
        assert_eq!((rmw, del), (Status::Ok, Status::Ok));
        batch.put([4], [50]);
        write(&mut batch);
        drop(db);
        let mut frames = case.frames();
        assert_eq!(frames[1][3], 4);
        frames[1][29] ^= 1;
        case.write_segment(0, &frames[..2]);
        case.write_segment(1, &frames[2..]);
        case.reject(Strict);
        let (db, report) = case.open(PointInTime).unwrap();
        assert_eq!(
            (report.outcome, report.truncated_from_lsn),
            (Repaired, Some(2))
        );
        assert_eq!((report.durable_lsn, report.replayed_records), (1, 2));
        assert_eq!(db.read(0), Some(10));
        assert_eq!(db.read(1), Some(20));
        for key in 2..=4 {
            assert_eq!(db.read(key), None);
        }
        assert!(!case.segment(1).exists());
        drop(db);
        case.restart(1, 2);
    }
}

#[test]
fn a_missing_first_segment_is_ambiguous_but_an_interior_gap_has_a_prefix() {
    for entry in ENTRIES {
        let case = Case::new(entry);
        case.seed(43, None);
        let frames = case.frames();
        case.write_segment(2, &frames[41..]);
        fs::remove_file(case.segment(0)).unwrap();
        case.reject(Strict);
        case.reject(PointInTime);
        case.write_segment(0, &frames[..40]);
        case.reject(Strict);
        let (db, report) = case.open(PointInTime).unwrap();
        assert_eq!(
            (report.outcome, report.truncated_from_lsn),
            (Repaired, Some(41))
        );
        assert_eq!((report.durable_lsn, report.replayed_records), (40, 40));
        assert_eq!(db.read(0), Some(40));
        assert!(!case.segment(2).exists());
        drop(db);
        let db = case.restart(40, 40);
        db.put(0, 90);
        assert_eq!(db.sync(), 41);
    }
}

#[test]
fn uncovered_gaps_never_skip_to_a_later_valid_frame() {
    for entry in ENTRIES {
        for damage in ["leading", "gap", "header", "torn", "duplicate"] {
            let case = Case::new(entry);
            case.seed(5, (damage == "duplicate").then_some(2));
            let mut frames = case.frames();
            case.write_segment(0, &frames[..2]);
            match damage {
                "leading" => case.write_segment(0, &frames[1..]),
                "gap" => case.write_segment(1, &frames[3..]),
                "header" => {
                    case.write_segment(1, &frames[2..3]);
                    let mut bytes = fs::read(case.segment(1)).unwrap();
                    bytes[24] ^= 1;
                    fs::write(case.segment(1), bytes).unwrap();
                    case.write_segment(2, &frames[3..]);
                }
                "torn" | "duplicate" => {
                    // Even a second copy of the first required LSN in the
                    // next segment cannot repair a break beyond the cut.
                    let start = if damage == "duplicate" { 2 } else { 3 };
                    case.write_segment(1, &frames[start..]);
                    frames[2].truncate(26);
                    case.write_segment(0, &frames[..3]);
                }
                _ => unreachable!(),
            }
            case.reject(Strict);
            let (db, report) = case
                .open_with(WalConfig {
                    pre_allocate: true,
                    recovery_mode: PointInTime,
                    ..anchors::wal()
                })
                .unwrap();
            let (last, count, outcome) = match damage {
                "leading" => (0, 0, Repaired),
                "duplicate" => (2, 0, CheckpointOnly),
                _ => (2, 2, Repaired),
            };
            assert_eq!(
                (report.outcome, report.truncated_from_lsn),
                (outcome, Some(last + 1))
            );
            assert_eq!((report.durable_lsn, report.replayed_records), (last, count));
            assert_eq!(db.read(0), (last != 0).then_some(2));
            assert!(!case.segment(1).exists() && !case.segment(2).exists());
            drop(db);
            if matches!(damage, "torn" | "duplicate") {
                let bytes = fs::read(case.segment(0)).unwrap();
                assert_eq!(bytes.len() as u64, anchors::wal().segment_bytes);
                let end = if damage == "duplicate" {
                    64
                } else {
                    32 + frames[0].len() * 2
                };
                assert!(bytes[end..].iter().all(|&byte| byte == 0));
            }
            let db = case.restart(last, count);
            db.put(0, 6);
            assert_eq!(db.sync(), last + 1);
            drop(db);
            assert_eq!(case.restart(last + 1, count + 1).read(0), Some(6));
        }
    }
}

#[test]
fn covered_damage_can_resume_only_at_the_first_required_lsn_and_still_filters_cpr() {
    for entry in ENTRIES {
        for damage in ["header", "torn", "missing", "empty", "short"] {
            let case = Case::new(entry);
            let token = case.seed(82, Some(80)).unwrap();
            let mut frames = case.frames();
            // Simulate a Prepare-side record already included in the checkpoint.
            // It counts toward WAL continuity but must not be applied again.
            let committed = frames[79][4..8].to_vec();
            frames[80][4..8].copy_from_slice(&committed);
            reseal(&mut frames[80]);
            case.write_segment(1, &frames[80..]);
            let path = case.segment(0);
            match damage {
                "header" => {
                    let mut raw = fs::read(&path).unwrap();
                    raw[24] ^= 1;
                    fs::write(&path, raw).unwrap();
                }
                "torn" => {
                    frames[70].truncate(29);
                    case.write_segment(0, &frames[..71]);
                }
                "missing" => fs::remove_file(&path).unwrap(),
                "empty" => case.write_segment(0, &[]),
                "short" => case.write_segment(0, &frames[..70]),
                _ => unreachable!(),
            }
            case.reject(Strict);
            let (store, report) = case.open(PointInTime).unwrap();
            assert_eq!(report.checkpoint_log_token, Some(token));
            assert_eq!(
                (report.outcome, report.truncated_from_lsn),
                (Repaired, None)
            );
            assert_eq!((report.durable_lsn, report.replayed_records), (82, 1));
            assert_eq!(store.read(0), Some(82));
            assert!(!path.exists());
            assert!(case.segment(1).exists());
            drop(store);
            let db = case.restart(82, 1);
            db.put(0, 83);
            assert_eq!(db.sync(), 83);
            drop(db);
            assert_eq!(case.restart(83, 2).read(0), Some(83));
        }
    }
}

#[test]
fn checkpoint_only_persists_the_cut_before_strict_restart_and_reuses_no_mutation_lsn() {
    for entry in ENTRIES {
        for (damage, truncated) in [
            ("short", Some(71)),
            ("missing", None),
            ("gap", Some(81)),
            ("leading", Some(81)),
            ("torn", Some(81)),
        ] {
            let case = Case::new(entry);
            let token = case.seed(82, Some(80)).unwrap();
            let mut frames = case.frames();
            match damage {
                "short" => case.write_segment(0, &frames[..70]),
                "missing" => fs::remove_file(case.segment(0)).unwrap(),
                "gap" => {
                    case.write_segment(0, &frames[..80]);
                    case.write_segment(1, &frames[81..]);
                }
                "leading" => case.write_segment(0, &frames[81..]),
                "torn" => {
                    frames[80][24] ^= 1;
                    case.write_segment(0, &frames);
                }
                _ => unreachable!(),
            }
            if damage != "torn" {
                case.reject(Strict);
            }
            let mode = if damage == "torn" {
                Strict
            } else {
                PointInTime
            };
            let (db, report) = case.open(mode).unwrap();
            assert_eq!(
                (report.outcome, report.truncated_from_lsn),
                (CheckpointOnly, truncated)
            );
            assert_eq!((report.durable_lsn, report.replayed_records), (80, 0));
            assert_eq!(report.checkpoint_index_token, Some(token));
            assert_eq!(report.checkpoint_log_token, Some(token));
            assert_eq!(db.read(0), Some(80));
            drop(db);

            let manifest = fs::read(case.wal().join("manifest")).unwrap();
            assert_eq!(&manifest[..8], b"RASTERW1");
            assert_eq!(manifest.len(), 88);
            assert_eq!(&manifest[72..80], &80u64.to_le_bytes());
            let seq = u64::from_le_bytes(manifest[16..24].try_into().unwrap());
            let marker = fs::read(case.segment(seq)).unwrap();
            assert_eq!(case.snapshot().len(), 2);
            assert_eq!(marker.len(), 32 + 32);
            assert_eq!(marker[35], 5);
            assert_eq!(&marker[40..48], &80u64.to_le_bytes());
            assert_eq!(&marker[48..56], &[0; 8]);

            let db = case.restart(80, 0);
            db.put(0, 100);
            assert_eq!(db.sync(), 81);
            drop(db);
            let mut db = case.restart(81, 1);
            assert_eq!(db.read(0), Some(100));
            db.checkpoint();
            drop(db);
            assert_eq!(case.restart(81, 0).read(0), Some(100));
        }
    }
}

#[test]
fn zero_cut_needs_no_marker_and_a_healthy_empty_wal_is_clean() {
    for entry in ENTRIES {
        let case = Case::new(entry);
        let token = case.seed(0, Some(0)).unwrap();
        let db = case.restart(0, 0);
        db.put(0, 1);
        db.put(0, 2);
        drop(db);
        case.write_segment(0, &case.frames()[1..]);
        case.reject(Strict);
        let (db, report) = case.open(PointInTime).unwrap();
        assert_eq!(report.checkpoint_log_token, Some(token));
        assert_eq!(
            (report.outcome, report.truncated_from_lsn),
            (CheckpointOnly, Some(1))
        );
        assert_eq!((report.durable_lsn, report.replayed_records), (0, 0));
        assert_eq!(db.read(0), None);
        assert_eq!(case.snapshot().len(), 1);
        drop(db);
        let db = case.restart(0, 0);
        db.put(0, 3);
        assert_eq!(db.sync(), 1);
        drop(db);
        assert_eq!(case.restart(1, 1).read(0), Some(3));
    }
}

#[test]
fn an_io_error_cannot_turn_into_a_repair_and_marker_publication_can_be_retried() {
    for entry in ENTRIES {
        let case = Case::new(entry);
        case.seed(3, Some(2));
        case.write_segment(0, &case.frames()[..1]);
        let before = case.snapshot();
        let blocked = case.segment(1);
        fs::create_dir(&blocked).unwrap();
        for mode in [Strict, PointInTime] {
            assert!(case.open(mode).is_err());
            assert!(blocked.is_dir());
        }
        fs::remove_dir(blocked).unwrap();
        assert_eq!(case.snapshot(), before);

        let temporary = case.segment(0).with_extension("tmp");
        fs::create_dir(&temporary).unwrap();
        assert!(case.open(PointInTime).is_err());
        fs::remove_dir(temporary).unwrap();
        assert_eq!(case.snapshot(), before);
        let (db, report) = case.open(PointInTime).unwrap();
        assert_eq!(report.outcome, CheckpointOnly);
        drop(db);
        assert_eq!(case.restart(2, 0).read(0), Some(2));
    }
}

#[test]
fn payload_errors_abort_even_when_the_frame_would_be_filtered_or_discarded() {
    for entry in ENTRIES {
        let case = Case::new(entry);
        case.seed(4, Some(1));
        let frames = case.frames();
        for kind in ["cut", "version", "gap", "missing"] {
            let mut input = frames.clone();
            let index = if kind == "cut" { 0 } else { 1 };
            let bad = &mut input[index];
            // A nonempty AtomicSpanByte cannot declare zero capacity.
            bad[25..29].fill(0);
            match kind {
                "version" => bad[4..8].copy_from_slice(&frames[0][4..8]),
                "gap" => bad[8..16].copy_from_slice(&3u64.to_le_bytes()),
                _ => {}
            }
            reseal(bad);
            if kind == "missing" {
                case.write_segment(0, &input[..1]);
                case.write_segment(2, &input[1..]);
            } else {
                case.write_segment(0, &input);
            }
            case.reject(Strict);
            case.reject(PointInTime);
        }
    }
}

#[test]
fn checksummed_incompatible_or_invalid_input_always_fails_closed() {
    for entry in ENTRIES {
        let case = Case::new(entry);
        case.seed(2, Some(1));
        let frames = case.frames();
        for kind in [
            "opcode",
            "tag",
            "zero_lsn",
            "delete",
            "batch",
            "marker",
            "misplaced",
        ] {
            let mut input = frames.clone();
            let frame = &mut input[1];
            match kind {
                "opcode" => frame[3] = 127,
                "tag" => frame[..4].fill(0),
                "zero_lsn" => frame[8..16].fill(0),
                "delete" => frame[3] = 3,
                "batch" => {
                    frame[3] = 4;
                    frame[16..24].fill(0);
                    frame[20] = 6;
                    frame[24..28].fill(0);
                }
                "marker" => frame[3] = 5,
                "misplaced" => {
                    frame[3] = 5;
                    frame[16..24].fill(0);
                    frame.truncate(32);
                }
                _ => unreachable!(),
            }
            reseal(frame);
            case.write_segment(0, &input);
            case.reject(Strict);
            case.reject(PointInTime);
        }

        // Even an empty trailing file with a supported checksum can belong
        // to a newer writer. It must not be mistaken for a torn rotation.
        case.write_segment(0, &frames);
        for offset in [0, 8, 12, 16] {
            case.write_segment(1, &[]);
            let mut header = fs::read(case.segment(1)).unwrap();
            header[offset] ^= 2;
            reseal(&mut header);
            fs::write(case.segment(1), header).unwrap();
            case.reject(Strict);
            case.reject(PointInTime);
        }
    }
}

#[test]
fn failed_anchor_validation_restoration_and_replay_leave_the_sidecar_untouched() {
    for entry in ENTRIES {
        let case = Case::new(entry);
        let first = case.seed(2, Some(1)).unwrap();
        let manifest = case.wal().join("manifest");
        let original = fs::read(&manifest).unwrap();
        let mut db = case.restart(2, 1);
        let second = db.checkpoint();
        db.put(0, 3);
        db.put(0, 4);
        drop(db);
        let current = fs::read(&manifest).unwrap();
        let mut frames = case.frames();
        frames[3].truncate(11);
        case.write_segment(0, &frames);
        let base = match entry {
            Entry::F2 => case.root.0.join("hot"),
            _ => case.root.0.clone(),
        };
        let reject = || {
            case.reject(Strict);
            case.reject(PointInTime);
        };

        fs::write(&manifest, b"bad manifest").unwrap();
        reject();
        let mut mismatched = original.clone();
        mismatched[64] ^= 1;
        reseal(&mut mismatched);
        fs::write(&manifest, mismatched).unwrap();
        reject();
        // A complete newer checkpoint cannot substitute for a damaged anchor.
        fs::write(&manifest, &original).unwrap();
        let anchor = base
            .join("cpr-checkpoints")
            .join(first.to_string())
            .join("info.dat");
        let info = fs::read(&anchor).unwrap();
        fs::remove_file(&anchor).unwrap();
        reject();
        fs::write(&anchor, b"broken").unwrap();
        reject();
        fs::write(&anchor, info).unwrap();

        // Metadata passes validation, but the selected index cannot be restored.
        fs::write(&manifest, &current).unwrap();
        let index = base
            .join("index-checkpoints")
            .join(second.to_string())
            .join("ht.dat");
        let valid = fs::read(&index).unwrap();
        fs::write(&index, b"short").unwrap();
        reject();
        fs::write(&index, valid).unwrap();

        // A checksummed AtomicSpanByte whose declared capacity is too small
        // fails during replay. Keep even the torn tail and obsolete segments.
        frames[2][25..29].fill(0);
        reseal(&mut frames[2]);
        case.write_segment(1, &frames[2..]);
        let mut moved = current;
        moved[16..24].copy_from_slice(&1u64.to_le_bytes());
        reseal(&mut moved);
        fs::write(&manifest, moved).unwrap();
        reject();
    }
}
