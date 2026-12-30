use super::frame::{
    FrameScan, SEGMENT_HEADER_BYTES, append_record_frame, decode_next_frame, encode_segment_header,
};
use super::*;
use crate::Guid;
use std::fs;

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("raster-batch-frame-{}", Guid::new()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn scan(&self) -> io::Result<engine::WalScan> {
        WalOpenState::open(
            self.0.clone(),
            &WalConfig {
                segment_bytes: MIN_WAL_SEGMENT_BYTES,
                pre_allocate: false,
                ..WalConfig::default()
            },
        )?
        .scan(false)
    }

    fn writer(&self) -> WalEngine {
        let scan = self.scan().unwrap();
        scan.replay(None, 0, &mut |_, _| Ok(())).unwrap();
        scan.finish(None).unwrap()
    }

    fn segment(&self) -> PathBuf {
        self.0.join("wal.0000000000000000.log")
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn body() -> WalBatch {
    let mut batch = WalBatch::default();
    batch
        .push(
            WalOpKind::Upsert,
            |b| b.push(11),
            |b| b.extend_from_slice(&[12, 13]),
        )
        .unwrap();
    for force_tombstone in [false, true] {
        batch
            .push(
                WalOpKind::Delete { force_tombstone },
                |b| b.push(14),
                |_| panic!("encoded tombstone value"),
            )
            .unwrap();
    }
    batch
}

fn encode(key: &[u8], body: &[u8]) -> Vec<u8> {
    let mut frame = Vec::new();
    append_record_frame(
        &mut frame,
        1,
        9,
        WalOpKind::Batch,
        &mut |buf| buf.extend_from_slice(key),
        &mut |buf| buf.extend_from_slice(body),
    );
    frame
}

#[test]
fn format_one_streams_checked_subrecords_under_one_lsn_and_cpr_version() {
    let dir = Temp::new();
    let batch = body();
    let frame = encode(&[], batch.body());
    assert_eq!(&frame[..4], &[0x4c, 0x57, 0x52, 4]);
    assert_eq!(&frame[4..8], &9u32.to_le_bytes());
    assert_eq!(&frame[8..16], &1u64.to_le_bytes());
    assert_eq!(&frame[16..20], &[0; 4]);
    assert_eq!(&frame[20..24], &36u32.to_le_bytes());
    assert_eq!(&frame[24..28], &3u32.to_le_bytes());
    assert_eq!(frame.len(), 36 + 32);
    let opened = dir.writer();
    assert_eq!(opened.enqueue_batch(9, &batch), 1);
    assert_eq!(opened.durable_lsn(), 0);
    assert_eq!(opened.sync().unwrap(), 1);
    drop(opened);
    let raw = fs::read(dir.segment()).unwrap();
    assert_eq!(&raw[..SEGMENT_HEADER_BYTES], &encode_segment_header(0));
    assert_eq!(&raw[SEGMENT_HEADER_BYTES..], frame);
    let mut applied = Vec::new();
    let replay = dir
        .scan()
        .unwrap()
        .replay(None, 0, &mut |record, replay| {
            assert!(replay);
            assert_eq!((record.lsn, record.op_version), (1, 9));
            applied.push((record.kind, record.key.to_vec(), record.value.to_vec()));
            Ok(())
        })
        .unwrap();
    assert_eq!(replay.replayed_records, 3);
    assert_eq!(
        applied,
        [
            (WalOpKind::Upsert, vec![11], vec![12, 13]),
            (
                WalOpKind::Delete {
                    force_tombstone: false
                },
                vec![14],
                vec![]
            ),
            (
                WalOpKind::Delete {
                    force_tombstone: true
                },
                vec![14],
                vec![]
            ),
        ]
    );
    for (committed, skip) in [(Some(9), 0), (None, 1)] {
        let replay = dir
            .scan()
            .unwrap()
            .replay(committed, skip, &mut |_, replay| {
                assert!(!replay, "partially applied skipped frame");
                Ok(())
            })
            .unwrap();
        assert_eq!(replay.replayed_records, 0);
        assert_eq!(replay.min_next_version, Some(10));
    }
}

#[test]
fn every_torn_prefix_and_every_corrupt_payload_byte_replays_zero_subrecords() {
    let dir = Temp::new();
    let frame = encode(&[], body().body());
    let check = |suffix: &[u8]| {
        let mut raw = encode_segment_header(0).to_vec();
        raw.extend_from_slice(suffix);
        fs::write(dir.segment(), raw).unwrap();
        let open = dir.scan().unwrap();
        assert_eq!(open.durable_lsn, 0);
        let r = open
            .replay(None, 0, &mut |_, _| panic!("torn sub-record was applied"))
            .unwrap();
        assert_eq!(r.replayed_records, 0);
        open.finish(None).unwrap();
        assert_eq!(
            fs::metadata(dir.segment()).unwrap().len(),
            SEGMENT_HEADER_BYTES as u64
        );
    };
    for len in 0..frame.len() {
        check(&frame[..len]);
    }
    for i in 24..frame.len() {
        let mut corrupted = frame.clone();
        corrupted[i] ^= 1;
        check(&corrupted);
    }
}

#[test]
fn malformed_bodies_with_valid_crc_fail_closed_even_in_the_final_segment() {
    let dir = Temp::new();
    let valid = body().body().to_vec();
    let mut cases = vec![encode(b"key", &valid), encode(&[], &[0; 4])];
    for len in 0..valid.len() {
        cases.push(encode(&[], &valid[..len]));
    }
    for (index, replacement) in [(4, 4), (4, 5), (4, 0xff), (21, 1), (0, 1), (0, 4)] {
        let mut bad = valid.clone();
        bad[index] = replacement;
        cases.push(encode(&[], &bad));
    }
    for frame in cases {
        assert!(matches!(decode_next_frame(&frame), FrameScan::Corrupt(_)));
        let mut bytes = encode_segment_header(0).to_vec();
        bytes.extend_from_slice(&frame);
        fs::write(dir.segment(), &bytes).unwrap();
        assert_eq!(dir.scan().err().unwrap().kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::read(dir.segment()).unwrap(), bytes);
    }
}

#[test]
fn a_change_after_open_is_detected_before_the_first_apply() {
    let dir = Temp::new();
    let mut raw = encode_segment_header(0).to_vec();
    let open = dir.writer();
    open.enqueue_batch(9, &body());
    open.sync().unwrap();
    drop(open);
    for checksum_valid in [true, false] {
        raw.truncate(SEGMENT_HEADER_BYTES);
        raw.extend_from_slice(&encode(&[], body().body()));
        fs::write(dir.segment(), &raw).unwrap();
        let open = dir.scan().unwrap();
        let mut bad = body().body().to_vec();
        bad[0] = 2;
        let mut damaged = encode(&[], &bad);
        if !checksum_valid {
            damaged[25] ^= 8;
        }
        raw.truncate(SEGMENT_HEADER_BYTES);
        raw.extend_from_slice(&damaged);
        fs::write(dir.segment(), &raw).unwrap();
        assert!(
            open.replay(None, 0, &mut |_, _| panic!("applied an invalid batch"))
                .is_err()
        );
        drop(open);
    }
}

#[test]
fn interrupted_rotation_and_failed_suffix_removal_preserve_the_torn_boundary() {
    let dir = Temp::new();
    let spare = dir.0.join("wal.0000000000000001.log");
    let mut active = encode_segment_header(0).to_vec();
    active.extend_from_slice(&encode(&[], body().body()));
    let good_end = active.len();
    active.extend_from_slice(b"torn");
    fs::write(dir.segment(), &active).unwrap();
    fs::write(&spare, [0; SEGMENT_HEADER_BYTES]).unwrap();

    let scan = dir.scan().unwrap();
    assert_eq!(scan.outcome, WalRecoveryOutcome::Repaired);
    assert_eq!(scan.truncated_from_lsn, Some(2));
    let replay = scan.replay(None, 0, &mut |_, _| Ok(())).unwrap();
    assert_eq!(replay.replayed_records, 3);
    // Fail the unlink after validation. The active file must still show
    // the original break until the suffix has been durably removed.
    fs::remove_file(&spare).unwrap();
    fs::create_dir(&spare).unwrap();
    assert!(scan.finish(None).is_err());
    assert_eq!(fs::read(dir.segment()).unwrap(), active);
    fs::remove_dir(&spare).unwrap();
    fs::write(&spare, []).unwrap();
    drop(dir.writer());
    assert!(!spare.exists());
    assert_eq!(fs::read(dir.segment()).unwrap(), &active[..good_end]);
    assert_eq!(dir.scan().unwrap().outcome, WalRecoveryOutcome::Clean);
}

#[test]
fn sorted_stripes_deduplicate_boundaries_and_drop_syncs_only_healthy_engines() {
    assert_eq!(size_of::<WalStripeMask>(), 32);
    let dir = Temp::new();
    let open = dir.writer();
    let hashes = [255, 0, 64, 128, 192, 63, 256, 511];
    let mut mask = WalStripeMask::default();
    for hash in hashes {
        mask.insert(hash);
    }
    {
        let mut guards = open.lock_stripes(&mask);
        for hash in hashes {
            assert_eq!(guards.sequence(hash), 0);
        }
        guards.record_publication();
    }
    for hash in hashes {
        assert_eq!(*open.lock_stripe(hash), 1);
    }
    assert_eq!(*open.lock_stripe(1), 0);
    assert_eq!(open.enqueue_batch(1, &body()), 1);
    drop(open);
    assert_eq!(dir.scan().unwrap().durable_lsn, 1);
    let unwinding = Temp::new();
    let result = std::panic::catch_unwind(|| {
        let open = unwinding.writer();
        open.enqueue_batch(1, &body());
        panic!("simulate unwinding");
    });
    assert!(result.is_err());
    assert_eq!(unwinding.scan().unwrap().durable_lsn, 0);
}
