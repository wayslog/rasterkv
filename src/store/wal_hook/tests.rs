use super::*;

#[test]
fn status_to_io_error_maps_all_error_categories() {
    assert_eq!(
        status_to_io_error(Status::Corruption, "ctx").kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        status_to_io_error(Status::NotFound, "ctx").kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(
        status_to_io_error(Status::InvalidArgument, "ctx").kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        status_to_io_error(Status::OutOfMemory, "ctx").kind(),
        io::ErrorKind::OutOfMemory
    );
    assert_eq!(
        status_to_io_error(Status::IoError, "ctx").kind(),
        io::ErrorKind::Other
    );
    assert_eq!(map_status(Ok(7u32), "ctx").unwrap(), 7);
    assert_eq!(
        map_status::<u32>(Err(Status::Corruption), "ctx")
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn wal_constructors_sync_every_missing_ancestor() {
    use crate::device::NullDevice;
    use crate::device::segment_cache::capture_synced_dirs;
    use crate::log::LogConfig;
    use std::fs;

    let root = std::env::temp_dir().join(format!("raster-wal-hook-{}", Guid::new()));
    fs::create_dir_all(&root).unwrap();
    let root_canon = root.canonicalize().unwrap();
    let small_log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };

    // 1) `FasterKv::open_with_wal` with separate `filepath`, `checkpoint_dir`, and `WalConfig::dir`
    //    durably syncs every missing ancestor directory + existing parent BEFORE opening devices.
    let fp = root.join("s1/s2/store");
    let ck = root.join("c1/c2/ckpt");
    let wd = root.join("w1/w2/wal");
    let (res, synced_single) = capture_synced_dirs(|| {
        FasterKv::<u64, u64>::open_with_wal(
            StoreConfig {
                index_buckets: 64,
                filepath: Some(fp.clone()),
                checkpoint_dir: Some(ck.clone()),
                log: small_log,
                ..StoreConfig::default()
            },
            WalConfig {
                dir: Some(wd.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
                ..WalConfig::default()
            },
        )
    });
    let (store, _) = res.unwrap();
    for expected in [
        root_canon.clone(),
        root.join("s1").canonicalize().unwrap(),
        root.join("s1/s2").canonicalize().unwrap(),
        fp.canonicalize().unwrap(),
        root.join("c1").canonicalize().unwrap(),
        root.join("c1/c2").canonicalize().unwrap(),
        ck.canonicalize().unwrap(),
        root.join("w1").canonicalize().unwrap(),
        root.join("w1/w2").canonicalize().unwrap(),
        wd.canonicalize().unwrap(),
    ] {
        assert!(
            synced_single.contains(&expected),
            "missing durable sync for {}",
            expected.display()
        );
    }
    drop(store);

    // 2) Sync missing checkpoint directories even with a custom device.
    let dev_ck = root.join("d1/d2/ckpt");
    let dev_wd = root.join("dw1/wal");
    let (dev_res, synced_dev) = capture_synced_dirs(|| {
        FasterKv::<u64, u64>::with_device_and_wal(
            StoreConfig {
                index_buckets: 64,
                filepath: None,
                checkpoint_dir: Some(dev_ck.clone()),
                log: small_log,
                ..StoreConfig::default()
            },
            Arc::new(NullDevice),
            WalConfig {
                dir: Some(dev_wd.clone()),
                segment_bytes: 64 * 1024,
                pre_allocate: false,
                ..WalConfig::default()
            },
        )
    });
    let (dev_store, _) = dev_res.unwrap();
    assert!(synced_dev.contains(&root.join("d1").canonicalize().unwrap()));
    assert!(synced_dev.contains(&dev_ck.canonicalize().unwrap()));

    drop(dev_store);
    fs::remove_dir_all(&root).unwrap();
}
