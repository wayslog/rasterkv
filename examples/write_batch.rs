//! Submit a reusable byte batch, flush its single WAL frame and reopen it.
//! Run with `cargo run --locked --example write_batch`.

mod example_support;

use example_support::{TempDir, read_session_bytes};
use rasterkv::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = TempDir::from_args_or_temp("rasterkv-write-batch");
    let config = StoreConfig {
        filepath: Some(dir.path().to_owned()),
        index_buckets: 256,
        log: LogConfig {
            page_bits: 12,
            memory_pages: 8,
            mutable_fraction: 0.5,
        },
        ..StoreConfig::default()
    };
    let wal = WalConfig {
        pre_allocate: false,
        ..WalConfig::default()
    };
    let durable = {
        let (store, _) =
            FasterKv::<SpanByteKey, SpanByte>::open_with_wal(config.clone(), wal.clone())?;
        let mut session = store.start_session();
        let mut batch = WriteBatch::with_capacity(128);
        batch.put("order/7/status", "packed");
        batch.put("order/7/items", [2]);
        batch.rmw("order/7/items", [1], |v| vec![v[0] + 1]);
        batch.set_save_point();
        batch.delete("order/7/status");
        batch.rollback_to_save_point()?;

        let options = WriteOptions::new().with_wal_mode(WalWriteMode::Buffered);
        let submission = session.write_with_options(&mut batch, 1, options)?;
        batch.clear();
        if submission.is_pending() {
            session.complete_pending_wait(None);
        }
        assert_eq!(submission.status(), Status::Ok);
        // Buffered completion makes the changes visible. Explicitly establish
        // the durable boundary before acknowledging the order.
        store.sync_wal()?
    };

    let (store, recovery) = FasterKv::<SpanByteKey, SpanByte>::open_with_wal(config, wal)?;
    assert_eq!(recovery.durable_lsn, durable);
    let mut session = store.start_session();
    let status = read_session_bytes(&mut session, b"order/7/status", 1).unwrap();
    let items = read_session_bytes(&mut session, b"order/7/items", 2).unwrap();
    assert_eq!(status, b"packed");
    assert_eq!(items, [3]);
    println!(
        "Recovered order 7 with {} items at WAL LSN {durable}",
        items[0]
    );
    Ok(())
}
