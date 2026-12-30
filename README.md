# RasterKV

[![Crates.io](https://img.shields.io/crates/v/rasterkv.svg)](https://crates.io/crates/rasterkv)
[![docs.rs](https://img.shields.io/docsrs/rasterkv)](https://docs.rs/rasterkv)
[![CI](https://img.shields.io/github/actions/workflow/status/wayslog/rasterkv/ci.yml?branch=main&label=CI)](https://github.com/wayslog/rasterkv/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/wayslog/rasterkv/badges/coverage.json)](https://github.com/wayslog/rasterkv/actions/workflows/coverage.yml)
[![Sanitizers](https://img.shields.io/github/actions/workflow/status/wayslog/rasterkv/sanitizers.yml?branch=main&label=sanitizers)](https://github.com/wayslog/rasterkv/actions/workflows/sanitizers.yml)
[![Nightly Fuzz](https://img.shields.io/github/actions/workflow/status/wayslog/rasterkv/fuzz-nightly.yml?branch=main&label=fuzz)](https://github.com/wayslog/rasterkv/actions/workflows/fuzz-nightly.yml)
[![MSRV](https://img.shields.io/crates/msrv/rasterkv.svg)](https://github.com/wayslog/rasterkv/blob/main/rust-toolchain.toml)
[![License: MIT](https://img.shields.io/crates/l/rasterkv.svg)](https://github.com/wayslog/rasterkv/blob/main/LICENSE)

RasterKV implements the FASTER single-store contract in Rust with inline fixed-size and variable-size records, session-level epoch protection, Pending operations, CPR fold-over checkpoints, recovery, compaction, index growth, and an optional read cache. F2 adds a hot store, a cold data log, and a disk-backed cold index. In-place concurrency belongs to the value type. The C++ reference is commit `321d872eabda6a0345c8bd76419f89723ed864ae`.

## Quick start

Add [`rasterkv`](https://crates.io/crates/rasterkv) to a project using Rust **1.98.1** or newer.

```sh
cargo add rasterkv
```

Write and read a byte string in an in-memory store.

```rust
use rasterkv::prelude::*;

fn main() {
    let store = FasterKv::<SpanByteKey, SpanByte>::new(StoreConfig::default());
    let mut session = store.start_session();
    let mut put = BytesUpsert::<SpanByte>::new(b"hello", b"world");
    assert_eq!(session.upsert(&mut put, 1), Status::Ok);
    let mut get = BytesRead::<SpanByte>::new(b"hello");
    assert_eq!(session.read(&mut get, 2), Status::Ok);
    assert_eq!(get.bytes(), Some(b"world".as_slice()));
}
```

The [prelude](https://docs.rs/rasterkv/latest/rasterkv/prelude/) includes single-store types and operation traits. For F2, add `use rasterkv::{F2Config, F2Kv};`.
Install the optional checkpoint inspector with `cargo install rasterkv --locked --bin raster-inspect`.

## Building from source

The repository pins Rust **1.98.1** in `rust-toolchain.toml` and CI. CI runs across Linux (`ubuntu-24.04`), macOS (`macos-15`), and Windows (`windows-latest`), including native Windows IOCP `FileDevice` (`direct = true`), Linux `--features io_uring` `IoUringDevice`, opt-in `--features stats` telemetry (with `serde::Serialize`, `LatencyHistogram`, and `MaintenanceStats`), opt-in `--features tracing` structured cold-path events (target `rasterkv`), Miri safety verification, ThreadSanitizer concurrency checks, and `>= 95%` LLVM code coverage gates. C++ benchmark comparisons run on Linux. Configuration parsing uses Serde and TOML.

Zero-`unsafe` inline variable-length records are provided via `SpanByteKey`, `SpanByte`, `AtomicSpanByte`, and `BytesRead`/`BytesUpsert`/`BytesRmw`/`BytesDelete`. Sessions provide runtime-agnostic `complete_pending_wait` and `complete_pending_future` adapters, and offline checkpoint verification is provided via `raster-inspect [--json] <path>`.

```sh
cargo test --locked
cargo test --locked --release
cargo run --locked --example basic
cargo run --locked --example variable
cargo run --locked --example write_batch
cargo run --locked --example async_pending
cargo run --locked --example cpr_recovery
cargo run --locked --example log_scan
cargo run --locked --example online_maintenance
cargo run --locked --example custom_types
cargo run --locked --features stats --example observability
cargo run --locked --example f2_tiered
cargo run --locked --bin raster-inspect -- --help
```

## Write batches

Use `Session::write` or `F2Session::write` to submit a `WriteBatch` with one serial number. A checkpoint includes the entire batch or none of it. On a WAL-enabled store the default policy waits for a single compound WAL frame to become durable. Readers can observe individual keys during publication (Read Committed).

The [write batch example](examples/write_batch.rs) shows save points, same-key updates, `WalWriteMode::Buffered`, explicit `sync_wal()`, and recovery. A pending submission owns its input, so you can immediately reuse the builder with `clear()`. Drive completion on the submitting session and check the final `BatchHandle::status()`.

## Recovering a damaged WAL

`FasterKv::open_with_wal`, `FasterKv::with_device_and_wal`, and `F2Kv::open_with_wal` default to `Strict`. They can truncate a torn or checksum-failing frame and everything after it in the final segment. Interior damage or a missing required segment stops the open.

To salvage the longest contiguous prefix after a verified checkpoint (or from LSN 1), back up the WAL directory first and pass this configuration for one open. **Point-in-time recovery can permanently discard acknowledged writes.** It stops at the first gap the checkpoint cannot cover and never splits a write batch.

```rust
use rasterkv::{WalConfig, WalRecoveryMode};

let wal = WalConfig {
    recovery_mode: WalRecoveryMode::PointInTime,
    ..WalConfig::default()
};
```

Inspect `WalRecoverySummary::outcome` before returning the store to service. `Repaired` means recovery removed damaged history. `CheckpointOnly` means only the verified checkpoint survived. `truncated_from_lsn` identifies the first expected LSN at the break when known. A subsequent healthy open reports `Clean`.

The crash and power-loss guarantee for synchronized writes excludes media corruption and external file loss. A whole missing final segment can look like clean EOF. See [WAL recovery rules](docs/adr/0010-sidecar-group-commit-wal.md) for the detection limits and checkpoint requirements.

## Custom operation contexts

The smallest operation context implements `KeyContext` plus the operation traits it needs.

```rust
use rasterkv::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone)]
struct Put { key: u64, value: u64 }
// SAFETY: the context owns a complete, immutable integer key.
unsafe impl KeyContext<u64> for Put {
    fn key(&self) -> &u64 { &self.key }
}
// SAFETY: new values are fully initialized; shared updates use an atomic store.
unsafe impl UpsertContext<u64, AtomicU64> for Put {
    fn put(&mut self, slot: ValueSlot<'_, AtomicU64>) {
        slot.write(AtomicU64::new(self.value));
    }
    fn put_atomic(&mut self, value: &AtomicU64) -> bool {
        value.store(self.value, Ordering::Relaxed);
        true
    }
}
```

A session protects log memory until its next `refresh`. Call `refresh` periodically and use `complete_pending` to finish asynchronous operations. A Pending operation owns a clone of its context; consume its result through `on_complete`, not the original context. Log keys and values are bytewise-relocatable data and never run destructors. Variable types report their allocation size and initialize their inline payload through `ValueSlot`. Key, Value, KeyContext and the mutation contexts require unsafe implementations with explicit layout, initialization and synchronization obligations.

`compact` returns completed progress and a separate optional checkpoint result. Inspect `result.checkpoint` when a checkpoint was requested; a checkpoint failure does not roll back completed copying or truncation.

- [Minimal fixed-size example](https://github.com/wayslog/raster/blob/main/examples/basic.rs)
- [Minimal variable-value example](https://github.com/wayslog/raster/blob/main/examples/variable.rs)
- [Disk spill, ReadCache, and async Pending adapters](https://github.com/wayslog/raster/blob/main/examples/async_pending.rs)
- [Concurrent CPR checkpoint, offline inspect, and session recovery](https://github.com/wayslog/raster/blob/main/examples/cpr_recovery.rs)
- [Sequential, prefetched, and concurrent log scanning](https://github.com/wayslog/raster/blob/main/examples/log_scan.rs)
- [Online index growth, session pause/resume, and compaction](https://github.com/wayslog/raster/blob/main/examples/online_maintenance.rs)
- [Custom inline Key/Value types, operation options, and Device wrapper](https://github.com/wayslog/raster/blob/main/examples/custom_types.rs)
- [Structural diagnostics and opt-in runtime telemetry (`--features stats`)](https://github.com/wayslog/raster/blob/main/examples/observability.rs)
- [API and configuration contract](https://github.com/wayslog/raster/blob/main/docs/03-功能与API契约.md)
- [Architecture and terminology](https://github.com/wayslog/raster/blob/main/CONTEXT.md)
- [Implementation and acceptance plan](https://github.com/wayslog/raster/blob/main/docs/06-变长键值与收尾计划.md)
- [Review fixes and renewed acceptance](https://github.com/wayslog/raster/blob/main/docs/07-审查修复与重新验收.md)
- [Benchmark pairs and results](https://github.com/wayslog/raster/blob/main/tools/performance/README.md)
- [Production operations and troubleshooting runbook](https://github.com/wayslog/raster/blob/main/docs/12-生产运维与排障手册.md)
- [Test coverage and fault-propagation matrix](https://github.com/wayslog/raster/blob/main/docs/13-测试覆盖率.md)
- [Document index](https://github.com/wayslog/raster/blob/main/docs/README.md)

## F2

`F2Kv::open` opens tiered hot/cold storage using `F2Config` (supporting buffered `FileDevice`, Linux `O_DIRECT`, Windows IOCP `FILE_FLAG_NO_BUFFERING`, and Linux `IoBackend::IoUring`). Run the counter example twice against the same directory to exercise checkpoint and reopen.

```sh
cargo run --example f2 -- /tmp/raster-f2-example
```

`F2Config::from_toml_str` and `from_toml_file` accept `[f2]`, `[f2.hot]`, and `[f2.cold]` tables (while `StoreConfig::from_toml_*` remains single-store only and explicitly rejects `[f2]`). Set the root with `f2.filepath` and choose separate child directories with each layer's `filepath`. Configure the hot log and index under `f2.hot.hlog` and `f2.hot.index`. Configure the cold data log under `f2.cold.hlog` and the disk-backed index under `f2.cold.index`. The cold index uses 32 slots per block. Its `table_size` sizes the in-memory hash table, and its `in_mem_size_mb` sets the memory window for index blocks. Each layer can set an optional `hlog.compaction` budget.

Joint checkpoints support both quiescent (`F2Kv::checkpoint(&mut self)`, requiring drained sessions and stopped background compaction) and concurrent non-blocking (`F2Kv::checkpoint_async` / `checkpoint_async_with_wait`, running alongside active `F2Session`s and background `AutoCompaction` with an optional lazy compaction window) modes. On reopen, obtain the token with `latest_checkpoint`, then call `recover` before starting sessions. `continue_session` returns the serial recorded for a recovered session (`SessionHistory` carries forward un-resumed recovered sessions alongside completed sessions up to the configurable `F2Config::max_completed_sessions` cap, defaulting to 1,024, with eviction telemetry exposed via `F2Kv::session_history_evictions()`). The catalog keeps the current and previous complete generations and cleans up retired or orphan checkpoint directories after commit; uncheckpointed compacted segments and the cold index prefix are reclaimed safely via slow-path session pinning. When `hot_read_cache` is enabled, cold-store read hits are cached in the hot read cache (`in_cold_hlog`). Recovering the previous token makes it current before new writes can reuse log space. See [ADR 0004](https://github.com/wayslog/raster/blob/main/docs/adr/0004-f2-quiescent-checkpoints.md) for the joint checkpoint and catalog design.

- [Minimal F2 counter example](https://github.com/wayslog/raster/blob/main/examples/f2.rs)
- [F2 TOML configuration, hot-to-cold migration, and concurrent joint checkpoint](https://github.com/wayslog/raster/blob/main/examples/f2_tiered.rs)
- [Paired F2 benchmark driver](https://github.com/wayslog/raster/blob/main/examples/f2_bench.rs)

F2 devices are configured through `F2Config` / `DeviceOptions`, supporting buffered `FileDevice` (`direct = false`), `O_DIRECT` (Linux) or Windows IOCP `FILE_FLAG_NO_BUFFERING` (`direct = true`), and Linux `IoBackend::IoUring` (`--features io_uring`).

## License

Licensed under the [MIT License](https://github.com/wayslog/raster/blob/main/LICENSE). Portions of the algorithms, constants, and design contracts are derived from [Microsoft FASTER](https://github.com/microsoft/FASTER) (MIT License).
