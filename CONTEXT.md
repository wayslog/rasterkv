# RasterKV domain terminology

RasterKV is a Rust implementation of FASTER that follows the FASTER C++ contract. Terms below match the upstream concepts.

## Language

**Store (RasterKV):** The complete keyspace, hash index, hybrid log, and checkpoint history. Do not call it a session.

**Session:** A thread's execution context against the store. It holds epoch protection, the serial number, the current phase and version, and its pending and retry queues. A session must call `refresh` periodically; an unrefreshed session blocks memory reclamation and phase changes.

**Serial number:** The monotonic operation identifier supplied by the caller within one session. CPR checkpoints record per-session serial numbers as the recovery boundary.

**Status:** The result of an operation: `Ok`, `Pending`, `NotFound`, `Aborted`, `OutOfMemory`, `IoError`, `Corruption`, or `InvalidArgument`. `Pending` means the operation context was copied into the session and completes later through `complete_pending`.

**Epoch protection:** The light-epoch mechanism (`LightEpoch`) that defers reclamation (page eviction, index growth, buffer reuse) until every protected session has moved past the epoch in which the resource was retired. Supports configurable user session slots (`max_sessions`, default `MAX_SESSIONS = 128`, up to `MAX_CONFIGURABLE_SLOTS = 4096`), 64 dedicated internal helper slots (`HELPER_SLOTS`) disjoint from user slots, tear-free seqlock GUIDs for `epoch_diagnostics` / `pending_phase_sessions`, non-panicking bounded-wait admission (`try_start_session_timeout`), and RAII `PausedSession` / `PausedF2Session` (`pause()` / `resume()`) to detach idle pooled sessions.

**Log address:** A 48-bit location in the hybrid-log address space, composed of a page number and an offset within the page. It is not a memory pointer.

**Hybrid log:** The address-ordered record space with a mutable in-memory tail, a read-only in-memory region, and a stable on-disk region. Boundaries are the begin, head, read-only, and tail addresses.

**Record:** An 8-byte `RecordInfo` header (previous address, checkpoint version, invalid, tombstone, final bits) followed by the inline key and value, padded to `Layout::<K, V>::RECORD_ALIGN = max(8, align_of::<K>(), align_of::<V>())` (up to `FIRST_VALID_OFFSET = 64` bytes, natively supporting `u128`/`i128` and 32/64-byte aligned types). Built-in safe variable-length inline types (`SpanByteKey`, `SpanByte`, `AtomicSpanByte`) and zero-`unsafe` contexts (`BytesRead`, `BytesUpsert`, `BytesRmw`, `BytesDelete`) are provided alongside scalar and `[u8; N]` implementations. A complete record fits in one log page.

**Key context:** The operation's key view. A shallow context may own external request bytes and provide hashing, equality, allocation size, and deep writing without materializing a complete inline key.

**Value slot:** Exclusive unpublished storage supplied to the context for initializing a new value. It includes the fixed header and any inline payload.

**In-place update:** An update applied directly to a record in the mutable region. Concurrency safety of in-place updates is the responsibility of the value type.

**Tombstone:** A record that marks a key as deleted and masks older records.

**CPR checkpoint:** A concurrent prefix-recovery checkpoint of the index, the hybrid log, or both, using the phases Prepare, InProgress, WaitPending, WaitFlush, PersistenceCallback, and Rest.

**Group-commit WAL (`WalConfig`, `WalCodec`, `ADR-0010`):** An optional sidecar Write-Ahead Log (`FasterKv::open_with_wal`, `FasterKv::with_device_and_wal`, `F2Kv::open_with_wal`) providing `RPO = 0` across crashes and power loss for writes acknowledged after synchronization, without altering C++ FASTER on-disk checkpoint or HLog formats (`ADR-0009`). By default, mutations serialize per-key post-images (`Upsert` / `Delete`) into CRC32C-checked frames (`RASTWSEG` / `RWL`) and wait outside locks and epoch protection for a Leader-Follower batch `fdatasync` (`sync_data` on pre-allocated segments) before returning `Status::Ok`. Checkpoints record CPR version and LSN cuts in `<wal_dir>/manifest` (`RASTERW1`) and prune older WAL segments only after checkpoint publication (after Phase 2 in `F2Kv`). Built-in scalar, atomic, `[u8; N]`, and `SpanByte*` types implement `WalCodec` automatically. Custom `Key` and `Value` types used without WAL do not need to implement `WalCodec`.

**WAL checkpoint cut:** The LSN boundary captured before a checkpoint starts, flushed durable before checkpoint publication, and recorded into the WAL manifest only after publication so older WAL segments can be pruned safely. _Avoid_: WAL checkpoint, auto checkpoint cut.

**WAL recovery mode:** The policy for handling damaged WAL history. Strict recovery limits automatic repair to the final segment, while point-in-time recovery can also discard a damaged suffix starting in an earlier segment.

**Contiguous WAL prefix:** An uninterrupted sequence of complete, valid frames with consecutive segment numbers and LSNs. It starts immediately after a verified WAL checkpoint cut or, without a checkpoint, at LSN 1 in segment 0.

**WAL gap:** A break in the required sequence of WAL segments or LSNs. Losing entire trailing segments leaves no detectable gap when the remaining history is contiguous and still satisfies the checkpoint's retention requirements.

**WAL truncation point:** The first expected LSN in a WAL suffix discarded during recovery. A clean end of log, including unused preallocated space, has no truncation point.

**Checkpoint-only recovery:** Recovery from a verified checkpoint when WAL damage leaves no contiguous prefix after the WAL checkpoint cut. The first new write takes the LSN immediately after the cut.

**WAL recovery marker:** A frame at a nonzero WAL checkpoint cut that records a completed checkpoint-only recovery. It carries no mutation and consumes no new LSN.

**WAL recovery outcome:** The result of a successful open, indicating whether the WAL needed no repair, was repaired while retaining a contiguous prefix, or required checkpoint-only recovery.

**Write batch:** An ordered multi-key mutation unit (`Put`, `Delete`, `RMW`) that folds same-key operations, runs under one session serial number and CPR checkpoint version, persists atomically as a single compound WAL frame when logging is requested on a WAL-enabled store, and exposes Read-Committed runtime visibility. _Avoid_: transaction, snapshot batch.

**Compaction:** Copying live records from the beginning of the log to the tail so that the log begin address can advance.

**Compaction assistance:** A writer above a configured log budget claims a bounded page batch from the active compaction. All page owners must finish their pending copies before truncation.

**Compaction result:** Completed copy and truncation progress plus a separate optional checkpoint outcome. A failed checkpoint does not undo a completed compaction.

**Shift begin address:** Making the oldest part of the log invalid and reclaimable.

**Read cache:** An optional in-memory log-structured cache of records read from disk, addressed via bit 47 (`readcache` tag) in hash index entries. Reads check cached records before issuing disk I/O; updates invalidate or supersede cached entries, and eviction reclaims the oldest cached pages. In F2, `hot.read_cache` also caches cold-store read hits using the `in_cold_hlog` record flag so cached cold records survive hot-log truncation while still being superseded by hot writes or tombstones.

**F2 (`F2Kv`):** A two-tier hot/cold store pairing a hot `FasterKv` (in-memory hash index with a post-recovery 64-group bucket occupancy mask that skips empty hot stripes, hot hybrid log, optional read cache) with a `ColdStore`. Reads check hot before cold (hot tombstones block cold fallback; cold hits populate `hot.read_cache` with `in_cold_hlog` when enabled), upserts and forced-tombstone deletes write to hot, cross-tier RMW promotes cold values into hot (reusing session-local 64-byte-aligned cold value buffers and deferring hot slot creation when the hot chain is empty), and hot/cold compaction migrates live records, compacts the `ColdIndex` prefix, and truncates uncheckpointed segments safely via slow-path session pinning (`ReclaimTracker`) and cold-index read-floor tracking.

**Hot reservation:** The hot-tier hold carried across a cold lookup during a cross-tier RMW so the eventual promotion preserves hot-log boundaries and CPR checkpoint consistency. _Avoid_: routed RMW placeholder, external pending slot.

**Cold store (`ColdStore`):** The cold tier of F2, combining a `ColdIndex` with a cold data hybrid log (`FasterKv` whose internal hash table is bypassed in favor of `ColdIndex`). Its sessions park epoch slots between index and data operations so neither log pins the other's reclamation. Under direct I/O or `io_uring`, both `ColdIndex` and `ColdStore` maintain bounded in-memory physical-offset caches (`ColdBlocks`, `1/32` of each log window clamped to `[4 KiB, 8 MiB]`) that coalesce overlapping in-flight reads, retain flushed pages, adaptively widen or prefetch strided reads, and compress sparse/equidistant 320-byte `ColdIndex` chunks (`PackedBlock`) and low-entropy fixed-stride cold data blocks (`Columns`) strictly in RAM without altering on-disk formats.

**Cold index (`ColdIndex`):** A disk-backed hash index that stores fixed-size 320-byte C++-compatible chunk records (`8B RecordInfo + 16B ChunkKey + 40B pad + 256B alignas(64) [AtomicU64; 32] Chunk`, with 3-bit `pos.tag = slot & 7` in bits `48..50`) inside a nested `FasterKv` whose `ht.dat` serializes 8-entry 3-bit-tag `ColdLogIndexHashBucket` buckets on disk while keeping Rust's 7-entry + overflow pointer `Bucket` in RAM. Cold lookups may incur index-chunk disk I/O before reading the cold data log.

**Joint checkpoint (F2):** An all-or-nothing checkpoint of the hot store (`<root>/hot`), cold data store (`<root>/cold`), cold index (`<root>/cold/cold-index`), and user-session serials under one shared `Guid` token across all three stores (persisting user session records to both `hot` and `cold` CPR directories so C++ `F2Kv::ContinueSession` works directly), with optional two-generation catalog tracking (`f2-checkpoints`) when `config.root` is configured and zero-step direct discovery/recovery of catalog-less C++ `F2Kv` stores (`ADR-0009`). Both quiescent (`F2Kv::checkpoint(&mut self)`, requiring drained sessions) and concurrent non-blocking (`F2Kv::checkpoint_async(&self, lazy, callback)` / `checkpoint_async_with_wait`, running across active `F2Session`s and background `AutoCompaction` with an optional 2-second lazy compaction window, `F2CheckpointPhase` state machine, and per-session `LogCallback` delivery on `refresh()`/`complete_pending()`) modes share atomic `FloorState` (`min(retained, in_flight)`) truncation protection and post-commit cleanup. `SessionHistory` carries forward un-resumed recovered sessions alongside completed sessions up to the configurable `F2Config::max_completed_sessions` cap (default `1,024`, eviction count exposed via `F2Kv::session_history_evictions()` and `F2Stats::session_history_evictions`), clearing only `seq < snapshot_seq` completed entries after publication so sessions that drop during an in-flight concurrent checkpoint are preserved. Single-store `FasterKv` and standalone `ColdStore` auto-remove failed checkpoint token directories and expose `prune_checkpoints_except`.

**Device backends:** `Device` implementations include `NullDevice`, cross-platform `FileDevice` (`IoBackend::ThreadPool`: buffered caller-side/worker-pool `FileExt` I/O on Unix — with `O_DIRECT` on Linux when `direct = true` — and synchronous `FileExt` buffered I/O when `direct = false` or native Win32 IOCP with `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` when `direct = true` on Windows), and the Linux-only opt-in `--features io_uring` `IoUringDevice` (`IoBackend::IoUring`, sharded across 4 submission/completion rings of 256 slots with per-ring 4 KiB `IORING_OP_READ_FIXED` registered read buffers, shared `eventfd` adaptive notification muting, and zero-copy `read_slice_async` / `read_chunks_async` streaming). All file-backed stores share `DeviceOptions` (`pre_allocate`, `direct`, `segment_bits`, `io_threads`, `io_backend`, `max_pending_ios`, `max_open_segments`) and `AlignedBufferPool` (including multi-stream `ReadWindow` sharing) for sector-aligned direct I/O.

**Statistics & observability (`--features stats`, `--features tracing`):** Always-available structural snapshots (`IndexStats` via `FasterKv::index_stats` / `F2Kv::hot_index_stats`) are distinct from compile-time opt-in `--features stats` telemetry (`StoreStats`, `F2Stats`, `ColdStoreStats`, `ColdIndexOpStats`, `HashIndexOpStats`, `ReadCacheStats`, `LatencyHistogram`, `MaintenanceStats`—all deriving `serde::Serialize` and gated by `enable_stats_collection()` / `disable_stats_collection()`—plus always-active-when-compiled `IoStats` on `FileDevice` and `IoUringDevice`). Optional `--features tracing` emits structured operational events on cold paths (direct-I/O fallbacks, flush errors, CPR transitions, checkpoints, compactions, and index growth) with zero overhead when disabled. Runtime-agnostic async completion is provided via `complete_pending_wait` and `complete_pending_future` (unified generic `CompletePendingFuture<'a, S: PendingSession>`) on thread-pinned `!Send` sessions, alongside `set_refresh_callback` and offline checkpoint inspection (`inspect::inspect_path` / `raster-inspect`).

**Layered module boundaries (`ADR-0008`):** Source code is organized as an acyclic bottom-up hierarchy under `src/{types,common,device,codec,wal,log,index,store,tier,inspect,stats}` with public modules `rasterkv::{types,device,wal,scan,store,tier,inspect}` and optional `rasterkv::stats`. The `rasterkv::prelude` module groups single-store imports, byte types, `WalCodec` / `WalConfig`, and operation traits. Individual items are also available at the crate root. `FasterKvCore` fields are sealed to `pub(in crate::store)` with a narrow `pub(crate)` seam (`store::tier_seam`, `store::session::tier_ext`, `store::wal_hook`) for `tier/`. `StoreConfig` and `F2Config` compose `DeviceOptions`, while `ColdIndex::open` and `ColdStore::open` accept `ColdIndexConfig` / `ColdStoreConfig`.

**Scope boundaries (`ADR-0005` / `ADR-0006` / `ADR-0007` / `ADR-0008` / `ADR-0009` / `ADR-0010` / `ADR-0011`):** Single-tier `FasterKv` and multi-tier `ColdIndex`/`ColdStore`/`F2Kv` on-disk artifacts (`log.log0..N`, 56B/512B `IndexMetadata`, 2,336B `LogMetadata`, 32B `PersistentExecContext` `<guid>.dat`, headerless `ht.dat`, sparse 64 MiB-slab `ofb.dat` with `FixedPageAddress`, 320B `ColdIndex` chunk records, 8-slot `ColdLogIndexHashBucket`, shared checkpoint `Guid` tokens, platform `Guid` ABI, and `FasterHash` built-in `Key` hashing) are 100% zero-step bidirectionally binary-compatible with upstream C++ `FASTER/cc` (`321d872e`), while keeping Rust's runtime in-memory structures decoupled (`ADR-0009`, superseding `ADR-0005` §2 and `ADR-0006` §2–§3). Write batches use one CPR version and extend only the optional sidecar WAL with a compound frame (`ADR-0011`). Local/cloud tiered storage (`StorageDevice` / Azure Blobs), Linux `libaio`, public custom `Device` factories for `ColdStore`/`F2Kv` (crate-internal `with_device`/`with_devices`/`open_with_devices` exist solely for unit-test fault injection), and lock-free `ReadCache` eviction remain out of scope (`wontfix`), while custom backends can attach via `FasterKv::with_device` or `FasterKv::with_device_and_wal` (`Arc<dyn Device>`).
