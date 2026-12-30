# ADR-0011: 原子 WriteBatch、并发发布语义与复合 WAL 帧

- **状态**: 已采纳
- **日期**: 2026-12-29

## 1. 背景

在 [ADR-0010](0010-sidecar-group-commit-wal.md) 引入旁路批次 `fdatasync` 组提交 WAL 之后，RasterKV 的所有写操作（`upsert`、`delete`、`rmw`）仍严格按单键逐次提交，带来三类限制：

1. **单线程写盘与锁放大**：启用 WAL 时，单线程连续写入 `K` 个键会获取 `BatchState` `K` 次、编码 `K` 条独立 `RWL` 帧并串行等待 `K` 次 `fdatasync`（组提交仅能合并*并发*线程间的同步）。
2. **缺乏跨多键崩溃与 CPR 检查点原子性**：进程崩溃、掉电或 `Phase::Prepare` -> `Phase::InProgress` 检查点切换若发生在 `K` 个关联写入中途，恢复结果会停留在部分前缀（`1..i`），而非全有或全无。
3. **字节工作负载的堆分配与线程亲和限制**：现有 `BytesUpsert` / `BytesDelete` / `BytesRmw` 上下文每次均需独立分配 `Vec<u8>` 并内嵌 `!Send` 的 `Rc<Cell<Option<Status>>>`，导致多线程异步运行时上的工作任务无法在外部组装 `Send + Sync` 批写再交给线程绑定的 `Session` / `F2Session` 执行。

## 2. 采纳的决策

### 2.1 公共类型、异步提交句柄与 WAL 落盘闭环

- **批写容器与字节/泛型双面接口**：新增 `pub struct WriteBatch<K = SpanByteKey, V = SpanByte>`（`Send + Sync`），内部由紧凑连续字节 arena（`clear()` 复用零每操作堆分配）、操作描述符、`Send + Sync` 字节 RMW 闭包表、按需分配的泛型自定义上下文表（对 `Key`、`Value` 与 `WriteBatch` **不**施加 `WalCodec` 约束）以及 `O(1)` `SavePoint` 栈构成。
  - 在 `WriteBatch<SpanByteKey, V>`（`V: SpanByteValue`，覆盖 `SpanByte` 与 `AtomicSpanByte`）上提供 RocksDB 风格字节方法：`put`、`delete`、`delete_with_options`、`rmw`、`rmw_with_options`、`iterate(&mut impl WriteBatchHandler)`，并在 `AtomicSpanByte` 上提供 `put_with_min_capacity` / `rmw_with_min_capacity`。
  - 在任意 `WriteBatch<K, V>`（`K: Key, V: Value`）上提供 `new`、`with_capacity`、`upsert_context`、`delete_context`、`delete_context_with_options`、`rmw_context`、`rmw_context_with_options`、`len`、`is_empty`、`data_size`、`clear`。
- **独立错误类型 `WriteBatchError`**：保持 `Status` 与上游 C++ FASTER 的 8 个枚举值严格对齐，新增 `WriteBatchError`（`BatchTooLarge`、`RecordTooLarge`、`NoSavePoint`、`WalSyncUnavailable`、`Engine(Status)`，提供 `Display`、`Error` 与 `to_status()`）。
- **异步提交句柄 `BatchSubmit` / `BatchHandle`**：`Session::{write, write_with_options}` 与 `F2Session::{write, write_with_options}` 返回 `Result<BatchSubmit, WriteBatchError>`，其中 `#[must_use] pub enum BatchSubmit { Done(Status), Pending(BatchHandle) }`（附 `status()` / `is_pending()` 便捷方法）。同步完成走 `Done(Status)` 零额外堆分配；仅当存在盘/冷层前导 RMW 挂起时才分配轻量 `Arc<AtomicU8>` 放进 `BatchHandle`（`Send + Sync + Clone`），允许调用方立刻 `batch.clear()` 复用 arena 并在 `complete_pending` 后准确取回最终 `Status`。
- **收敛后的 `WriteOptions` 与 `WalWriteMode`**：定义 `#[non_exhaustive] pub struct WriteOptions` 与单一互斥枚举 `WalWriteMode::{StoreDefault, ForceSync, Buffered, Disabled}`（不引入无语义的 `no_slowdown` 占位字段，并在编译期消除 `disable_wal + ForceSync` 非法组合）。
- **`Buffered` 模式的显式与退出刷盘闭环**：在 `FasterKv` 与 `F2Kv` 上公开 `sync_wal(&self) -> io::Result<u64>`（未启用 WAL 时返回 `Ok(0)`，启用时刷出当前 `assigned_lsn()` 并 `fdatasync`），同时在 `WalEngine::drop`（非 unwinding 且未 poisoned 且存在未刷残余帧时）尽力执行一次 `wait_durable`，防止优雅关闭时静默丢失已缓冲的 `Buffered` 写入。

### 2.2 通用自定义上下文契约与批内折叠

- 保留 `upsert_context` / `delete_context` / `rmw_context` 以原生覆盖不可 `Clone` 的内置原子值（如 `AtomicU64`）与自定义变长内联 `Key` / `Value`，要求传入上下文满足 `Send + Sync + Clone + 'static`。
- Stage 0 执行批内同键代数折叠（`Put -> Rmw* => Put`、`Delete -> Rmw(create=true) => Put`、`Delete -> Rmw(create=false) => Delete`、`... -> Put/Delete => Put/Delete`）：字节路径走零开销 `&[u8]`，泛型自定义上下文路径通过 64B 对齐临时缓冲（`AlignedUninitBlock`）物化折叠。
- **整批作为唯一完成单元**：`WriteBatch` 绝不调用单条 `Context::on_complete`（统一经 `BatchSubmit` / `BatchHandle` 汇报最终结果）。保留现有 `ReadContext`/`UpsertContext`/`RmwContext`/`DeleteContext` 的 `on_complete` 方法名以避免破坏 `0.1.1` 公共 trait，但在 `src/types/kv.rs` 为 4 个 `on_complete` 补齐明确 rustdoc（说明仅单键 `Status::Pending` 异步完成时回调，同步路径与 `WriteBatch` 不触发）。
- 批内未命中的 `Rmw(create_if_not_exists: false)` 与单层未强制 `Delete` 均按幂等 no-op 处理，整批继续提交并返回 `Status::Ok`；`F2Session::write` 对批内所有删除强制写入墓碑，防止冷层旧值复活。
- `WriteBatchHandler` 提供默认空实现 `fn custom_op(&mut self, _op_index: usize) {}`，确保在 `WriteBatch<SpanByteKey, V>` 中混入自定义 `*_context` 时 `iterate` 不会静默跳过。

### 2.3 并发发布原子性、非 WAL 零锁守恒与 F2 跨层接缝

- **多键批严格禁用原地更新（Append-Only 预分配）**：去重后键数 `> 1` 的批次禁止执行 `put_atomic_ptr` / `rmw_atomic_ptr` 原地写，全部在 WAL 分片锁之外预分配 `HybridLog` 追加记录并通过 `slot.try_update` CAS 发布（仅单键批可走原地更新快路径），彻底消除原地写半途失败无法回滚或重试导致 RMW 重复执行的漏洞。
- **启用 WAL 时的确定性全发布**：按升序 32B `[u64; 4]` 位图获取去重后的 256 路 WAL 分片锁（即使在 WAL 开启实例上使用 `WalWriteMode::Disabled`，也同样先检查 WAL 毒化并持有分片锁以防止撕裂并发 WAL 写入），执行零副作用 `slot` 预检；若发布循环中某键的 `slot.try_update` 仅因并发 `read_cache` 插入/驱逐失败（底层逻辑链头未变），在锁内失效该键读缓存并重试 CAS，确保 `K` 个键 100% 确定性全发布并写入单帧 `WalOpKind::Batch`，释放锁后一次性等待 `WalSyncTicket`。
- **未启用 WAL 时守住 [ADR-0001](0001-adopt-faster-cpp-contract.md) 与 Read-Committed 语义**：不给非 WAL 单键 `Phase::Rest` 热点加任何分片锁；若多键批中前键已发布而后键与并发单键写冲突，在同一 CPR `op_version`（及已持有的 `Phase::Prepare` 桶锁）下重算/重提交冲突键，保证 **CPR 检查点原子性** 与 **Read-Committed 运行时可见性**（对标 RocksDB `unordered_write = true`，不提供多键 Snapshot Isolation）。
- **`F2Session::write` 无环跨层接缝（[ADR-0008](0008-layered-module-architecture-and-clean-crate-surface.md)）**：在 `store::session` 提供独立的 `pub(crate)` 批处理预留接缝——先并行完成热盘前导 RMW 预取，再由 `F2Session` 并行预取未命中热层的冷层前导 RMW，最后在单次 `hot_cut.read()` 与排序 WAL 分片锁下原子发布整批并写入单帧 `WalOpKind::Batch`。

### 2.4 复合 WAL 帧格式（`WalOpKind::Batch`, `code = 4`）

- 直接纳入现有 `SEGMENT_FORMAT = 1`（`src/wal/frame.rs`）：外层 24B `RWL` 帧头（`tag_and_op = "RWL" | (4 << 24)`、统一 CPR `op_version`、单个连续 `lsn`、`key_len = 0`、`val_len = body_len`），帧体 `[op_count: u32][sub_op: u8, key_len: u32, val_len: u32, key, val]...`，以及外层 8B `checksum_word(crc32c)` 帧尾。
- 恢复重放先校验整帧外层 CRC32C（100% 拒绝半截掉电撕裂帧），并拒收 `op_count == 0`、截断子记录或尾随多余字节的畸形帧；校验通过后逐子记录调用 `apply(WalRecordRef)`，使 `F2Kv` `hot_memory_only` 模式在子记录之间继续触发溢写压缩保护。
- 空批或经折叠/未命中过滤后无有效写入的批次跳过 WAL 入队与 `fdatasync`（但在进入快速返回前仍先校验 `WalSyncUnavailable` 与 WAL 毒化状态）。

## 3. 考虑过的替代方案

- **`write` 直接返回 `Result<Status, WriteBatchError>` 并把异步状态挂在 `WriteBatch` 内部**：调用方在 `Pending` 后立即 `batch.clear()` 复用 arena 会覆盖/丢失异步 `IoError`，且 `complete_pending(true)` 仅返回 `bool`，容易静默漏检失败；改用 `BatchSubmit::{Done, Pending(BatchHandle)}` 在类型层面彻底封堵。
- **保留多键批原地更新，或给非 WAL 单键写加 256 分片锁**：前者无法约束自定义 `*_atomic_ptr` 返回 `false` 造成不可回滚的半提交，后者直接违背 `ADR-0001` 的非 WAL 单键无锁快路径契约。
- **保留 RocksDB 风格 `disable_wal: bool` + `wal_sync` + `no_slowdown: bool`**：`no_slowdown` 在 RasterKV 缺乏写限流语义，分离的 `disable_wal` 与 `ForceSync` 产生非法状态组合；收敛为 `#[non_exhaustive] WriteOptions` + `WalWriteMode` 更契合 Rust 类型安全。
- **借 `0.2.0` 将 4 个 `Context` trait 的 `on_complete` 改名为 `on_pending_complete`**：属于覆盖 40+ 文件及所有 `0.1.1` 下游实现的公共 trait 破坏性变更，收益不足以抵消迁移成本，通过补齐 `src/types/kv.rs` rustdoc 即可消除歧义。

## 4. 后果

- 严格保持 [ADR-0001](0001-adopt-faster-cpp-contract.md)、[ADR-0008](0008-layered-module-architecture-and-clean-crate-surface.md)、[ADR-0009](0009-cpp-faster-binary-compatibility.md) 与 [ADR-0010](0010-sidecar-group-commit-wal.md) 的全部既有契约（零 C++ FASTER 落盘格式改动、零 `WalCodec` 侵入约束、零非 WAL 单键热点回归）。
- 明确并发可见性边界：提供崩溃、WAL 与 CPR 检查点级的多键原子性，运行时提供 Read-Committed 可见性而不承诺跨键 MVCC / Snapshot Isolation。
