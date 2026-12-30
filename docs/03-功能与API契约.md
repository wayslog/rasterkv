# C++ 实现的功能与 API 契约

## 当前 RasterKV API

单层存储的常用类型和操作 trait 可通过 `use rasterkv::prelude::*;` 导入。使用双层存储时，再导入 `rasterkv::{F2Config, F2Kv}`。

Rust 公共入口为 crate 根 `rasterkv::*` 与分层子模块 `rasterkv::{types, device, wal, scan, store, tier, inspect}`（及可选 `rasterkv::stats`；其中 F2 位于 `rasterkv::tier::f2`、`rasterkv::tier::cold_store`、`rasterkv::tier::cold_index`）。这部分描述当前实现：已提供跨平台 `FileDevice`（含 Linux `O_DIRECT` 与 Windows IOCP `FILE_FLAG_NO_BUFFERING`）、Linux 可选 `--features io_uring` `IoUringDevice`、`NullDevice` 与组合化 `DeviceOptions`（嵌入 `StoreConfig::device`、`F2Config::device`、`ColdIndexConfig::device`、`ColdStoreConfig::{index_device,data_device}`），可选旁路批次 `fdatasync` 组提交 WAL（`WalConfig`、`WalRecoverySummary`、非侵入式 `WalCodec`，详见 [ADR 0010](adr/0010-sidecar-group-commit-wal.md)），以及可选 `--features stats` / `--features tracing` 可观测接口；分层边界详见 [ADR 0008](adr/0008-layered-module-architecture-and-clean-crate-surface.md)。C++ FASTER 二进制检查点互通见 [ADR 0009](adr/0009-cpp-faster-binary-compatibility.md)。`StorageDevice`/Azure Blob 仍按 [ADR 0005](adr/0005-extended-storage-and-checkpoint-format-scope.md) 排除在支持范围外。

### 键、值和上下文

- `Key: Eq + Send + Sync + 'static`：`hash()` 必需，`size()` 默认返回固定头。内置整数、`[u8; N]` 与 `SpanByteKey`。
- `Value: Send + Sync + 'static`：需实现 `initialize_empty`。内置标量、原子、`[u8; N]` 与 `SpanByte` 系列。
- `WalCodec`（安全可选 trait）：仅在使用 `FasterKv::open_with_wal`、`FasterKv::with_device_and_wal` 或 `F2Kv::open_with_wal` 时要求实现；全部内置标量、原子、`[u8; N]`、`SpanByteKey`、`SpanByte` 与 `AtomicSpanByte` 已自动实现，未启用 WAL 的自定义 `Key`/`Value` 无需实现。
- Key/Value 按字节搬移且不 Drop，不得持有堆资源或引用。记录对齐为 `RECORD_ALIGN`（8..=64 字节），单记录不超一页。
- 普通变长字节场景可直接使用 `BytesRead`/`BytesUpsert`/`BytesRmw`/`BytesDelete`，零 `unsafe`。
- `KeyContext<K>` 提供 `key()`、`key_hash()`、`key_size()`、`key_equals()` 和 unsafe `write_key(dst)`。默认 deep copy 要求 key 引用后确有 key_size 字节；浅键必须覆盖 deep write、hash 和 equality。请求完成前，键、哈希和等值判断必须保持一致，包括重试和 Pending 副本。Pending 的 Clone 必须拥有全部请求数据。
- `ValueSlot<'_,V>` 提供 `write(V)`、`len()`、`as_mut_ptr()`。原地初始化必须写入全部会被读取的字节，且初始化后的 `V::size()` 必须等于预留长度。

Key、Value、KeyContext、UpsertContext、RmwContext、DeleteContext 均为 **unsafe trait**。实现者必须通过 `unsafe impl` 承诺记录布局、尺寸稳定性、完整初始化、Pending 副本所有权和原地并发安全；固定头必须能承载任意位模式，分级磁盘校验才可以先检查尺寸。只将 Key/Value 改为 unsafe 不足以约束上下文漏写 `put` 或伪造 `key_size`。ReadContext 的读取／完成回调仍为安全方法；正常使用 Session 不要求 unsafe。

| 上下文 | 新记录初始化 | 现有记录访问 |
| --- | --- | --- |
| `ReadContext<K,V>` | 无 | `get(&V)` / `get_atomic(&V)` |
| `UpsertContext<K,V>` | `value_size()`、`put(ValueSlot<V>)` | `put_atomic(&V) -> bool` |
| `RmwContext<K,V>` | `initial_value_size()`、`copy_value_size(&V)`、`rmw_initial(slot)`、`rmw_copy(&V,slot)` | `rmw_atomic(&V) -> bool` |
| `DeleteContext<K>` | `value_size() -> Option<u32>`；None 使用 V 固定头大小 | 由引擎写墓碑 |

DeleteContext 不携带 V 参数，因此用 None 表达固定头默认值。变长上下文可返回 Some；Value::initialize_empty 负责写入准确的分配尺寸。所有上下文均继承 KeyContext，并有 `on_complete(Status)`。只有返回 `Status::Pending` 的单键请求在异步完成时才回调此方法。同步请求和批内操作均不会触发它。

`put_atomic` / `rmw_atomic` 返回 false 时追加记录。并发的可变长值应在尺寸不足时用 replaced 位冻结旧值，再允许其他线程复制；仅返回 false 而继续允许原地更新会丢失更新。示例见测试共用的 generation lock。缩短逻辑长度不能缩小记录的分配尺寸。

### 会话和维护

默认 `read/upsert/rmw/delete` 保持原契约；Pending 请求复制上下文并由 `complete_pending` 完成，原上下文不会自动得到副本的输出。

上下文回调必须正常返回，不能 panic。当前不提供回调展开后的会话恢复；在 Pending 回调中 panic 可能使析构等待无法结束。

| 入口 | 行为 |
| --- | --- |
| `read_with_options(ctx, serial, ReadOptions)` | `abort_if_tombstone=true` 时匹配墓碑返回 Aborted；真正不存在仍为 NotFound |
| `rmw_with_options(ctx, serial, RmwOptions)` | `create_if_not_exists=false` 时不创建缺失或已删除键 |
| `delete_with_options(ctx, serial, DeleteOptions)` | `force_tombstone=true` 时为索引中不存在的键也追加墓碑 |
| `compact(until, shift_begin, threads, checkpoint)` | 返回 `Result<CompactionResult, Status>`；`until` 和 `begin_address` 表示已完成进度，`checkpoint` 单独表示未请求／成功 token／失败状态。检查点失败不会撤销复制或截断 |
| `num_active_sessions()` | 观察活跃业务会话数量，不计扫描等内部 helper |
| `index_distribution()` | 返回直方图的 Result；无 epoch 槽时返回 OutOfMemory。统计已发布且地址有效的链头条目，是并发观测值，不是逻辑键数 |
| `index_stats()` | 始终可用的结构化索引快照（`IndexStats`）；无 epoch 槽时返回 `OutOfMemory` |
| `enable_stats_collection()` / `disable_stats_collection()` / `stats_collection_enabled()` | 仅 `--features stats` 编译时可用（Cargo `stats` feature 默认关闭且零热路径开销；启用该 feature 后运行期采集默认开启，即 `stats_collection_enabled() == true`）：控制 `StoreStats`、`HashIndexOpStats`、`ReadCacheStats` 等操作级计数采集开关 |
| `stats()` / `reset_stats()` / `print_stats()` / `write_stats(w)` / `read_cache_stats()` / `hash_index_op_stats()` / `io_stats()` | 仅 `--features stats` 可用：获取、重置或输出操作/索引/读缓存/设备 I/O 统计（`io_stats()` 在编译期启用 `stats` 后即对 `FileDevice`/`IoUringDevice` 持续统计）；`F2Kv`、`ColdStore`、`ColdIndex` 亦提供对应 `enable_stats_collection`/`disable_stats_collection`/`stats_collection_enabled`/`stats`/`reset_stats`/`print_stats`/`write_stats` |
| `recover(&mut self, index_token, log_token)` | 独占恢复新建实例；已有日志内容或延迟任务仍持有页存储时返回 Aborted。不能与会话或扫描同时使用 |

`StoreConfig::log_size_budget=0` 默认关闭写侧协作；非零时，超过预算的 Upsert/RMW 会参与正在进行的压缩。它不是无条件拒绝写入的硬容量上限，未启动压缩时不会自动删除数据。旧的扫描版 C++ Compact 不实现，采用 CompactWithLookup 的存活判断。

非零日志预算会使该 store 的会话持续使用配置路径，即使当前处于 REST、未超预算或没有压缩任务；不会回到无缓存且预算为零的 plain 快路径。已有用户 Pending 的会话跳过写侧协助，避免在 Upsert/RMW 内触发其他请求的回调。每批协助只等待本批拷贝，不等待 CPR／GC 回到 Rest。

压缩 `until` 落在记录内部时，在任何复制前返回 InvalidArgument；复制或扫描失败仍不会截断。协助扫描复用现有会话的 epoch 保护；工作线程无法取得会话时由协调器接手。`try_start_session` 在状态机非 Rest 或槽满时返回 None；独立扫描无可用槽时由 `next_page` 返回 OutOfMemory，可稍后重试。自定义 Device 必须返回请求长度的字节（含可选覆盖的 `read_slice_async` 借用切片回调与 `read_chunks_async` 顺序流式分块回调，两者默认委托 `read_async`）；短读会终止为 I/O 错误，不会不断重读同一前缀。缓存页小于记录时跳过缓存插入。

恢复须先用 `let mut store` 创建独占实例。索引开始加载前的元数据失败可重试；加载开始后的失败会保留 `Action::Recover`，必须重建实例。

`HybridLog` 与内部边界原子为 crate 私有，外部仅能通过 `FasterKv` 只读访问器观察地址。

检查点的 begin/start/end 必须符合页几何、按 `RECORD_ALIGN` 对齐且有序，否则返回 `Corruption`。初始空库检查点可正常恢复。

扫描仍将范围夹紧到日志 begin 和 safe_read_only，`Address::MAX` 可用作上界。夹紧后的非空范围若包含超出配置页大小的偏移，`next_page` 返回 InvalidArgument，且不复制内存、不提交磁盘读取；页末必须表示为下一页偏移 0。空范围返回 None。单次读取的长度按当前页剩余空间计算，不从未校验的设备偏移相减推导。

`shift_begin_address` 与恢复共用页几何和 `RECORD_ALIGN` 对齐规则；无效地址返回 false，begin 不变。调用方须传记录边界。

`FasterKv::shift_read_only_to` 在发布边界前检查地址：页内偏移必须小于配置页大小，不带读缓存标记，且不超过当前 tail；无效请求会 panic，日志边界不变。页末地址使用下一页偏移 0 的规范形式；若配合压缩/GC/扫描，应传入记录边界或 `tail_address()`。

### 原子批写

`Session` 和 `F2Session` 都提供 `write(&mut batch, serial)` 与 `write_with_options(&mut batch, serial, options)`，返回 `Result<BatchSubmit, WriteBatchError>`。同一批使用一个会话序列号和一个 CPR 版本。检查点按整批划界，启用 WAL 的写入以一个 LSN、一个校验和保护整批。并发读取遵循 Read Committed，可在发布期间看到部分键已更新，跨键读取没有一致快照保证。设计见 [ADR 0011](adr/0011-atomic-write-batch-and-compound-wal.md)。

`WriteBatch<K = SpanByteKey, V = SpanByte>` 可以跨线程构建和传递，提交与驱动完成仍在会话所属线程进行。`new()` 或 `with_capacity(bytes)` 创建批次，`clear()` 保留可复用的存储。`len()` 统计原始操作条数，`data_size()` 统计字节 arena 内的键和值字节数。`set_save_point()` 保存当前前缀，`rollback_to_save_point()` 回退并弹出最近保存点，`pop_save_point()` 仅弹出保存点。栈为空时两种弹出操作均返回 `NoSavePoint`。

- 字节键和 `SpanByteValue` 值支持 `put`、`delete`、`delete_with_options`、`rmw(key, initial, update)`、`rmw_with_options(key, initial, update, options)`。`AtomicSpanByte` 还支持 `put_with_min_capacity` 和 `rmw_with_min_capacity`。`iterate` 按添加顺序调用 `WriteBatchHandler`，遇到自定义操作调用默认空实现的 `custom_op(op_index)`，遍历期间不会运行 RMW 闭包。
- 类型化入口为 `upsert_context`、`delete_context`、`delete_context_with_options`、`rmw_context` 和 `rmw_context_with_options`。上下文按值传入，须满足 `Send + Sync + Clone + 'static`。`K` 和 `V` 沿用原有约束，只有打开 WAL 实例时才要求 `WalCodec`。
- 同键操作依次折叠，后续 Put 或 Delete 会覆盖此前的计算。只有以 RMW 开头的有效操作链需要读取旧值。更新函数须能安全重试。未命中且禁止创建的 RMW 和单层未强制的缺失键 Delete 对批次均无影响。单层未强制的删除遇到磁盘上的候选记录时，可能返回 `Pending`，此时只核对记录头和键。F2 总是写删除墓碑，遮蔽冷层旧值。多键批次全部追加，单键批次可以原地更新。
- `BatchSubmit::Done(status)` 同步完成。`BatchSubmit::Pending(handle)` 表示会话已独立持有请求，可立即清空或丢弃输入。使用 `complete_pending`、`complete_pending_wait` 或 `complete_pending_future` 驱动进度，再用 `handle.status()` 或 `submission.status()` 查询整批结果。`BatchHandle` 可克隆、跨线程观察。等待器的返回值仅表示进度，交付结果以句柄为准。F2 先并行预取热盘，再并行预取热层缺失键的冷层值，全部就绪才发布。

通过 `WriteOptions::new().with_wal_mode(mode)` 选择互斥的持久性策略。

| `WalWriteMode` | 完成条件 |
| --- | --- |
| `StoreDefault` | 启用 WAL 时等待整帧持久化，未启用时由检查点提供恢复边界 |
| `ForceSync` | 必须启用 WAL 并等待整帧持久化，否则返回 `WalSyncUnavailable` |
| `Buffered` | 在 WAL 实例上入队后返回，显式调用 `sync_wal()` 确认持久化。刷盘前崩溃可能丢失缓冲内容 |
| `Disabled` | 跳过本批 WAL 记录。在 WAL 实例上仍检查毒化状态并与并发写入共享分片锁 |

`FasterKv::sync_wal()` 和 `F2Kv::sync_wal()` 返回 `io::Result<u64>`，成功值为本次确保持久化的 LSN，未启用 WAL 时为 `0`。正常关闭时健康的 WAL 会尽力刷盘，需确认写入结果时请显式同步。空批和全无效操作批次在检查强制同步条件及 WAL 健康状态后跳过入队与刷盘。

`RecordTooLarge` 包含从零开始的操作位置、记录长度及页大小。`BatchTooLarge` 包含批次占用及上限，按对齐后的记录与跨页间隙计算，窗口为 `max((memory_pages.saturating_sub(2)) * page_size, page_size)`，复合 WAL 帧体另受 `u32::MAX - 32` 限制。引擎错误由 `Engine(Status)` 携带，`to_status()` 可映射到原有八种状态。持久化失败时，内存可能已有新值，后续写入将被拒绝，应检查 I/O 错误并重新打开实例。

运行 `cargo run --locked --example write_batch` 可验证保存点回退、同键折叠、显式刷盘和重开恢复。

### WAL 恢复

`FasterKv::open_with_wal`、`FasterKv::with_device_and_wal` 和 `F2Kv::open_with_wal` 共用 `WalConfig::recovery_mode`。默认的 `Strict` 可截去尾段中的半截帧或 CRC 失败帧及其后续内容，遇到内部损坏或缺失必需段时拒绝打开。显式选择 `PointInTime` 时，从已验证检查点的 `cut_lsn + 1`（无检查点时从第 0 段的 LSN 1）起保留连续完整的帧，在检查点未覆盖的第一个缺口停止。**这可能永久丢弃已确认的写入，建议事先备份 WAL 目录。**

返回的 `WalRecoverySummary` 只描述本次打开。两种模式都报告 `outcome` 与 `truncated_from_lsn`。

| `outcome` | 本次恢复结果 | `truncated_from_lsn` |
| --- | --- | --- |
| `Clean` | 无需修复，包括修复后立即重启 | `None` |
| `Repaired` | 已丢弃损坏后缀，或仅清理了检查点覆盖的历史 | 截断处预期的首个 LSN，仅清理已覆盖历史时为 `None` |
| `CheckpointOnly` | 仅恢复检查点，重放数为 0，下一次写入从 `cut_lsn + 1` 开始 | 首个可确定的截断 LSN，无法确定时为 `None` |

已同步写入的崩溃和断电持久性保证不涵盖介质损坏或外部文件丢失。清单 v1 无法总是识别整个尾段的丢失。两种模式均拒绝损坏的检查点锚点、I/O 错误、不支持的格式、校验通过但内容非法的帧和载荷解码失败。详见 [ADR 0010](adr/0010-sidecar-group-commit-wal.md)。

### F2 热冷分层接口

`F2Kv<K, V>` 组合热层 `FasterKv` 与冷层 `ColdStore`（`ColdIndex` + 冷数据日志），通过 `F2Config` / `DeviceOptions` 支持 buffered `FileDevice`、Linux `O_DIRECT`、Windows 原生 IOCP（`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`）或 Linux `IoBackend::IoUring`（`--features io_uring`），且 `f2.hot.filepath = ""` 支持内存热层：

| 入口 | 行为 |
| --- | --- |
| `ColdIndex::open(root, ColdIndexConfig)` / `ColdStore::open(root, ColdStoreConfig)` | 独立打开可落盘冷索引或冷存储，通过配置结构体统一指定桶数、日志与 `DeviceOptions` |
| `F2Kv::open(F2Config)` / `F2Kv::open_with_wal(F2Config, WalConfig)` / `F2Kv::new(hot, cold)` | `open` 打开带持久化目录的 F2 实例（若根目录已有 `f2-checkpoints`，须先 `recover` 才允许开启会话）；`open_with_wal` 自动恢复最新联合检查点并重放未折叠 WAL 记录以保证 `RPO = 0`（提供 `wal_enabled()` 与 `wal_durable_lsn()`）；`new` 组装非持久化实例（调用检查点/恢复接口返回 `InvalidArgument`） |
| `try_start_session()` / `continue_session(guid)` | 启动新 `F2Session`，或按已恢复 GUID 一次性续接并返回 `(F2Session, serial)` |
| `F2Session::{read, upsert, rmw, delete, refresh, complete_pending}` | `read` 先热后冷（热墓碑直接返回 `NotFound`；启用 `hot_read_cache` 时冷命中以 `in_cold_hlog` 插入热读缓存）；`upsert` / `delete`（强制墓碑）写热层；`rmw` 热层未命中时读冷层并条件发布回热层 |
| `hot_compaction_limit()` / `cold_compaction_limit()` | 返回各层可安全迁移/压缩的 `safe_head` 上界 |
| `compact_hot(until, threads)` / `compact_cold(until, threads)` | 将热层存活前缀迁移到冷层，或压缩冷层与冷索引前缀，并按 `ReclaimTracker` 安全截断未检查点段文件；返回 `Result<CompactionResult, Status>` |
| `compact_hot_with_checkpoint` / `compact_cold_with_checkpoint` | 独占借用 `&mut self`：压缩后执行联合检查点，检查点结果独立保存在 `result.checkpoint` |
| `spawn_auto_compaction(hot, cold)` / `spawn_configured_compaction()` | 启动后台热/冷自动压缩线程；丢弃返回的 `AutoCompaction` 句柄会停止并等待线程退出 |
| `checkpoint(&mut self)` / `checkpoint_async(&self, lazy, callback)` / `checkpoint_async_with_wait` / `checkpoint_phase` / `wait_for_checkpoint` / `latest_checkpoint()` / `recover(&mut self, token)` | 静默与并发非阻塞联合检查点及两代目录恢复（未重连会话跨检查点结转，上限由 `max_completed_sessions` 配置，默认 1024，支持 `session_history_evictions()`）；详见 [ADR 0004](adr/0004-f2-quiescent-checkpoints.md) |

### TOML 配置

`StoreConfig::from_toml_str` / `from_toml_file` 返回 Result；接受 `[faster.hlog]` 等带 faster 前缀的格式，也接受顶层 `[hlog]`。未知字段、越界尺寸和非法索引/日志几何配置会返回错误；单 store 入口明确拒绝 `[f2]` 表，以避免把热冷分层配置静默按单层解析。

F2 配置使用 `F2Config::from_toml_str` / `from_toml_file`，接受 `[f2]`、`[f2.hot]` 与 `[f2.cold]`（均启用 `deny_unknown_fields`）：`f2.filepath` 为根目录，`f2.cold.filepath` 为其下非空相对子目录，`f2.hot.filepath` 为与冷层互不重叠的相对子目录或空字符串 `""`（空字符串表示内存热层）；`f2.hot` 不允许设置 `checkpoint_dir`（热层检查点固定置于热目录下），支持可选 `[f2.hot.read_cache]`；`f2.cold.index` 必填 `table_size` 与 `in_mem_size_mb`，可选 `mutable_fraction` 与 `pre_allocate`；热冷两层均支持可选 `hlog.compaction`。

```toml
[f2]
filepath = "f2-store"

[f2.hot]
filepath = "hot"
[f2.hot.hlog]
in_mem_size_mb = 128
mutable_fraction = 0.6
[f2.hot.index]
table_size = 256

[f2.cold]
filepath = "cold"
[f2.cold.hlog]
in_mem_size_mb = 256
mutable_fraction = 0.0
[f2.cold.hlog.compaction]
enabled = true
hlog_size_budget_mb = 512
num_threads = 2
[f2.cold.index]
table_size = 1024
in_mem_size_mb = 128
mutable_fraction = 0.5
```

单层 `StoreConfig` 中 `filepath` 必填且空字符串明确选择内存设备（`F2Config` 要求 `f2` 与 `f2.cold` 的 `filepath` 非空，`f2.hot.filepath = ""` 支持内存热层）；`hlog.in_mem_size_mb` 和 `index.table_size` 必填。出现 `compaction` 表时 `hlog_size_budget_mb` 必填，启用时预算不能小于内存窗口。未启用读缓存时不检查其几何参数。TOML 和直接构造配置的 `pre_allocate` 默认值均为 `false`（开启惰性页帧分配，仅在开页与恢复时按需分配页帧；设为 `true` 时启动即预分配全部帧）。内存窗口最多覆盖日志地址空间的 2^22 个 32 MiB 页，这只是格式上限，不保证宿主内存足够。

```toml
[faster]
filepath = "store-data"
checkpoint_dir = "checkpoints"
[faster.index]
table_size = 1024
[faster.hlog]
in_mem_size_mb = 256
mutable_fraction = 0.9
pre_allocate = true
[faster.hlog.compaction]
enabled = true
hlog_size_budget_mb = 1024
trigger_pct = 0.8
compact_pct = 0.2
max_compacted_size_mb = 512
check_interval_ms = 250
num_threads = 4
[faster.read_cache]
enabled = false
in_mem_size_mb = 256
mutable_fraction = 0.9
pre_allocate = true
```

`FasterKv::open(config)` 根据 `DeviceOptions`（`direct`、`segment_bits`、`io_threads`、`io_backend`、`max_pending_ios`）打开跨平台本地 `FileDevice`（Unix/Linux `O_DIRECT` 或 Windows IOCP `FILE_FLAG_NO_BUFFERING`）或 Linux `IoUringDevice`（`--features io_uring`），空路径选择 `NullDevice`；`new`、`with_device` 与 `with_read_cache` 保留显式设备选择；`open_with_wal(config, wal_config)` 与 `with_device_and_wal(config, device, wal_config)` 开启旁路组提交 WAL 并自动恢复最新已提交检查点与 WAL 后像记录（支持 `wal_enabled()` 与 `wal_durable_lsn()`）。`StoreConfig` 与 `F2Config` 的 TOML 配置均支持上述设备字段（`io_backend` 可取 `"thread_pool"` 或 `"io_uring"`）。配置中的 `read_cache` 与 `auto_compaction` 自动应用；显式调用 `spawn_auto_compaction` 时由调用方持有并释放返回的句柄以停止后台线程。

配置文件的内存尺寸为 MiB，页为 32 MiB；窗口必须为至少 128 MiB 的二次幂。`pre_allocate = false`（默认）启用惰性帧分配（M2-1 / PR #24），`pre_allocate = true` 在构造时预分配全部页帧。Rust 拒绝未知字段，区别于 C++ 的警告后忽略行为。配置解析用法依据 [toml 官方 API](https://docs.rs/toml/latest/toml/fn.from_str.html)。

## 历史 C++ API 调查


本文面向将 `FASTER/cc` 改写为 Rust 的前期调查。依据是当前工作区源代码的静态阅读；未编译、未运行测试、未验证崩溃恢复或性能。文中 API 标识符保留原文，解释使用中文；行号对应本次调查快照。这里的“公共 API”指 C++ 模板与头文件接口，不是 HTTP API、RPC 或稳定 C ABI。

## 1. 能力清单与实现边界

| 能力 | 当前 C++ 入口 / 行为 | 主要证据 |
|---|---|---|
| 通用键值存储 | `FasterKv<K,V,D,H,OH>`；键、值、设备、索引均可替换 | [faster.h:93](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L93) |
| 单键读写 | `Read`、`Upsert`、`Rmw`、`Delete`；直接返回状态，读取结果放入调用者上下文 | [faster.h:209](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L209) |
| 内存与磁盘混合日志 | 可变区就地更新、不可变/磁盘记录追加或异步读取；可使用无后备存储配置 | [faster.h:139](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L139) |
| 异步操作推进 | `CompletePending`、`Refresh`；异步上下文深拷贝和完成回调 | [faster.h:948](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L948)、[async.h:27](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/async.h#L27) |
| 线程会话与持续恢复 | 会话 GUID、操作序列号、`ContinueSession` 返回已持久化序列号 | [faster.h:696](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L696) |
| 检查点与恢复 | 完整、仅索引、仅日志三类检查点；按 token 恢复 | [faster.h:229](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L229) |
| 日志压缩与回收 | 旧 `Compact`、查索引式 `CompactWithLookup`、自动压缩、`ShiftBeginAddress` | [faster.h:239](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L239) |
| 在线索引扩容 | `GrowIndex` 启动协作阶段，通过回调返回新大小 | [faster.h:3545](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L3545) |
| 读缓存 | 构造配置开启；默认关闭 | [config.h:30](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/config.h#L30) |
| 热冷分层存储 | `F2Kv` 组合热 `FasterKv` 与冷 `FasterKv`，默认热内存索引、冷 `ColdIndex` | [f2.h:19](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L19) |
| 变长键值 | 上下文提供大小与深键写入；记录布局与对齐由模板约束 | [internal_contexts_f2.h:19](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/internal_contexts_f2.h#L19)、[test_types.h:162](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/test/test_types.h#L162) |
| 日志记录扫描 | `LogRecordIterator`、页迭代器；按物理地址扫描，不等于当前有效键集合枚举 | [log_scan.h:764](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/log_scan.h#L764) |
| 配置与诊断 | TOML 构造、索引分布、日志跨度、会话数量；条件编译统计 | [faster.h:254](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L254) |
| 本地 / 云设备 | 本地文件系统、空设备、可选 Azure Blob 分层设备 | [file_system_disk.h:23](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/device/file_system_disk.h#L23)、[storage.h:48](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/device/storage.h#L48) |

在已审查的 `FasterKv` / `F2Kv` 公共入口中，没有 SQL、范围有序索引、多键事务、网络服务、复制协议或 Rust 风格 `Future` 接口；不要将仓库其他语言版本的能力直接算入 C++ 迁移范围。独立追加日志产品也不应仅凭 `hlog` 内部成员就认定已经有同等高层 C++ API。

## 2. FasterKv 构造和公共数据

源签名：

```cpp
template<class K, class V, class D, class H = MemHashIndex<D>, class OH = H>
class FasterKv;

FasterKv(IndexConfig index_config, uint64_t hlog_mem_size,
         const std::string& filepath,
         double hlog_mutable_fraction = DEFAULT_HLOG_MUTABLE_FRACTION,
         ReadCacheConfig rc_config = DEFAULT_READ_CACHE_CONFIG,
         HlogCompactionConfig hlog_compaction_config = DEFAULT_HLOG_COMPACTION_CONFIG,
         bool pre_allocate_log = false, const std::string& config = "");
FasterKv(const Config& config);
```

`H` 默认 `MemHashIndex<D>`；`OH` 用于配合另一个存储实例，主要服务于 F2。参数分别控制索引、日志内存预算、存储路径、可变区比例、缓存、自动压缩、预分配以及设备专用配置字符串。`filepath.empty()` 被传为 `hasNoBackingStorage`；不能把空路径构造当作持久化保证。禁止拷贝构造。析构会等待系统恢复 REST 阶段并停止自动压缩线程，不能替代正确的会话和持久化生命周期。证据：[faster.h:93](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L93)、[faster.h:139](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L139)、[faster.h:179](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L179)。

`Config` 包含 `index_config`、`hlog_config`、`hlog_compaction_config`、`rc_config`、`filepath`。单层日志默认可变比例为 `0.9`，读缓存和自动压缩默认关闭。F2 使用自己的默认值，不能共用单层默认策略。证据：[config.h:21](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/config.h#L21)、[config.h:207](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/config.h#L207)。

原实现公开了 `disk`、`hlog`、`hash_index_`、`read_cache_`，并公开部分名为 `Internal*` 的方法与 `SetRefreshCallback`。这意味着 C++ 的 `public` 不完全等于应承诺兼容的用户接口；Rust 设计需区分稳定操作入口与引擎扩展接口。证据：[faster.h:286](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L286)、[faster.h:403](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L403)。

## 3. 会话、操作和返回值

### 3.1 线程会话

| 签名 | 参数、输出与约束 |
|---|---|
| `Guid StartSession(Guid guid = Guid())` | 空 GUID 时创建新 GUID；只允许 REST 阶段；初始化当前线程执行上下文并进入 epoch 保护。 |
| `uint64_t ContinueSession(const Guid& guid)` | 从恢复得到的会话集合继续，返回该会话持久化序列号；未知 GUID 抛 `invalid_argument`，非 REST 抛 `runtime_error`。 |
| `void Refresh(bool from_callback = false)` | 推进 epoch 和检查点等特殊阶段；普通用户使用默认参数。无活跃会话仅有警告并非完整防误用机制。 |
| `void StopSession()` | 推进并等待当前会话挂起请求及阶段完成，退出索引会话和 epoch 保护。 |
| `bool CompletePending(bool wait = false)` | 轮询设备和索引完成队列、处理当前/前一执行上下文和重试；`false` 做一轮后返回是否完成，`true` 持续循环到完成。不是持久化提交 API。 |
| `void CompletePendingCompactions()` | 等待已调度的自动压缩；会话受保护时也推进挂起请求。 |

证据：[faster.h:696](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L696)、[faster.h:766](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L766)、[faster.h:948](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L948)。执行上下文通过 `Thread::id()` 索引，线程槽上限是 **96**，不能将旧注释中的 64 当成当前限制。[thread.h:18](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/thread.h#L18)。

迁移时必须显式处理会话的线程归属：当前会话不是可任意迁移到线程池其他线程的对象。长时间不调用 `Refresh` / `CompletePending` 的活跃线程可能阻碍协作阶段推进。

### 3.2 单键操作签名

```cpp
template<class RC>
Status Read(RC& context, AsyncCallback callback, uint64_t monotonic_serial_num,
            bool abort_if_tombstone = false);
template<class UC>
Status Upsert(UC& context, AsyncCallback callback, uint64_t monotonic_serial_num);
template<class MC>
Status Rmw(MC& context, AsyncCallback callback, uint64_t monotonic_serial_num,
           bool create_if_not_exists = true);
template<class DC>
Status Delete(DC& context, AsyncCallback callback, uint64_t monotonic_serial_num,
              bool force_tombstone = false);
```

| 操作 | 输入和实际输出 | 特殊语义 |
|---|---|---|
| `Read` | key 由上下文提供；值由 `Get` / `GetAtomic` 写到上下文，方法返回状态 | 不存在返回 `NotFound`；`abort_if_tombstone=true` 时墓碑可返回 `Aborted`，供 F2 区别“删除”与“热层没有”。 |
| `Upsert` | 上下文负责写值；返回状态 | 可变区可以尝试原位原子写；不能原位写则追加。`Ok` 不代表本次操作已持久化。 |
| `Rmw` | 上下文定义初值、原位修改、拷贝修改；返回状态 | 默认不存在就创建；`create_if_not_exists=false` 时不存在可返回 `NotFound`。 |
| `Delete` | 上下文提供 key 与记录值大小；返回状态 | 默认路径可能返回 `NotFound`；`force_tombstone` 用于确保产生遮蔽旧数据的墓碑语义。 |

证据：[faster.h:792](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L792)、[faster.h:837](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L837)、[faster.h:872](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L872)、[faster.h:912](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L912)。

各方法将调用者的 `monotonic_serial_num` 写入当前执行上下文。源代码不是替用户自动分配序号，也未在这些入口强制检查单调递增；恢复依赖应用正确维护其操作序列。四类上下文的 `value_t` 必须与 store 值类型满足继承关系及相同对齐，入口用 `static_assert` 检查。

### 3.3 状态与异步所有权

| `Status` 数值 | 解释 |
|---|---|
| `Ok = 0` | 此次操作成功，不等于持久化完成。 |
| `Pending = 1` | 已进入异步完成协议；最终结果经回调返回。 |
| `NotFound = 2` | 不存在，适用于读取及相关条件更新路径。 |
| `OutOfMemory = 3` | 如上下文深拷贝分配失败。 |
| `IOError = 4` | I/O 错误状态。 |
| `Corruption = 5` | 如恢复时索引与日志检查点版本不一致。 |
| `Aborted = 6` | 按 API 可能是状态冲突、墓碑条件终止或 F2 恢复失败归并；不能统一解释为事务回滚。 |

完整枚举：[status.h:10](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/status.h#L10)。并非每个操作都正常返回表中每一项；异常和断言也是当前错误模型的一部分。

回调签名为 `void (*AsyncCallback)(IAsyncContext* ctxt, Status result)`。同步完成直接读取原上下文和返回状态，不应等待同步操作再触发一次回调。发生异步时，框架深拷贝上下文到堆上，回调收到的是持续存活的副本；原栈对象不是异步结果容器。回调通常通过 `CallbackContext<C>` 管理副本释放，继续异步时其 `async` 标志影响所有权移交。`IAsyncContext::DeepCopy_Internal` 必须深拷贝父上下文和被引用数据的必要所有权。证据：[async.h:35](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/async.h#L35)、[async.h:96](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/async.h#L96)、[faster.h:987](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L987)。

## 4. 用户提供的键、值与操作上下文

这是泛型引擎，不是传入任意 `std::string` 就自动序列化的容器。用户需要提供以下编译期协议。

| 扩展点 | 最小关键成员 / 语义 |
|---|---|
| 所有操作上下文 | 继承 `IAsyncContext`；声明 `key_t`、`value_t`；提供 `key()` 与 `DeepCopy_Internal`。 |
| 键 / 浅键 | `size()`、`GetHash()`、与存储键比较的 `operator==`。普通键通过放置构造复制进日志；浅键提供 `write_deep_key_at(dst)` 写入真正持久存储键。 |
| Read 上下文 | `Get(const value_t&)` 与 `GetAtomic(const value_t&)`，读取输出留在上下文或其安全拥有的结果对象。 |
| Upsert 上下文 | `value_size()`、`Put(value_t&)`、`bool PutAtomic(value_t&)`；原子路径返回是否成功。 |
| Rmw 上下文 | `value_size()`、`value_size(const value_t&)`、`RmwInitial(value_t&)`、`RmwCopy(const value_t&, value_t&)`、`bool RmwAtomic(value_t&)`。 |
| Delete 上下文 | `value_size()`；删除记录仍需正确的记录布局信息。 |
| 值类型 | 必须符合日志记录的尺寸、对齐和访问规则；原子访问正确性由用户操作实现承担，不能将无同步的普通写伪装为 `PutAtomic`。 |

证据：[internal_contexts_f2.h:19](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/internal_contexts_f2.h#L19)、[internal_contexts_f2.h:87](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/internal_contexts_f2.h#L87)、[internal_contexts.h:297](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/internal_contexts.h#L297)、[internal_contexts.h:388](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/internal_contexts.h#L388)、[internal_contexts.h:477](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/internal_contexts.h#L477)。

可读范例：计数增量与读上下文位于 [sum_store.h:73](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/playground/sum_store-dir/sum_store.h#L73)；定长与变长键分别位于 [test_types.h:16](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/test/test_types.h#L16)、[test_types.h:162](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/test/test_types.h#L162)。这些是源代码范例证据，不代表本次运行通过。

## 5. 持久化、维护与输出

| 签名 | 返回与完成协议 |
|---|---|
| `bool Checkpoint(IndexPersistenceCallback, HybridLogPersistenceCallback, Guid& token)` | 返回是否成功启动完整检查点；成功时生成 token。`true` 不是已经落盘。 |
| `bool CheckpointIndex(IndexPersistenceCallback, Guid& token)` | 仅索引检查点；有其他系统操作时可返回 `false`。 |
| `bool CheckpointHybridLog(HybridLogPersistenceCallback, Guid& token)` | 仅日志检查点；需要会话继续推进阶段。 |
| `Status Recover(const Guid& index_token, const Guid& hybrid_log_token, uint32_t& version, std::vector<Guid>& session_ids)` | 同步恢复；成功填充版本和可恢复会话 GUID；入口先清空输出。系统动作冲突返回 `Aborted`，索引/日志版本不等返回 `Corruption`。 |
| `bool Compact(uint64_t untilAddress)` | 使用临时 FasterKv 和日志扫描识别活记录并搬到尾部；此方法末尾直接返回，不自动调用截断。 |
| `bool CompactWithLookup(uint64_t until_address, bool shift_begin_address, int n_threads = 8, bool to_other_store = false, bool checkpoint = false)` | 查索引的多线程压缩，调用内等待工作线程以及所请求的后续阶段；要求活跃会话，地址介于 begin 与 safe-read-only 之间；`to_other_store` 依赖配对存储，不能独立开启。 |
| `bool ShiftBeginAddress(Address, GcState::truncate_callback_t, GcState::complete_callback_t)` | 启动 GC、更新逻辑 begin，后续通过回调分别通知截断和索引回收；不是只复制活数据的压缩操作。 |
| `bool GrowIndex(GrowCompleteCallback)` | 争用全局阶段并启动扩容；返回是否启动，回调给新大小。 |

证据：[faster.h:3307](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L3307)、[faster.h:3436](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L3436)、[faster.h:3495](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L3495)、[faster.h:3592](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L3592)、[faster.h:4287](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L4287)、[faster.h:4376](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L4376)。

持久化回调为 `void(Status)` 与 `void(Status, uint64_t persistent_serial_num)`；日志回调在参与会话的持久化阶段执行，序号来自此前执行上下文。GC 回调分别为 `void(uint64_t offset)`、`void()`；扩容回调为 `void(uint64_t new_size)`。证据：[checkpoint_state.h:21](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/checkpoint_state.h#L21)、[faster.h:3204](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L3204)、[gc_state.h:21](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/gc_state.h#L21)、[grow_state.h:15](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/grow_state.h#L15)。

文件系统设备在根路径下使用 `index-checkpoints/<GUID>/` 和 `cpr-checkpoints/<GUID>/`。索引包含 `ht.dat`，日志元数据含 `info.dat`，另有会话上下文持久化。源代码存在 `snapshot.dat` 路径，但当前 `fold_over_snapshot` 是编译期固定 `true`，不能将独立快照文件模式写成默认可配置能力。证据：[file_system_disk.h:496](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/device/file_system_disk.h#L496)、[mem_index.h:936](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/index/mem_index.h#L936)、[faster.h:2518](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L2518)、[faster.h:439](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L439)。Rust 已通过 [ADR 0005](adr/0005-extended-storage-and-checkpoint-format-scope.md) 正式裁决不兼容 C++ 二进制检查点文件且不支持 `snapshot.dat`（`wontfix`），持久化统一采用自描述小端 `RASTER*` 格式。

诊断接口中，`Size()` 返回 `tail_address - begin_address`，**是日志地址跨度而非有效键数量**；`DumpDistribution()` 输出索引分布；`NumActiveSessions()`、`AutoCompactionScheduled()`、`HlogMaxSizeReached()` 返回状态。`STATISTICS` 下另外暴露 `EnableStatsCollection()`、`DisableStatsCollection()`、`PrintStats()`。证据：[faster.h:260](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L260)、[faster.h:490](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/faster.h#L490)。

## 6. F2Kv 的额外 API 与差异

`F2Kv<K,V,D,HHI=MemHashIndex<D>,CHI=ColdIndex<D>>` 的构造参数包含热/冷两组索引配置、日志内存预算和路径；默认热可变比例 `0.6`、冷比例 `0`。也可以传入两组 `FasterKvConfig`。它公开 `hot_store` 与 `cold_store`，并总是启动一个后台状态工作线程。默认 F2 热冷自动压缩均开启，预算分别为 1 GiB 与 8 GiB。证据：[f2.h:19](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L19)、[f2.h:42](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L42)、[config.h:75](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/config.h#L75)。

| F2 公共入口 | 与单层实现的差异 |
|---|---|
| `Guid StartSession()` | 为热冷两层启动同一个新 GUID；没有允许调用者指定 GUID 的该重载。 |
| `uint64_t ContinueSession(const Guid&)` | 两层都继续，返回热层序号。 |
| `StopSession()`、`Refresh()`、`CompletePending(bool=false)` | 协调两层，以及额外的 RMW 重试队列。 |
| `Read(RC&, AsyncCallback, uint64_t)` | 先热后冷；热层墓碑转为最终 `NotFound`，不再回冷层读旧值；冷层命中可插入热读缓存。 |
| `Upsert(UC&, AsyncCallback, uint64_t)` | 转交热层。 |
| `Rmw(MC&, AsyncCallback, uint64_t)` | 热层 RMW、冷层读取、热层条件插入及必要重试构成组合操作。 |
| `Delete(DC&, AsyncCallback, uint64_t)` | 调用热层 `Delete(..., true)`，强制墓碑遮蔽冷层旧数据。 |
| `bool Checkpoint(HybridLogPersistenceCallback, Guid& token, bool lazy=true)` | 后台协调两层检查点；默认允许 2 秒延迟窗口；冲突时抛异常，不是单层的返回 `false` 行为。 |
| `Status Recover(const Guid& token, uint32_t& version, std::vector<Guid>& session_ids)` | 同 token 恢复两层；当前实现对底层失败归并成 `Aborted`。见下方静态问题。 |
| `bool CompactHotLog(uint64_t until_address, bool shift_begin_address, int n_threads=8)` | 将有效热记录迁移到冷层。 |
| `bool CompactColdLog(uint64_t until_address, bool shift_begin_address, int n_threads=8)` | 冷层内部压缩。 |
| `CompletePendingCompactions()`、`Size()`、`DumpDistribution()`、`NumActiveSessions()`、`AutoCompactionScheduled()` | `Size` 是两层日志跨度之和；会话数取两层最大值；其余协调两层。 |
| 条件配置和统计接口 | `TOML_CONFIG` 下 `FromConfigString` / `FromConfigFile`；`STATISTICS` 下统计控制与输出。 |

证据：[f2.h:90](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L90)、[f2.h:229](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L229)、[f2.h:303](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L303)、[f2.h:409](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L409)、[f2.h:577](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L577)、[f2.h:619](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L619)、[f2.h:731](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L731)。

**静态阅读发现，待验证：** `F2Kv::Recover` 的 `version` 引用参数没有赋值；底层任一层恢复失败会在将 F2 阶段复位前直接返回，留下 `RECOVER`；两层版本不一致只记警告。上述是可定位的源码行为，不是已复现测试失败，也不应作为需要原样复制到 Rust 的理想契约。证据：[f2.h:695](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/f2.h#L695)。

## 7. 扫描、设备和平台扩展

Rust 扫描页拥有记录副本，`ScannedRecord` 借用该页并提供 `address`、`info`、类型化 `key` / `value` 和 `size()`。不公开原始 `words` 切片，避免与值内部的原子访问重叠；原先用 `words.len() * 8` 取得记录长度的调用方应改用 `size()`。日志句柄移动或销毁后，已排队的 epoch 动作和 I/O 回调仍通过共享所有权保持页帧存活，详见 [ADR 0003](adr/0003-deferred-log-ownership.md)。

`LogRecordIterator<F>` 构造签名为 `(hlog_t* log, Buffering mode, Address begin, Address end, disk_t* disk)`，`GetNext(Address& record_address)` 同时返回记录指针和地址，也有无地址输出的 `GetNext()`。缓冲选项是 `UN_BUFFERED`、`SINGLE_PAGE`、`DOUBLE_PAGE`；同文件还包含页级以及并发页级迭代器。它读取日志物理记录，不能自动解释为去重、排除墓碑的逻辑快照。返回指针关联日志/缓冲存活期，Rust 需重新表达其借用边界。证据：[log_scan.h:784](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/log_scan.h#L784)、[log_scan.h:834](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/log_scan.h#L834)。

设备是模板协议：提供文件/日志文件类型、文件创建、检查点路径和目录、I/O 完成推进；文件核心接口包括 `Open` / `Close` / `Delete`、`ReadAsync(source,dest,length,callback,context)`、`WriteAsync(source,dest,length,callback,context)`、`alignment()`、`Truncate(...)`。I/O 回调签名为 `void(IAsyncContext*, Status, size_t bytes_transferred)`，区别于键值操作回调。`FileSystemFile` 自身的 `Truncate` 是仅回调的空操作，实际日志分段层负责相应回收，不能假设每一层都执行物理截断。证据：[file_system_disk.h:25](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/device/file_system_disk.h#L25)、[async.h:24](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/core/async.h#L24)。

当前平台头文件 `_WIN32` 选择 Windows，否则选择 Linux 文件实现；没有看到独立 macOS I/O 实现。因此本次在 macOS 上能阅读代码不等于原生构建和 I/O 运行支持。`USE_URING` 默认关闭；`USE_BLOBS` 默认关闭，开启后关联 Azure 依赖及示例。TOML 入口受 `TOML_CONFIG` 控制，在当前常用 Debug/Release 配置中启用。证据：[file.h:6](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/src/environment/file.h#L6)、[CMakeLists.txt:10](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/CMakeLists.txt#L10)、[CMakeLists.txt:29](https://github.com/microsoft/FASTER/blob/321d872eabda6a0345c8bd76419f89723ed864ae/cc/CMakeLists.txt#L29)。

## 8. 典型调用流程与迁移验收输入

### 常规单线程会话

1. 定义可存储键值及四类上下文，选择设备、索引与日志预算，构造 store。
2. 当前线程调用 `StartSession()`，保留会话 GUID。
3. 按应用序号调用 `Upsert` / `Read` / `Rmw` / `Delete`。若返回同步结果，立即处理状态及原上下文输出；若 `Pending`，由完成回调处理副本输出。
4. 循环中定期 `Refresh()` 和 `CompletePending(false)`，结束前 `CompletePending(true)`。
5. 若需要可恢复进度，启动检查点，并持续推进到持久化回调成功，记录 token 和持久化序号；只完成挂起 I/O 不替代此步骤。
6. `StopSession()`，最后销毁实例。

### 恢复继续执行

1. 构造使用相同持久化数据布局与设备路径的实例，在恢复完成前不启动业务读写会话。
2. `Recover(index_token, hybrid_log_token, version, session_ids)` 并检查最终状态。F2 使用单 token 入口，但需先明确上文静态问题的处理方式。
3. 为待继续的 GUID 调用 `ContinueSession`，取得已持久化序号。
4. 应用从该恢复边界决定哪些操作需要重放，并从正确的后继序号继续；不能仅依据进程崩溃前客户端最后一次 `Ok` 判断已持久化。

### 后续 Rust 验收应保留的行为矩阵

- 同一业务操作在内存同步完成、日志磁盘 `Pending`、索引磁盘 `Pending` 三条路径上输出一致。
- 读不存在 / 墓碑；RMW 不存在是否创建；F2 删除冷层已有键后不能读到旧值。
- 变长键、浅键写入、值增长、原子更新失败回退；异步上下文不依赖原栈数据继续存活。
- 多线程会话与检查点、扩容、压缩请求竞争或交错时能够推进，退出会话前能收齐结果；单个存储的顶层系统动作仍按状态机串行协调。
- 恢复输出 token、版本、GUID、持久化序号可用于正确重放；错误恢复后对象状态可解释。
- `Size`、扫描记录数、有效键数分别验证，避免指标和逻辑 API 混用。

这些是从现有契约提取的验收需求，不代表本次已经编写或执行了相应测试，也不预先决定 Rust 的接口设计。

## 9. Rust 异步等待、可观测性与工具补充（ADR-0007）

- 线程绑定会话新增 `complete_pending_wait`（非忙等条件变量）与 `complete_pending_future`。
- 上述能力同时覆盖 `Session`、`ColdIndexSession`、`ColdStoreSession` 与 `F2Session`。
- 新增 `FasterKv::set_refresh_callback` 与 `F2Kv::set_refresh_callback` 生命周期回调。
- 可选 `--features tracing` 在冷路径输出结构化运维事件，关闭时零开销。
- `--features stats` 派生 `serde::Serialize`，并新增 `LatencyHistogram` 与 `MaintenanceStats`。
- 提供 `inspect_path` 与 `raster-inspect [--json] <path>` 离线检查单层和 F2 检查点。
- `libaio`、冷层自定义设备与无锁 ReadCache 淘汰已裁决为 `wontfix`。
- 上述完整裁决与约束详见 [ADR-0007](adr/0007-async-observability-and-edge-parity.md)。
