# ADR-0010: 旁路批次 `fdatasync` 组提交 WAL 与非侵入式 `WalCodec`

- **状态**: 已采纳
- **日期**: 2026-12-23

## 1. 背景

上游 FASTER 论文与 C++ 实现采用并发前缀恢复（CPR）检查点协议：日常 `upsert`、`rmw` 与 `delete` 仅修改内存可变区（`HybridLog` mutable region）而不同步刷盘，故障恢复只能回退至最近一次已提交的检查点版本 `v`。对于要求“任何已确认写入（含进程崩溃、内核崩溃与掉电）均零数据丢失（`RPO = 0`）”的工作负载，仅靠提高 CPR 频率或将 `HybridLog` 页改为同步刷盘均不可行：

1. CPR 检查点需要序列化完整哈希表或增量状态，且依赖全会话纪元推进，无法作为微秒级逐笔写屏障。
2. `HybridLog` 允许在可变区执行原地更新（in-place atomic / mutable updates）且哈希索引常驻内存；即便同步刷写 `HybridLog` 页，重启时若无配套索引检查点或操作日志也无法重建索引并区分未提交修改。
3. 同时必须满足两项硬约束：
   - 不得破坏 [ADR-0009](0009-cpp-faster-binary-compatibility.md) 确立的上游 C++ FASTER 单层及 `F2Kv` 多层磁盘文件 100% 二进制兼容；
   - 未启用 WAL 的自定义 `Key` / `Value` 类型不得被迫实现任何额外持久化编解码 trait。

## 2. 采纳的决策

### 2.1 旁路（Sidecar）WAL 目录与抗撕裂帧格式

- WAL 独立存放在用户配置的 `<wal_dir>/` 下（默认位于 `<checkpoint_dir_or_filepath>/wal` 或 `<f2_root>/wal`，不改动任何 `log.log0..N`、`index-checkpoints/`、`cpr-checkpoints/` 或 `f2-checkpoints/` 文件格式）：
  - `manifest`（魔数 `"RASTERW1"`，无检查点时 32B 主体 + 8B `checksum_word(crc32c)` 尾，含检查点时 80B 主体 + 8B `checksum_word(crc32c)` 尾）：通过 `.tmp` -> `sync_all()` -> `rename` -> `sync_dir` 原子发布检查点绑定令牌、已提交 CPR `committed_version`、`cut_lsn` 与最小保留段号 `min_kept_segment`。
  - `wal.<16-hex>.log` 段文件：默认 `64 MiB`（最小 `64 KiB`）预分配（`set_len` + `sync_all()` + `sync_dir`），包含 32B 校验段头（`"RASTWSEG"`）与连续帧（`"RWL"` 24B 帧头 + 键值载荷 + 8B 反全零/反全一 `checksum_word(crc32c)` 帧尾）。
- 打开与恢复时，在底层 `Device` 创建目录前，自底向上持久化同步 WAL 目录、存储目录及检查点目录的全部新建祖先与既有父目录。按段有界内存流式校验与重放（`64 KiB` 流式读缓冲 + 24B 帧头前置校验后的单帧复用缓冲区，峰值内存与累计 WAL 总体积无关）。默认拒绝可检测的保留段缺失、空内部段、首段起始 LSN 断层与 `< cut_lsn` 截断。
- `Strict` 和 `PointInTime` 都先只读扫描现有 WAL，确定连续有效帧的边界。按 §2.4 验证并恢复适用的检查点，成功重放应保留的记录后，才执行截断、删除段或写入恢复标记，并在开放写入前同步修复结果。若检查点验证、恢复或 WAL 重放失败，原有 WAL 段和 `manifest` 保持不变。
- `WalManifest` v1 记录最小保留段号和检查点的 `cut_lsn`，不记录最后写入的段号。若末尾整段丢失后，剩余段号和 LSN 仍连续且满足检查点的保留要求，恢复时无法区分这种缺失与正常结束。引擎只能报告可检测的 WAL 缺失和损坏。
- 默认严格模式（`Strict`）将尾段中的半截帧（torn tail）或 CRC 校验失败的帧及其后续内容截去，保留到上一个完整且校验通过的帧。成功打开时，`WalRecoverySummary::truncated_from_lsn` 应报告截断处预期的首个 LSN。例如尾段中 LSN 5 的帧 CRC 校验失败，即使 LSN 6 完整，也只保留到 LSN 4，报告 `Some(5)`。正常结束或预分配的全零尾部返回 `None`。
- 一旦某次 WAL 批次写盘或 `fdatasync` 失败，引擎立即锁存 `fatal_err`（`poisoned`）毒化状态：后续写入在修改内存 `HybridLog` 与哈希索引前即快速返回 `Status::IoError`，且单层 `FasterKv` 与双层 `F2Kv` 拒绝启动或提交任何检查点推进，彻底杜绝短暂 I/O 故障恢复后在磁盘上留下 LSN 缺口或将未确认脏写固化进检查点。

### 2.2 非侵入式 `WalCodec` Trait 与对 `ADR-0008` 表面的增量扩展

- 新增安全公共 trait `WalCodec`（位于 `rasterkv::types::WalCodec`），自动为全部内置标量（`u8..=u128`、`i8..=i128`、`usize`、`isize`、`f32`、`f64`）、内置原子值（`AtomicU32`、`AtomicU64`、`AtomicI32`、`AtomicI64`）、定长字节数组 `[u8; N]` 以及变长内联字节类型（`SpanByteKey`、`SpanByte`、`AtomicSpanByte`，其中 `AtomicSpanByte` 保留预分配 `capacity`）提供默认实现；变长内联记录的底层原始指针与尺寸分派表通过 crate 私有字段密封（外部安全代码无法伪造内联分配尺寸或跳过槽位初始化），定长类型重放时强制校验 `size() == size_of::<Self>()`。
- `Key` 与 `Value` **不**继承 `WalCodec`；`FasterKv<K, V>` 与 `F2Kv<K, V>` 结构体及其常规构造函数保持原有 `K: Key, V: Value` 约束，仅 `FasterKv::open_with_wal`、`FasterKv::with_device_and_wal` 与 `F2Kv::open_with_wal` 要求 `K: Key + WalCodec, V: Value + WalCodec`。内部通过函数指针擦除将 WAL 钩子挂载到 `FasterKvCore`。
- 相对 [ADR-0008](0008-layered-module-architecture-and-clean-crate-surface.md) 的三项局部增量修订：公共子模块新增 `rasterkv::wal`（§2.2），`store/` 向 `tier/` 暴露窄 `pub(crate) mod wal_hook` 接缝（§2.1），自定义 `Device` 公共入口在 `FasterKv::with_device` 基础上新增 `FasterKv::with_device_and_wal`（§3）。

### 2.3 256 分片发布串行化与无锁等待的 Leader-Follower 批次 `fdatasync`

- **写后像（Post-Image）记录**：所有用户变更（原地或追加 `upsert`、原地或追加或异步挂起 `rmw`、原地或追加墓碑 `delete`）在内存发布点持有按 `key_hash` 分片的 256 路轻量互斥锁，使同一键的内存可见顺序与 WAL LSN 顺序严格一致；分片锁**绝不**跨越 `HybridLog` 块分配（`block_allocate_tracked`）或磁盘 I/O，彻底杜绝与 `LightEpoch` 页回收的锁序死锁。
- **双缓冲 Leader-Follower 组提交**：线程将帧追加至 `pending_buf` 后释放缓冲区锁，先行释放同步与 `Phase::Prepare` 挂起请求持有的 CPR `CheckpointLocks` 及 `F2Kv::hot_cut` 读锁，并临时挂起当前会话的 `LightEpoch` 纪元保护。首个等待者成为 Leader，交换双缓冲并一次性写出整批帧后对预分配段执行单次 `sync_data()`（`fdatasync`），唤醒整批 Follower 后才向调用方返回 `Status::Ok`。

### 2.4 CPR 版本精确过滤、跨崩溃单调水位与单层 / F2 检查点协同裁剪

- 每条 WAL 帧记录写入操作生效时的 32 位 CPR `op_version`。当检查点从版本 `v` 推进到 `v + 1` 时，所有属于 `<= v` 的记录（`(op_version.wrapping_sub(committed_version) as i32) <= 0`）均已精确包含在检查点快照中，仅 `> v` 的记录在恢复检查点后按 LSN 幂等重放；恢复结束开放写入前，将实例起始 CPR `version` 推进至不低于保留 WAL 帧所需单调水位，防止未提交检查点中止或 C++ `Recover` 版本归零后发生跨崩溃 `op_version` 倒退。`WalManifest` v1（`RASTERW1`）保持存储无关，不写入任何日志地址水位；当 `wal/manifest` 已记录检查点锚点 `m` 时，单层 `FasterKv` 与双层 `F2Kv` 仅在**磁盘上仍可读取 `m` 的检查点元数据且实测磁盘检查点 `D` 严格领先于 `m`**（优先按地址进度排序，其次比较 CPR 版本，以兼容 C++ `Recover` 版本归零后的新检查点）时，才允许 `D` 取代 `m`——并在 `D.version <= m.committed_version` 时将 `cut_lsn` 设为 `durable_at_open`（否则沿用 `m.cut_lsn`），于重放与水位推进完成后、开放后续写入前立即将接管的检查点绑定及其固定 `cut_lsn` 写回 `wal/manifest`，防止后续无检查点重启重复跳写。若 `wal/manifest` 已引用锚点 `m`，但 `m` 在磁盘上缺失或损坏（无法区分磁盘快照回滚与外部/C++ 向前裁剪），或者磁盘缺失检查点、或者 `F2Kv` 误以纯内存热层模式打开，单层与双层均必须直接 fail-closed 返回错误，绝不猜测接管其他磁盘检查点。
- 单层 `FasterKv` 在完整检查点（或同版本配对的 `checkpoint_index` + `checkpoint_hybrid_log`）完成 `PersistenceCallback` 后自动推进 `wal/manifest` 并裁剪旧段；双层 `F2Kv` 禁用热层单边裁剪，严格推迟至阶段二冷层检查点与 `f2-checkpoints` 发布成功后才推进 `wal/manifest` 并删除旧 WAL 段。

### 2.5 WAL 恢复模式与连续前缀

`FasterKv::open_with_wal`、`FasterKv::with_device_and_wal` 和 `F2Kv::open_with_wal` 共用 `WalConfig::recovery_mode`，默认值为 `WalRecoveryMode::Strict`。[Issue #79](https://github.com/wayslog/rasterkv/issues/79) 引入显式选择的 `WalRecoveryMode::PointInTime`，允许在内部损坏处截断 WAL。截断可能舍弃已确认的写入。

**两种模式都拒绝启动的情况**

- `manifest` 损坏，或其引用的检查点锚点缺失、损坏或不匹配。即使另有完整的磁盘检查点，也必须遵守 §2.4 的锚点规则。
- 发生 I/O 错误、遇到不支持的格式，或帧通过 CRC 校验但操作码未知、内容非法。即使该帧位于尾段，也须保留原始 WAL 并返回错误。
- 没有检查点且第 0 段缺失，但后续段仍存在。首次打开空库时没有任何 WAL 段，可以正常启动。

**连续前缀的边界**

`PointInTime` 仅允许修复 WAL 段或帧的 CRC 校验失败、物理截断、缺段和 LSN 断层。没有检查点时从第 0 段的 LSN 1 开始，有已验证的检查点时从 `cut_lsn + 1` 开始。遇到第一个检查点未覆盖的缺口就停止，按 §2.1 截去损坏后缀并删除后续段。按 [ADR-0011](0011-atomic-write-batch-and-compound-wal.md) 的复合帧边界保留或舍弃整个写批次。

| WAL 和检查点状态 | `PointInTime` 恢复结果 |
| --- | --- |
| 无检查点，第 0 段完整且止于 LSN 40，第 1 段缺失，第 2 段完整 | 保留第 0 段，删除第 2 段，报告 `Repaired` 和 `Some(41)` |
| `cut_lsn = 80`，前段损坏，下一段的段头和首帧通过校验，首帧为 LSN 81 | 检查点已覆盖损坏部分。从 81 起按 §2.4 过滤并重放，报告 `Repaired`。若后续完整，截断位置为 `None` |
| `cut_lsn = 80`，LSN 81 无法恢复，下一段从 82 开始 | 仅恢复检查点，按 §2.6 从 81 续写，报告 `CheckpointOnly` |

### 2.6 仅从检查点恢复

当 WAL 末尾低于 `cut_lsn` 或保留段的首个 LSN 大于 `cut_lsn + 1` 时，`Strict` 拒绝启动。若 WAL 损坏且无法从 `cut_lsn + 1` 接续，显式选择 `PointInTime` 时，须先按 §2.4 验证检查点锚点并成功恢复检查点。检查点已覆盖截至 `cut_lsn` 的写入，因此恢复后从 `cut_lsn + 1` 续写。修复完成后，即使没有新写入，也必须能以 `Strict` 重新打开。

仅从检查点恢复时，沿用 `WalManifest` v1，按检查点的 `cut_lsn` 决定是否写入 WAL 恢复标记帧。

- `cut_lsn > 0` 时，在新保留段起始处写入标记帧。标记帧使用检查点的 `cut_lsn`，不携带键值，不执行写操作，也不计入 `replayed_records`。`Strict` 据此识别已完成的修复，仍拒绝意外丢失的必需 WAL 段。
- `cut_lsn = 0` 时，空 WAL 已满足检查点的保留要求。省略标记帧，保留检查点，下一笔写入使用 LSN 1。因损坏退回该检查点时报告 `CheckpointOnly`，正常打开空 WAL 时不报告修复。

例如检查点覆盖到 LSN 80，WAL 只剩到 LSN 70。恢复结果为 `CheckpointOnly`，`replayed_records` 为 0，标记帧的 LSN 和 `durable_lsn` 均为 80。下一笔写入使用 LSN 81。

### 2.7 WAL 恢复结果与公共接口

`WalRecoverySummary` 用 `outcome: WalRecoveryOutcome` 表示本次成功打开的结果，用 `truncated_from_lsn: Option<u64>` 标明截断位置。两种恢复模式共用这份报告。

| `outcome` | 本次恢复 | `truncated_from_lsn` |
| --- | --- | --- |
| `Clean` | 无需修复，包括正常重放、预分配零填充和读取已有恢复标记 | `None` |
| `Repaired` | 截去损坏的 WAL 后缀，保留连续前缀 | 首个舍弃位置的预期 LSN |
| `Repaired` | 仅清理检查点已覆盖的坏段，保留从 `cut_lsn + 1` 开始的连续记录 | `None` |
| `CheckpointOnly` | 因 WAL 损坏或缺失而仅恢复检查点 | 首个可确定的截断 LSN，无法确定时为 `None` |

恢复结果只描述本次打开。若所需 WAL 段全部缺失，即使无法确定首个缺失 LSN，`CheckpointOnly` 也能明确报告这次修复。修复后正常重启返回 `Clean`。

在 0.2.0 发布前确定 `WalConfig` 的字段，保留与 `StoreConfig` 一致的结构体字面量用法。调用方可用 `..WalConfig::default()` 填充其余字段。未来新增字段会影响逐一列出全部字段的调用方。仅给 `WalRecoverySummary` 添加 `#[non_exhaustive]`，以便后续扩展恢复报告。

## 3. 后果

- 单层 `FasterKv` 与双层 `F2Kv` 对 WAL 同步完成后确认的写入提供进程崩溃和掉电时的 `RPO = 0` 持久性。高并发下通过组提交摊销 `fdatasync` 延迟。介质损坏或 WAL 文件丢失可能导致已确认的写入丢失。
- 未启用 WAL 的工作负载保持零额外类型约束与零 WAL 分支/锁开销；经一次正常检查点折叠后，存储主目录继续保持与上游 C++ FASTER 100% 零转换直接互开。
