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
- 打开与恢复时在底层 `Device` 创建目录前，自底向上持久化同步 WAL 目录、存储目录及检查点目录的全部新建祖先与既有父目录；按段有界内存流式校验与重放（`64 KiB` 流式读缓冲 + 24B 帧头前置校验后的单帧复用缓冲区，峰值内存与累计 WAL 总体积无关），严格拦截保留段缺失、空内部段、首段起始 LSN 断层与 `< cut_lsn` 截断；自动识别预分配零填充尾及掉电导致的半截帧（torn tail），在恢复重放前将尾段截断并同步修复至最后一个完整校验帧边界。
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

## 3. 后果

- 启用 WAL 后，单层 `FasterKv` 与双层 `F2Kv` 对每一次返回 `Status::Ok` 的写入均提供掉电安全的 `RPO = 0` 持久性，高并发下通过单次批次 `fdatasync` 摊销磁盘同步延迟。
- 未启用 WAL 的工作负载保持零额外类型约束与零 WAL 分支/锁开销；经一次正常检查点折叠后，存储主目录继续保持与上游 C++ FASTER 100% 零转换直接互开。
