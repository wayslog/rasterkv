# RasterKV 文档

RasterKV 是 FASTER 的 Rust 实现，按 FASTER C++ 契约重写，性能目标为不低于 C++。

| 文档 | 内容 |
| --- | --- |
| [项目结构与构建](01-项目结构与构建.md) | Rust 构建、模块、示例与测试入口，以及 C++ 调研记录 |
| [核心抽象与架构](02-核心抽象与架构.md) | 索引、变长混合日志、设备、会话、epoch、检查点、协作压缩与 F2 热冷分层架构 |
| [功能与 API 契约](03-功能与API契约.md) | 当前 Rust 单层与 F2 trait、操作选项、维护与 TOML 配置，以及 C++ API 对照 |
| [Rust 改写关键约束](04-Rust改写关键约束.md) | 从 C++ 源码归纳的移植风险与需保留的语义 |
| [FASTER 契约重写计划](05-FASTER契约重写计划.md) | 当前执行计划：模块结构、阶段 A–E、验收门槛 |
| [变长键值与收尾计划](06-变长键值与收尾计划.md) | V0–V5、D+、E 的范围、执行记录与验收状态 |
| [审查修复与重新验收](07-审查修复与重新验收.md) | 并发与健全性修复、资源边界、检查点结果语义及新测量方案 |
| [C++ FASTER 完整功能对齐路线图](11-C++FASTER完整功能对齐路线图.md) | 相对 C++ `321d872e` 的完整功能缺口审计、完成目标与 M1–M4 路线图 |
| [生产运维与排障手册](12-生产运维与排障手册.md) | 容量规划、会话与 Epoch 调度、检查点备份、Linux/io_uring 调优与排障 |
| [测试覆盖率](13-测试覆盖率.md) | 常用路径、故障传播、恢复边界和覆盖率检查命令 |
| [ADR 0001](adr/0001-adopt-faster-cpp-contract.md) | 采用 FASTER C++ 契约并重写引擎的决策 |
| [ADR 0002](adr/0002-variable-length-records.md) | KeyContext、ValueSlot、变长记录与默认操作快路径 |
| [ADR 0003](adr/0003-deferred-log-ownership.md) | 延迟日志任务的所有权、扫描借用边界与审查修复 |
| [ADR 0004](adr/0004-f2-quiescent-checkpoints.md) | F2 静默与并发非阻塞联合检查点、两代目录与恢复设计 |
| [ADR 0005](adr/0005-extended-storage-and-checkpoint-format-scope.md) | 扩展云存储（`StorageDevice`/Azure）、C++ 二进制检查点互通与遗留历史路径的范围裁决 |
| [ADR 0006](adr/0006-persistence-checksums-and-corruption-hardening.md) | `RASTER*` 持久化 CRC32C 校验和、索引条目校验与日志链损坏防御边界 |
| [ADR 0007](adr/0007-async-observability-and-edge-parity.md) | 运行时无关 Future、tracing/stats 可观测性、refresh 回调与边角裁决 |
| [ADR 0008](adr/0008-layered-module-architecture-and-clean-crate-surface.md) | 自底向上分层模块架构、收敛公共 crate 表面与内部设备测试接缝 |
| [ADR 0009](adr/0009-cpp-faster-binary-compatibility.md) | 与上游 C++ FASTER 单层及 F2 多层的 100% 零转换双向二进制兼容 |
| [ADR 0010](adr/0010-sidecar-group-commit-wal.md) | 旁路批次 `fdatasync` 组提交 WAL 与非侵入式 `WalCodec` |

01–04 首先说明当前 Rust 实现，再保留对 FASTER C++ 固定提交 `321d872eabda6a0345c8bd76419f89723ed864ae` 的历史源码调研；其中 `cc/` 路径相对于 FASTER 根目录。
