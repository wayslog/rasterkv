//! Common imports for single-store reads, writes, updates, and deletes.
//!
//! `use rasterkv::prelude::*;` brings the built-in [byte types](crate::types::bytes)
//! and the traits for custom requests into scope. For a two-tier store, also
//! import [`F2Config`](crate::F2Config) and [`F2Kv`](crate::F2Kv).

pub use crate::LogConfig;
pub use crate::store::{FasterKv, Session, Status, StoreConfig};
pub use crate::types::{
    AtomicSpanByte, BatchHandle, BatchSubmit, BytesDelete, BytesRead, BytesRmw, BytesUpsert,
    DeleteContext, KeyContext, ReadContext, RmwContext, SpanByte, SpanByteKey, SpanByteValue,
    UpsertContext, ValueSlot, WalCodec, WalWriteMode, WriteBatch, WriteBatchError,
    WriteBatchHandler, WriteOptions,
};
pub use crate::wal::{WalConfig, WalRecoveryMode, WalRecoveryOutcome, WalRecoverySummary};
