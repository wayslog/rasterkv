//! Core key-value traits, record layout, status codes, options, and built-in byte types.

pub mod address;
pub mod batch;
pub mod bytes;
pub mod guid;
pub mod kv;
pub mod options;
pub(crate) mod record;
pub mod status;
pub mod wal_codec;

pub use address::Address;
pub use batch::{
    BatchHandle, BatchSubmit, SpanByteValue, WalWriteMode, WriteBatch, WriteBatchError,
    WriteBatchHandler, WriteOptions,
};
pub use bytes::{
    AtomicSpanByte, BytesDelete, BytesRead, BytesRmw, BytesUpsert, SpanByte, SpanByteKey,
};
pub use guid::Guid;
pub use kv::{
    DeleteContext, Key, KeyContext, ReadContext, RmwContext, UpsertContext, Value, ValueSlot,
    faster_hash, faster_hash_u64,
};
pub use options::{DeleteOptions, ReadOptions, RmwOptions};
pub use record::{FIRST_VALID_OFFSET, RecordInfo};
pub use status::Status;
pub use wal_codec::WalCodec;
