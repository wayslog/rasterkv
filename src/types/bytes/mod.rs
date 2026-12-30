//! Built-in safe variable-length inline byte key/value types and operation contexts.
//!
//! This module provides audited, zero-user-`unsafe` equivalents of FASTER C++'s
//! `SpanByte` for variable-length byte slices:
//!
//! - [`SpanByteKey`]: inline variable-length byte key (`4`-byte length header +
//!   inline bytes).
//! - [`SpanByte`]: immutable append-on-update inline byte value (`4`-byte length
//!   header + inline bytes). Updates and RMWs always append a new record to the
//!   tail (zero locking overhead).
//! - [`AtomicSpanByte`]: concurrent in-place updatable inline byte value
//!   (`16`-byte generation/capacity/length header + inline atomic bytes).
//!   In-place updates fit within the record's fixed `capacity` using a seqlock;
//!   larger updates mark `REPLACED` and trigger an RCU append to the tail.
//! - [`BytesRead`], [`BytesUpsert`], [`BytesRmw`], [`BytesDelete`]: safe
//!   operation contexts working with both single-tier and F2 stores.

mod atomic_span;
mod contexts;
mod span;

pub use atomic_span::AtomicSpanByte;
pub use contexts::{BytesDelete, BytesRead, BytesRmw, BytesUpsert};
pub(super) use span::write_span_key;
pub use span::{SpanByte, SpanByteKey};
