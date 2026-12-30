//! Submission results, completion state and write batch validation errors.
use crate::types::Status;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Controls WAL durability for one write batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WalWriteMode {
    /// Wait for durable group commit when the store has a WAL.
    #[default]
    StoreDefault,
    /// Require an enabled WAL and wait for durable group commit.
    ForceSync,
    /// Enqueue without waiting. Call `sync_wal` to establish a durable boundary.
    Buffered,
    /// Omit this write from the WAL. Checkpoints can still include the write.
    Disabled,
}

/// Options for a single write batch submission.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteOptions {
    /// The durability policy for this submission.
    pub wal_mode: WalWriteMode,
}

impl WriteOptions {
    /// Use the store's default durability policy.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the WAL policy, replacing any previous selection.
    pub fn with_wal_mode(mut self, mode: WalWriteMode) -> Self {
        self.wal_mode = mode;
        self
    }
}

/// A submission or save point error. The engine's eight status codes stay
/// compatible with C++ FASTER.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteBatchError {
    /// The mutable log window or the compound WAL frame limit was exceeded.
    BatchTooLarge { batch_bytes: u64, limit_bytes: u64 },
    /// The operation at this zero-based index cannot fit on a log page.
    RecordTooLarge {
        op_index: usize,
        record_bytes: u32,
        page_bytes: u32,
    },
    /// The save point stack was empty.
    NoSavePoint,
    /// The caller required WAL durability on a store without a WAL.
    WalSyncUnavailable,
    /// The underlying store rejected the operation.
    Engine(Status),
}

impl WriteBatchError {
    /// Convert a batch error to a status, including for asynchronous completion.
    pub fn to_status(&self) -> Status {
        match self {
            Self::Engine(status) => *status,
            Self::NoSavePoint => Status::NotFound,
            _ => Status::InvalidArgument,
        }
    }
}

impl fmt::Display for WriteBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BatchTooLarge {
                batch_bytes,
                limit_bytes,
            } => write!(
                f,
                "write batch requires {batch_bytes} bytes and exceeds the {limit_bytes}-byte limit"
            ),
            Self::RecordTooLarge {
                op_index,
                record_bytes,
                page_bytes,
            } => write!(
                f,
                "operation {op_index} requires {record_bytes} bytes on a {page_bytes}-byte page"
            ),
            Self::NoSavePoint => f.write_str("no save point in this write batch"),
            Self::WalSyncUnavailable => f.write_str("forced sync requires a WAL-enabled store"),
            Self::Engine(status) => write!(f, "write batch failed with {status:?}"),
        }
    }
}

impl std::error::Error for WriteBatchError {}

impl From<Status> for WriteBatchError {
    fn from(value: Status) -> Self {
        Self::Engine(value)
    }
}

/// A thread-safe observation of one pending write batch. Drive completion on
/// the submitting session. Clearing or dropping the input batch is safe.
#[derive(Clone, Debug)]
pub struct BatchHandle(Arc<AtomicU8>);

impl BatchHandle {
    pub(crate) fn pending() -> Self {
        Self(Arc::new(AtomicU8::new(Status::Pending as u8)))
    }

    pub(crate) fn finish(&self, status: Status) {
        debug_assert_ne!(status, Status::Pending);
        self.0.store(status as u8, Ordering::Release);
    }

    /// The current status, or `Status::Pending` until completion.
    pub fn status(&self) -> Status {
        const STATES: [Status; 8] = [
            Status::Ok,
            Status::Pending,
            Status::NotFound,
            Status::Aborted,
            Status::OutOfMemory,
            Status::IoError,
            Status::Corruption,
            Status::InvalidArgument,
        ];
        STATES[self.0.load(Ordering::Acquire) as usize]
    }

    /// Whether this batch still needs completion.
    pub fn is_pending(&self) -> bool {
        self.status() == Status::Pending
    }
}

/// The whole write batch completes once. Only pending submissions allocate a
/// shared completion handle.
#[derive(Debug)]
#[must_use = "check the write batch status and drive pending I/O on its session"]
pub enum BatchSubmit {
    /// The submission completed synchronously.
    Done(Status),
    /// The session owns an independent copy of the work.
    Pending(BatchHandle),
}

impl BatchSubmit {
    /// The current status, including the final result after a pending operation.
    pub fn status(&self) -> Status {
        match self {
            Self::Done(status) => *status,
            Self::Pending(handle) => handle.status(),
        }
    }

    /// Whether the submission is still pending.
    pub fn is_pending(&self) -> bool {
        self.status() == Status::Pending
    }
}
