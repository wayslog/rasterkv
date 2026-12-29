//! One publication scope for a whole write batch. Even an unlogged batch in
//! a WAL store shares the ordering of other mutations and invalidates stamps.

use super::{FasterKvCore, StoreWal, WalStripeGuard, WalStripeStamp, WalSyncTicket};
use crate::types::record::Record;
use crate::types::{Key, Status, Value, WalWriteMode, WriteBatchError};
use crate::wal::{MAX_BATCH_BODY, WalBatch, WalOpKind, WalStripeMask, WalStripes};
use std::num::NonZeroU64;

pub(in crate::store) struct BatchWalGuard<'a, K: Key, V: Value> {
    locked: Option<(&'a StoreWal<K, V>, WalStripes<'a>)>,
    bucket_mask: u64,
    body: WalBatch,
    mode: WalWriteMode,
}

impl<K: Key, V: Value> FasterKvCore<K, V> {
    /// A small index may put hashes with different low bytes in the same
    /// chain. All such publishers must hold the same stripe.
    #[inline]
    pub(super) fn stripe_hash(&self, hash: u64) -> u64 {
        hash & (self.index.buckets() - 1)
    }

    pub(in crate::store) fn wal_copy_guard(&self, hash: u64) -> Option<WalStripeGuard<'_, K, V>> {
        self.active_wal()
            .map(|wal| WalStripeGuard::lock(wal, self.stripe_hash(hash)))
    }

    pub(in crate::store) fn check_batch_wal(
        &self,
        mode: WalWriteMode,
    ) -> Result<u64, WriteBatchError> {
        if self.active_wal().is_none() && mode == WalWriteMode::ForceSync {
            return Err(WriteBatchError::WalSyncUnavailable);
        }
        if self.has_poisoned_wal() {
            return Err(Status::IoError.into());
        }
        Ok(
            if self.active_wal().is_some() && mode != WalWriteMode::Disabled {
                MAX_BATCH_BODY
            } else {
                u64::MAX
            },
        )
    }

    pub(in crate::store) fn lock_batch_wal(
        &self,
        hashes: impl Iterator<Item = u64>,
        mode: WalWriteMode,
    ) -> Result<BatchWalGuard<'_, K, V>, WriteBatchError> {
        let bucket_mask = self.index.buckets() - 1;
        let locked = if let Some(wal) = self.active_wal() {
            let mut mask = WalStripeMask::default();
            for hash in hashes {
                mask.insert(hash & bucket_mask);
            }
            let stripes = wal.engine.lock_stripes(&mask);
            if wal.engine.is_poisoned() {
                return Err(Status::IoError.into());
            }
            Some((wal, stripes))
        } else {
            None
        };
        Ok(BatchWalGuard {
            locked,
            bucket_mask,
            body: WalBatch::default(),
            mode,
        })
    }
}

impl<K: Key, V: Value> BatchWalGuard<'_, K, V> {
    pub(in crate::store) fn unchanged(&self, hash: u64, stamp: WalStripeStamp) -> bool {
        self.locked.as_ref().is_none_or(|(_, stripes)| {
            WalStripeStamp(stripes.sequence(hash & self.bucket_mask)) == stamp
        })
    }

    /// # Safety
    /// The record has a complete key and initialized post-image, protected
    /// by the caller's epoch. A delete supplies its tombstone policy.
    pub(in crate::store) unsafe fn capture(
        &mut self,
        record: Record<K, V>,
        delete: Option<bool>,
    ) -> Result<(), WriteBatchError> {
        if let Some((wal, _)) = self.locked.as_ref()
            && self.mode != WalWriteMode::Disabled
        {
            let kind = delete.map_or(WalOpKind::Upsert, |force_tombstone| WalOpKind::Delete {
                force_tombstone,
            });
            self.body
                .push(
                    kind,
                    |out| {
                        // SAFETY: The caller protects the complete inline key.
                        unsafe { (wal.encode_key)(record.key_ptr(), out) }
                    },
                    |out| {
                        // SAFETY: Only a live, initialized value is encoded.
                        unsafe { (wal.encode_val)(record.value_ptr(), out) }
                    },
                )
                .map_err(|batch_bytes| WriteBatchError::BatchTooLarge {
                    batch_bytes,
                    limit_bytes: MAX_BATCH_BODY,
                })?;
        }
        Ok(())
    }

    /// Called exactly once after publishing at least one live mutation.
    pub(in crate::store) fn commit(self, version: u32) -> WalSyncTicket {
        if let Some((wal, mut stripes)) = self.locked {
            stripes.record_publication();
            if self.mode != WalWriteMode::Disabled {
                let lsn = wal.engine.enqueue_batch(version, &self.body);
                if self.mode != WalWriteMode::Buffered {
                    return WalSyncTicket(NonZeroU64::new(lsn));
                }
            }
        }
        WalSyncTicket::noop()
    }
}
