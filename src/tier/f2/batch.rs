//! Supply F2's cold reader and migration cut to the hot batch reservation.
//! All planning, CPR participation and WAL publication belong to the store.

use super::F2Session;
use crate::store::session::BatchRoute;
use crate::types::{BatchSubmit, Key, Value, WriteBatch, WriteBatchError, WriteOptions};

impl<K: Key, V: Value> F2Session<'_, K, V> {
    /// Submit one write batch. Deletes always leave hot tombstones so an
    /// older cold value cannot reappear. A pending batch owns its input.
    pub fn write(
        &mut self,
        batch: &mut WriteBatch<K, V>,
        serial: u64,
    ) -> Result<BatchSubmit, WriteBatchError> {
        self.write_with_options(batch, serial, WriteOptions::default())
    }

    /// Submit with a WAL policy and one CPR version across both tiers.
    /// Drive pending hot and cold reads on this session before inspecting
    /// the final handle status.
    pub fn write_with_options(
        &mut self,
        batch: &mut WriteBatch<K, V>,
        serial: u64,
        options: WriteOptions,
    ) -> Result<BatchSubmit, WriteBatchError> {
        let hot = self.hot.as_mut().expect("live hot session");
        let cold = self.cold.as_mut().expect("live cold session");
        let result = {
            let _epoch = hot.epoch_scope();
            hot.submit_batch(
                batch,
                serial,
                options,
                Some(BatchRoute {
                    hot_cut: self.hot_cut,
                    read: &mut |ctx, serial| cold.read(ctx, serial),
                }),
            )
        };
        self.unpin_if_idle();
        result
    }

    pub(super) fn resume_batches(&mut self) {
        let hot = self.hot.as_mut().expect("live hot session");
        let cold = self.cold.as_mut().expect("live cold session");
        let _epoch = hot.epoch_scope();
        hot.resume_batches(Some(BatchRoute {
            hot_cut: self.hot_cut,
            read: &mut |ctx, serial| cold.read(ctx, serial),
        }));
    }
}

#[cfg(test)]
mod tests;
