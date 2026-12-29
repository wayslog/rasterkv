//! Cross-tier RMW. Both inline and resumed lookups use the same cold read loop.

use super::F2Session;
use crate::store::Status;
use crate::store::session::{
    ColdSource, ColdValueRead, HotRmwReservation, Parked, PublishOutcome, ReservationMode,
    RoutedRmwProbe,
};
use crate::types::kv::{Key, RmwContext, Value};
use crate::types::options::RmwOptions;

type ParkedRmw<K, V> = HotRmwReservation<Parked<K, V>>;

#[cfg(test)]
mod tests;

impl<'a, K: Key, V: Value> F2Session<'a, K, V> {
    /// Updates a hot or cold value, creating a hot value on a miss.
    pub fn rmw<C>(&mut self, ctx: &mut C, serial: u64) -> Status
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        self.rmw_with_options(ctx, serial, RmwOptions::default())
    }

    /// Updates a value across tiers. A hot tombstone masks the cold value.
    /// With creation disabled a missing or deleted key completes with
    /// `Status::NotFound`, without publishing a record.
    pub fn rmw_with_options<C>(&mut self, ctx: &mut C, serial: u64, options: RmwOptions) -> Status
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        self.buckets.prefetch(ctx.key_hash());
        let resume = self.resume_rmw();
        let status = match self
            .hot_mut()
            .begin_routed_rmw(ctx, serial, options, resume)
        {
            RoutedRmwProbe::Done(status) => status,
            RoutedRmwProbe::NeedCold(reservation) => self.drive_routed_rmw(reservation, ctx, None),
        };
        self.unpin_if_idle();
        status
    }

    fn resume_rmw<C>(
        &self,
    ) -> impl FnOnce(ParkedRmw<K, V>, C, Option<ColdSource<V>>) + Clone + use<K, V, C>
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        let ready = self.ready.clone();
        move |reservation, mut ctx, source| {
            ready.push(Box::new(move |session| {
                let status = session.drive_routed_rmw(reservation, &mut ctx, source);
                if status != Status::Pending {
                    ctx.on_complete(status);
                }
            }));
        }
    }

    fn drive_routed_rmw<S: ReservationMode<'a, K, V>, C>(
        &mut self,
        mut reservation: HotRmwReservation<S>,
        ctx: &mut C,
        mut source: Option<ColdSource<V>>,
    ) -> Status
    where
        C: RmwContext<K, V> + Clone + 'static,
    {
        loop {
            let resume = self.resume_rmw();
            let cold = if let Some(cold) = source.take() {
                cold
            } else {
                let mut read = ColdValueRead::new(self.hot_mut(), ctx.clone(), resume.clone());
                let status = self.cold_mut().read(&mut read, reservation.serial());
                if status == Status::Pending {
                    let parked = reservation.into_parked(self.hot_mut());
                    read.park(self.hot_mut(), parked);
                    return Status::Pending;
                }
                read.source(status)
            };
            let cut = self.hot_cut;
            match reservation.publish(self.hot_mut(), cut, ctx, cold, resume) {
                PublishOutcome::Done(status) => return status,
                PublishOutcome::NeedCold(next) => reservation = next,
            }
        }
    }
}
