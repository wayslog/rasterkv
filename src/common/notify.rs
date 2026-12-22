//! Runtime-agnostic asynchronous completion notification, `Future` adapter,
//! bounded condition-variable wait, and unwind-safe continuation queue.

use std::cell::RefCell;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

#[derive(Default)]
struct NotifyState {
    seq: u64,
    waiters: usize,
    waits: u64,
    waker: Option<Waker>,
}

/// Cold-path completion notifier shared between a session (or multi-store session)
/// and its asynchronous device I/O callbacks. Never touched on synchronous hits.
#[derive(Default)]
pub(crate) struct PendingNotifier {
    seq: AtomicU64,
    state: Mutex<NotifyState>,
    cvar: Condvar,
}

impl PendingNotifier {
    #[inline]
    pub(crate) fn seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// Signals that at least one asynchronous I/O response was enqueued.
    ///
    /// Drops the internal mutex strictly before calling `Waker::wake()` so an
    /// executor waker can never deadlock on `PendingNotifier`.
    pub(crate) fn notify(&self) {
        let waker = {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.seq = guard.seq.wrapping_add(1);
            self.seq.store(guard.seq, Ordering::Release);
            if guard.waiters != 0 {
                self.cvar.notify_all();
            }
            guard.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// Registers `waker` to be woken on the next [`Self::notify`], dropping
    /// any replaced waker outside the lock.
    pub(crate) fn register_waker(&self, waker: &Waker) {
        let displaced = {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.waker.as_ref().is_some_and(|w| w.will_wake(waker)) {
                None
            } else {
                guard.waker.replace(waker.clone())
            }
        };
        drop(displaced);
    }

    /// Clears any registered waker (e.g. on `Future::drop`), dropping it outside the lock.
    pub(crate) fn clear_waker(&self) {
        let displaced = {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.waker.take()
        };
        drop(displaced);
    }

    /// Blocks until `seq != seen_seq` or `timeout` elapses (`None` waits unboundedly).
    pub(crate) fn wait_timeout(&self, seen_seq: u64, timeout: Option<Duration>) {
        if timeout == Some(Duration::ZERO) || self.seq() != seen_seq {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.seq != seen_seq {
            return;
        }
        guard.waiters += 1;
        guard.waits = guard.waits.wrapping_add(1);
        let mut guard = match timeout {
            Some(dur) => {
                self.cvar
                    .wait_timeout(guard, dur)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
            None => self
                .cvar
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner),
        };
        guard.waiters -= 1;
    }

    #[cfg(test)]
    pub(crate) fn wait_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .waits
    }
}

#[doc(hidden)]
pub mod __sealed {
    use std::task::Waker;
    use std::time::Duration;

    pub trait PendingDriver {
        fn register_waker(&self, waker: &Waker);
        fn clear_waker(&self);
        fn notifier_seq(&self) -> u64;
        fn wait_notifier(&self, seen_seq: u64, timeout: Option<Duration>);
        fn step_nonblocking(&mut self) -> bool;
        fn should_yield_immediately(&self) -> bool;
        fn in_phase_barrier(&self) -> bool;
        fn has_in_flight_disk_io(&self) -> bool;
    }
}

/// Sealed marker trait implemented by thread-pinned sessions that support
/// asynchronous pending completion (`Session`, `ColdIndexSession`,
/// `ColdStoreSession`, `F2Session`).
pub trait PendingSession: __sealed::PendingDriver {}

impl<T: __sealed::PendingDriver + ?Sized> PendingSession for T {}

/// Drives `driver` until all pending operations and phase barriers complete or
/// `timeout` elapses, parking on `PendingNotifier`'s condition variable instead
/// of busy-spinning while awaiting asynchronous device I/O.
pub(crate) fn drive_pending_wait<S: __sealed::PendingDriver + ?Sized>(
    driver: &mut S,
    timeout: Option<Duration>,
) -> bool {
    let deadline = timeout.and_then(|dur| Instant::now().checked_add(dur));
    loop {
        let before_seq = driver.notifier_seq();
        if driver.step_nonblocking() {
            return true;
        }
        if timeout == Some(Duration::ZERO) {
            return false;
        }
        let remaining = match deadline {
            Some(dl) => match dl.checked_duration_since(Instant::now()) {
                Some(rem) if !rem.is_zero() => Some(rem),
                _ => return false,
            },
            None => None,
        };
        if driver.notifier_seq() != before_seq {
            continue;
        }
        if driver.should_yield_immediately() {
            std::thread::yield_now();
            continue;
        }
        if driver.in_phase_barrier() {
            let step = remaining.map_or(Duration::from_millis(1), |r| {
                r.min(Duration::from_millis(1))
            });
            driver.wait_notifier(before_seq, Some(step));
        } else if driver.has_in_flight_disk_io() {
            driver.wait_notifier(before_seq, remaining);
        } else {
            std::thread::yield_now();
        }
    }
}

/// Runtime-agnostic [`Future`] driving pending operations on any RasterKV
/// session (`Session`, `ColdIndexSession`, `ColdStoreSession`, or `F2Session`).
///
/// Registers the polling task's [`Waker`] on the session's async I/O notifier
/// before draining pending work, sleeping with zero CPU while waiting on device
/// I/O and yielding cooperatively when retries or checkpoint/grow transitions
/// are active. Dropping the future before completion clears the registered waker.
pub struct CompletePendingFuture<'s, S: PendingSession + ?Sized> {
    session: &'s mut S,
}

impl<'s, S: PendingSession + ?Sized> CompletePendingFuture<'s, S> {
    #[inline]
    pub(crate) fn new(session: &'s mut S) -> Self {
        Self { session }
    }
}

impl<S: PendingSession + ?Sized> Future for CompletePendingFuture<'_, S> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.as_mut().get_mut();
        let session = &mut *this.session;
        session.register_waker(cx.waker());
        let before_seq = session.notifier_seq();
        if session.step_nonblocking() {
            session.clear_waker();
            return Poll::Ready(());
        }
        if session.notifier_seq() != before_seq
            || session.should_yield_immediately()
            || session.in_phase_barrier()
            || !session.has_in_flight_disk_io()
        {
            cx.waker().wake_by_ref();
        }
        Poll::Pending
    }
}

impl<S: PendingSession + ?Sized> Drop for CompletePendingFuture<'_, S> {
    fn drop(&mut self) {
        self.session.clear_waker();
    }
}

/// Sessions assign a unique id to each outstanding operation. Keep one
/// operation inline so a serial caller never allocates or hashes a table.
pub(crate) struct PendingEntries<T> {
    first: Option<(u64, T)>,
    others: HashMap<u64, T>,
}

impl<T> PendingEntries<T> {
    pub(crate) fn new() -> Self {
        Self {
            first: None,
            others: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        usize::from(self.first.is_some()) + self.others.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.first.is_none() && self.others.is_empty()
    }

    pub(crate) fn insert(&mut self, id: u64, value: T) {
        if let Some((key, existing)) = &mut self.first
            && *key == id
        {
            *existing = value;
            return;
        }
        if self.first.is_none() && !self.others.contains_key(&id) {
            self.first = Some((id, value));
        } else {
            self.others.insert(id, value);
        }
    }

    pub(crate) fn get(&self, id: u64) -> Option<&T> {
        if let Some((key, value)) = &self.first
            && *key == id
        {
            return Some(value);
        }
        self.others.get(&id)
    }

    pub(crate) fn get_mut(&mut self, id: u64) -> Option<&mut T> {
        if let Some((key, value)) = &mut self.first
            && *key == id
        {
            return Some(value);
        }
        self.others.get_mut(&id)
    }

    pub(crate) fn remove(&mut self, id: u64) -> Option<T> {
        self.first
            .take_if(|(key, _)| *key == id)
            .map(|(_, value)| value)
            .or_else(|| self.others.remove(&id))
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &u64> {
        self.first
            .iter()
            .map(|(id, _)| id)
            .chain(self.others.keys())
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        self.first
            .iter()
            .map(|(_, v)| v)
            .chain(self.others.values())
    }

    pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.first
            .iter_mut()
            .map(|(_, v)| v)
            .chain(self.others.values_mut())
    }

    pub(crate) fn drain(&mut self) -> impl Iterator<Item = (u64, T)> + '_ {
        self.first.take().into_iter().chain(self.others.drain())
    }
}

/// Single-threaded deferred continuation queue that preserves unexecuted
/// continuations if an earlier callback unwinds.
pub(crate) struct ContinuationQueue<C> {
    queue: Rc<RefCell<Vec<C>>>,
}

impl<C> Default for ContinuationQueue<C> {
    fn default() -> Self {
        Self {
            queue: Rc::new(RefCell::new(Vec::new())),
        }
    }
}

impl<C> Clone for ContinuationQueue<C> {
    fn clone(&self) -> Self {
        Self {
            queue: Rc::clone(&self.queue),
        }
    }
}

impl<C> ContinuationQueue<C> {
    #[inline]
    pub(crate) fn push(&self, item: C) {
        self.queue.borrow_mut().push(item);
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.queue.borrow().is_empty()
    }

    #[inline]
    pub(crate) fn clear(&self) {
        self.queue.borrow_mut().clear();
    }

    /// Takes all currently queued items and passes each to `run`, restoring any
    /// unexecuted suffix back into the queue if `run` unwinds.
    /// Returns `true` if at least one item ran.
    pub(crate) fn drain_with(&self, mut run: impl FnMut(C)) -> bool {
        let mut queue = self.queue.borrow_mut();
        match queue.len() {
            0 => return false,
            1 => {
                let item = queue.pop().unwrap();
                drop(queue);
                run(item);
                return true;
            }
            _ => {}
        }
        let ready = std::mem::take(&mut *queue);
        drop(queue);
        struct RestoreReady<T> {
            queue: Rc<RefCell<Vec<T>>>,
            remaining: std::vec::IntoIter<T>,
        }
        impl<T> Drop for RestoreReady<T> {
            fn drop(&mut self) {
                if self.remaining.len() > 0 {
                    self.queue.borrow_mut().extend(&mut self.remaining);
                }
            }
        }
        let mut cursor = RestoreReady {
            queue: Rc::clone(&self.queue),
            remaining: ready.into_iter(),
        };
        for item in cursor.remaining.by_ref() {
            run(item);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{ContinuationQueue, PendingEntries, PendingNotifier};
    use std::time::Duration;

    #[test]
    fn pending_entries_reuse_the_first_slot_while_older_operations_remain() {
        let mut entries = PendingEntries::new();
        entries.insert(1, 10);
        entries.insert(2, 20);
        assert_eq!(entries.remove(1), Some(10));
        entries.insert(3, 30);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries.keys().min(), Some(&2));
        for value in entries.values_mut() {
            *value += 1;
        }
        assert_eq!(entries.values().sum::<i32>(), 52);
        *entries.get_mut(3).unwrap() += 2;
        assert_eq!(entries.get(3), Some(&33));
        assert_eq!(entries.remove(2), Some(21));
        entries.insert(4, 40);
        let mut drained = entries.drain().collect::<Vec<_>>();
        drained.sort_unstable();
        assert_eq!(drained, [(3, 33), (4, 40)]);
        assert!(entries.is_empty());
    }

    #[test]
    fn timed_out_waiter_unregisters_before_the_next_notification() {
        let notifier = PendingNotifier::default();
        notifier.wait_timeout(0, Some(Duration::from_millis(1)));
        assert_eq!(notifier.state.lock().unwrap().waiters, 0);
        notifier.notify();
        assert_eq!(notifier.seq(), 1);
        notifier.wait_timeout(0, None);
        assert_eq!(notifier.state.lock().unwrap().waiters, 0);
    }

    #[test]
    fn single_continuation_reuses_storage_and_defers_nested_work() {
        let queue = ContinuationQueue::default();
        queue.push(1);
        let capacity = queue.queue.borrow().capacity();
        assert!(queue.drain_with(|item| {
            assert_eq!(item, 1);
            assert_eq!(queue.queue.borrow().capacity(), capacity);
            queue.push(2);
        }));
        assert!(queue.drain_with(|item| assert_eq!(item, 2)));
        assert!(!queue.drain_with(|_| unreachable!()));
        assert_eq!(queue.queue.borrow().capacity(), capacity);
    }
}
