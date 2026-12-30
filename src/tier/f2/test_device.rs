//! Shared fault injection and gated completion for in-memory F2 tests.
use super::{F2Config, F2Kv};
use crate::log::LogConfig;
use crate::types::{BytesRead, BytesUpsert, SpanByte, SpanByteKey, Status};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};

type Store = F2Kv<SpanByteKey, SpanByte>;
type DeferredReadCompletion = Box<dyn FnOnce() + Send>;
type DeferredReadHook = Box<dyn FnOnce(DeferredReadCompletion) + Send>;

pub(super) struct InMemF2Device {
    data: Mutex<Vec<u8>>,
    pub(super) reads: AtomicU64,
    pub(super) on_read: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    pub(super) defer_read: Mutex<Option<DeferredReadHook>>,
    pub(super) fail_reads: std::sync::atomic::AtomicBool,
    pub(super) fail_writes: std::sync::atomic::AtomicBool,
    pub(super) fail_sync_on: AtomicU64,
    pub(super) on_sync: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl InMemF2Device {
    pub(super) fn new() -> Self {
        Self {
            data: Mutex::new(Vec::new()),
            reads: AtomicU64::new(0),
            on_read: Mutex::new(None),
            defer_read: Mutex::new(None),
            fail_reads: std::sync::atomic::AtomicBool::new(false),
            fail_writes: std::sync::atomic::AtomicBool::new(false),
            fail_sync_on: AtomicU64::new(0),
            on_sync: Mutex::new(None),
        }
    }
}

impl crate::device::Device for InMemF2Device {
    unsafe fn write_async(
        &self,
        offset: u64,
        data: *const u8,
        len: usize,
        done: crate::device::WriteCallback,
    ) {
        if self.fail_writes.load(Ordering::Acquire) {
            done(Err(io::Error::other("injected f2 write failure")));
            return;
        }
        // SAFETY: caller keeps `data..data + len` valid through callback.
        let src = unsafe { std::slice::from_raw_parts(data, len) };
        let mut buf = self.data.lock().unwrap();
        let end = offset as usize + len;
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[offset as usize..end].copy_from_slice(src);
        drop(buf);
        done(Ok(()));
    }

    fn read_async(&self, offset: u64, len: usize, done: crate::device::ReadCallback) {
        self.reads.fetch_add(1, Ordering::Relaxed);
        let on_read = self.on_read.lock().unwrap().take();
        if let Some(action) = on_read {
            action();
        }
        if self.fail_reads.load(Ordering::Acquire) {
            done(Err(io::Error::other("injected f2 read failure")));
            return;
        }
        let buf = self.data.lock().unwrap();
        let start = offset as usize;
        let end = start + len;
        let mut out = vec![0u8; len];
        if start < buf.len() {
            let copy_end = end.min(buf.len());
            out[..copy_end - start].copy_from_slice(&buf[start..copy_end]);
        }
        drop(buf);
        let defer_read = self.defer_read.lock().unwrap().take();
        if let Some(defer) = defer_read {
            defer(Box::new(move || done(Ok(out))));
        } else {
            done(Ok(out));
        }
    }

    fn sync(&self) -> io::Result<()> {
        let on_sync = self.on_sync.lock().unwrap().take();
        if let Some(action) = on_sync {
            action();
        }
        if self
            .fail_sync_on
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            == Ok(1)
        {
            Err(io::Error::other("injected f2 sync failure"))
        } else {
            Ok(())
        }
    }
}

pub(super) fn store() -> (Store, Arc<InMemF2Device>, Arc<InMemF2Device>) {
    let log = LogConfig {
        page_bits: 12,
        memory_pages: 4,
        mutable_fraction: 0.5,
    };
    let config = F2Config {
        hot_index_buckets: 256,
        cold_index_buckets: 256,
        hot_log: log,
        cold_log: log,
        cold_index_log: LogConfig {
            memory_pages: 128,
            ..log
        },
        ..F2Config::new("")
    };
    let hot = Arc::new(InMemF2Device::new());
    let data = Arc::new(InMemF2Device::new());
    let store = Store::open_with_devices(
        config,
        hot.clone(),
        Arc::new(InMemF2Device::new()),
        data.clone(),
    )
    .unwrap();
    #[cfg(feature = "stats")]
    store.enable_stats_collection();
    (store, hot, data)
}

pub(super) fn fill(store: &Store, start: u64) {
    let mut s = store.start_session();
    for i in start..start + 144 {
        let mut put = BytesUpsert::<SpanByte>::new(i.to_le_bytes(), [i as u8; 256]);
        assert_eq!(s.upsert(&mut put, i + 1), Status::Ok);
    }
}

pub(super) fn gated_read(device: &InMemF2Device) -> mpsc::Receiver<Box<dyn FnOnce() + Send>> {
    let (send, receive) = mpsc::channel();
    *device.defer_read.lock().unwrap() =
        Some(Box::new(move |complete| send.send(complete).unwrap()));
    receive
}

pub(super) fn assert_value(store: &Store, key: &[u8], expected: u8) {
    let mut s = store.start_session();
    let mut read = BytesRead::new(key);
    assert_eq!(s.read(&mut read, 1), Status::Ok);
    assert_eq!(read.bytes().unwrap(), [expected]);
}
