//! Cross-platform file I/O and directory durability helpers.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};

/// Default maximum number of open segment file descriptors retained per file device.
pub const DEFAULT_MAX_OPEN_SEGMENTS: usize = 256;

/// One cached segment file descriptor with LRU metadata and eviction-sync state.
pub(crate) struct CachedSegment {
    pub(crate) index: u64,
    pub(crate) file: File,
    last_used: AtomicU64,
    written: AtomicBool,
    evicted: AtomicBool,
}

impl CachedSegment {
    /// Records that a write completed on this segment and flushes it immediately
    /// if the segment was concurrently evicted from the LRU cache before the
    /// write finished, ensuring subsequent `Device::sync()` never misses it.
    pub(crate) fn finish_write(&self) -> io::Result<()> {
        self.written.store(true, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.evicted.load(Ordering::Acquire) {
            self.file.sync_all()?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct EvictSyncState {
    in_flight: usize,
    failed_segments: BTreeSet<u64>,
}

/// Bounded LRU segment file-descriptor cache with `O(Δ segments)` lock-free
/// incremental truncation shared by all file-backed storage devices.
pub(crate) struct SegmentCache {
    directory: PathBuf,
    max_open: usize,
    segments: RwLock<HashMap<u64, Arc<CachedSegment>>>,
    access_seq: AtomicU64,
    /// Lowest segment index that may still exist on disk (`u64::MAX` if none).
    lowest_segment: AtomicU64,
    truncate_lock: Mutex<()>,
    evict_sync: Mutex<EvictSyncState>,
    evict_sync_cv: Condvar,
}

/// Segment filename prefix matching C++ FASTER `FileSystemDisk`
/// (`root_path + "log.log" + std::to_string(idx)` -> `log.log0`, `log.log1`, ...).
pub(crate) const SEGMENT_FILE_PREFIX: &str = "log.log";

fn segment_file_name(index: u64) -> String {
    format!("{SEGMENT_FILE_PREFIX}{index}")
}

fn parse_segment_name(name: &std::ffi::OsStr) -> Option<u64> {
    let rest = name.to_str()?.strip_prefix(SEGMENT_FILE_PREFIX)?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u64>().ok()
}

fn scan_lowest_segment(directory: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return u64::MAX;
    };
    let mut lowest = u64::MAX;
    for entry in entries.flatten() {
        if let Some(index) = parse_segment_name(&entry.file_name()) {
            lowest = lowest.min(index);
        }
    }
    lowest
}

impl SegmentCache {
    pub(crate) fn new(directory: PathBuf, max_open_segments: usize) -> Self {
        let lowest = scan_lowest_segment(&directory);
        Self::with_lowest(directory, max_open_segments, lowest)
    }

    #[cfg_attr(not(all(windows, not(miri))), allow(dead_code))]
    pub(crate) fn empty_stub(directory: PathBuf, max_open_segments: usize) -> Self {
        Self::with_lowest(directory, max_open_segments, u64::MAX)
    }

    fn with_lowest(directory: PathBuf, max_open_segments: usize, lowest: u64) -> Self {
        let max_open = if max_open_segments == 0 {
            DEFAULT_MAX_OPEN_SEGMENTS
        } else {
            max_open_segments
        };
        Self {
            directory,
            max_open,
            segments: RwLock::new(HashMap::new()),
            access_seq: AtomicU64::new(1),
            lowest_segment: AtomicU64::new(lowest),
            truncate_lock: Mutex::new(()),
            evict_sync: Mutex::new(EvictSyncState::default()),
            evict_sync_cv: Condvar::new(),
        }
    }

    #[cfg_attr(
        not(all(target_os = "linux", feature = "io_uring", not(miri))),
        allow(dead_code)
    )]
    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }

    pub(crate) fn cached_len(&self) -> usize {
        self.segments
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    #[cfg_attr(not(all(windows, not(miri))), allow(dead_code))]
    pub(crate) fn clear(&self) {
        let removed: Vec<Arc<CachedSegment>> = {
            let mut map = self
                .segments
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            map.drain()
                .map(|(_, seg)| {
                    seg.evicted.store(true, Ordering::Release);
                    seg
                })
                .collect()
        };
        drop(removed);
    }

    #[cfg(any(test, all(target_os = "linux", feature = "io_uring", not(miri))))]
    pub(crate) fn cached_read(
        &self,
        previous: &std::sync::Weak<CachedSegment>,
        index: u64,
    ) -> Option<Arc<CachedSegment>> {
        let seg = previous.upgrade()?;
        if seg.index != index || seg.evicted.load(Ordering::Acquire) {
            return None;
        }
        self.touch(&seg);
        Some(seg)
    }

    #[inline]
    fn touch(&self, seg: &CachedSegment) {
        let cur = self.access_seq.load(Ordering::Relaxed);
        if seg.last_used.load(Ordering::Relaxed) != cur {
            let next = self.access_seq.fetch_add(1, Ordering::Relaxed) + 1;
            seg.last_used.store(next, Ordering::Relaxed);
        }
    }

    /// Pops the least-recently-used segment from `map` and registers an
    /// in-flight eviction sync (while `segments` write lock is still held) if
    /// the victim was written, preventing a race window with `Self::sync()`.
    fn pop_lru_locked(
        &self,
        map: &mut HashMap<u64, Arc<CachedSegment>>,
    ) -> Option<(Arc<CachedSegment>, bool)> {
        let (&victim_idx, _) = map
            .iter()
            .min_by_key(|(_, seg)| seg.last_used.load(Ordering::Relaxed))?;
        let victim = map.remove(&victim_idx)?;
        victim.evicted.store(true, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        let needs_sync = victim.written.load(Ordering::Acquire);
        if needs_sync {
            self.evict_sync
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .in_flight += 1;
        }
        Some((victim, needs_sync))
    }

    fn finish_evicted(&self, victim: Arc<CachedSegment>, needs_sync: bool) {
        if needs_sync {
            struct EvictGuard<'a>(&'a SegmentCache);
            impl Drop for EvictGuard<'_> {
                fn drop(&mut self) {
                    let mut st = self
                        .0
                        .evict_sync
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    st.in_flight -= 1;
                    if st.in_flight == 0 {
                        self.0.evict_sync_cv.notify_all();
                    }
                }
            }
            let _guard = EvictGuard(self);
            let idx = victim.index;
            let failed = victim.file.sync_all().is_err();
            // Drop the evicted handle before releasing `in_flight` so Windows
            // does not leave a delete-pending handle open when `sync()` wakes.
            drop(victim);
            if failed {
                let lowest = self.lowest_segment.load(Ordering::Acquire);
                if lowest == u64::MAX || idx >= lowest {
                    self.evict_sync
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .failed_segments
                        .insert(idx);
                }
            }
            return;
        }
        drop(victim);
    }

    /// Returns the cached segment for `index` or opens it via `open_fn`,
    /// evicting and closing the LRU segment first when at `max_open` capacity.
    pub(crate) fn get_or_open(
        &self,
        index: u64,
        open_fn: impl Fn(&Path) -> io::Result<File>,
    ) -> io::Result<Arc<CachedSegment>> {
        {
            let map = self.segments.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(seg) = map.get(&index) {
                self.touch(seg);
                return Ok(seg.clone());
            }
        }

        // Evict and close one LRU descriptor before opening a new file so
        // non-concurrent workloads stay strictly within `max_open` FDs.
        let pre_evicted = {
            let mut map = self
                .segments
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(seg) = map.get(&index) {
                self.touch(seg);
                return Ok(seg.clone());
            }
            if map.len() >= self.max_open {
                self.pop_lru_locked(&mut map)
            } else {
                None
            }
        };
        if let Some((victim, needs_sync)) = pre_evicted {
            self.finish_evicted(victim, needs_sync);
        }

        let path = self.directory.join(segment_file_name(index));
        let file = open_fn(&path)?;
        let mut low = self.lowest_segment.load(Ordering::Acquire);
        while index < low {
            match self.lowest_segment.compare_exchange_weak(
                low,
                index,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => low = observed,
            }
        }
        let seq = self.access_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let fresh = Arc::new(CachedSegment {
            index,
            file,
            last_used: AtomicU64::new(seq),
            written: AtomicBool::new(false),
            evicted: AtomicBool::new(false),
        });

        let mut extra_evicted = Vec::new();
        let chosen = {
            let mut map = self
                .segments
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(existing) = map.get(&index) {
                self.touch(existing);
                existing.clone()
            } else {
                while map.len() >= self.max_open {
                    let Some(evicted) = self.pop_lru_locked(&mut map) else {
                        break;
                    };
                    extra_evicted.push(evicted);
                }
                map.insert(index, fresh.clone());
                fresh
            }
        };
        for (victim, needs_sync) in extra_evicted {
            self.finish_evicted(victim, needs_sync);
        }
        Ok(chosen)
    }

    /// Flushes all open segments, waits for any in-flight eviction syncs,
    /// retries any previously failed eviction syncs for live segments, and
    /// syncs the directory metadata.
    pub(crate) fn sync(
        &self,
        open_for_retry: impl Fn(&Path) -> io::Result<File>,
    ) -> io::Result<()> {
        // Snapshot open segments FIRST; any segment evicted prior to this lock
        // acquisition already incremented `evict_sync.in_flight` under the write lock.
        let files: Vec<Arc<CachedSegment>> = self
            .segments
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .cloned()
            .collect();

        let pending_retries: Vec<u64> = {
            let mut st = self
                .evict_sync
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            while st.in_flight != 0 {
                st = self
                    .evict_sync_cv
                    .wait(st)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            st.failed_segments.iter().copied().collect()
        };

        for idx in pending_retries {
            let lowest = self.lowest_segment.load(Ordering::Acquire);
            if lowest == u64::MAX || idx >= lowest {
                let path = self.directory.join(segment_file_name(idx));
                if let Err(error) = open_for_retry(&path).and_then(|file| file.sync_all()) {
                    let state = self
                        .evict_sync
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if state.failed_segments.contains(&idx) {
                        return Err(error);
                    }
                    continue;
                }
            }
            self.evict_sync
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .failed_segments
                .remove(&idx);
        }

        for seg in files {
            seg.file.sync_all()?;
        }
        sync_dir(&self.directory)
    }

    /// Incrementally removes cached handles and unlinks disk segments in
    /// `[lowest_segment, first_kept)` without holding the segment lookup lock
    /// across `unlink()` syscalls.
    pub(crate) fn truncate(&self, first_kept: u64) {
        let _truncate_guard = self
            .truncate_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let removed: Vec<Arc<CachedSegment>> = {
            let mut map = self
                .segments
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let mut out = Vec::new();
            if !map.is_empty() {
                map.retain(|&idx, seg| {
                    if idx < first_kept {
                        seg.evicted.store(true, Ordering::Release);
                        out.push(seg.clone());
                        false
                    } else {
                        true
                    }
                });
            }
            out
        };
        drop(removed);

        {
            let mut st = self
                .evict_sync
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            st.failed_segments.retain(|&idx| idx >= first_kept);
        }

        let prev = self.lowest_segment.load(Ordering::Acquire);
        if prev == u64::MAX || first_kept <= prev {
            return;
        }

        let mut earliest_unremoved: Option<u64> = None;
        const DIRECT_UNLINK_SPAN: u64 = 4096;
        if first_kept - prev <= DIRECT_UNLINK_SPAN {
            for index in prev..first_kept {
                match std::fs::remove_file(self.directory.join(segment_file_name(index))) {
                    Ok(()) => {}
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => {
                        earliest_unremoved = Some(match earliest_unremoved {
                            Some(cur) => cur.min(index),
                            None => index,
                        });
                    }
                }
            }
        } else if let Ok(entries) = std::fs::read_dir(&self.directory) {
            for entry in entries.flatten() {
                if let Some(index) = parse_segment_name(&entry.file_name())
                    && index >= prev
                    && index < first_kept
                {
                    match std::fs::remove_file(entry.path()) {
                        Ok(()) => {}
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                        Err(_) => {
                            earliest_unremoved = Some(match earliest_unremoved {
                                Some(cur) => cur.min(index),
                                None => index,
                            });
                        }
                    }
                }
            }
        } else {
            earliest_unremoved = Some(prev);
        }

        let next_lowest = earliest_unremoved.unwrap_or(first_kept);
        self.lowest_segment.store(next_lowest, Ordering::Release);
    }
}

/// Reads exactly `buf.len()` bytes starting at `offset` without modifying the
/// file cursor.
pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let at = offset.checked_add(done as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "read offset overflow")
            })?;
            match file.seek_read(&mut buf[done..], at) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                Ok(n) => done += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positioned file read is unsupported on this platform",
        ))
    }
}

/// Writes all bytes in `buf` starting at `offset` without modifying the file
/// cursor.
pub(crate) fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let at = offset.checked_add(done as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "write offset overflow")
            })?;
            match file.seek_write(&buf[done..], at) {
                Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
                Ok(n) => done += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positioned file write is unsupported on this platform",
        ))
    }
}

/// Returns the parent directory of `path`, falling back to `"."` when `path`
/// has no explicit parent component.
pub(crate) fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

#[cfg(test)]
std::thread_local! {
    static SYNCED_DIRS_RECORDER: std::cell::RefCell<Option<Vec<PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

/// Captures canonicalized directory paths durably synced by [`sync_dir`] on the
/// current thread while executing `f`.
#[cfg(test)]
pub(crate) fn capture_synced_dirs<R>(f: impl FnOnce() -> R) -> (R, Vec<PathBuf>) {
    SYNCED_DIRS_RECORDER.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
    let out = f();
    let captured = SYNCED_DIRS_RECORDER.with(|slot| slot.borrow_mut().take().unwrap_or_default());
    (out, captured)
}

/// Flushes directory metadata to disk on platforms that support opening and
/// fsyncing directory handles.
pub(crate) fn sync_dir(path: &Path) -> io::Result<()> {
    let res = {
        #[cfg(unix)]
        {
            File::open(path)?.sync_all()
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            const FILE_SHARE_READ: u32 = 1;
            const FILE_SHARE_WRITE: u32 = 2;
            const FILE_SHARE_DELETE: u32 = 4;
            const ERROR_INVALID_FUNCTION: i32 = 1;
            const ERROR_NOT_SUPPORTED: i32 = 50;

            let is_unsupported = |err: &io::Error| {
                matches!(
                    err.kind(),
                    io::ErrorKind::PermissionDenied | io::ErrorKind::Unsupported
                ) || matches!(
                    err.raw_os_error(),
                    Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED)
                )
            };
            match std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .open(path)
            {
                Ok(dir) => match dir.sync_all() {
                    Ok(()) => Ok(()),
                    Err(err) if is_unsupported(&err) => Ok(()),
                    Err(err) => Err(err),
                },
                Err(err) if is_unsupported(&err) && path.is_dir() => Ok(()),
                Err(err) => Err(err),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = path;
            Ok(())
        }
    };
    #[cfg(test)]
    if res.is_ok() {
        SYNCED_DIRS_RECORDER.with(|slot| {
            if let Some(list) = slot.borrow_mut().as_mut()
                && let Ok(canon) = path.canonicalize()
            {
                list.push(canon);
            }
        });
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("raster_file_io_{name}_{}_{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    #[cfg(all(unix, not(miri)))]
    fn failed_eviction_sync_requires_a_durable_retry_for_live_files() {
        use std::os::fd::OwnedFd;
        use std::os::unix::net::UnixStream;

        let dir = temp_dir("eviction_sync_retry");
        let cache = SegmentCache::new(dir.clone(), 1);
        let (stream, _peer) = UnixStream::pair().unwrap();
        let victim = cache
            .get_or_open(0, |_| Ok(File::from(OwnedFd::from(stream.try_clone()?))))
            .unwrap();
        victim.finish_write().unwrap();
        let current = cache.get_or_open(1, |path| File::create(path)).unwrap();
        assert!(victim.finish_write().is_err());
        assert_eq!(
            cache.sync(|p| File::open(p)).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        let denied = cache.sync(|_| Err(io::ErrorKind::PermissionDenied.into()));
        assert_eq!(denied.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        let segment = dir.join("log.log0");
        std::fs::write(&segment, [42]).unwrap();
        cache
            .sync(|path| {
                assert_eq!(path, segment);
                File::options().write(true).open(path)
            })
            .unwrap();
        cache.sync(|_| unreachable!()).unwrap();
        assert_eq!(std::fs::read(segment).unwrap(), [42]);
        drop(current);
        drop(cache);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sync_forgets_failed_segments_after_truncation() {
        let dir = temp_dir("truncated_retries");
        let cache = SegmentCache::new(dir.clone(), 0);
        assert_eq!(cache.max_open, DEFAULT_MAX_OPEN_SEGMENTS);
        assert_eq!(cache.directory(), dir);
        for index in 0..3 {
            cache.get_or_open(index, |path| File::create(path)).unwrap();
        }
        cache
            .evict_sync
            .lock()
            .unwrap()
            .failed_segments
            .extend([0, 1, 2]);
        cache
            .sync(|path| {
                assert_eq!(path, dir.join("log.log0"));
                cache.truncate(3);
                File::open(path)
            })
            .unwrap();
        assert_eq!(cache.cached_len(), 0);
        cache.sync(|_| unreachable!()).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_unlinks_remain_eligible_for_sparse_and_short_truncation() {
        for limit in [5, 10_000] {
            let dir = temp_dir("retry_truncate");
            for index in [1, 3] {
                std::fs::create_dir(dir.join(segment_file_name(index))).unwrap();
            }
            let cache = SegmentCache::new(dir.clone(), 2);
            std::fs::write(dir.join("log.log4"), [4]).unwrap();
            cache.truncate(limit);
            assert_eq!(cache.lowest_segment.load(Ordering::Acquire), 1);
            assert!(!dir.join("log.log4").exists());
            for index in [1, 3] {
                let path = dir.join(segment_file_name(index));
                std::fs::remove_dir(&path).unwrap();
                std::fs::write(path, [7]).unwrap();
            }
            cache.truncate(limit);
            assert_eq!(cache.lowest_segment.load(Ordering::Acquire), limit);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn read_hint_expires_on_removal_with_an_outstanding_handle() {
        let dir = temp_dir("read-hint");
        for i in 0..2 {
            std::fs::write(dir.join(segment_file_name(i)), [i as u8]).unwrap();
        }
        let cache = SegmentCache::new(dir.clone(), 1);
        let open = |i| cache.get_or_open(i, |p| File::open(p)).unwrap();
        let first = open(0);
        let hint = Arc::downgrade(&first);
        assert!(Arc::ptr_eq(&cache.cached_read(&hint, 0).unwrap(), &first));
        assert!(cache.cached_read(&hint, 1).is_none());
        let second = open(1);
        assert!(cache.cached_read(&hint, 0).is_none());
        let hint = Arc::downgrade(&second);
        cache.clear();
        assert!(cache.cached_read(&hint, 1).is_none());
        let third = open(0);
        let hint = Arc::downgrade(&third);
        cache.truncate(1);
        assert!(cache.cached_read(&hint, 0).is_none());
        drop((first, second, third));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn clearing_a_poisoned_cache_keeps_checked_out_files_readable() {
        let dir = temp_dir("cache-clear");
        let cache = SegmentCache::empty_stub(dir.clone(), 1);
        std::fs::write(dir.join("log.log0"), [7, 8]).unwrap();
        let first = cache.get_or_open(0, |path| File::open(path)).unwrap();
        let failed = std::panic::catch_unwind(|| {
            let _map = cache.segments.write().unwrap();
            panic!("segment update interrupted");
        });
        assert!(failed.is_err());
        assert!(cache.segments.is_poisoned());
        assert_eq!(cache.cached_len(), 1);
        cache.clear();
        assert_eq!(cache.cached_len(), 0);
        let current = cache.get_or_open(0, |path| File::open(path)).unwrap();
        assert!(!Arc::ptr_eq(&first, &current));
        for segment in [&first, &current] {
            let mut buf = [0; 2];
            read_exact_at(&segment.file, &mut buf, 0).unwrap();
            assert_eq!(buf, [7, 8]);
        }
        drop((first, current, cache));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn segment_cache_caps_open_handles_and_syncs_evicted() {
        let dir = temp_dir("lru_cap");
        let cache = SegmentCache::new(dir.clone(), 4);
        for seg_idx in 0..16u64 {
            let seg = cache
                .get_or_open(seg_idx, |p| {
                    std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(p)
                })
                .unwrap();
            let payload = seg_idx.to_le_bytes();
            write_all_at(&seg.file, &payload, 0).unwrap();
            seg.finish_write().unwrap();
            assert!(cache.cached_len() <= 4);
        }
        cache
            .sync(|p| std::fs::OpenOptions::new().read(true).write(true).open(p))
            .unwrap();
        assert!(cache.cached_len() <= 4);

        for seg_idx in 0..16u64 {
            let mut buf = [0u8; 8];
            let f = std::fs::File::open(dir.join(format!("log.log{seg_idx}"))).unwrap();
            read_exact_at(&f, &mut buf, 0).unwrap();
            assert_eq!(u64::from_le_bytes(buf), seg_idx);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn segment_cache_truncates_high_sparse_indices_fast_and_on_reopen() {
        let dir = temp_dir("high_truncate");
        // Empty directory with high segment index jump must not iterate 1_000_000 times.
        let cache = SegmentCache::new(dir.clone(), 8);
        let start = std::time::Instant::now();
        cache.truncate(1_000_000);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(2),
            "empty-dir high truncate should be O(1)"
        );

        // Create two high-numbered segments on disk, reopen a fresh cache, and truncate past them.
        std::fs::write(dir.join("log.log1000000"), b"a").unwrap();
        std::fs::write(dir.join("log.log1005000"), b"b").unwrap();
        std::fs::write(dir.join("log.log1005001"), b"c").unwrap();
        let reopened = SegmentCache::new(dir.clone(), 8);
        reopened.truncate(1_005_001);
        assert!(!dir.join("log.log1000000").exists());
        assert!(!dir.join("log.log1005000").exists());
        assert!(dir.join("log.log1005001").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_segment_name_accepts_only_unsigned_decimal_indices() {
        use std::ffi::OsStr;
        assert_eq!(parse_segment_name(OsStr::new("log.log0")), Some(0));
        assert_eq!(parse_segment_name(OsStr::new("log.log42")), Some(42));
        assert_eq!(parse_segment_name(OsStr::new("log.log+1")), None);
        assert_eq!(parse_segment_name(OsStr::new("log.log-1")), None);
        assert_eq!(parse_segment_name(OsStr::new("log.log")), None);
        assert_eq!(parse_segment_name(OsStr::new("log.log1a")), None);
        assert_eq!(parse_segment_name(OsStr::new("log.0")), None);
        assert_eq!(parse_segment_name(OsStr::new("other.1")), None);
    }
}
