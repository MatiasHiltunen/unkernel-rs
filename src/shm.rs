//! Host-side `kwshm` zero-copy shared-memory driver (`drivers/misc/kwshm.c`).
//!
//! Gives the host direct, pinned read/write access to guest Linux `shmem` files (`/dev/shm/*`
//! and `memfd_create` descriptors exported via `/dev/kwshm`) inside Wasm `SharedMemory`:
//! - Consecutive 4 KiB guest pages are coalesced into contiguous `ShmRun` extents.
//! - Reads and writes transfer straight across `SharedMemory` using vectorized relaxed-atomic
//!   `AtomicU64` helpers with zero vsock or 9P framing overhead.
//! - Host requests (`open`, `create`, `refresh`, `check`, `close`) are dispatched via `IRQ 7`
//!   (`IRQ_SHM_BIT`) and answered asynchronously by `wasm_driver_shm_reply`.

use crate::host::{shared_mem_read, shared_mem_write};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;
use wasmtime::{Result, SharedMemory, bail, format_err};

pub const SHM_PAGE_SIZE: usize = 4096;
const REQ_SIZE: usize = 280;
const NAME_MAX: usize = 255;

const OP_OPEN: u32 = 1;
const OP_CREATE: u32 = 2;
const OP_REFRESH: u32 = 3;
const OP_CHECK: u32 = 4;
const OP_CLOSE: u32 = 5;
const REFRESH_FORCE: u32 = 1;

const FLAG_WRITABLE: u32 = 1;
const FLAG_GUEST: u32 = 2;

const ENODEV: i32 = 19;
const EINVAL: i32 = 22;
const MAX_SHM_PAGES: usize = 262_144; // 1 GiB cap per export
const MAX_SHM_EXPORTS: usize = 4096; // KWSHM_MAX_EXPORTS in the guest driver

/// Metadata describing an active pinned guest `shmem` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShmInfo {
    pub id: u32,
    pub size: u64,
    pub pages: u32,
    pub generation: u32,
    pub writable: bool,
    pub guest: bool,
}

/// Runtime `kwshm` counters for diagnostics and HUD telemetry.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ShmStats {
    pub probed: bool,
    pub requests: u64,
    pub failed: u64,
    pub attaches: u64,
    pub detaches: u64,
    pub exports: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
}

#[derive(Debug, Clone, Copy)]
struct ShmRun {
    file_off: u64,
    mem_addr: usize,
    len: usize,
}

struct ExportRec {
    info: ShmInfo,
    runs: Vec<ShmRun>,
}

fn valid_mapping(
    info: ShmInfo,
    mut pages: impl ExactSizeIterator<Item = u32>,
    memory_bytes: usize,
) -> bool {
    pages.len() == info.pages as usize
        && pages.len() <= MAX_SHM_PAGES
        && info.size.div_ceil(SHM_PAGE_SIZE as u64) == info.pages as u64
        && pages.all(|addr| {
            (addr as usize).is_multiple_of(SHM_PAGE_SIZE)
                && (addr as usize)
                    .checked_add(SHM_PAGE_SIZE)
                    .is_some_and(|end| end <= memory_bytes)
        })
}

impl ExportRec {
    fn from_pages(info: ShmInfo, pages: impl Iterator<Item = u32>) -> Self {
        let mut runs: Vec<ShmRun> = Vec::new();
        for (idx, addr) in pages.enumerate() {
            let mem_addr = addr as usize;
            if let Some(last) = runs.last_mut()
                && last.mem_addr + last.len == mem_addr
            {
                last.len += SHM_PAGE_SIZE;
            } else {
                runs.push(ShmRun {
                    file_off: (idx * SHM_PAGE_SIZE) as u64,
                    mem_addr,
                    len: SHM_PAGE_SIZE,
                });
            }
        }
        Self { info, runs }
    }

    fn page_addresses(&self) -> Vec<u32> {
        self.runs
            .iter()
            .flat_map(|run| {
                (run.mem_addr..run.mem_addr + run.len)
                    .step_by(SHM_PAGE_SIZE)
                    .map(|addr| addr as u32)
            })
            .collect()
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct ShmSnapshot {
    probed: bool,
    next_tag: u32,
    // Guest linear addresses refer to the pinned pages in this checkpoint.
    exports: Vec<(ShmInfo, Vec<u32>)>,
}

impl ShmSnapshot {
    pub(crate) fn validate(&self, memory_bytes: usize) -> Result<()> {
        if self.next_tag == 0 || self.exports.len() > MAX_SHM_EXPORTS {
            bail!("invalid RAM snapshot kwshm export table");
        }
        let mut ids = HashSet::new();
        // The guest driver accounts every pin, including aliases, against half of guest RAM.
        let mut pages_left = memory_bytes / SHM_PAGE_SIZE / 2;
        for (info, pages) in &self.exports {
            if pages.len() > pages_left
                || !ids.insert(info.id)
                || !valid_mapping(*info, pages.iter().copied(), memory_bytes)
            {
                bail!("invalid RAM snapshot kwshm export {}", info.id);
            }
            pages_left -= pages.len();
        }
        Ok(())
    }
}

struct ShmInner {
    exports: HashMap<u32, ExportRec>,
    queue: VecDeque<[u8; REQ_SIZE]>,
    pending: HashMap<u32, mpsc::SyncSender<i32>>,
    next_tag: u32,
    closed: bool,
    stats: ShmStats,
}

/// Host state backing `wasm_driver_shm_*` (`IRQ 7`).
pub struct ShmHost {
    enabled: bool,
    memory: SharedMemory,
    raise_irq: Arc<dyn Fn() + Send + Sync>,
    inner: Mutex<ShmInner>,
}

impl ShmHost {
    pub fn new(
        enabled: bool,
        memory: SharedMemory,
        raise_irq: Arc<dyn Fn() + Send + Sync>,
    ) -> Arc<Self> {
        Arc::new(Self {
            enabled,
            memory,
            raise_irq,
            inner: Mutex::new(ShmInner {
                exports: HashMap::new(),
                queue: VecDeque::new(),
                pending: HashMap::new(),
                next_tag: 1,
                closed: false,
                stats: ShmStats::default(),
            }),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Keep host writes to pinned pages out of the guest RAM copy while the kernel is parked.
    pub(crate) fn with_snapshot<T>(
        &self,
        capture: impl FnOnce(Option<ShmSnapshot>) -> T,
    ) -> Result<T> {
        if !self.enabled {
            return Ok(capture(None));
        }
        let inner = self.inner.lock().unwrap();
        if !inner.pending.is_empty() || !inner.queue.is_empty() {
            bail!("kwshm request in progress at RAM checkpoint");
        }
        let mut exports: Vec<_> = inner
            .exports
            .values()
            .map(|rec| (rec.info, rec.page_addresses()))
            .collect();
        exports.sort_unstable_by_key(|(info, _)| info.id);
        let result = capture(Some(ShmSnapshot {
            probed: inner.stats.probed,
            next_tag: inner.next_tag,
            exports,
        }));
        drop(inner);
        Ok(result)
    }

    pub(crate) fn restore_exports(&self, saved: &ShmSnapshot) {
        let mut inner = self.inner.lock().unwrap();
        inner.exports = saved
            .exports
            .iter()
            .map(|(info, pages)| (info.id, ExportRec::from_pages(*info, pages.iter().copied())))
            .collect();
        inner.stats.exports = inner.exports.len() as u64;
        inner.stats.probed = saved.probed;
        inner.next_tag = saved.next_tag;
    }

    pub fn stats(&self) -> ShmStats {
        self.inner.lock().unwrap().stats
    }

    pub fn info(&self, id: u32) -> Option<ShmInfo> {
        self.inner.lock().unwrap().exports.get(&id).map(|r| r.info)
    }

    pub fn shutdown(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.closed = true;
        inner.queue.clear();
        for (_, tx) in inner.pending.drain() {
            let _ = tx.send(-ENODEV);
        }
    }

    /// `wasm_driver_shm_init(req_size) -> i32`
    pub fn driver_init(&self, req_size: i32) -> i32 {
        let mut inner = self.inner.lock().unwrap();
        inner.stats.probed = true;
        if !self.enabled {
            return -ENODEV;
        }
        if req_size as usize != REQ_SIZE {
            return -EINVAL;
        }
        0
    }

    /// `wasm_driver_shm_request(buf_ptr, max_len) -> i32`
    pub fn driver_request(&self, buf_ptr: i64, max_len: i32) -> i32 {
        if max_len <= 0 {
            return 0;
        }
        let Ok(addr) = usize::try_from(buf_ptr) else {
            return 0;
        };
        let req = {
            let mut inner = self.inner.lock().unwrap();
            inner.queue.pop_front()
        };
        let Some(req) = req else {
            return 0;
        };
        let n = REQ_SIZE.min(max_len as usize);
        let data = self.memory.data();
        if addr.checked_add(n).is_none_or(|end| end > data.len()) {
            return 0;
        }
        shared_mem_write(data, addr, &req[..n]);
        n as i32
    }

    /// `wasm_driver_shm_attach(id, flags, gen, size, pages_ptr, npages)`
    pub fn driver_attach(
        &self,
        id: i32,
        flags: i32,
        generation: i32,
        size: i64,
        pages_ptr: i64,
        npages: i32,
    ) {
        let id = id as u32;
        let flags = flags as u32;
        let generation = generation as u32;
        let (Ok(size), Ok(npages), Ok(paddr)) = (
            u64::try_from(size),
            usize::try_from(npages),
            usize::try_from(pages_ptr),
        ) else {
            return;
        };
        let data = self.memory.data();
        if !self.enabled
            || npages > MAX_SHM_PAGES
            || paddr
                .checked_add(npages * 4)
                .is_none_or(|end| end > data.len())
        {
            return;
        }
        let info = ShmInfo {
            id,
            size,
            pages: npages as u32,
            generation,
            writable: (flags & FLAG_WRITABLE) != 0,
            guest: (flags & FLAG_GUEST) != 0,
        };
        let mut raw = vec![[0u8; 4]; npages];
        shared_mem_read(data, paddr, raw.as_flattened_mut());
        let pages = raw.iter().copied().map(u32::from_le_bytes);
        if !valid_mapping(info, pages.clone(), data.len()) {
            return;
        }
        let rec = ExportRec::from_pages(info, pages);
        let mut inner = self.inner.lock().unwrap();
        if inner.exports.insert(id, rec).is_none() {
            inner.stats.exports += 1;
        }
        inner.stats.attaches += 1;
    }

    /// `wasm_driver_shm_detach(id)`
    pub fn driver_detach(&self, id: i32) {
        let mut inner = self.inner.lock().unwrap();
        if inner.exports.remove(&(id as u32)).is_some() {
            inner.stats.exports = inner.stats.exports.saturating_sub(1);
            inner.stats.detaches += 1;
        }
    }

    /// `wasm_driver_shm_reply(tag, result)`
    pub fn driver_reply(&self, tag: i32, result: i32) {
        let tx = {
            let mut inner = self.inner.lock().unwrap();
            if result < 0 {
                inner.stats.failed += 1;
            }
            inner.pending.remove(&(tag as u32))
        };
        if let Some(tx) = tx {
            let _ = tx.send(result);
        }
    }

    fn send_request(
        &self,
        op: u32,
        id: u32,
        flags: u32,
        size: u64,
        name: Option<&str>,
        timeout: Duration,
    ) -> Result<i32> {
        if !self.enabled {
            bail!("kwshm is disabled");
        }
        let mut req = [0u8; REQ_SIZE];
        if let Some(n) = name {
            let b = n.as_bytes();
            if b.len() > NAME_MAX || b.contains(&0) {
                bail!("invalid kwshm name {n:?}");
            }
            req[24..24 + b.len()].copy_from_slice(b);
        }
        let (tx, rx) = mpsc::sync_channel::<i32>(1);
        let tag = {
            let mut inner = self.inner.lock().unwrap();
            if inner.closed {
                bail!("VM exited");
            }
            let tag = inner.next_tag;
            inner.next_tag = inner.next_tag.wrapping_add(1).max(1);
            req[0..4].copy_from_slice(&op.to_le_bytes());
            req[4..8].copy_from_slice(&tag.to_le_bytes());
            req[8..12].copy_from_slice(&id.to_le_bytes());
            req[12..16].copy_from_slice(&flags.to_le_bytes());
            req[16..24].copy_from_slice(&size.to_le_bytes());
            inner.stats.requests += 1;
            inner.pending.insert(tag, tx);
            inner.queue.push_back(req);
            tag
        };
        (self.raise_irq)();
        match rx.recv_timeout(timeout) {
            Ok(rc) if rc >= 0 => Ok(rc),
            Ok(neg) => bail!("kwshm op={op} failed with errno {}", -neg),
            Err(_) => {
                self.inner.lock().unwrap().pending.remove(&tag);
                bail!("kwshm op={op} timed out after {:?}", timeout);
            }
        }
    }

    /// Open an existing guest `/dev/shm/<name>` file and pin its pages in `SharedMemory`.
    pub fn open(&self, name: &str, timeout: Duration) -> Result<ShmInfo> {
        let id = self.send_request(OP_OPEN, 0, 0, 0, Some(name), timeout)? as u32;
        self.info(id)
            .ok_or_else(|| format_err!("kwshm open({name:?}) returned id {id} without attach"))
    }

    /// Create (or open) a guest `/dev/shm/<name>` file sized to `size` bytes with UNIX `mode`.
    pub fn create(&self, name: &str, size: u64, mode: u32, timeout: Duration) -> Result<ShmInfo> {
        let id = self.send_request(OP_CREATE, 0, mode, size, Some(name), timeout)? as u32;
        self.info(id)
            .ok_or_else(|| format_err!("kwshm create({name:?}) returned id {id} without attach"))
    }

    /// Refresh an export's pinned page list if the guest resized or replaced pages.
    pub fn refresh(&self, id: u32, force: bool, timeout: Duration) -> Result<ShmInfo> {
        let flags = if force { REFRESH_FORCE } else { 0 };
        let _ = self.send_request(OP_REFRESH, id, flags, 0, None, timeout)?;
        self.info(id)
            .ok_or_else(|| format_err!("kwshm export {id} missing after refresh"))
    }

    /// Ask the kernel whether export `id`'s pinned page list is stale (`true` = stale).
    pub fn is_stale(&self, id: u32, timeout: Duration) -> Result<bool> {
        Ok(self.send_request(OP_CHECK, id, 0, 0, None, timeout)? != 0)
    }

    /// Close a host-opened export and unpin its guest pages.
    pub fn close(&self, id: u32, timeout: Duration) -> Result<()> {
        let _ = self.send_request(OP_CLOSE, id, 0, 0, None, timeout)?;
        Ok(())
    }

    /// Copy `[offset .. offset + dst.len()]` directly out of pinned guest `SharedMemory` pages.
    pub fn read(&self, id: u32, offset: u64, dst: &mut [u8]) -> Result<()> {
        let len = dst.len() as u64;
        let data = self.memory.data();
        let mut inner = self.inner.lock().unwrap();
        let rec = inner
            .exports
            .get(&id)
            .ok_or_else(|| format_err!("kwshm read: unknown export {id}"))?;
        if offset.checked_add(len).is_none_or(|e| e > rec.info.size) {
            bail!(
                "kwshm read: {offset}+{len} outside export {id} ({} bytes)",
                rec.info.size
            );
        }
        if !dst.is_empty() {
            let start_idx = rec
                .runs
                .partition_point(|r| r.file_off <= offset)
                .saturating_sub(1);
            let mut pos = 0usize;
            for run in &rec.runs[start_idx..] {
                if pos >= dst.len() {
                    break;
                }
                let cur_off = offset + pos as u64;
                let in_run = (cur_off - run.file_off) as usize;
                if in_run >= run.len {
                    continue;
                }
                let take = (run.len - in_run).min(dst.len() - pos);
                shared_mem_read(data, run.mem_addr + in_run, &mut dst[pos..pos + take]);
                pos += take;
            }
        }
        inner.stats.bytes_read += len;
        Ok(())
    }

    /// Copy `src` directly into pinned guest `SharedMemory` pages at `offset`.
    pub fn write(&self, id: u32, offset: u64, src: &[u8]) -> Result<()> {
        let len = src.len() as u64;
        let data = self.memory.data();
        let mut inner = self.inner.lock().unwrap();
        let rec = inner
            .exports
            .get(&id)
            .ok_or_else(|| format_err!("kwshm write: unknown export {id}"))?;
        if !rec.info.writable {
            bail!("kwshm write: export {id} is read-only");
        }
        if offset.checked_add(len).is_none_or(|e| e > rec.info.size) {
            bail!(
                "kwshm write: {offset}+{len} outside export {id} ({} bytes)",
                rec.info.size
            );
        }
        if !src.is_empty() {
            let start_idx = rec
                .runs
                .partition_point(|r| r.file_off <= offset)
                .saturating_sub(1);
            let mut pos = 0usize;
            for run in &rec.runs[start_idx..] {
                if pos >= src.len() {
                    break;
                }
                let cur_off = offset + pos as u64;
                let in_run = (cur_off - run.file_off) as usize;
                if in_run >= run.len {
                    continue;
                }
                let take = (run.len - in_run).min(src.len() - pos);
                shared_mem_write(data, run.mem_addr + in_run, &src[pos..pos + take]);
                pos += take;
            }
        }
        inner.stats.bytes_written += len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::{Config, Engine, MemoryType};

    #[test]
    fn shm_host_coalesces_pages_and_roundtrips_zero_copy() {
        let mut cfg = Config::new();
        cfg.wasm_threads(true);
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).unwrap();
        let mem = SharedMemory::new(&engine, MemoryType::shared(2, 2)).unwrap();
        let shm = ShmHost::new(true, mem.clone(), Arc::new(|| {}));
        assert_eq!(shm.driver_init(REQ_SIZE as i32), 0);

        // Two contiguous pages (0x2000, 0x3000) + one non-contiguous page (0x5000).
        let page_addrs: [u32; 3] = [0x2000, 0x3000, 0x5000];
        let mut raw = Vec::new();
        for p in page_addrs {
            raw.extend_from_slice(&p.to_le_bytes());
        }
        shared_mem_write(mem.data(), 0x1000, &raw);
        shm.driver_attach(
            7,
            FLAG_WRITABLE as i32,
            1,
            (3 * SHM_PAGE_SIZE) as i64,
            0x1000,
            3,
        );

        // Write spanning across page 1 -> page 2 boundary (0x3ff0 -> 0x5010).
        let payload: Vec<u8> = (0u8..64).collect();
        shm.write(7, 8192 - 16, &payload).unwrap();
        let mut got = vec![0u8; 64];
        shm.read(7, 8192 - 16, &mut got).unwrap();
        assert_eq!(got, payload);
        let mut saved = shm.with_snapshot(|s| s.unwrap()).unwrap();
        saved.validate(mem.data_size()).unwrap();
        let restored_memory = SharedMemory::new(&engine, MemoryType::shared(2, 2)).unwrap();
        let restored = ShmHost::new(true, restored_memory.clone(), Arc::new(|| {}));
        restored.restore_exports(&saved);
        restored.write(7, 8192 - 16, &[9; 64]).unwrap();
        let mut tail = [0; 48];
        shared_mem_read(restored_memory.data(), 0x5000, &mut tail);
        assert_eq!(tail, [9; 48]);
        shm.read(7, 8192 - 16, &mut got).unwrap();
        assert_eq!(got, payload);
        saved.exports[0].1[2] = mem.data_size() as u32;
        assert!(saved.validate(mem.data_size()).is_err());
        shm.driver_detach(7);
        assert!(shm.info(7).is_none());
    }
}
