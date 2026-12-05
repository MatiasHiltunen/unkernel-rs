//! Host-side `kwvirtio` split-virtqueue transport (`drivers/virtio/kwvirtio.c`).
//!
//! Connects stock Linux virtio drivers (starting with `drivers/gpu/drm/virtio`) inside the
//! Wasm kernel to pure-Rust host device models. Every ring and descriptor address is a direct
//! linear offset in Wasm `SharedMemory`, accessed with `Acquire`/`Release` atomic ring indices
//! and vectorized bulk memory helpers.

use crate::host::{shared_mem_read, shared_mem_write};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use wasmtime::SharedMemory;

pub const VIRTIO_F_VERSION_1: u64 = 1u64 << 32;

pub const VIRTIO_STATUS_ACKNOWLEDGE: u32 = 1;
pub const VIRTIO_STATUS_DRIVER: u32 = 2;
pub const VIRTIO_STATUS_DRIVER_OK: u32 = 4;
pub const VIRTIO_STATUS_FEATURES_OK: u32 = 8;
pub const VIRTIO_STATUS_DEVICE_NEEDS_RESET: u32 = 0x40;
pub const VIRTIO_STATUS_FAILED: u32 = 0x80;

const VIRTQ_DESC_F_NEXT: u16 = 1;
const VIRTQ_DESC_F_WRITE: u16 = 2;
const VIRTQ_DESC_F_INDIRECT: u16 = 4;
const VIRTQ_AVAIL_F_NO_INTERRUPT: u16 = 1;

const INT_VRING: u32 = 1;
const INT_CONFIG: u32 = 2;

const ENOENT: i32 = 2;
const ENODEV: i32 = 19;
const EINVAL: i32 = 22;

/// Maximum bytes read from a single descriptor chain (DoS guard).
const MAX_CHAIN_BYTES: usize = 32 << 20;

/// One descriptor buffer in guest `SharedMemory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtqBuffer {
    pub addr: usize,
    pub len: usize,
}

/// A parsed split-virtqueue descriptor chain.
#[derive(Debug, Clone)]
pub struct VirtqChain {
    pub head: u16,
    pub readable: Vec<VirtqBuffer>,
    pub writable: Vec<VirtqBuffer>,
    pub readable_len: usize,
    pub writable_len: usize,
}

/// Runtime virtio transport counters.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct VirtioStats {
    pub probed: bool,
    pub notifies: u64,
    pub pushes: u64,
    pub interrupts: u64,
}

/// One live split virtqueue mapped into guest `SharedMemory`.
pub struct Virtqueue {
    pub index: usize,
    pub num: u16,
    desc: usize,
    avail: usize,
    used: usize,
    last_avail: Mutex<u16>,
    alive: AtomicBool,
    memory: SharedMemory,
    on_push: Arc<dyn Fn(&Virtqueue) + Send + Sync>,
}

impl Virtqueue {
    fn new(
        index: usize,
        num: u16,
        desc: usize,
        avail: usize,
        used: usize,
        memory: SharedMemory,
        on_push: Arc<dyn Fn(&Virtqueue) + Send + Sync>,
    ) -> Self {
        Self {
            index,
            num,
            desc,
            avail,
            used,
            last_avail: Mutex::new(0),
            alive: AtomicBool::new(true),
            memory,
            on_push,
        }
    }

    fn kill(&self) {
        self.alive.store(false, Ordering::Release);
    }

    pub fn memory(&self) -> &SharedMemory {
        &self.memory
    }

    fn load_u16_acquire(&self, offset: usize) -> u16 {
        let data = self.memory.data();
        // `avail` and `used` are verified 2-byte aligned and in-bounds at queue setup.
        let atom = unsafe { AtomicU16::from_ptr(data[offset].get().cast()) };
        u16::from_le(atom.load(Ordering::Acquire))
    }

    fn store_u16_release(&self, offset: usize, val: u16) {
        let data = self.memory.data();
        let atom = unsafe { AtomicU16::from_ptr(data[offset].get().cast()) };
        atom.store(val.to_le(), Ordering::Release);
    }

    pub fn no_interrupt(&self) -> bool {
        (self.load_u16_acquire(self.avail) & VIRTQ_AVAIL_F_NO_INTERRUPT) != 0
    }

    /// Pop the next available descriptor chain, or `Ok(None)` if empty.
    pub fn pop(&self) -> Result<Option<VirtqChain>, String> {
        if !self.alive.load(Ordering::Acquire) {
            return Ok(None);
        }
        let mut last_avail = self.last_avail.lock().unwrap();
        let avail_idx = self.load_u16_acquire(self.avail + 2);
        if avail_idx == *last_avail {
            return Ok(None);
        }

        let data = self.memory.data();
        let mem_len = data.len();
        let slot = (*last_avail % self.num) as usize;
        let mut head_bytes = [0u8; 2];
        shared_mem_read(data, self.avail + 4 + 2 * slot, &mut head_bytes);
        let head = u16::from_le_bytes(head_bytes);
        *last_avail = last_avail.wrapping_add(1);
        drop(last_avail);

        if head >= self.num {
            return Err(format!("queue {}: head {head} out of range", self.index));
        }

        let mut chain = VirtqChain {
            head,
            readable: Vec::with_capacity(4),
            writable: Vec::with_capacity(2),
            readable_len: 0,
            writable_len: 0,
        };

        let mut i = head;
        let mut raw_desc = [0u8; 16];
        for step in 0..=self.num {
            if step == self.num {
                return Err(format!("queue {}: descriptor loop at {head}", self.index));
            }
            shared_mem_read(data, self.desc + 16 * (i as usize), &mut raw_desc);
            let addr_u64 = u64::from_le_bytes(raw_desc[0..8].try_into().unwrap());
            let len = u32::from_le_bytes(raw_desc[8..12].try_into().unwrap()) as usize;
            let flags = u16::from_le_bytes(raw_desc[12..14].try_into().unwrap());
            let next = u16::from_le_bytes(raw_desc[14..16].try_into().unwrap());

            if (flags & VIRTQ_DESC_F_INDIRECT) != 0 {
                return Err(format!(
                    "queue {}: unnegotiated indirect descriptor",
                    self.index
                ));
            }
            let addr = usize::try_from(addr_u64).map_err(|_| "descriptor address overflow")?;
            let end = addr
                .checked_add(len)
                .ok_or_else(|| "descriptor length overflow".to_string())?;
            if end > mem_len {
                return Err(format!(
                    "queue {}: buffer {addr:#x}+{len} outside memory ({mem_len:#x})",
                    self.index
                ));
            }
            if (flags & VIRTQ_DESC_F_WRITE) != 0 {
                chain.writable_len = chain
                    .writable_len
                    .checked_add(len)
                    .filter(|&v| v <= MAX_CHAIN_BYTES)
                    .ok_or_else(|| "writable chain exceeds limit".to_string())?;
                chain.writable.push(VirtqBuffer { addr, len });
            } else {
                if !chain.writable.is_empty() {
                    return Err(format!(
                        "queue {}: readable descriptor after writable descriptor",
                        self.index
                    ));
                }
                chain.readable_len = chain
                    .readable_len
                    .checked_add(len)
                    .filter(|&v| v <= MAX_CHAIN_BYTES)
                    .ok_or_else(|| "readable chain exceeds limit".to_string())?;
                chain.readable.push(VirtqBuffer { addr, len });
            }
            if (flags & VIRTQ_DESC_F_NEXT) == 0 {
                break;
            }
            if next >= self.num {
                return Err(format!("queue {}: next {next} out of range", self.index));
            }
            i = next;
        }
        Ok(Some(chain))
    }

    /// Read all readable descriptor bytes into `dst` (clearing and reusing `dst`).
    pub fn read_into(&self, chain: &VirtqChain, dst: &mut Vec<u8>) {
        dst.resize(chain.readable_len, 0);
        let data = self.memory.data();
        let mut off = 0usize;
        for b in &chain.readable {
            if b.len > 0 {
                shared_mem_read(data, b.addr, &mut dst[off..off + b.len]);
                off += b.len;
            }
        }
    }

    /// Write `src` into the chain's writable descriptors; returns bytes written.
    pub fn write(&self, chain: &VirtqChain, src: &[u8]) -> usize {
        let data = self.memory.data();
        let mut off = 0usize;
        for b in &chain.writable {
            if off >= src.len() {
                break;
            }
            let n = b.len.min(src.len() - off);
            if n > 0 {
                shared_mem_write(data, b.addr, &src[off..off + n]);
                off += n;
            }
        }
        off
    }

    /// Return a processed descriptor chain to the used ring and signal the driver if needed.
    pub fn push(&self, chain: &VirtqChain, written_len: usize) {
        if !self.alive.load(Ordering::Acquire) {
            return;
        }
        let data = self.memory.data();
        let idx = self.load_u16_acquire(self.used + 2);
        let slot = (idx % self.num) as usize;
        let mut entry = [0u8; 8];
        entry[0..4].copy_from_slice(&(chain.head as u32).to_le_bytes());
        entry[4..8].copy_from_slice(&(written_len as u32).to_le_bytes());
        shared_mem_write(data, self.used + 4 + 8 * slot, &entry);
        self.store_u16_release(self.used + 2, idx.wrapping_add(1));
        (self.on_push)(self);
    }
}

/// Host device model attached to a [`VirtioHost`] slot.
pub trait VirtioDeviceModel: Send + Sync {
    /// Virtio device ID (e.g. `16` for virtio-gpu).
    fn device_id(&self) -> u32;
    /// Device feature bits (the transport adds [`VIRTIO_F_VERSION_1`]).
    fn features(&self) -> u64;
    /// Maximum size of each queue; length determines queue count.
    fn queue_sizes(&self) -> &'static [u16];
    /// Read device-specific configuration space bytes.
    fn config(&self) -> Vec<u8>;
    /// Handle a guest write into device-specific configuration space.
    fn config_write(&self, _offset: usize, _data: &[u8]) {}
    /// Record features accepted by the guest driver.
    fn set_features(&self, _features: u64) {}
    /// Reset device state (`status == 0`).
    fn reset(&self);
    /// Process newly available descriptor chains on queue `q`.
    fn notify(&self, q: &Arc<Virtqueue>) -> Result<(), String>;
}

struct DeviceSlot {
    model: Arc<dyn VirtioDeviceModel>,
    status: AtomicU32,
    features: AtomicU64,
    isr: AtomicU32,
    queues: Mutex<Vec<Option<Arc<Virtqueue>>>>,
}

/// Transport managing all paravirtualized `kwvirtio` devices for one VM.
pub struct VirtioHost {
    memory: SharedMemory,
    raise_irq: Arc<dyn Fn() + Send + Sync>,
    devices: Mutex<Vec<Arc<DeviceSlot>>>,
    stats: Mutex<VirtioStats>,
}

impl VirtioHost {
    pub fn new(memory: SharedMemory, raise_irq: Arc<dyn Fn() + Send + Sync>) -> Arc<Self> {
        Arc::new(Self {
            memory,
            raise_irq,
            devices: Mutex::new(Vec::new()),
            stats: Mutex::new(VirtioStats::default()),
        })
    }

    /// Register a virtio device before the guest kernel probes `wasm_driver_virtio_init`.
    pub fn add_device(&self, model: Arc<dyn VirtioDeviceModel>) -> usize {
        let qcount = model.queue_sizes().len();
        let mut devices = self.devices.lock().unwrap();
        let idx = devices.len();
        devices.push(Arc::new(DeviceSlot {
            model,
            status: AtomicU32::new(0),
            features: AtomicU64::new(0),
            isr: AtomicU32::new(0),
            queues: Mutex::new(vec![None; qcount]),
        }));
        idx
    }

    pub fn stats(&self) -> VirtioStats {
        *self.stats.lock().unwrap()
    }

    /// Signal a configuration change (`INT_CONFIG`) on `dev_index` and raise `WASM_IRQ_VIRTIO`.
    pub fn config_changed(&self, dev_index: usize) {
        let slot = { self.devices.lock().unwrap().get(dev_index).cloned() };
        let Some(slot) = slot else {
            return;
        };
        if (slot.status.load(Ordering::Acquire) & VIRTIO_STATUS_DRIVER_OK) == 0 {
            return;
        }
        slot.isr.fetch_or(INT_CONFIG, Ordering::AcqRel);
        self.stats.lock().unwrap().interrupts += 1;
        (self.raise_irq)();
    }

    fn slot(&self, dev: i32) -> Option<Arc<DeviceSlot>> {
        if dev < 0 {
            return None;
        }
        self.devices.lock().unwrap().get(dev as usize).cloned()
    }

    fn drop_queues(slot: &DeviceSlot) {
        let mut qs = slot.queues.lock().unwrap();
        for q in qs.iter_mut() {
            if let Some(old) = q.take() {
                old.kill();
            }
        }
    }

    fn reset_slot(slot: &DeviceSlot) {
        slot.status.store(0, Ordering::Release);
        slot.features.store(0, Ordering::Release);
        slot.isr.store(0, Ordering::Release);
        Self::drop_queues(slot);
        slot.model.reset();
    }

    pub fn driver_init(&self, index: i32) -> i32 {
        self.stats.lock().unwrap().probed = true;
        if index < 0 {
            return 0;
        }
        self.devices
            .lock()
            .unwrap()
            .get(index as usize)
            .map(|s| s.model.device_id() as i32)
            .unwrap_or(0)
    }

    pub fn driver_features(&self, dev: i32) -> i64 {
        let Some(slot) = self.slot(dev) else {
            return 0;
        };
        (slot.model.features() | VIRTIO_F_VERSION_1) as i64
    }

    pub fn driver_set_features(&self, dev: i32, features: i64) -> i32 {
        let Some(slot) = self.slot(dev) else {
            return -ENODEV;
        };
        let offered = slot.model.features() | VIRTIO_F_VERSION_1;
        let f = features as u64;
        if (f & !offered) != 0 {
            return -EINVAL;
        }
        slot.features.store(f, Ordering::Release);
        slot.model.set_features(f);
        0
    }

    pub fn driver_config(&self, dev: i32, offset: i32, buf_ptr: i64, len: i32, write: i32) {
        let Some(slot) = self.slot(dev) else {
            return;
        };
        if offset < 0 || len <= 0 {
            return;
        }
        let Ok(addr) = usize::try_from(buf_ptr) else {
            return;
        };
        let off = offset as usize;
        let n = len as usize;
        let data = self.memory.data();
        if addr.checked_add(n).is_none_or(|end| end > data.len()) {
            return;
        }
        if write != 0 {
            let mut tmp = vec![0u8; n];
            shared_mem_read(data, addr, &mut tmp);
            slot.model.config_write(off, &tmp);
            return;
        }
        let cfg = slot.model.config();
        let mut out = vec![0u8; n];
        if off < cfg.len() {
            let copy = (cfg.len() - off).min(n);
            out[..copy].copy_from_slice(&cfg[off..off + copy]);
        }
        shared_mem_write(data, addr, &out);
    }

    pub fn driver_status(&self, dev: i32, status: i32) {
        let Some(slot) = self.slot(dev) else {
            return;
        };
        let st = (status as u32) & 0xff;
        if st == 0 {
            Self::reset_slot(&slot);
            return;
        }
        slot.status.store(st, Ordering::Release);
    }

    pub fn driver_queue_max(&self, dev: i32, queue: i32) -> i32 {
        let Some(slot) = self.slot(dev) else {
            return 0;
        };
        if queue < 0 {
            return 0;
        }
        slot.model
            .queue_sizes()
            .get(queue as usize)
            .copied()
            .map(i32::from)
            .unwrap_or(0)
    }

    pub fn driver_queue_set(
        self: &Arc<Self>,
        dev: i32,
        queue: i32,
        num: i32,
        desc: i64,
        avail: i64,
        used: i64,
    ) -> i32 {
        let Some(slot) = self.slot(dev) else {
            return -ENOENT;
        };
        if queue < 0 || num < 0 {
            return -EINVAL;
        }
        let qi = queue as usize;
        let Some(&max_q) = slot.model.queue_sizes().get(qi) else {
            return -ENOENT;
        };
        let mut qs = slot.queues.lock().unwrap();
        if let Some(old) = qs[qi].take() {
            old.kill();
        }
        if num == 0 {
            return 0;
        }
        let n = num as u16;
        if n > max_q || !n.is_power_of_two() {
            return -EINVAL;
        }
        let (Ok(d), Ok(a), Ok(u)) = (
            usize::try_from(desc),
            usize::try_from(avail),
            usize::try_from(used),
        ) else {
            return -EINVAL;
        };
        let mem_len = self.memory.data().len();
        let desc_end = d.checked_add(16 * (n as usize));
        let avail_end = a.checked_add(6 + 2 * (n as usize));
        let used_end = u.checked_add(6 + 8 * (n as usize));
        if !a.is_multiple_of(2)
            || !u.is_multiple_of(4)
            || desc_end.is_none_or(|e| e > mem_len)
            || avail_end.is_none_or(|e| e > mem_len)
            || used_end.is_none_or(|e| e > mem_len)
        {
            return -EINVAL;
        }

        let host_weak = Arc::downgrade(self);
        let slot_weak = Arc::downgrade(&slot);
        let on_push: Arc<dyn Fn(&Virtqueue) + Send + Sync> = Arc::new(move |q| {
            let (Some(host), Some(slot)) = (host_weak.upgrade(), slot_weak.upgrade()) else {
                return;
            };
            {
                let mut st = host.stats.lock().unwrap();
                st.pushes += 1;
                if q.no_interrupt() {
                    return;
                }
                st.interrupts += 1;
            }
            slot.isr.fetch_or(INT_VRING, Ordering::AcqRel);
            (host.raise_irq)();
        });

        qs[qi] = Some(Arc::new(Virtqueue::new(
            qi,
            n,
            d,
            a,
            u,
            self.memory.clone(),
            on_push,
        )));
        0
    }

    pub fn driver_notify(&self, dev: i32, queue: i32) {
        self.stats.lock().unwrap().notifies += 1;
        let Some(slot) = self.slot(dev) else {
            return;
        };
        if queue < 0 {
            return;
        }
        let q = {
            slot.queues
                .lock()
                .unwrap()
                .get(queue as usize)
                .and_then(|o| o.clone())
        };
        let Some(q) = q else {
            return;
        };
        if slot.model.notify(&q).is_err() {
            slot.status
                .fetch_or(VIRTIO_STATUS_DEVICE_NEEDS_RESET, Ordering::AcqRel);
            Self::drop_queues(&slot);
        }
    }

    pub fn driver_interrupt(&self, dev: i32) -> i32 {
        let Some(slot) = self.slot(dev) else {
            return 0;
        };
        slot.isr.swap(0, Ordering::AcqRel) as i32
    }
}
