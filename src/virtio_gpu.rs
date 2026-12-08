//! Virtio-GPU 2D KMS device model (`VIRTIO_ID_GPU = 16`) with EDID hotplug and a pluggable
//! 3D/Venus backend hook ([`Gpu3dBackend`]).
//!
//! Serves Linux's stock `drivers/gpu/drm/virtio` driver (`/dev/dri/card0`) over `kwvirtio`:
//! - `GET_DISPLAY_INFO`, `GET_EDID` (CVT-RB EDID 1.4 with dynamic resize hotplug)
//! - `RESOURCE_CREATE_2D`, `RESOURCE_CREATE_BLOB`, `RESOURCE_UNREF`, `RESOURCE_ATTACH_BACKING`, `RESOURCE_DETACH_BACKING`
//! - `SET_SCANOUT`, `SET_SCANOUT_BLOB`, `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`
//! - Hardware cursor plane (`UPDATE_CURSOR` / `MOVE_CURSOR` on `cursorq`)
//! - Forwarding of 3D / capset / blob commands to an optional [`Gpu3dBackend`].

use crate::display::{
    CursorImage, DisplayHost, DisplayMode, DisplaySize, DisplaySourceKind, ExternalScanout,
    FOURCC_XRGB8888,
};
use crate::host::shared_mem_read;
use crate::virtio::{VirtioDeviceModel, VirtqBuffer, Virtqueue};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use wasmtime::SharedMemory;

pub const VIRTIO_ID_GPU: u32 = 16;

pub const VIRTIO_GPU_F_VIRGL: u64 = 1 << 0;
pub const VIRTIO_GPU_F_EDID: u64 = 1 << 1;
pub const VIRTIO_GPU_F_RESOURCE_UUID: u64 = 1 << 2;
pub const VIRTIO_GPU_F_RESOURCE_BLOB: u64 = 1 << 3;
pub const VIRTIO_GPU_F_CONTEXT_INIT: u64 = 1 << 4;

// Control commands
const CMD_GET_DISPLAY_INFO: u32 = 0x0100;
const CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
const CMD_RESOURCE_UNREF: u32 = 0x0102;
const CMD_SET_SCANOUT: u32 = 0x0103;
const CMD_RESOURCE_FLUSH: u32 = 0x0104;
const CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
const CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
const CMD_GET_CAPSET_INFO: u32 = 0x0108;
const CMD_GET_EDID: u32 = 0x010a;
const CMD_RESOURCE_CREATE_BLOB: u32 = 0x010c;
const CMD_SET_SCANOUT_BLOB: u32 = 0x010d;

// Cursor commands (`cursorq`, virtqueue 1)
const CMD_UPDATE_CURSOR: u32 = 0x0300;
const CMD_MOVE_CURSOR: u32 = 0x0301;

const BLOB_MEM_GUEST: u32 = 1;

// Responses
pub const RESP_OK_NODATA: u32 = 0x1100;
const RESP_OK_DISPLAY_INFO: u32 = 0x1101;
const RESP_OK_EDID: u32 = 0x1104;
pub const RESP_ERR_UNSPEC: u32 = 0x1200;
const RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;
const RESP_ERR_INVALID_SCANOUT_ID: u32 = 0x1202;
const RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
const RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;

const FLAG_FENCE: u32 = 1;
const FLAG_INFO_RING_IDX: u32 = 2;
const EVENT_DISPLAY: u32 = 1;
const HDR_LEN: usize = 24;
const MAX_SCANOUTS: usize = 16;
const MAX_RESOURCES: usize = 512;
const MAX_DIM: u32 = 4096;
const MAX_CURSOR_DIM: u32 = 256;
const MAX_BACKING_ENTRIES: usize = 65536;
/// Cumulative cap on host-side 2D/cursor shadow buffers across all active resources.
const MAX_TOTAL_HOST_BYTES: usize = 256 << 20;

/// Pluggable 3D/Venus backend hook for `VirtioGpu` (e.g. VirGL or Virtio-GPU Venus).
pub trait Gpu3dBackend: Send + Sync {
    /// Additional `VIRTIO_GPU_F_*` feature bits exposed alongside `VIRTIO_GPU_F_EDID`.
    fn features(&self) -> u64;
    /// Number of 3D capsets exposed in virtio-gpu config space.
    fn capset_count(&self) -> u32;
    /// Handle a 3D / capset / blob command; returning `None` replies with `ERR_UNSPEC`.
    fn command(&self, req: &[u8], memory: &SharedMemory) -> Option<Vec<u8>>;
    /// Dimensions of a 3D resource created by the backend (for `SET_SCANOUT`).
    fn resource_size(&self, id: u32) -> Option<(u32, u32)>;
    /// Reset all 3D contexts and resources on virtio device reset.
    fn reset(&self);
}

/// Runtime virtio-gpu counters.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct VirtioGpuStats {
    pub commands: u64,
    pub errors: u64,
    pub transfers: u64,
    pub transfer_bytes: u64,
    pub flushes: u64,
    pub cursor_cmds: u64,
    pub backend_cmds: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

struct Resource2d {
    format: u32,
    width: u32,
    height: u32,
    stride: u32,
    is_blob: bool,
    blob_offset: usize,
    backing_total: usize,
    backing: Vec<VirtqBuffer>,
    starts: Vec<usize>,
    host: Option<Arc<Mutex<Vec<u8>>>>,
}

struct ActiveScanout {
    resource_id: u32,
    rect: Rect,
}

struct ActiveCursor {
    resource_id: u32,
    x: i32,
    y: i32,
    hot_x: u32,
    hot_y: u32,
    visible: bool,
    image: Arc<CursorImage>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Connector {
    Connected,
    UnplugRequested,
    UnplugReported,
    WaitingForRelease(u64),
}

struct GpuInner {
    resources: HashMap<u32, Resource2d>,
    total_host_bytes: usize,
    scanout: Option<ActiveScanout>,
    cursor: Option<ActiveCursor>,
    events_read: u32,
    told_size: Option<DisplaySize>,
    connector: Connector,
    replug_id: u64,
    stats: VirtioGpuStats,
    /// Scratch buffers reused across `notify()` calls.
    req_buf: Vec<u8>,
    cursor_req_buf: Vec<u8>,
    row_tmp: Vec<u8>,
}

impl GpuInner {
    fn reconnect(&mut self) {
        self.connector = Connector::Connected;
        self.events_read |= EVENT_DISPLAY;
    }

    fn release_scanout(&mut self, display: &DisplayHost) {
        if self.scanout.take().is_some() {
            display.set_virtio_scanout(None);
            if matches!(self.connector, Connector::WaitingForRelease(_)) {
                self.reconnect();
            }
        }
    }
}

/// Host Virtio-GPU device feeding scanout frames into [`DisplayHost`].
pub struct VirtioGpu {
    weak: Weak<Self>,
    display: Arc<DisplayHost>,
    backend: Option<Arc<dyn Gpu3dBackend>>,
    config_notify: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    inner: Mutex<GpuInner>,
}

impl VirtioGpu {
    pub fn new(display: Arc<DisplayHost>, backend: Option<Arc<dyn Gpu3dBackend>>) -> Arc<Self> {
        Arc::new_cyclic(|weak| Self {
            weak: weak.clone(),
            display,
            backend,
            config_notify: Mutex::new(None),
            inner: Mutex::new(GpuInner {
                resources: HashMap::new(),
                total_host_bytes: 0,
                scanout: None,
                cursor: None,
                events_read: 0,
                told_size: None,
                connector: Connector::Connected,
                replug_id: 0,
                stats: VirtioGpuStats::default(),
                req_buf: Vec::with_capacity(4096),
                cursor_req_buf: Vec::with_capacity(64),
                row_tmp: Vec::new(),
            }),
        })
    }

    pub fn set_config_notifier(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        *self.config_notify.lock().unwrap() = Some(cb);
    }

    pub fn stats(&self) -> VirtioGpuStats {
        self.inner.lock().unwrap().stats
    }

    fn notify_config(&self) {
        let cb = self.config_notify.lock().unwrap().clone();
        if let Some(cb) = cb {
            cb();
        }
    }

    fn reconnect_if_still_waiting(&self, id: u64) {
        let mut inner = self.inner.lock().unwrap();
        if inner.connector == Connector::WaitingForRelease(id) {
            inner.reconnect();
            drop(inner);
            self.notify_config();
        }
    }

    /// Notify the guest DRM driver that the host window size changed (`VIRTIO_GPU_EVENT_DISPLAY`).
    pub fn display_changed(&self, force: bool) -> bool {
        let wanted = fit_gpu_size(self.display.wanted_size());
        let notify = {
            let mut inner = self.inner.lock().unwrap();
            if inner.connector != Connector::Connected {
                // The reconnect advertises the latest requested size.
                return false;
            }
            let should = match inner.told_size {
                Some(prev) => force || prev != wanted,
                None => force,
            };
            if should {
                // Some KMS compositors enumerate modes only when a monitor is connected.
                // An active scanout needs a disconnect followed by the new preferred mode.
                if inner.scanout.is_some()
                    && inner
                        .told_size
                        .is_some_and(|s| (s.width, s.height) != (wanted.width, wanted.height))
                {
                    inner.connector = Connector::UnplugRequested;
                    inner.replug_id = inner.replug_id.wrapping_add(1);
                }
                inner.events_read |= EVENT_DISPLAY;
            }
            should
        };
        if notify {
            self.notify_config();
        }
        notify
    }

    fn handle_command(&self, inner: &mut GpuInner, req: &[u8], memory: &SharedMemory) -> Vec<u8> {
        if req.len() < HDR_LEN {
            inner.stats.errors += 1;
            return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
        }
        let cmd_type = read_u32(req, 0);
        match cmd_type {
            CMD_GET_DISPLAY_INFO => {
                let mut out = make_resp(RESP_OK_DISPLAY_INFO, HDR_LEN + MAX_SCANOUTS * 24);
                if inner.connector != Connector::Connected {
                    if inner.connector == Connector::UnplugRequested {
                        inner.connector = Connector::UnplugReported;
                    }
                    return out;
                }
                let s = fit_gpu_size(self.display.wanted_size());
                inner.told_size = Some(s);
                write_u32(&mut out, HDR_LEN + 8, s.width);
                write_u32(&mut out, HDR_LEN + 12, s.height);
                write_u32(&mut out, HDR_LEN + 16, 1); // enabled
                out
            }
            CMD_GET_EDID => {
                if req.len() < HDR_LEN + 8 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let scanout = read_u32(req, HDR_LEN);
                if scanout != 0 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_SCANOUT_ID, HDR_LEN);
                }
                let mut out = make_resp(RESP_OK_EDID, HDR_LEN + 8 + 1024);
                if inner.connector != Connector::Connected {
                    return out;
                }
                let edid = make_edid(fit_gpu_size(self.display.wanted_size()));
                write_u32(&mut out, HDR_LEN, edid.len() as u32);
                out[HDR_LEN + 8..HDR_LEN + 8 + edid.len()].copy_from_slice(&edid);
                out
            }
            CMD_GET_CAPSET_INFO => {
                if req.len() < HDR_LEN + 4 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let idx = read_u32(req, HDR_LEN);
                let count = self.backend.as_ref().map(|b| b.capset_count()).unwrap_or(0);
                if idx >= count {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                self.forward_backend(inner, req, memory, RESP_ERR_INVALID_PARAMETER)
            }
            CMD_RESOURCE_CREATE_2D => {
                if req.len() < HDR_LEN + 16 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let id = read_u32(req, HDR_LEN);
                let format = read_u32(req, HDR_LEN + 4);
                let width = read_u32(req, HDR_LEN + 8);
                let height = read_u32(req, HDR_LEN + 12);
                if id == 0 || inner.resources.contains_key(&id) {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_RESOURCE_ID, HDR_LEN);
                }
                if inner.resources.len() >= MAX_RESOURCES {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_OUT_OF_MEMORY, HDR_LEN);
                }
                if format_channel_order(format).is_none()
                    || width == 0
                    || height == 0
                    || width > MAX_DIM
                    || height > MAX_DIM
                {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                inner.resources.insert(
                    id,
                    Resource2d {
                        format,
                        width,
                        height,
                        stride: width * 4,
                        is_blob: false,
                        blob_offset: 0,
                        backing_total: 0,
                        backing: Vec::new(),
                        starts: Vec::new(),
                        host: None,
                    },
                );
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_RESOURCE_CREATE_BLOB => {
                if req.len() < HDR_LEN + 32 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let id = read_u32(req, HDR_LEN);
                let blob_mem = read_u32(req, HDR_LEN + 4);
                let _blob_flags = read_u32(req, HDR_LEN + 8);
                let nr_entries = read_u32(req, HDR_LEN + 12) as usize;
                let _blob_id = read_u64(req, HDR_LEN + 16);
                let size = read_u64(req, HDR_LEN + 24);
                if blob_mem != BLOB_MEM_GUEST {
                    return self.forward_backend(inner, req, memory, RESP_ERR_INVALID_PARAMETER);
                }
                if id == 0 || inner.resources.contains_key(&id) {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_RESOURCE_ID, HDR_LEN);
                }
                if inner.resources.len() >= MAX_RESOURCES {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_OUT_OF_MEMORY, HDR_LEN);
                }
                if size == 0
                    || nr_entries > MAX_BACKING_ENTRIES
                    || req.len() < HDR_LEN + 32 + nr_entries.saturating_mul(16)
                {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let mem_len = memory.data().len();
                let mut backing = Vec::with_capacity(nr_entries);
                let mut starts = Vec::with_capacity(nr_entries);
                let mut total = 0usize;
                for i in 0..nr_entries {
                    let at = HDR_LEN + 32 + i * 16;
                    let addr_u64 = read_u64(req, at);
                    let len = read_u32(req, at + 8) as usize;
                    let Ok(addr) = usize::try_from(addr_u64) else {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                    };
                    if addr.checked_add(len).is_none_or(|e| e > mem_len) {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                    }
                    backing.push(VirtqBuffer { addr, len });
                    starts.push(total);
                    total = total.saturating_add(len);
                }
                inner.resources.insert(
                    id,
                    Resource2d {
                        format: 1, // B8G8R8A8 default until SET_SCANOUT_BLOB specifies format
                        width: 0,
                        height: 0,
                        stride: 0,
                        is_blob: true,
                        blob_offset: 0,
                        backing_total: total,
                        backing,
                        starts,
                        host: None,
                    },
                );
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_SET_SCANOUT_BLOB => {
                if req.len() < HDR_LEN + 72 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let r = read_rect(req, HDR_LEN);
                let scanout_id = read_u32(req, HDR_LEN + 16);
                let res_id = read_u32(req, HDR_LEN + 20);
                let width = read_u32(req, HDR_LEN + 24);
                let height = read_u32(req, HDR_LEN + 28);
                let format = read_u32(req, HDR_LEN + 32);
                let stride0 = read_u32(req, HDR_LEN + 40);
                let offset0 = read_u32(req, HDR_LEN + 56) as usize;
                if scanout_id != 0 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_SCANOUT_ID, HDR_LEN);
                }
                if res_id == 0 || r.width == 0 || r.height == 0 {
                    inner.release_scanout(&self.display);
                    return make_resp(RESP_OK_NODATA, HDR_LEN);
                }
                if format_channel_order(format).is_none()
                    || width == 0
                    || height == 0
                    || width > MAX_DIM
                    || height > MAX_DIM
                    || r.x.saturating_add(r.width) > width
                    || r.y.saturating_add(r.height) > height
                {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let stride = stride0.max(width * 4);
                if !inner.resources.contains_key(&res_id) {
                    return self.forward_backend(inner, req, memory, RESP_ERR_INVALID_RESOURCE_ID);
                }
                let (size_changed, host_buf, copied) = {
                    let total_host_bytes = &mut inner.total_host_bytes;
                    let row_tmp = &mut inner.row_tmp;
                    let res = inner.resources.get_mut(&res_id).unwrap();
                    let size_changed =
                        res.width != width || res.height != height || res.host.is_none();
                    res.format = format;
                    res.width = width;
                    res.height = height;
                    res.stride = stride;
                    res.blob_offset = offset0;
                    if !ensure_host_buffer(res, total_host_bytes) {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_OUT_OF_MEMORY, HDR_LEN);
                    }
                    let host_buf = res.host.as_ref().unwrap().clone();
                    let full = Rect {
                        x: 0,
                        y: 0,
                        width,
                        height,
                    };
                    let copied = transfer_2d(res, full, offset0, memory, row_tmp);
                    (size_changed, host_buf, copied)
                };
                inner.stats.transfer_bytes += copied as u64;

                let same = inner
                    .scanout
                    .as_ref()
                    .is_some_and(|s| s.resource_id == res_id && s.rect == r && !size_changed);
                inner.scanout = Some(ActiveScanout {
                    resource_id: res_id,
                    rect: r,
                });
                if !same {
                    let dst_stride = width * 4;
                    let start = (r.y as usize) * (dst_stride as usize) + (r.x as usize) * 4;
                    self.display.set_virtio_scanout(Some(ExternalScanout {
                        kind: DisplaySourceKind::VirtioGpu,
                        mode: DisplayMode {
                            width: r.width,
                            height: r.height,
                            stride: dst_stride,
                            format: FOURCC_XRGB8888,
                        },
                        offset: start,
                        pixels: host_buf,
                    }));
                } else {
                    self.display.notify_scanout_flush();
                }
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_RESOURCE_UNREF => {
                if req.len() < HDR_LEN + 8 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let id = read_u32(req, HDR_LEN);
                if inner.scanout.as_ref().is_some_and(|s| s.resource_id == id) {
                    inner.release_scanout(&self.display);
                }
                let Some(removed) = inner.resources.remove(&id) else {
                    return self.forward_backend(inner, req, memory, RESP_ERR_INVALID_RESOURCE_ID);
                };
                if let Some(buf) = removed.host {
                    let len = buf.lock().unwrap().len();
                    inner.total_host_bytes = inner.total_host_bytes.saturating_sub(len);
                }
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_RESOURCE_ATTACH_BACKING => {
                if req.len() < HDR_LEN + 8 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let id = read_u32(req, HDR_LEN);
                let nr_entries = read_u32(req, HDR_LEN + 4) as usize;
                if !inner.resources.contains_key(&id) {
                    return self.forward_backend(inner, req, memory, RESP_ERR_INVALID_RESOURCE_ID);
                }
                if nr_entries > MAX_BACKING_ENTRIES
                    || req.len() < HDR_LEN + 8 + nr_entries.saturating_mul(16)
                {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let mem_len = memory.data().len();
                let mut backing = Vec::with_capacity(nr_entries);
                let mut starts = Vec::with_capacity(nr_entries);
                let mut total = 0usize;
                for i in 0..nr_entries {
                    let at = HDR_LEN + 8 + i * 16;
                    let addr_u64 = read_u64(req, at);
                    let len = read_u32(req, at + 8) as usize;
                    let Ok(addr) = usize::try_from(addr_u64) else {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                    };
                    if addr.checked_add(len).is_none_or(|e| e > mem_len) {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                    }
                    backing.push(VirtqBuffer { addr, len });
                    starts.push(total);
                    total = total.saturating_add(len);
                }
                if let Some(res) = inner.resources.get_mut(&id) {
                    res.backing_total = total;
                    res.backing = backing;
                    res.starts = starts;
                }
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_RESOURCE_DETACH_BACKING => {
                if req.len() < HDR_LEN + 8 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let id = read_u32(req, HDR_LEN);
                let Some(res) = inner.resources.get_mut(&id) else {
                    return self.forward_backend(inner, req, memory, RESP_ERR_INVALID_RESOURCE_ID);
                };
                res.backing_total = 0;
                res.backing.clear();
                res.starts.clear();
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_SET_SCANOUT => {
                if req.len() < HDR_LEN + 24 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let r = read_rect(req, HDR_LEN);
                let scanout_id = read_u32(req, HDR_LEN + 16);
                let res_id = read_u32(req, HDR_LEN + 20);
                if scanout_id != 0 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_SCANOUT_ID, HDR_LEN);
                }
                if res_id == 0 || r.width == 0 || r.height == 0 {
                    inner.release_scanout(&self.display);
                    return if self.backend.is_some() {
                        self.forward_backend(inner, req, memory, RESP_OK_NODATA)
                    } else {
                        make_resp(RESP_OK_NODATA, HDR_LEN)
                    };
                }
                if !inner.resources.contains_key(&res_id) {
                    if let Some((bw, bh)) =
                        self.backend.as_ref().and_then(|b| b.resource_size(res_id))
                    {
                        if r.x.saturating_add(r.width) > bw || r.y.saturating_add(r.height) > bh {
                            inner.stats.errors += 1;
                            return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                        }
                        inner.scanout = Some(ActiveScanout {
                            resource_id: res_id,
                            rect: r,
                        });
                        return self.forward_backend(
                            inner,
                            req,
                            memory,
                            RESP_ERR_INVALID_RESOURCE_ID,
                        );
                    }
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_RESOURCE_ID, HDR_LEN);
                }
                let (res_w, res_h, host_buf) = {
                    let total_host_bytes = &mut inner.total_host_bytes;
                    let row_tmp = &mut inner.row_tmp;
                    let res = inner.resources.get_mut(&res_id).unwrap();
                    if r.x.saturating_add(r.width) > res.width
                        || r.y.saturating_add(r.height) > res.height
                    {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                    }
                    let need_init = res.host.is_none();
                    if !ensure_host_buffer(res, total_host_bytes) {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_OUT_OF_MEMORY, HDR_LEN);
                    }
                    let buf = res.host.as_ref().unwrap().clone();
                    if need_init {
                        let full = Rect {
                            x: 0,
                            y: 0,
                            width: res.width,
                            height: res.height,
                        };
                        let copied = transfer_2d(res, full, 0, memory, row_tmp);
                        inner.stats.transfer_bytes += copied as u64;
                    }
                    (res.width, res.height, buf)
                };
                let same = inner
                    .scanout
                    .as_ref()
                    .is_some_and(|s| s.resource_id == res_id && s.rect == r);
                inner.scanout = Some(ActiveScanout {
                    resource_id: res_id,
                    rect: r,
                });
                if !same {
                    let stride = res_w * 4;
                    let offset = (r.y as usize) * (stride as usize) + (r.x as usize) * 4;
                    let _ = res_h;
                    self.display.set_virtio_scanout(Some(ExternalScanout {
                        kind: DisplaySourceKind::VirtioGpu,
                        mode: DisplayMode {
                            width: r.width,
                            height: r.height,
                            stride,
                            format: FOURCC_XRGB8888,
                        },
                        offset,
                        pixels: host_buf,
                    }));
                }
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_TRANSFER_TO_HOST_2D => {
                if req.len() < HDR_LEN + 32 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let r = read_rect(req, HDR_LEN);
                let offset = read_u64(req, HDR_LEN + 16) as usize;
                let res_id = read_u32(req, HDR_LEN + 24);
                if !inner.resources.contains_key(&res_id) {
                    return self.forward_backend(inner, req, memory, RESP_ERR_INVALID_RESOURCE_ID);
                }
                let copied = {
                    let total_host_bytes = &mut inner.total_host_bytes;
                    let row_tmp = &mut inner.row_tmp;
                    let res = inner.resources.get_mut(&res_id).unwrap();
                    if r.x.saturating_add(r.width) > res.width
                        || r.y.saturating_add(r.height) > res.height
                    {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                    }
                    if !ensure_host_buffer(res, total_host_bytes) {
                        inner.stats.errors += 1;
                        return make_resp(RESP_ERR_OUT_OF_MEMORY, HDR_LEN);
                    }
                    transfer_2d(res, r, offset, memory, row_tmp)
                };
                inner.stats.transfers += 1;
                inner.stats.transfer_bytes += copied as u64;
                // If this resource is currently bound as the visible hardware cursor, refresh its snapshot.
                if inner
                    .cursor
                    .as_ref()
                    .is_some_and(|c| c.visible && c.resource_id == res_id)
                    && let Some(res) = inner.resources.get(&res_id)
                    && let Some(img) = cursor_image_from_host(res)
                {
                    let cur = inner.cursor.as_mut().unwrap();
                    cur.image = img.clone();
                    self.display
                        .set_cursor(Some((cur.x, cur.y, cur.hot_x, cur.hot_y, img)));
                }
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_RESOURCE_FLUSH => {
                if req.len() < HDR_LEN + 24 {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
                }
                let r = read_rect(req, HDR_LEN);
                let res_id = read_u32(req, HDR_LEN + 16);
                if !inner.resources.contains_key(&res_id) {
                    if inner
                        .scanout
                        .as_ref()
                        .is_some_and(|s| s.resource_id == res_id)
                    {
                        inner.stats.flushes += 1;
                        self.display.notify_scanout_flush();
                    }
                    return self.forward_backend(inner, req, memory, RESP_ERR_INVALID_RESOURCE_ID);
                }
                // Guest-backed blob resources skip TRANSFER_TO_HOST_2D: refresh directly from guest pages on flush.
                if let Some(res) = inner.resources.get(&res_id)
                    && res.is_blob
                    && res.host.is_some()
                    && res.width > 0
                    && res.height > 0
                {
                    let flush_rect = if r.width > 0
                        && r.height > 0
                        && r.x.saturating_add(r.width) <= res.width
                        && r.y.saturating_add(r.height) <= res.height
                    {
                        r
                    } else {
                        Rect {
                            x: 0,
                            y: 0,
                            width: res.width,
                            height: res.height,
                        }
                    };
                    let src_stride = (res.stride as usize).max((res.width as usize) * 4);
                    let start_off = res
                        .blob_offset
                        .saturating_add((flush_rect.y as usize) * src_stride)
                        .saturating_add((flush_rect.x as usize) * 4);
                    let copied =
                        transfer_2d(res, flush_rect, start_off, memory, &mut inner.row_tmp);
                    inner.stats.transfer_bytes += copied as u64;
                }
                if inner
                    .scanout
                    .as_ref()
                    .is_some_and(|s| s.resource_id == res_id)
                {
                    inner.stats.flushes += 1;
                    self.display.notify_scanout_flush();
                }
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_UPDATE_CURSOR | CMD_MOVE_CURSOR => self.handle_cursor_command(inner, req, memory),
            _ => self.forward_backend(inner, req, memory, RESP_ERR_UNSPEC),
        }
    }

    fn handle_cursor_command(
        &self,
        inner: &mut GpuInner,
        req: &[u8],
        memory: &SharedMemory,
    ) -> Vec<u8> {
        if req.len() < HDR_LEN + 32 {
            inner.stats.errors += 1;
            return make_resp(RESP_ERR_INVALID_PARAMETER, HDR_LEN);
        }
        let cmd_type = read_u32(req, 0);
        let scanout_id = read_u32(req, HDR_LEN);
        let x = read_u32(req, HDR_LEN + 4) as i32;
        let y = read_u32(req, HDR_LEN + 8) as i32;
        let res_id = read_u32(req, HDR_LEN + 16);
        let hot_x = read_u32(req, HDR_LEN + 20);
        let hot_y = read_u32(req, HDR_LEN + 24);
        if scanout_id != 0 {
            inner.stats.errors += 1;
            return make_resp(RESP_ERR_INVALID_SCANOUT_ID, HDR_LEN);
        }
        match cmd_type {
            CMD_UPDATE_CURSOR => {
                if res_id == 0 {
                    inner.cursor = None;
                    self.display.set_cursor(None);
                    return make_resp(RESP_OK_NODATA, HDR_LEN);
                }
                let Some((img, copied)) = snapshot_cursor_resource(inner, res_id, memory) else {
                    inner.stats.errors += 1;
                    return make_resp(RESP_ERR_INVALID_RESOURCE_ID, HDR_LEN);
                };
                inner.stats.transfer_bytes += copied as u64;
                inner.cursor = Some(ActiveCursor {
                    resource_id: res_id,
                    x,
                    y,
                    hot_x,
                    hot_y,
                    visible: true,
                    image: img.clone(),
                });
                self.display.set_cursor(Some((x, y, hot_x, hot_y, img)));
                make_resp(RESP_OK_NODATA, HDR_LEN)
            }
            CMD_MOVE_CURSOR => {
                if res_id == 0 {
                    if let Some(cur) = inner.cursor.as_mut() {
                        cur.visible = false;
                    }
                    self.display.set_cursor(None);
                    return make_resp(RESP_OK_NODATA, HDR_LEN);
                }
                let matches_cached = inner
                    .cursor
                    .as_ref()
                    .is_some_and(|c| c.resource_id == res_id);
                if matches_cached {
                    let cur = inner.cursor.as_mut().unwrap();
                    cur.x = x;
                    cur.y = y;
                    if cur.visible {
                        self.display.move_cursor(x, y);
                    } else {
                        cur.visible = true;
                        self.display.set_cursor(Some((
                            x,
                            y,
                            cur.hot_x,
                            cur.hot_y,
                            cur.image.clone(),
                        )));
                    }
                    return make_resp(RESP_OK_NODATA, HDR_LEN);
                }
                if let Some((img, copied)) = snapshot_cursor_resource(inner, res_id, memory) {
                    inner.stats.transfer_bytes += copied as u64;
                    let (hx, hy) = inner.cursor.as_ref().map_or((0, 0), |c| (c.hot_x, c.hot_y));
                    inner.cursor = Some(ActiveCursor {
                        resource_id: res_id,
                        x,
                        y,
                        hot_x: hx,
                        hot_y: hy,
                        visible: true,
                        image: img.clone(),
                    });
                    self.display.set_cursor(Some((x, y, hx, hy, img)));
                    return make_resp(RESP_OK_NODATA, HDR_LEN);
                }
                // Allow MOVE_CURSOR after the guest unreffed the cursor resource (matches QEMU).
                if let Some(cur) = inner.cursor.as_mut() {
                    cur.x = x;
                    cur.y = y;
                    if cur.visible {
                        self.display.move_cursor(x, y);
                    } else {
                        cur.visible = true;
                        self.display.set_cursor(Some((
                            x,
                            y,
                            cur.hot_x,
                            cur.hot_y,
                            cur.image.clone(),
                        )));
                    }
                    return make_resp(RESP_OK_NODATA, HDR_LEN);
                }
                inner.stats.errors += 1;
                make_resp(RESP_ERR_INVALID_RESOURCE_ID, HDR_LEN)
            }
            _ => {
                inner.stats.errors += 1;
                make_resp(RESP_ERR_UNSPEC, HDR_LEN)
            }
        }
    }

    fn forward_backend(
        &self,
        inner: &mut GpuInner,
        req: &[u8],
        memory: &SharedMemory,
        fallback_code: u32,
    ) -> Vec<u8> {
        let Some(backend) = &self.backend else {
            if fallback_code >= RESP_ERR_UNSPEC {
                inner.stats.errors += 1;
            }
            return make_resp(fallback_code, HDR_LEN);
        };
        inner.stats.backend_cmds += 1;
        match backend.command(req, memory) {
            Some(resp) => resp,
            None => {
                inner.stats.errors += 1;
                make_resp(RESP_ERR_UNSPEC, HDR_LEN)
            }
        }
    }
}

impl VirtioDeviceModel for VirtioGpu {
    fn device_id(&self) -> u32 {
        VIRTIO_ID_GPU
    }

    fn features(&self) -> u64 {
        VIRTIO_GPU_F_EDID
            | VIRTIO_GPU_F_RESOURCE_BLOB
            | self.backend.as_ref().map(|b| b.features()).unwrap_or(0)
    }

    fn queue_sizes(&self) -> &'static [u16] {
        &[256, 16]
    }

    fn config(&self) -> Vec<u8> {
        let events_read = self.inner.lock().unwrap().events_read;
        let num_capsets = self.backend.as_ref().map(|b| b.capset_count()).unwrap_or(0);
        let mut cfg = vec![0u8; 16];
        write_u32(&mut cfg, 0, events_read);
        write_u32(&mut cfg, 4, 0); // events_clear
        write_u32(&mut cfg, 8, 1); // num_scanouts
        write_u32(&mut cfg, 12, num_capsets);
        cfg
    }

    fn config_write(&self, offset: usize, data: &[u8]) {
        if offset != 4 || data.len() < 4 || read_u32(data, 0) & EVENT_DISPLAY == 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        inner.events_read &= !EVENT_DISPLAY;
        match inner.connector {
            Connector::UnplugRequested => {
                // The driver cleared an earlier event before it read the disconnect.
                inner.events_read |= EVENT_DISPLAY;
            }
            Connector::UnplugReported if inner.scanout.is_none() => inner.reconnect(),
            Connector::UnplugReported => {
                let id = inner.replug_id;
                inner.connector = Connector::WaitingForRelease(id);
                drop(inner);
                // A raw KMS client may keep its scanout even after hot-unplug.
                let weak = self.weak.clone();
                if std::thread::Builder::new()
                    .name("unkernel-gpu-replug".into())
                    .spawn(move || {
                        std::thread::sleep(Duration::from_secs(1));
                        if let Some(gpu) = weak.upgrade() {
                            gpu.reconnect_if_still_waiting(id);
                        }
                    })
                    .is_err()
                {
                    self.reconnect_if_still_waiting(id);
                }
                return;
            }
            _ => return,
        }
        drop(inner);
        self.notify_config();
    }

    fn reset(&self) {
        {
            let mut inner = self.inner.lock().unwrap();
            inner.resources.clear();
            inner.total_host_bytes = 0;
            inner.scanout = None;
            inner.cursor = None;
            inner.events_read = 0;
            inner.connector = Connector::Connected;
            inner.told_size = None;
        }
        self.display.set_virtio_scanout(None);
        self.display.set_cursor(None);
        if let Some(backend) = &self.backend {
            backend.reset();
        }
    }

    fn notify(&self, q: &Arc<Virtqueue>) -> Result<(), String> {
        if q.index == 1 {
            // Cursor queue (`UPDATE_CURSOR` / `MOVE_CURSOR`).
            while let Some(chain) = q.pop()? {
                let resp = {
                    let mut inner = self.inner.lock().unwrap();
                    inner.stats.cursor_cmds += 1;
                    let mut req = std::mem::take(&mut inner.cursor_req_buf);
                    q.read_into(&chain, &mut req);
                    let mut out = self.handle_cursor_command(&mut inner, &req, q.memory());
                    mirror_fence_header(&req, &mut out);
                    inner.cursor_req_buf = req;
                    out
                };
                let written = if chain.writable_len > 0 {
                    q.write(&chain, &resp)
                } else {
                    0
                };
                q.push(&chain, written);
            }
            return Ok(());
        }

        while let Some(chain) = q.pop()? {
            let (mut resp, reconnect) = {
                let mut inner = self.inner.lock().unwrap();
                inner.stats.commands += 1;
                let mut req = std::mem::take(&mut inner.req_buf);
                q.read_into(&chain, &mut req);
                let waiting = matches!(inner.connector, Connector::WaitingForRelease(_));
                let mut out = self.handle_command(&mut inner, &req, q.memory());
                mirror_fence_header(&req, &mut out);
                inner.req_buf = req;
                let reconnect = waiting && inner.connector == Connector::Connected;
                (out, reconnect)
            };
            let written = q.write(&chain, &resp);
            resp.clear();
            q.push(&chain, written);
            if reconnect {
                self.notify_config();
            }
        }
        Ok(())
    }
}

fn mirror_fence_header(req: &[u8], out: &mut [u8]) {
    if out.len() >= HDR_LEN && req.len() >= HDR_LEN {
        let flags = read_u32(req, 4);
        if (flags & FLAG_FENCE) != 0 {
            let out_flags = read_u32(out, 4) | (flags & (FLAG_FENCE | FLAG_INFO_RING_IDX));
            write_u32(out, 4, out_flags);
            out[8..16].copy_from_slice(&req[8..16]); // fence_id
            out[16..20].copy_from_slice(&req[16..20]); // ctx_id
            out[20] = req[20]; // ring_idx
        }
    }
}

fn ensure_host_buffer(res: &mut Resource2d, total_host_bytes: &mut usize) -> bool {
    let Some(needed) = (res.width as usize)
        .checked_mul(res.height as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return false;
    };
    if needed == 0 {
        return false;
    }
    let old_len = res.host.as_ref().map_or(0, |h| h.lock().unwrap().len());
    if old_len == needed {
        return true;
    }
    let Some(next_total) = total_host_bytes.saturating_sub(old_len).checked_add(needed) else {
        return false;
    };
    if next_total > MAX_TOTAL_HOST_BYTES {
        return false;
    }
    *total_host_bytes = next_total;
    res.host = Some(Arc::new(Mutex::new(vec![0u8; needed])));
    true
}

fn cursor_image_from_host(res: &Resource2d) -> Option<Arc<CursorImage>> {
    if res.width == 0
        || res.height == 0
        || res.width > MAX_CURSOR_DIM
        || res.height > MAX_CURSOR_DIM
    {
        return None;
    }
    let expected = (res.width as usize)
        .checked_mul(res.height as usize)?
        .checked_mul(4)?;
    let host_arc = res.host.as_ref()?;
    let mut pixels = host_arc.lock().unwrap().clone();
    if pixels.len() < expected {
        return None;
    }
    pixels.truncate(expected);
    let has_alpha = format_channel_order(res.format).is_some_and(|(_, a)| a.is_some());
    if !has_alpha {
        for px in pixels.as_chunks_mut::<4>().0 {
            px[3] = 0xff;
        }
    }
    Some(Arc::new(CursorImage {
        width: res.width,
        height: res.height,
        pixels,
    }))
}

fn snapshot_cursor_resource(
    inner: &mut GpuInner,
    res_id: u32,
    memory: &SharedMemory,
) -> Option<(Arc<CursorImage>, usize)> {
    let total_host_bytes = &mut inner.total_host_bytes;
    let row_tmp = &mut inner.row_tmp;
    let res = inner.resources.get_mut(&res_id)?;
    if res.is_blob && (res.width == 0 || res.height == 0) && res.backing_total >= 64 * 64 * 4 {
        res.width = 64;
        res.height = 64;
        res.stride = 64 * 4;
    }
    if res.width == 0
        || res.height == 0
        || res.width > MAX_CURSOR_DIM
        || res.height > MAX_CURSOR_DIM
    {
        return None;
    }
    let mut copied = 0usize;
    if res.host.is_none() || res.is_blob {
        if !ensure_host_buffer(res, total_host_bytes) {
            return None;
        }
        let full = Rect {
            x: 0,
            y: 0,
            width: res.width,
            height: res.height,
        };
        copied = transfer_2d(res, full, res.blob_offset, memory, row_tmp);
    }
    let img = cursor_image_from_host(res)?;
    Some((img, copied))
}

/// Byte offsets `((B, G, R), optional A)` inside a 4-byte pixel for supported `virtio_gpu_formats`.
fn format_channel_order(format: u32) -> Option<([usize; 3], Option<usize>)> {
    match format {
        1 => Some(([0, 1, 2], Some(3))),   // B8G8R8A8_UNORM (DRM ARGB8888)
        2 => Some(([0, 1, 2], None)),      // B8G8R8X8_UNORM (DRM XRGB8888)
        3 => Some(([3, 2, 1], Some(0))),   // A8R8G8B8_UNORM
        4 => Some(([3, 2, 1], None)),      // X8R8G8B8_UNORM
        67 => Some(([2, 1, 0], Some(3))),  // R8G8B8A8_UNORM (DRM ABGR8888)
        134 => Some(([2, 1, 0], None)),    // R8G8B8X8_UNORM
        68 => Some(([1, 2, 3], None)),     // X8B8G8R8_UNORM
        121 => Some(([1, 2, 3], Some(0))), // A8B8G8R8_UNORM
        _ => None,
    }
}

fn transfer_2d(
    res: &Resource2d,
    r: Rect,
    offset: usize,
    memory: &SharedMemory,
    row_tmp: &mut Vec<u8>,
) -> usize {
    let Some(host_arc) = &res.host else {
        return 0;
    };
    if res.backing.is_empty() {
        return 0;
    }
    let Some((order, alpha)) = format_channel_order(res.format) else {
        return 0;
    };
    let dst_stride = (res.width as usize) * 4;
    let src_stride = (res.stride as usize).max(dst_stride);
    let row_bytes = (r.width as usize) * 4;
    let direct = order == [0, 1, 2];
    if !direct {
        row_tmp.resize(row_bytes, 0);
    }

    let data = memory.data();
    let mut host = host_arc.lock().unwrap();
    for h in 0..r.height as usize {
        let src_off = offset.saturating_add(h * src_stride);
        let dst_off = ((r.y as usize) + h) * dst_stride + (r.x as usize) * 4;
        if dst_off + row_bytes > host.len() {
            break;
        }
        if direct {
            gather_backing(res, data, src_off, &mut host[dst_off..dst_off + row_bytes]);
        } else {
            gather_backing(res, data, src_off, &mut row_tmp[..row_bytes]);
            let dst_slice = &mut host[dst_off..dst_off + row_bytes];
            let (src_pixels, _) = row_tmp[..row_bytes].as_chunks::<4>();
            for (src_px, dst_px) in src_pixels.iter().zip(dst_slice.as_chunks_mut::<4>().0) {
                dst_px[0] = src_px[order[0]];
                dst_px[1] = src_px[order[1]];
                dst_px[2] = src_px[order[2]];
                dst_px[3] = alpha.map_or(0xff, |a| src_px[a]);
            }
        }
    }
    row_bytes * (r.height as usize)
}

fn gather_backing(
    res: &Resource2d,
    mem: &[std::cell::UnsafeCell<u8>],
    mut off: usize,
    dst: &mut [u8],
) {
    if res.starts.is_empty() || dst.is_empty() {
        return;
    }
    let idx = res.starts.partition_point(|&s| s <= off).saturating_sub(1);
    let mut at = 0usize;
    let mut rem = dst.len();
    for i in idx..res.backing.len() {
        if rem == 0 {
            break;
        }
        let b = res.backing[i];
        let start = res.starts[i];
        if off < start {
            break;
        }
        let skip = off - start;
        if skip >= b.len {
            continue;
        }
        let k = rem.min(b.len - skip);
        shared_mem_read(mem, b.addr + skip, &mut dst[at..at + k]);
        at += k;
        off += k;
        rem -= k;
    }
}

fn make_resp(code: u32, len: usize) -> Vec<u8> {
    let mut b = vec![0u8; len];
    write_u32(&mut b, 0, code);
    b
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_rect(buf: &[u8], off: usize) -> Rect {
    Rect {
        x: read_u32(buf, off),
        y: read_u32(buf, off + 4),
        width: read_u32(buf, off + 8),
        height: read_u32(buf, off + 12),
    }
}

fn cvt_vblank(h: u32) -> u32 {
    let f = (460e-6 * 60.0 * (h as f64 + 3.0)) / (1.0 - 460e-6 * 60.0);
    (f.ceil() as u32).max(15)
}

fn edid_clock_10khz(w: u32, h: u32) -> u32 {
    let px = (w as f64 + 160.0) * (h as f64 + cvt_vblank(h) as f64) * 60.0;
    (px / 10_000.0).round() as u32
}

/// Fit a display size to valid EDID 1.4 CVT-RB bounds (`64..=4095` per side, clock <= `655.35 MHz`).
pub fn fit_gpu_size(s: DisplaySize) -> DisplaySize {
    let mut w = if s.width == 0 { 640 } else { s.width };
    let mut h = if s.height == 0 { 480 } else { s.height };
    if w > 4095 || h > 4095 {
        let k = (4095.0 / w as f64).min(4095.0 / h as f64);
        w = ((w as f64 * k).round() as u32).min(4095);
        h = ((h as f64 * k).round() as u32).min(4095);
    }
    w = w.max(64);
    h = h.max(64);
    while edid_clock_10khz(w, h) > 0xffff {
        w = ((w as f64 * 0.99).floor() as u32).max(64);
        h = ((h as f64 * 0.99).floor() as u32).max(64);
    }
    DisplaySize {
        width: w,
        height: h,
        dpi: s.dpi,
    }
}

/// Generate a valid 128-byte EDID 1.4 base block for one 60 Hz CVT-RB preferred mode.
pub fn make_edid(s: DisplaySize) -> [u8; 128] {
    let mut e = [0u8; 128];
    e[0..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
    // Manufacturer "UNK", product 1, week 1 of 2026.
    let mfg: u16 = (21 << 10) | (14 << 5) | 11;
    e[8] = (mfg >> 8) as u8;
    e[9] = (mfg & 0xff) as u8;
    e[10] = 1;
    e[16] = 1;
    e[17] = (2026 - 1990) as u8;
    e[18] = 1;
    e[19] = 4;
    e[20] = 0xa5; // digital, 8-bit color, DisplayPort
    let w = s.width.min(4095);
    let h = s.height.min(4095);
    let mm_w = s
        .dpi
        .filter(|&d| d > 0)
        .map(|d| ((w as f64 * 25.4) / d as f64).round() as u32)
        .unwrap_or(0);
    let mm_h = s
        .dpi
        .filter(|&d| d > 0)
        .map(|d| ((h as f64 * 25.4) / d as f64).round() as u32)
        .unwrap_or(0);
    e[21] = ((mm_w as f64 / 10.0).round() as u32).min(255) as u8;
    e[22] = ((mm_h as f64 / 10.0).round() as u32).min(255) as u8;
    e[23] = 120; // gamma 2.2
    e[24] = 0x06; // RGB 4:4:4, sRGB default, preferred timing first
    e[25..35].copy_from_slice(&[0xee, 0x91, 0xa3, 0x54, 0x4c, 0x99, 0x26, 0x0f, 0x50, 0x54]);
    e[38..54].fill(1); // no standard timings

    // Detailed timing descriptor (CVT-RB)
    let hb: u32 = 160;
    let hfp: u32 = 48;
    let hs: u32 = 32;
    let vfp: u32 = 3;
    let vs: u32 = 6;
    let vb = cvt_vblank(h);
    let clock = edid_clock_10khz(w, h).min(0xffff);
    let d = 54;
    e[d] = (clock & 0xff) as u8;
    e[d + 1] = (clock >> 8) as u8;
    e[d + 2] = (w & 0xff) as u8;
    e[d + 3] = (hb & 0xff) as u8;
    e[d + 4] = (((w >> 8) << 4) | (hb >> 8)) as u8;
    e[d + 5] = (h & 0xff) as u8;
    e[d + 6] = (vb & 0xff) as u8;
    e[d + 7] = (((h >> 8) << 4) | (vb >> 8)) as u8;
    e[d + 8] = hfp as u8;
    e[d + 9] = hs as u8;
    e[d + 10] = ((vfp << 4) | vs) as u8;
    e[d + 11] = 0;
    let dw = mm_w.min(4095);
    let dh = mm_h.min(4095);
    e[d + 12] = (dw & 0xff) as u8;
    e[d + 13] = (dh & 0xff) as u8;
    e[d + 14] = (((dw >> 8) << 4) | (dh >> 8)) as u8;
    e[d + 17] = 0x1a;

    // Monitor name descriptor
    e[72..77].copy_from_slice(&[0, 0, 0, 0xfc, 0]);
    e[77..90].copy_from_slice(b"unkernel\n    ");
    // Two dummy descriptors
    e[90..95].copy_from_slice(&[0, 0, 0, 0x10, 0]);
    e[108..113].copy_from_slice(&[0, 0, 0, 0x10, 0]);

    let sum: u32 = e[..127].iter().map(|&b| b as u32).sum();
    e[127] = (256 - (sum & 0xff)) as u8;
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::{Config, Engine, MemoryType};

    #[test]
    fn active_scanout_resize_reconnects_with_the_latest_preferred_mode() {
        let mut cfg = Config::new();
        cfg.wasm_threads(true).shared_memory(true);
        let memory =
            SharedMemory::new(&Engine::new(&cfg).unwrap(), MemoryType::shared(1, 1)).unwrap();
        let initial = DisplaySize {
            width: 800,
            height: 600,
            dpi: Some(96),
        };
        let latest = DisplaySize {
            width: 1280,
            height: 720,
            ..initial
        };
        // The KMS client may release the old buffer on either side of the driver's event ack.
        for release_first in [false, true] {
            let display = DisplayHost::new(true, initial);
            let gpu = VirtioGpu::new(display.clone(), None);
            let command = |opcode, body: &[u32]| {
                let mut req = make_resp(opcode, HDR_LEN);
                for word in body {
                    req.extend_from_slice(&word.to_le_bytes());
                }
                gpu.handle_command(&mut gpu.inner.lock().unwrap(), &req, &memory)
            };
            let mode = || {
                let info = command(CMD_GET_DISPLAY_INFO, &[]);
                assert_eq!(read_u32(&info, 0), RESP_OK_DISPLAY_INFO);
                (
                    read_u32(&info, HDR_LEN + 8),
                    read_u32(&info, HDR_LEN + 12),
                    read_u32(&info, HDR_LEN + 16),
                )
            };
            let clear_event = || gpu.config_write(4, &EVENT_DISPLAY.to_le_bytes());
            let release = || {
                assert_eq!(
                    read_u32(&command(CMD_SET_SCANOUT, &[0; 6]), 0),
                    RESP_OK_NODATA
                );
            };

            assert_eq!(mode(), (800, 600, 1));
            assert_eq!(
                read_u32(&command(CMD_RESOURCE_CREATE_2D, &[1, 2, 800, 600]), 0),
                RESP_OK_NODATA
            );
            assert_eq!(
                read_u32(&command(CMD_SET_SCANOUT, &[0, 0, 800, 600, 0, 1]), 0),
                RESP_OK_NODATA
            );
            display.set_wanted_size(DisplaySize::default());
            assert!(gpu.display_changed(false));
            clear_event(); // An early ack must not lose the disconnect.
            assert_eq!(read_u32(&gpu.config(), 0), EVENT_DISPLAY);
            assert_eq!(mode(), (0, 0, 0));
            assert_eq!(read_u32(&command(CMD_GET_EDID, &[0, 0]), HDR_LEN), 0);

            display.set_wanted_size(latest);
            assert!(!gpu.display_changed(false));
            if release_first {
                release();
                assert_eq!(mode(), (0, 0, 0));
                clear_event();
            } else {
                clear_event();
                assert_eq!(read_u32(&gpu.config(), 0), 0);
                release();
            }
            assert_eq!(read_u32(&gpu.config(), 0), EVENT_DISPLAY);
            assert_eq!(mode(), (1280, 720, 1));
            let edid = command(CMD_GET_EDID, &[0, 0]);
            assert_eq!(&edid[HDR_LEN + 8..HDR_LEN + 8 + 128], &make_edid(latest));
            clear_event();
            assert_eq!(read_u32(&gpu.config(), 0), 0);
            assert!(!gpu.display_changed(false));
        }
    }

    #[test]
    fn edid_checksum_and_dimensions_are_valid() {
        let size = fit_gpu_size(DisplaySize {
            width: 1280,
            height: 720,
            dpi: Some(96),
        });
        let edid = make_edid(size);
        let sum: u32 = edid.iter().map(|&b| b as u32).sum();
        assert_eq!(sum & 0xff, 0, "EDID checksum must sum to 0 mod 256");
        let w = (edid[56] as u32) | (((edid[58] >> 4) as u32) << 8);
        let h = (edid[59] as u32) | (((edid[61] >> 4) as u32) << 8);
        assert_eq!((w, h), (1280, 720));
    }

    #[test]
    fn hardware_cursor_update_move_hide_and_alpha_transfer_work() {
        let mut cfg = Config::new();
        cfg.wasm_threads(true).shared_memory(true);
        let memory =
            SharedMemory::new(&Engine::new(&cfg).unwrap(), MemoryType::shared(1, 1)).unwrap();

        let display = DisplayHost::new(true, DisplaySize::default());
        let gpu = VirtioGpu::new(display.clone(), None);

        let send_ctrl = |opcode: u32, body: &[u32]| {
            let mut req = make_resp(opcode, HDR_LEN);
            for word in body {
                req.extend_from_slice(&word.to_le_bytes());
            }
            gpu.handle_command(&mut gpu.inner.lock().unwrap(), &req, &memory)
        };
        let send_cursor =
            |opcode: u32, scanout: u32, x: i32, y: i32, res_id: u32, hx: u32, hy: u32| {
                let mut req = make_resp(opcode, HDR_LEN);
                for word in [scanout, x as u32, y as u32, 0, res_id, hx, hy, 0] {
                    req.extend_from_slice(&word.to_le_bytes());
                }
                gpu.handle_cursor_command(&mut gpu.inner.lock().unwrap(), &req, &memory)
            };

        // Write a 2x2 B8G8R8A8_UNORM (format=1) cursor at guest address 4096 with real alpha.
        let cursor_bgra: [u8; 16] = [
            0x00, 0x00, 0x00, 0x00, // transparent
            0x10, 0x20, 0x30, 0x80, // semi-transparent
            0x40, 0x50, 0x60, 0xff, // opaque
            0xff, 0xff, 0xff, 0xff, // opaque white
        ];
        crate::host::shared_mem_write(memory.data(), 4096, &cursor_bgra);

        // Create resource 7, attach backing, and transfer WITHOUT ever calling SET_SCANOUT.
        assert_eq!(
            read_u32(&send_ctrl(CMD_RESOURCE_CREATE_2D, &[7, 1, 2, 2]), 0),
            RESP_OK_NODATA
        );
        assert_eq!(
            read_u32(
                &send_ctrl(CMD_RESOURCE_ATTACH_BACKING, &[7, 1, 4096, 0, 16, 0]),
                0
            ),
            RESP_OK_NODATA
        );
        assert_eq!(
            read_u32(
                &send_ctrl(CMD_TRANSFER_TO_HOST_2D, &[0, 0, 2, 2, 0, 0, 7, 0]),
                0
            ),
            RESP_OK_NODATA
        );

        // UPDATE_CURSOR at signed negative X (-4, 12) with hotspot (4, 2).
        assert_eq!(
            read_u32(&send_cursor(CMD_UPDATE_CURSOR, 0, -4, 12, 7, 4, 2), 0),
            RESP_OK_NODATA
        );
        let cur = display.cursor().expect("cursor should be visible");
        assert_eq!((cur.x, cur.y, cur.hot_x, cur.hot_y), (-4, 12, 4, 2));
        assert_eq!((cur.image.width, cur.image.height), (2, 2));
        assert_eq!(cur.image.pixels, cursor_bgra);
        let img_gen_1 = cur.image_generation;
        let pos_gen_1 = cur.position_generation;

        // MOVE_CURSOR updates position without re-snapshotting image (image_generation unchanged).
        assert_eq!(
            read_u32(&send_cursor(CMD_MOVE_CURSOR, 0, 100, 200, 7, 0, 0), 0),
            RESP_OK_NODATA
        );
        let cur2 = display.cursor().expect("cursor still visible");
        assert_eq!((cur2.x, cur2.y), (100, 200));
        assert_eq!(cur2.image_generation, img_gen_1);
        assert!(cur2.position_generation > pos_gen_1);

        // Updating the active cursor resource in-place refreshes its snapshot automatically.
        let updated_px = [0xaa, 0xbb, 0xcc, 0xdd];
        crate::host::shared_mem_write(memory.data(), 4096, &updated_px);
        assert_eq!(
            read_u32(
                &send_ctrl(CMD_TRANSFER_TO_HOST_2D, &[0, 0, 1, 1, 0, 0, 7, 0]),
                0
            ),
            RESP_OK_NODATA
        );
        let cur3 = display.cursor().unwrap();
        assert_eq!(&cur3.image.pixels[0..4], &updated_px);
        assert!(cur3.image_generation > img_gen_1);

        // R8G8B8A8_UNORM (format=67) cursor must swizzle RGB->BGR while preserving real alpha.
        let rgba_cursor: [u8; 4] = [0xee, 0x22, 0x11, 0x77];
        crate::host::shared_mem_write(memory.data(), 8192, &rgba_cursor);
        assert_eq!(
            read_u32(&send_ctrl(CMD_RESOURCE_CREATE_2D, &[8, 67, 1, 1]), 0),
            RESP_OK_NODATA
        );
        assert_eq!(
            read_u32(
                &send_ctrl(CMD_RESOURCE_ATTACH_BACKING, &[8, 1, 8192, 0, 4, 0]),
                0
            ),
            RESP_OK_NODATA
        );
        assert_eq!(
            read_u32(
                &send_ctrl(CMD_TRANSFER_TO_HOST_2D, &[0, 0, 1, 1, 0, 0, 8, 0]),
                0
            ),
            RESP_OK_NODATA
        );
        assert_eq!(
            read_u32(&send_cursor(CMD_UPDATE_CURSOR, 0, 5, 6, 8, 0, 0), 0),
            RESP_OK_NODATA
        );
        let cur_rgba = display.cursor().unwrap();
        assert_eq!(cur_rgba.image.pixels, vec![0x11, 0x22, 0xee, 0x77]);

        // Unreffing the cursor resource keeps cached cursor movable (matches QEMU), and res_id=0 hides it.
        assert_eq!(
            read_u32(&send_ctrl(CMD_RESOURCE_UNREF, &[8, 0]), 0),
            RESP_OK_NODATA
        );
        assert_eq!(
            read_u32(&send_cursor(CMD_MOVE_CURSOR, 0, 15, 25, 8, 0, 0), 0),
            RESP_OK_NODATA
        );
        assert_eq!(display.cursor().map(|c| (c.x, c.y)), Some((15, 25)));
        assert_eq!(
            read_u32(&send_cursor(CMD_MOVE_CURSOR, 0, 15, 25, 0, 0, 0), 0),
            RESP_OK_NODATA
        );
        assert!(display.cursor().is_none());
        assert_eq!(
            read_u32(&send_cursor(CMD_MOVE_CURSOR, 0, 30, 40, 8, 0, 0), 0),
            RESP_OK_NODATA
        );
        assert_eq!(display.cursor().map(|c| (c.x, c.y)), Some((30, 40)));

        // UPDATE_CURSOR with res_id=0 and reset() both clear active cursor and host memory tracking.
        assert_eq!(
            read_u32(&send_cursor(CMD_UPDATE_CURSOR, 0, 0, 0, 0, 0, 0), 0),
            RESP_OK_NODATA
        );
        assert!(display.cursor().is_none());
        gpu.reset();
        assert_eq!(gpu.inner.lock().unwrap().total_host_bytes, 0);
    }
}
