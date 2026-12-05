//! Host-side display surface unifying `kwfb` (`/dev/fb0`), `virtio-gpu` KMS scanouts
//! (`/dev/dri/card0`), and external `kwvk` Vulkan presents.
//!
//! When `DisplayHost` is enabled, the guest kernel registers `/dev/fb0` (`kwfb`) at boot.
//! No guest framebuffer memory is allocated until a program opens `/dev/fb0`, at which point
//! the kernel queries `wasm_driver_fb_mode()` and calls `wasm_driver_fb_attach()` with the
//! direct-mapped linear address inside Wasm `SharedMemory`.
//!
//! While a `virtio-gpu` scanout or external Vulkan present is active, it takes priority over
//! `kwfb` without unregistering `/dev/fb0`.

use crate::host::shared_mem_read;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use wasmtime::SharedMemory;

/// DRM fourcc for little-endian 32-bit `XRGB8888` (`"XR24"`: memory order B, G, R, X).
pub const FOURCC_XRGB8888: u32 = 0x3432_5258;
/// DRM fourcc for little-endian 32-bit `ABGR8888` / `RGBA8888` (`"AB24"`: memory order R, G, B, A).
pub const FOURCC_ABGR8888: u32 = 0x3432_4241;

const ENODEV: i64 = 19;
const MAX_FB_DIM: u32 = 4096;
const MAX_FB_BYTES: usize = 64 << 20;

/// Desired display geometry and optional physical DPI reported to the guest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplaySize {
    pub width: u32,
    pub height: u32,
    /// Optional host pixels-per-inch so `/dev/fb0` and EDID report accurate physical mm.
    pub dpi: Option<u32>,
}

impl Default for DisplaySize {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 768,
            dpi: Some(96),
        }
    }
}

/// Active guest framebuffer or scanout geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayMode {
    pub width: u32,
    pub height: u32,
    /// Bytes per row (>= `width * 4`).
    pub stride: u32,
    /// DRM fourcc (typically [`FOURCC_XRGB8888`]).
    pub format: u32,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct FramebufferAttachment {
    addr: usize,
    mode: DisplayMode,
}

impl FramebufferAttachment {
    fn fits(self, memory_bytes: usize) -> bool {
        let mode = self.mode;
        (1..=MAX_FB_DIM).contains(&mode.width)
            && (1..=MAX_FB_DIM).contains(&mode.height)
            && mode.format == FOURCC_XRGB8888
            && mode.stride >= mode.width * 4
            && self.addr != 0
            && self.addr.is_multiple_of(4)
            && (mode.stride as usize)
                .checked_mul(mode.height as usize)
                .is_some_and(|len| {
                    len <= MAX_FB_BYTES
                        && self
                            .addr
                            .checked_add(len)
                            .is_some_and(|end| end <= memory_bytes)
                })
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) struct FramebufferSnapshot {
    pub(crate) wanted: DisplaySize,
    offered: Option<DisplaySize>,
    attachment: Option<FramebufferAttachment>,
    probed: bool,
}

impl FramebufferSnapshot {
    pub(crate) fn validate(&self, memory_bytes: usize) -> wasmtime::Result<()> {
        if self.attachment.is_some_and(|fb| !fb.fits(memory_bytes)) {
            wasmtime::bail!("invalid RAM snapshot framebuffer mapping");
        }
        Ok(())
    }
}

/// Which guest video source currently owns the display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisplaySourceKind {
    /// Linux fbdev `/dev/fb0` (`kwfb`) read directly from Wasm `SharedMemory`.
    Framebuffer,
    /// Linux DRM/KMS `/dev/dri/card0` (`virtio-gpu`) scanout 0.
    VirtioGpu,
    /// Native Vulkan (`kwvk`) swapchain present.
    VulkanPresent,
}

/// Snapshot metadata for a captured frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameMeta {
    pub width: u32,
    pub height: u32,
    /// Tightly packed row stride (`width * 4`) in the copied pixel buffer.
    pub stride: u32,
    /// DRM fourcc of the bytes in the buffer (`FOURCC_XRGB8888` or `FOURCC_ABGR8888`).
    pub format: u32,
    pub source: DisplaySourceKind,
    /// Monotonic counter incremented on attaches, flushes, and external presents.
    pub generation: u64,
}

/// Owned copy of a captured guest frame.
#[derive(Debug, Clone)]
pub struct DisplayFrame {
    pub meta: FrameMeta,
    /// Tightly packed 32-bpp pixels (`height * width * 4` bytes) in `meta.format`.
    pub pixels: Vec<u8>,
}

impl DisplayFrame {
    /// Convert pixels into tightly packed `RGBA8` (alpha forced to `0xFF` for `XRGB8888`).
    pub fn to_rgba(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.pixels.len()];
        match self.meta.format {
            FOURCC_ABGR8888 => {
                out.copy_from_slice(&self.pixels);
            }
            _ => {
                // XRGB8888 little-endian memory order: [B, G, R, X] -> [R, G, B, 255]
                let (pixels, _) = self.pixels.as_chunks::<4>();
                for (&[b, g, r, _], dst) in pixels.iter().zip(out.as_chunks_mut::<4>().0) {
                    *dst = [r, g, b, 0xff];
                }
            }
        }
        out
    }

    /// Encode this frame as a binary PPM (`P6`) image for debugging or headless tests.
    pub fn to_ppm(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.meta.width, self.meta.height);
        let npx = (self.meta.width as usize) * (self.meta.height as usize);
        let mut out = Vec::with_capacity(header.len() + npx * 3);
        out.extend_from_slice(header.as_bytes());
        match self.meta.format {
            FOURCC_ABGR8888 => {
                for &[r, g, b, _] in self.pixels.as_chunks::<4>().0 {
                    out.extend_from_slice(&[r, g, b]);
                }
            }
            _ => {
                for &[b, g, r, _] in self.pixels.as_chunks::<4>().0 {
                    out.extend_from_slice(&[r, g, b]);
                }
            }
        }
        out
    }
}

/// Runtime display counters for diagnostics and HUD telemetry.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct DisplayStats {
    pub probed: bool,
    pub attaches: u64,
    pub detaches: u64,
    pub scanout_flushes: u64,
    pub vulkan_presents: u64,
}

/// Backing buffer shared between `VirtioGpu` (or `kwvk`) and `DisplayHost`.
#[derive(Debug, Clone)]
pub(crate) struct ExternalScanout {
    pub kind: DisplaySourceKind,
    pub mode: DisplayMode,
    /// Offset into `pixels` where row 0 begins (supports sub-rect scanouts).
    pub offset: usize,
    /// Tightly or loosely strided 32-bpp pixel buffer.
    pub pixels: Arc<Mutex<Vec<u8>>>,
}

struct DisplayInner {
    wanted: DisplaySize,
    offered: Option<DisplaySize>,
    framebuffer: Option<FramebufferAttachment>,
    scanout: Option<ExternalScanout>,
    vulkan_frame: Option<ExternalScanout>,
    stats: DisplayStats,
}

/// Host state backing `wasm_driver_fb_*` and receiving scanouts from `virtio-gpu` / `kwvk`.
pub struct DisplayHost {
    enabled: bool,
    inner: Mutex<DisplayInner>,
    generation: AtomicU64,
}

impl DisplayHost {
    pub fn new(enabled: bool, size: DisplaySize) -> Arc<Self> {
        Arc::new(Self {
            enabled,
            inner: Mutex::new(DisplayInner {
                wanted: size,
                offered: None,
                framebuffer: None,
                scanout: None,
                vulkan_frame: None,
                stats: DisplayStats::default(),
            }),
            generation: AtomicU64::new(0),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn framebuffer_snapshot(&self) -> Option<FramebufferSnapshot> {
        self.enabled.then(|| {
            let inner = self.inner.lock().unwrap();
            FramebufferSnapshot {
                wanted: inner.wanted,
                offered: inner.offered,
                attachment: inner.framebuffer,
                probed: inner.stats.probed,
            }
        })
    }

    pub(crate) fn restore_framebuffer(&self, saved: FramebufferSnapshot) {
        let mut inner = self.inner.lock().unwrap();
        inner.wanted = saved.wanted;
        inner.offered = saved.offered;
        inner.framebuffer = saved.attachment;
        inner.stats.probed = saved.probed;
        if saved.attachment.is_some() {
            inner.stats.attaches += 1;
            self.bump_generation();
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn bump_generation(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn wanted_size(&self) -> DisplaySize {
        self.inner.lock().unwrap().wanted
    }

    pub fn set_wanted_size(&self, size: DisplaySize) {
        if !self.enabled {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        inner.wanted = DisplaySize {
            width: size.width.clamp(64, MAX_FB_DIM),
            height: size.height.clamp(64, MAX_FB_DIM),
            dpi: size.dpi,
        };
    }

    pub fn active_mode(&self) -> Option<(DisplayMode, DisplaySourceKind)> {
        let inner = self.inner.lock().unwrap();
        if let Some(vk) = &inner.vulkan_frame {
            return Some((vk.mode, DisplaySourceKind::VulkanPresent));
        }
        if let Some(sc) = &inner.scanout {
            return Some((sc.mode, sc.kind));
        }
        inner
            .framebuffer
            .map(|fb| (fb.mode, DisplaySourceKind::Framebuffer))
    }

    pub fn stats(&self) -> DisplayStats {
        self.inner.lock().unwrap().stats
    }

    /// `wasm_driver_fb_init() -> i64`: `0` enables `/dev/fb0`, `-ENODEV` disables it.
    pub fn driver_init(&self) -> i64 {
        let mut inner = self.inner.lock().unwrap();
        inner.stats.probed = true;
        if self.enabled { 0 } else { -ENODEV }
    }

    /// `wasm_driver_fb_mode() -> i32`: returns `(width << 16) | height` wanted at first open.
    pub fn driver_mode(&self) -> i32 {
        let mut inner = self.inner.lock().unwrap();
        let wanted = inner.wanted;
        inner.offered = Some(wanted);
        let w = wanted.width.clamp(64, 0xffff);
        let h = wanted.height.clamp(64, 0xffff);
        ((w << 16) | h) as i32
    }

    /// `wasm_driver_fb_attach(pixels, width, height, stride, format) -> i32`:
    /// attaches or detaches the guest `/dev/fb0` linear address and returns physical size in mm
    /// packed as `(width_mm << 16) | height_mm` (or `0` if DPI is unknown).
    pub fn driver_attach(
        &self,
        memory_bytes: usize,
        pixels: u64,
        width: u32,
        height: u32,
        stride: u32,
        format: u32,
    ) -> i32 {
        if !self.enabled {
            return 0;
        }
        let mut inner = self.inner.lock().unwrap();
        if pixels == 0 {
            inner.framebuffer = None;
            inner.stats.detaches += 1;
            drop(inner);
            self.bump_generation();
            return 0;
        }

        let Ok(addr) = usize::try_from(pixels) else {
            return 0;
        };
        let mode = DisplayMode {
            width,
            height,
            stride,
            format,
        };
        let fb = FramebufferAttachment { addr, mode };
        if !fb.fits(memory_bytes) {
            return 0;
        }
        inner.framebuffer = Some(fb);
        inner.stats.attaches += 1;
        let mm = physical_mm(inner.offered.unwrap_or(inner.wanted), mode);
        drop(inner);
        self.bump_generation();
        mm as i32
    }

    /// Set or clear the active `virtio-gpu` scanout.
    pub(crate) fn set_virtio_scanout(&self, scanout: Option<ExternalScanout>) {
        let mut inner = self.inner.lock().unwrap();
        let had = inner.scanout.is_some();
        if scanout.is_some() {
            inner.stats.attaches += 1;
        } else if had {
            inner.stats.detaches += 1;
        }
        inner.scanout = scanout;
        drop(inner);
        self.bump_generation();
    }

    /// Record a `virtio-gpu` `RESOURCE_FLUSH` notification.
    pub(crate) fn notify_scanout_flush(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.stats.scanout_flushes += 1;
        drop(inner);
        self.bump_generation();
    }

    /// Present a rendered frame from the native Vulkan (`kwvk`) host directly onto the display.
    pub fn present_vulkan_frame(&self, width: u32, height: u32, format: u32, pixels: Vec<u8>) {
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if width == 0 || height == 0 || pixels.len() < expected {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        inner.stats.vulkan_presents += 1;
        inner.vulkan_frame = Some(ExternalScanout {
            kind: DisplaySourceKind::VulkanPresent,
            mode: DisplayMode {
                width,
                height,
                stride: width * 4,
                format,
            },
            offset: 0,
            pixels: Arc::new(Mutex::new(pixels)),
        });
        drop(inner);
        self.bump_generation();
    }

    /// Clear any active `kwvk` Vulkan present override (e.g. when the guest Vulkan app exits).
    pub fn clear_vulkan_frame(&self) {
        let mut inner = self.inner.lock().unwrap();
        if inner.vulkan_frame.take().is_some() {
            drop(inner);
            self.bump_generation();
        }
    }

    /// Copy the currently active frame into `dst` (tightly packed `width * height * 4` bytes)
    /// reusing `dst`'s allocation across frames.
    ///
    /// Returns `None` when no framebuffer, scanout, or Vulkan present is currently active.
    pub fn read_frame_into(&self, memory: &SharedMemory, dst: &mut Vec<u8>) -> Option<FrameMeta> {
        enum Source {
            External(ExternalScanout),
            Fb(FramebufferAttachment),
        }

        let src = {
            let inner = self.inner.lock().unwrap();
            if let Some(vk) = &inner.vulkan_frame {
                Source::External(vk.clone())
            } else if let Some(sc) = &inner.scanout {
                Source::External(sc.clone())
            } else {
                Source::Fb(inner.framebuffer?)
            }
        };

        let generation = self.generation();
        match src {
            Source::External(ext) => {
                let row_bytes = (ext.mode.width as usize).checked_mul(4)?;
                let out_len = row_bytes.checked_mul(ext.mode.height as usize)?;
                let stride = ext.mode.stride as usize;
                let guard = ext.pixels.lock().unwrap();
                let needed = ext.offset.checked_add(
                    stride
                        .checked_mul(ext.mode.height.saturating_sub(1) as usize)?
                        .checked_add(row_bytes)?,
                )?;
                if needed > guard.len() {
                    return None;
                }
                dst.resize(out_len, 0);
                if stride == row_bytes {
                    dst.copy_from_slice(&guard[ext.offset..ext.offset + out_len]);
                } else {
                    for y in 0..ext.mode.height as usize {
                        let s0 = ext.offset + y * stride;
                        let d0 = y * row_bytes;
                        dst[d0..d0 + row_bytes].copy_from_slice(&guard[s0..s0 + row_bytes]);
                    }
                }
                Some(FrameMeta {
                    width: ext.mode.width,
                    height: ext.mode.height,
                    stride: row_bytes as u32,
                    format: ext.mode.format,
                    source: ext.kind,
                    generation,
                })
            }
            Source::Fb(FramebufferAttachment { addr, mode }) => {
                let row_bytes = (mode.width as usize).checked_mul(4)?;
                let out_len = row_bytes.checked_mul(mode.height as usize)?;
                let stride = mode.stride as usize;
                let total_src = stride.checked_mul(mode.height as usize)?;
                let data = memory.data();
                if addr.checked_add(total_src)? > data.len() {
                    return None;
                }
                dst.resize(out_len, 0);
                if stride == row_bytes {
                    shared_mem_read(data, addr, dst);
                } else {
                    for y in 0..mode.height as usize {
                        let s0 = addr + y * stride;
                        let d0 = y * row_bytes;
                        shared_mem_read(data, s0, &mut dst[d0..d0 + row_bytes]);
                    }
                }
                Some(FrameMeta {
                    width: mode.width,
                    height: mode.height,
                    stride: row_bytes as u32,
                    format: mode.format,
                    source: DisplaySourceKind::Framebuffer,
                    generation,
                })
            }
        }
    }

    /// Capture an owned [`DisplayFrame`] from the active video source.
    pub fn capture_frame(&self, memory: &SharedMemory) -> Option<DisplayFrame> {
        let mut pixels = Vec::new();
        let meta = self.read_frame_into(memory, &mut pixels)?;
        Some(DisplayFrame { meta, pixels })
    }
}

fn physical_mm(offered: DisplaySize, mode: DisplayMode) -> u32 {
    let Some(dpi) = offered.dpi.filter(|&d| d > 0) else {
        return 0;
    };
    if mode.width == 0 || mode.height == 0 || offered.width == 0 || offered.height == 0 {
        return 0;
    }
    let scale =
        (offered.width as f64 / mode.width as f64).min(offered.height as f64 / mode.height as f64);
    let to_mm = |px: u32| -> u32 {
        ((px as f64 * scale * 25.4) / dpi as f64)
            .round()
            .clamp(1.0, 65535.0) as u32
    };
    (to_mm(mode.width) << 16) | to_mm(mode.height)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fb_mode_and_physical_mm_pack_expected_bits() {
        let host = DisplayHost::new(
            true,
            DisplaySize {
                width: 1280,
                height: 720,
                dpi: Some(96),
            },
        );
        assert_eq!(host.driver_init(), 0);
        let packed = host.driver_mode() as u32;
        assert_eq!(packed >> 16, 1280);
        assert_eq!(packed & 0xffff, 720);

        let mm = host.driver_attach(64 << 20, 4096, 1280, 720, 1280 * 4, FOURCC_XRGB8888) as u32;
        let w_mm = mm >> 16;
        let h_mm = mm & 0xffff;
        assert!((335..=342).contains(&w_mm), "unexpected w_mm={w_mm}");
        assert!((188..=194).contains(&h_mm), "unexpected h_mm={h_mm}");

        // Reject out-of-bounds or unaligned framebuffer addresses.
        assert_eq!(
            host.driver_attach(4096, 4096, 64, 64, 256, FOURCC_XRGB8888),
            0
        );
        assert_eq!(
            host.driver_attach(64 << 20, 4098, 64, 64, 256, FOURCC_XRGB8888),
            0
        );
    }

    #[test]
    fn xrgb_to_rgba_and_ppm_swizzle_correctly() {
        let frame = DisplayFrame {
            meta: FrameMeta {
                width: 2,
                height: 1,
                stride: 8,
                format: FOURCC_XRGB8888,
                source: DisplaySourceKind::Framebuffer,
                generation: 1,
            },
            // Pixel 0: B=0x10, G=0x20, R=0x30, X=0x00; Pixel 1: B=0xFF, G=0x00, R=0x80, X=0x00
            pixels: vec![0x10, 0x20, 0x30, 0x00, 0xff, 0x00, 0x80, 0x00],
        };
        assert_eq!(
            frame.to_rgba(),
            vec![0x30, 0x20, 0x10, 0xff, 0x80, 0x00, 0xff, 0xff]
        );
        let ppm = frame.to_ppm();
        assert!(ppm.starts_with(b"P6\n2 1\n255\n"));
        assert_eq!(&ppm[ppm.len() - 6..], &[0x30, 0x20, 0x10, 0x80, 0x00, 0xff]);
    }
}
