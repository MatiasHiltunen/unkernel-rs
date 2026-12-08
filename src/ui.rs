//! Native GPU-accelerated host display window and live VM inspector (`wgpu` + `winit` + `egui`).
//!
//! Renders `/dev/fb0` (`kwfb`), `/dev/dri/card0` (`virtio-gpu`), and native Vulkan (`kwvk`)
//! swapchain presents at native refresh rate with zero CPU pixel swizzle:
//! - Guest 32-bpp pixels are copied via vectorized `AtomicU64` `shared_mem_read` into a single
//!   reusable host staging buffer and uploaded straight to a `wgpu::Texture`.
//! - A tiny WGSL fullscreen-triangle shader converts `XRGB8888` (`[B, G, R, X]`) or
//!   `ABGR8888` (`[R, G, B, A]`) into an opaque `Rgba8Unorm` texture entirely on the GPU.
//! - The GPU texture is registered directly into `egui_wgpu::Renderer` alongside a toggleable
//!   HUD/inspector showing live VMI processes, pause/resume, RAM snapshots, display resolution
//!   hotplug, native `ash` Vulkan telemetry, and an interactive guest command/console runner.

#![cfg(feature = "ui")]

use crate::display::{CursorState, DisplaySize, DisplaySourceKind, FOURCC_ABGR8888, FrameMeta};
use crate::host::{RamSnapshot, Vm};
use crate::input::{BTN_LEFT, BTN_MIDDLE, BTN_RIGHT};
use crate::kwtty::ExecOptions;
use crate::sandbox::peak_rss_mib;
use crate::vmi::ProcInfo;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use wasmtime::{Result, bail, format_err};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Default Sway Wayland compositor configuration installed on first desktop launch.
pub const DEFAULT_SWAY_CONFIG: &str = r#"# unkernel-rs default Wayland desktop (Sway)
set $mod Mod1
xwayland disable

output * bg #1b222c solid_color
font pango:DejaVu Sans 10
default_border normal 2
floating_modifier $mod normal

# Focus & window management (Alt-based so Windows/macOS Super keys aren't hijacked)
bindsym $mod+Left focus left
bindsym $mod+Down focus down
bindsym $mod+Up focus up
bindsym $mod+Right focus right
bindsym $mod+Shift+Left move left
bindsym $mod+Shift+Down move down
bindsym $mod+Shift+Up move up
bindsym $mod+Shift+Right move right
bindsym $mod+f fullscreen toggle
bindsym $mod+e layout toggle split
bindsym $mod+s layout stacking
bindsym $mod+w layout tabbed
bindsym Ctrl+Shift+space floating toggle
bindsym $mod+Shift+q kill

# Workspaces
bindsym $mod+1 workspace number 1
bindsym $mod+2 workspace number 2
bindsym $mod+3 workspace number 3
bindsym $mod+4 workspace number 4
bindsym $mod+Shift+1 move container to workspace number 1
bindsym $mod+Shift+2 move container to workspace number 2
bindsym $mod+Shift+3 move container to workspace number 3
bindsym $mod+Shift+4 move container to workspace number 4

# Launchers
bindsym Ctrl+Return exec foot
bindsym $mod+Return exec foot
bindsym $mod+t exec thunar /home/user

bar {
    position top
    status_command while printf 'unkernel-rs Wayland  |  Ctrl+Enter: Terminal  |  Alt+T: Files  |  Alt+Shift+Q: Close  |  F12: Inspector  |  %s\n' "$(date '+%H:%M')"; do sleep 5; done
    colors {
        statusline #d8dee9
        background #161b22
        focused_workspace #3b82f6 #1f2937 #f8fafc
        inactive_workspace #161b22 #161b22 #8b949e
    }
}

exec thunar /home/user
exec foot
"#;

/// Default guest session launcher script (`/usr/local/bin/start-unkernel-wayland`).
pub const DEFAULT_WAYLAND_LAUNCHER: &str = r#"#!/bin/sh
set -eu
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
for sock in "$XDG_RUNTIME_DIR"/wayland-[0-9]*; do
    if [ -S "$sock" ]; then
        exit 0
    fi
done
exec </dev/null >/tmp/unkernel-wayland.log 2>&1
sudo -n install -d -m 700 -o "$(id -u)" -g "$(id -g)" "$XDG_RUNTIME_DIR"
sudo -n env SEATD_VTBOUND=0 /etc/init.d/seatd restart
if [ ! -S /run/udev/control ]; then
    sudo -n /usr/lib/systemd/systemd-udevd --daemon
fi
sudo -n udevadm trigger --action=add --subsystem-match=drm
sudo -n udevadm trigger --action=add --subsystem-match=input
sudo -n udevadm settle
export LIBSEAT_BACKEND=seatd WLR_BACKENDS=drm,libinput WLR_RENDERER=pixman
export WLR_DRM_NO_MODIFIERS=1
export XDG_CURRENT_DESKTOP=sway
exec dbus-run-session -- sway --config /etc/sway/unkernel.conf
"#;

/// Debian packages installed automatically on first Wayland desktop boot.
pub const DEBIAN_WAYLAND_PACKAGES: &[&str] = &[
    "sway",
    "swaybg",
    "foot",
    "thunar",
    "wl-clipboard",
    "seatd",
    "udev",
    "dbus-daemon",
    "fonts-dejavu-core",
    "adwaita-icon-theme",
    "vulkan-tools",
    "alsa-utils",
];

/// Default persistent ext4 overlay disk path used by `unkernel-rs ui` for the Debian Wayland desktop.
pub fn default_wayland_desktop_disk(cache_root: &Path) -> PathBuf {
    cache_root.join("desktop-debian.ext4")
}

/// Host-side marker path recorded once Wayland desktop packages and launcher are synced to `disk`.
pub fn wayland_ready_marker_path(disk: &Path) -> PathBuf {
    let mut name = disk.file_name().unwrap_or_default().to_os_string();
    name.push(".wayland-v1.ready");
    disk.with_file_name(name)
}

/// Configuration for automatic Debian Wayland desktop (Sway) provisioning and startup.
#[derive(Debug, Clone)]
pub struct WaylandDesktopConfig {
    /// Allow one-time `apt-get` installation of Wayland desktop packages when absent on disk.
    pub allow_install: bool,
    /// Optional host-side marker file written once packages and launcher are synced to disk.
    pub ready_marker: Option<PathBuf>,
}

/// Configuration for the native `wgpu` + `egui` host window.
#[derive(Debug, Clone)]
pub struct UiConfig {
    pub title: String,
    pub window_width: u32,
    pub window_height: u32,
    pub show_inspector: bool,
    pub target_fps: u32,
    /// When set, automatically provisions (if needed) and launches the Debian Wayland desktop.
    pub desktop: Option<WaylandDesktopConfig>,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            title: "unkernel-rs".to_string(),
            window_width: 1360,
            window_height: 820,
            show_inspector: true,
            target_fps: 60,
            desktop: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DesktopPhase {
    Idle,
    Checking,
    Installing,
    Starting,
    Running,
    Failed,
}

#[derive(Debug, Clone)]
struct DesktopLaunchState {
    phase: DesktopPhase,
    headline: String,
    log: String,
}

impl Default for DesktopLaunchState {
    fn default() -> Self {
        Self {
            phase: DesktopPhase::Idle,
            headline: String::new(),
            log: String::new(),
        }
    }
}

fn build_wayland_install_configs_script() -> String {
    format!(
        r#"set -eu
install -d -m 755 /etc/sway /usr/local/bin
if [ ! -f /etc/sway/unkernel.conf ]; then
cat > /etc/sway/unkernel.conf <<'UNKERNEL_SWAY_EOF'
{sway_cfg}UNKERNEL_SWAY_EOF
fi
if [ ! -x /usr/local/bin/start-unkernel-wayland ]; then
cat > /usr/local/bin/start-unkernel-wayland <<'UNKERNEL_LAUNCH_EOF'
{launcher}UNKERNEL_LAUNCH_EOF
chmod 755 /usr/local/bin/start-unkernel-wayland
fi
sync
"#,
        sway_cfg = DEFAULT_SWAY_CONFIG,
        launcher = DEFAULT_WAYLAND_LAUNCHER,
    )
}

/// Provision (on first run if `cfg.allow_install` is true) and start the Debian Sway Wayland
/// session inside `vm`, reporting progress via `on_progress(phase, headline, log)`.
fn provision_and_start_wayland_desktop<F>(
    vm: &Arc<Vm>,
    cfg: &WaylandDesktopConfig,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(DesktopPhase, &str, &str),
{
    on_progress(
        DesktopPhase::Checking,
        "Checking Debian Wayland desktop packages...",
        "",
    );

    let mut check_opts = ExecOptions::shell(
        "if command -v sway >/dev/null 2>&1 && command -v foot >/dev/null 2>&1 && command -v thunar >/dev/null 2>&1; then \
            if [ -x /usr/local/bin/start-unkernel-wayland ]; then echo READY; else echo NEED_CONFIG; fi; \
         else echo NEED_INSTALL; fi",
    );
    check_opts.user = Some("root".to_string());
    check_opts.timeout_ms = Some(15_000);
    let check_res = vm.exec(&check_opts)?;
    let status_tag = check_res.stdout_lossy().trim().to_string();

    if status_tag == "NEED_INSTALL" {
        if !cfg.allow_install {
            bail!(
                "Debian Wayland desktop packages (sway, thunar, foot) are not installed on this disk yet. \
                 Re-run once without --offline / --disk-ro to install automatically, or pass --no-desktop for console mode."
            );
        }

        let pkg_list = DEBIAN_WAYLAND_PACKAGES.join(" ");
        on_progress(
            DesktopPhase::Installing,
            "First-time setup: installing Debian Wayland desktop (Sway, Thunar, Foot, Vulkan tools)...",
            "Updating Debian package index (deb.debian.org)...\n",
        );

        // Stream live apt-get/dpkg output via a small background log poller while apt runs.
        let install_done = Arc::new(AtomicBool::new(false));
        let log_snapshot = Arc::new(Mutex::new(String::new()));
        let vm_poll = vm.clone();
        let done_poll = install_done.clone();
        let log_poll = log_snapshot.clone();
        let poller = std::thread::Builder::new()
            .name("unkernel-desktop-log-poll".into())
            .spawn(move || {
                while !done_poll.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1200));
                    if done_poll.load(Ordering::Acquire) {
                        break;
                    }
                    let mut tail = ExecOptions::shell(
                        "tail -n 18 /tmp/unkernel-desktop-setup.log 2>/dev/null || true",
                    );
                    tail.user = Some("root".to_string());
                    tail.timeout_ms = Some(3_000);
                    if let Ok(r) = vm_poll.exec(&tail) {
                        let s = r.stdout_lossy();
                        if !s.is_empty() {
                            *log_poll.lock().unwrap() = s;
                        }
                    }
                }
            })
            .ok();

        let install_script = format!(
            "set -eu\n\
             : > /tmp/unkernel-desktop-setup.log\n\
             dpkg --configure -a >> /tmp/unkernel-desktop-setup.log 2>&1 || true\n\
             apt-get update >> /tmp/unkernel-desktop-setup.log 2>&1\n\
             DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends {pkg_list} >> /tmp/unkernel-desktop-setup.log 2>&1\n\
             apt-get clean >> /tmp/unkernel-desktop-setup.log 2>&1 || true\n"
        );
        let vm_inst = vm.clone();
        let inst_handle = std::thread::Builder::new()
            .name("unkernel-desktop-apt".into())
            .spawn(move || {
                let mut opts = ExecOptions::shell(install_script);
                opts.user = Some("root".to_string());
                opts.timeout_ms = Some(900_000);
                vm_inst.exec(&opts)
            })
            .map_err(|e| format_err!("spawn desktop apt thread: {e}"))?;

        let mut last_seen = String::new();
        while !inst_handle.is_finished() {
            std::thread::sleep(Duration::from_millis(400));
            let cur = log_snapshot.lock().unwrap().clone();
            if cur != last_seen && !cur.is_empty() {
                on_progress(
                    DesktopPhase::Installing,
                    "First-time setup: installing Debian Wayland desktop (Sway, Thunar, Foot, Vulkan tools)...",
                    &cur,
                );
                last_seen = cur;
            }
        }
        install_done.store(true, Ordering::Release);
        if let Some(p) = poller {
            let _ = p.join();
        }
        let inst_res = inst_handle
            .join()
            .map_err(|_| format_err!("desktop install thread panicked"))??;
        if inst_res.exit_code != Some(0) {
            let mut tail = ExecOptions::shell(
                "tail -n 30 /tmp/unkernel-desktop-setup.log 2>/dev/null || true",
            );
            tail.user = Some("root".to_string());
            tail.timeout_ms = Some(3_000);
            let log = vm
                .exec(&tail)
                .map(|r| r.stdout_lossy())
                .unwrap_or_else(|_| inst_res.stderr_lossy());
            bail!(
                "Debian Wayland desktop package install failed (exit {:?}):\n{log}",
                inst_res.exit_code
            );
        }
    }

    if status_tag != "READY" {
        on_progress(
            DesktopPhase::Starting,
            "Writing Sway configuration & Wayland launcher...",
            "Installing /etc/sway/unkernel.conf and /usr/local/bin/start-unkernel-wayland...\n",
        );
        let mut cfg_opts = ExecOptions::shell(build_wayland_install_configs_script());
        cfg_opts.user = Some("root".to_string());
        cfg_opts.timeout_ms = Some(30_000);
        let cfg_res = vm.exec(&cfg_opts)?;
        if cfg_res.exit_code != Some(0) {
            bail!(
                "failed to write Wayland launcher (exit {:?}): {}",
                cfg_res.exit_code,
                cfg_res.stderr_lossy()
            );
        }
    }

    if let Some(marker) = &cfg.ready_marker {
        if let Some(parent) = marker.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(marker, b"wayland-v1\n");
    }

    on_progress(
        DesktopPhase::Starting,
        "Starting Wayland compositor (Sway)...",
        "Launching seatd, udevd, dbus, Sway, Thunar, and Foot...\n",
    );

    let mut launch = ExecOptions::new("setsid", ["-f", "/usr/local/bin/start-unkernel-wayland"]);
    launch.timeout_ms = Some(15_000);
    let launch_res = vm.exec(&launch)?;
    if launch_res.exit_code != Some(0) {
        bail!(
            "failed to launch /usr/local/bin/start-unkernel-wayland (exit {:?}): {}",
            launch_res.exit_code,
            launch_res.stderr_lossy()
        );
    }

    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if vm.display().has_virtio_scanout() {
            on_progress(DesktopPhase::Running, "Wayland desktop active (Sway)", "");
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    let mut log_opts =
        ExecOptions::shell("tail -n 30 /tmp/unkernel-wayland.log 2>/dev/null || true");
    log_opts.timeout_ms = Some(3_000);
    let log = vm
        .exec(&log_opts)
        .map(|r| r.stdout_lossy())
        .unwrap_or_default();
    bail!(
        "Sway Wayland compositor did not attach a virtio-gpu scanout within 20s.\n/tmp/unkernel-wayland.log:\n{log}"
    );
}

/// GPU shader that unpacks little-endian `XRGB8888` (`[B, G, R, X]`) or `ABGR8888` (`[R, G, B, A]`)
/// uploaded as raw `Rgba8Unorm` into opaque `RGBA` and composites the optional `virtio-gpu`
/// hardware cursor plane (`BGRA8888`, premultiplied alpha) with zero CPU swizzle or blending.
const DISPLAY_BLIT_WGSL: &str = r#"
struct Params {
    is_rgba: u32,
    cursor_visible: u32,
    cursor_x: i32,
    cursor_y: i32,
    cursor_w: u32,
    cursor_h: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_smp: sampler;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var cursor_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var out: VsOut;
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32((idx >> 1u) & 1u) * 4 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let raw = textureSample(src_tex, src_smp, in.uv);
    // Raw XRGB8888 memory bytes [B, G, R, X] sampled via Rgba8Unorm -> (r=B, g=G, b=R).
    var bg = select(vec3<f32>(raw.b, raw.g, raw.r), raw.rgb, params.is_rgba != 0u);
    if (params.cursor_visible != 0u) {
        let rel = vec2<i32>(in.pos.xy) - vec2<i32>(params.cursor_x, params.cursor_y);
        if (rel.x >= 0 && rel.y >= 0 && rel.x < i32(params.cursor_w) && rel.y < i32(params.cursor_h)) {
            let c_raw = textureLoad(cursor_tex, rel, 0);
            // Cursor texture holds premultiplied BGRA8888 bytes [B, G, R, A] in Rgba8Unorm.
            let c_rgb = vec3<f32>(c_raw.b, c_raw.g, c_raw.r);
            bg = clamp(c_rgb + bg * (1.0 - c_raw.a), vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }
    return vec4<f32>(bg, 1.0);
}
"#;

/// Launch the native GPU-accelerated display + inspector window attached to a running [`Vm`].
///
/// Blocks the calling thread on the OS window event loop until the window is closed.
pub fn run_ui(vm: Arc<Vm>, config: UiConfig) -> Result<()> {
    let event_loop = EventLoop::new().map_err(|e| format_err!("create winit event loop: {e}"))?;
    let mut app = UiApp::new(vm, config);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format_err!("winit event loop failed: {e}"))?;
    Ok(())
}

struct GuestTexturePipeline {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    src_tex: Option<wgpu::Texture>,
    src_view: Option<wgpu::TextureView>,
    dst_tex: Option<wgpu::Texture>,
    dst_view: Option<wgpu::TextureView>,
    cursor_tex: wgpu::Texture,
    cursor_view: wgpu::TextureView,
    cursor_tex_w: u32,
    cursor_tex_h: u32,
    bind_group: Option<wgpu::BindGroup>,
    egui_tex_id: Option<egui::TextureId>,
    tex_width: u32,
    tex_height: u32,
    last_params: Option<[u32; 8]>,
    last_gen: u64,
    last_source: Option<DisplaySourceKind>,
    last_cursor_img_gen: u64,
}

impl GuestTexturePipeline {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unkernel-display-blit"),
            source: wgpu::ShaderSource::Wgsl(DISPLAY_BLIT_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unkernel-display-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("unkernel-display-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("unkernel-display-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("unkernel-display-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unkernel-display-params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cursor_tex = Self::create_cursor_texture(device, 1, 1);
        let cursor_view = cursor_tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            pipeline,
            bgl,
            sampler,
            uniform_buf,
            src_tex: None,
            src_view: None,
            dst_tex: None,
            dst_view: None,
            cursor_tex,
            cursor_view,
            cursor_tex_w: 1,
            cursor_tex_h: 1,
            bind_group: None,
            egui_tex_id: None,
            tex_width: 0,
            tex_height: 0,
            last_params: None,
            last_gen: u64::MAX,
            last_source: None,
            last_cursor_img_gen: u64::MAX,
        }
    }

    fn create_cursor_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("unkernel-guest-cursor"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn invalidate(&mut self) {
        self.last_gen = u64::MAX;
        self.last_source = None;
        self.last_params = None;
        self.last_cursor_img_gen = u64::MAX;
    }

    fn cached_frame_key(&self) -> Option<(DisplaySourceKind, u64, u32, u32)> {
        let src = self.last_source?;
        if self.src_tex.is_none() || self.tex_width == 0 || self.tex_height == 0 {
            return None;
        }
        Some((src, self.last_gen, self.tex_width, self.tex_height))
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_and_blit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        egui_renderer: &mut egui_wgpu::Renderer,
        meta: FrameMeta,
        pixels: Option<&[u8]>,
        cursor: Option<&CursorState>,
    ) -> Option<(egui::TextureId, [u32; 2])> {
        let w = meta.width;
        let h = meta.height;
        if w == 0 || h == 0 {
            return None;
        }
        let active_cursor = cursor.filter(|_| meta.source == DisplaySourceKind::VirtioGpu);

        let need_recreate = self.tex_width != w || self.tex_height != h || self.src_tex.is_none();
        let mut need_bg_rebuild = need_recreate || self.bind_group.is_none();
        if need_recreate {
            let size = wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            };
            let src = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("unkernel-guest-src"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let dst = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("unkernel-guest-dst"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
            let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
            if let Some(id) = self.egui_tex_id {
                egui_renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    &dst_view,
                    wgpu::FilterMode::Linear,
                    id,
                );
            } else {
                self.egui_tex_id = Some(egui_renderer.register_native_texture(
                    device,
                    &dst_view,
                    wgpu::FilterMode::Linear,
                ));
            }
            self.src_tex = Some(src);
            self.src_view = Some(src_view);
            self.dst_tex = Some(dst);
            self.dst_view = Some(dst_view);
            self.tex_width = w;
            self.tex_height = h;
            self.last_gen = u64::MAX;
            self.last_params = None;
        }

        if let Some(cur) = active_cursor
            && (cur.image.width != self.cursor_tex_w || cur.image.height != self.cursor_tex_h)
        {
            self.cursor_tex =
                Self::create_cursor_texture(device, cur.image.width, cur.image.height);
            self.cursor_view = self
                .cursor_tex
                .create_view(&wgpu::TextureViewDescriptor::default());
            self.cursor_tex_w = cur.image.width.max(1);
            self.cursor_tex_h = cur.image.height.max(1);
            self.last_cursor_img_gen = u64::MAX;
            need_bg_rebuild = true;
        }

        if need_bg_rebuild && let Some(src_view) = &self.src_view {
            self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("unkernel-display-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.cursor_view),
                    },
                ],
            }));
        }

        // Skip redundant GPU upload for explicit-flush sources (`VirtioGpu`, `VulkanPresent`)
        // when generation has not advanced; `kwfb` writes in-place so always refresh while open.
        let need_src_upload = need_recreate
            || meta.source == DisplaySourceKind::Framebuffer
            || self.last_source != Some(meta.source)
            || self.last_gen != meta.generation;

        let mut src_uploaded = false;
        if need_src_upload
            && let (Some(src), Some(px)) = (&self.src_tex, pixels)
            && px.len() >= (w as usize) * (h as usize) * 4
        {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: src,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                px,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            self.last_gen = meta.generation;
            self.last_source = Some(meta.source);
            src_uploaded = true;
        }

        let mut cursor_uploaded = false;
        if let Some(cur) = active_cursor
            && self.last_cursor_img_gen != cur.image_generation
            && cur.image.width > 0
            && cur.image.height > 0
            && cur.image.pixels.len()
                >= (cur.image.width as usize) * (cur.image.height as usize) * 4
        {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.cursor_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &cur.image.pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(cur.image.width * 4),
                    rows_per_image: Some(cur.image.height),
                },
                wgpu::Extent3d {
                    width: cur.image.width,
                    height: cur.image.height,
                    depth_or_array_layers: 1,
                },
            );
            self.last_cursor_img_gen = cur.image_generation;
            cursor_uploaded = true;
        }

        let is_rgba = meta.format == FOURCC_ABGR8888;
        let (cv, cx, cy, cw, ch) = match active_cursor {
            Some(c) => (1u32, c.x as u32, c.y as u32, c.image.width, c.image.height),
            None => (0u32, 0u32, 0u32, 0u32, 0u32),
        };
        let params_words = [u32::from(is_rgba), cv, cx, cy, cw, ch, 0, 0];
        let params_changed = self.last_params != Some(params_words);
        if params_changed {
            let mut udata = [0u8; 32];
            for (i, word) in params_words.iter().enumerate() {
                udata[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
            queue.write_buffer(&self.uniform_buf, 0, &udata);
            self.last_params = Some(params_words);
        }

        if (src_uploaded || cursor_uploaded || params_changed)
            && let (Some(dst_view), Some(bg)) = (&self.dst_view, &self.bind_group)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("unkernel-display-blit-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        self.egui_tex_id.map(|id| (id, [w, h]))
    }
}

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    adapter_name: String,
    adapter_backend: String,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    guest_blit: GuestTexturePipeline,
}

impl GpuState {
    fn new(window: Arc<Window>) -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format_err!("create wgpu surface: {e}"))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format_err!("no compatible GPU adapter found: {e}"))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("unkernel-ui-device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| format_err!("request wgpu device: {e}"))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let egui_ctx = egui::Context::default();
        install_system_fonts(&egui_ctx);
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
        let guest_blit = GuestTexturePipeline::new(&device);

        Ok(Self {
            window,
            surface,
            device,
            queue,
            surface_config,
            adapter_name: info.name,
            adapter_backend: format!("{:?}", info.backend),
            egui_ctx,
            egui_winit,
            egui_renderer,
            guest_blit,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
    }
}

struct RestoredVm {
    label: String,
    vm: Arc<Vm>,
}

#[derive(Clone, Copy)]
struct GuestCanvas {
    layer: egui::LayerId,
    rect: egui::Rect,
}

impl GuestCanvas {
    fn fit(ui: &egui::Ui, width: u32, height: u32) -> Self {
        let bounds = ui.available_rect_before_wrap();
        let size = egui::vec2(width as f32, height as f32);
        let scale = (bounds.width() / size.x).min(bounds.height() / size.y);
        Self {
            layer: ui.layer_id(),
            rect: egui::Align2::CENTER_CENTER.align_size_within_rect(size * scale, bounds),
        }
    }

    fn pointer_at(self, ctx: &egui::Context, (x, y): (f64, f64)) -> Option<(f32, f32)> {
        let pos = egui::pos2(x as f32, y as f32) / ctx.pixels_per_point();
        if !self.rect.is_positive()
            || !self.rect.contains(pos)
            || ctx.layer_id_at(pos) != Some(self.layer)
            || egui::Popup::is_any_open(ctx)
        {
            return None;
        }
        Some((
            (pos.x - self.rect.left()) / self.rect.width(),
            (pos.y - self.rect.top()) / self.rect.height(),
        ))
    }
}

/// Maximum UTF-8 clipboard payload synced between host and guest (1 MiB DoS guard).
const MAX_CLIPBOARD_BYTES: usize = 1 << 20;

const GUEST_CLIPBOARD_PUSH_SH: &str = r#"
for sock in /run/user/*/wayland-[0-9]*; do
    [ -S "$sock" ] || continue
    case "$sock" in *.lock) continue ;; esac
    export XDG_RUNTIME_DIR="${sock%/*}"
    export WAYLAND_DISPLAY="${sock##*/}"
    break
done
if [ -n "${WAYLAND_DISPLAY:-}" ] && command -v wl-copy >/dev/null 2>&1; then
    wl-copy >/dev/null 2>&1
    exit $?
fi
if [ -S /tmp/.X11-unix/X0 ] && command -v xclip >/dev/null 2>&1; then
    DISPLAY=:0 xclip -selection clipboard -i >/dev/null 2>&1
    exit $?
fi
exit 127
"#;

const GUEST_CLIPBOARD_PULL_SH: &str = r#"
for sock in /run/user/*/wayland-[0-9]*; do
    [ -S "$sock" ] || continue
    case "$sock" in *.lock) continue ;; esac
    export XDG_RUNTIME_DIR="${sock%/*}"
    export WAYLAND_DISPLAY="${sock##*/}"
    break
done
if [ -n "${WAYLAND_DISPLAY:-}" ] && command -v wl-paste >/dev/null 2>&1; then
    wl-paste --no-newline --type text/plain 2>/dev/null || wl-paste --no-newline 2>/dev/null
    exit $?
fi
if [ -S /tmp/.X11-unix/X0 ] && command -v xclip >/dev/null 2>&1; then
    DISPLAY=:0 xclip -selection clipboard -o 2>/dev/null
    exit $?
fi
exit 127
"#;

struct ClipboardBridge {
    auto_sync: bool,
    in_flight: Arc<AtomicBool>,
    last_synced: Arc<Mutex<Option<String>>>,
    status: Arc<Mutex<String>>,
}

impl ClipboardBridge {
    fn new() -> Self {
        Self {
            auto_sync: true,
            in_flight: Arc::new(AtomicBool::new(false)),
            last_synced: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new("Idle (auto-sync on focus)".to_string())),
        }
    }

    fn status(&self) -> String {
        self.status.lock().unwrap().clone()
    }

    /// Push host OS clipboard text into the guest Wayland/X11 clipboard (or `hvc0` console when
    /// `console_fallback == true` and no graphical desktop clipboard helper is present).
    fn sync_host_to_guest(
        &self,
        vm: &Arc<Vm>,
        banner: &Arc<Mutex<String>>,
        manual: bool,
        console_fallback: bool,
    ) {
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let vm = vm.clone();
        let in_flight = self.in_flight.clone();
        let last_synced = self.last_synced.clone();
        let status = self.status.clone();
        let banner = banner.clone();
        let spawn = std::thread::Builder::new()
            .name("unkernel-clip-push".into())
            .spawn(move || {
                struct ResetFlag(Arc<AtomicBool>);
                impl Drop for ResetFlag {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = ResetFlag(in_flight);

                let text = match arboard::Clipboard::new().and_then(|mut cb| cb.get_text()) {
                    Ok(t) if !t.is_empty() && t.len() <= MAX_CLIPBOARD_BYTES => t,
                    Ok(t) if t.len() > MAX_CLIPBOARD_BYTES => {
                        if manual {
                            *status.lock().unwrap() = "Host clipboard exceeds 1 MiB limit".into();
                        }
                        return;
                    }
                    Ok(_) => {
                        if manual {
                            *status.lock().unwrap() = "Host clipboard is empty".into();
                        }
                        return;
                    }
                    Err(e) => {
                        if manual {
                            *status.lock().unwrap() = format!("Host clipboard unavailable: {e}");
                        }
                        return;
                    }
                };

                if !manual && last_synced.lock().unwrap().as_deref() == Some(text.as_str()) {
                    return;
                }

                let mut opts = ExecOptions::shell(GUEST_CLIPBOARD_PUSH_SH);
                opts.stdin = Some(text.as_bytes().to_vec());
                opts.timeout_ms = Some(2_000);
                match vm.exec(&opts) {
                    Ok(res) if res.exit_code == Some(0) => {
                        let n = text.len();
                        *last_synced.lock().unwrap() = Some(text);
                        *status.lock().unwrap() = format!("Synced {n} B → guest");
                        if manual {
                            *banner.lock().unwrap() = format!("Clipboard: pushed {n} B to guest");
                        }
                    }
                    Ok(res) if res.exit_code == Some(127) => {
                        if manual && console_fallback {
                            let n = text.len();
                            vm.push_console_input(text.as_bytes());
                            *last_synced.lock().unwrap() = Some(text);
                            *status.lock().unwrap() = format!("Pasted {n} B into console");
                            *banner.lock().unwrap() = format!("Clipboard: pasted {n} B to console");
                        } else if manual {
                            *status.lock().unwrap() =
                                "Install wl-clipboard (wl-copy) in guest".into();
                            *banner.lock().unwrap() =
                                "Clipboard: install wl-clipboard in guest".into();
                        }
                    }
                    Ok(_) | Err(_) => {
                        if manual {
                            *status.lock().unwrap() = "Guest clipboard push failed".into();
                        }
                    }
                }
            });
        if spawn.is_err() {
            self.in_flight.store(false, Ordering::Release);
        }
    }

    /// Pull guest Wayland/X11 clipboard text into the host OS clipboard.
    fn sync_guest_to_host(&self, vm: &Arc<Vm>, banner: &Arc<Mutex<String>>, manual: bool) {
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let vm = vm.clone();
        let in_flight = self.in_flight.clone();
        let last_synced = self.last_synced.clone();
        let status = self.status.clone();
        let banner = banner.clone();
        let spawn = std::thread::Builder::new()
            .name("unkernel-clip-pull".into())
            .spawn(move || {
                struct ResetFlag(Arc<AtomicBool>);
                impl Drop for ResetFlag {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = ResetFlag(in_flight);

                let mut opts = ExecOptions::shell(GUEST_CLIPBOARD_PULL_SH);
                opts.timeout_ms = Some(2_000);
                let Ok(res) = vm.exec(&opts) else {
                    if manual {
                        *status.lock().unwrap() = "Guest clipboard read failed".into();
                    }
                    return;
                };
                if res.exit_code == Some(127) {
                    if manual {
                        *status.lock().unwrap() = "Install wl-clipboard (wl-paste) in guest".into();
                        *banner.lock().unwrap() = "Clipboard: install wl-clipboard in guest".into();
                    }
                    return;
                }
                if res.exit_code != Some(0) || res.stdout.is_empty() {
                    if manual {
                        *status.lock().unwrap() = "Guest clipboard is empty".into();
                    }
                    return;
                }
                if res.stdout.len() > MAX_CLIPBOARD_BYTES {
                    if manual {
                        *status.lock().unwrap() = "Guest clipboard exceeds 1 MiB limit".into();
                    }
                    return;
                }
                let Ok(text) = String::from_utf8(res.stdout) else {
                    if manual {
                        *status.lock().unwrap() = "Guest clipboard is non-UTF-8".into();
                    }
                    return;
                };
                if !manual && last_synced.lock().unwrap().as_deref() == Some(text.as_str()) {
                    return;
                }
                match arboard::Clipboard::new().and_then(|mut cb| cb.set_text(text.clone())) {
                    Ok(()) => {
                        let n = text.len();
                        *last_synced.lock().unwrap() = Some(text);
                        *status.lock().unwrap() = format!("Synced {n} B ← guest");
                        if manual {
                            *banner.lock().unwrap() = format!("Clipboard: copied {n} B from guest");
                        }
                    }
                    Err(e) => {
                        if manual {
                            *status.lock().unwrap() = format!("Host clipboard write failed: {e}");
                        }
                    }
                }
            });
        if spawn.is_err() {
            self.in_flight.store(false, Ordering::Release);
        }
    }
}

struct UiApp {
    vm: Arc<Vm>,
    config: UiConfig,
    gpu: Option<GpuState>,
    show_inspector: bool,
    staging: Vec<u8>,
    last_meta: Option<FrameMeta>,
    guest_canvas: Option<GuestCanvas>,
    last_cursor: Option<(f64, f64)>,
    last_window_size: Option<(u32, u32)>,
    window_resize_at: Option<Instant>,
    frame_times: VecDeque<Instant>,
    fps: f32,
    procs: Vec<ProcInfo>,
    last_poll: Instant,
    console_cache: String,
    console_job: egui::text::LayoutJob,
    cmd_input: String,
    console_input: String,
    cmd_output: Arc<Mutex<String>>,
    cmd_running: Arc<Mutex<bool>>,
    status_banner: Arc<Mutex<String>>,
    ram_snapshots: Arc<Mutex<Vec<(String, usize, RamSnapshot)>>>,
    restored_vm: Arc<Mutex<Option<RestoredVm>>>,
    clipboard: ClipboardBridge,
    desktop_state: Arc<Mutex<DesktopLaunchState>>,
    desktop_running: Arc<AtomicBool>,
    force_console: bool,
    #[cfg(feature = "vulkan")]
    vk_demo: Option<(crate::vulkan::VulkanPlasmaDemo, Instant)>,
}

impl UiApp {
    fn new(vm: Arc<Vm>, config: UiConfig) -> Self {
        let show_inspector = config.show_inspector;
        let desktop_cfg = config.desktop.clone();
        let app = Self {
            vm,
            config,
            gpu: None,
            show_inspector,
            staging: Vec::with_capacity(1024 * 768 * 4),
            last_meta: None,
            guest_canvas: None,
            last_cursor: None,
            last_window_size: None,
            window_resize_at: None,
            frame_times: VecDeque::with_capacity(120),
            fps: 0.0,
            procs: Vec::new(),
            last_poll: Instant::now() - Duration::from_secs(1),
            console_cache: String::new(),
            console_job: egui::text::LayoutJob::default(),
            cmd_input: "ls -la /dev/fb0 /dev/dri /dev/input /dev/kwshm /dev/snd; uname -a"
                .to_string(),
            console_input: String::new(),
            cmd_output: Arc::new(Mutex::new(String::new())),
            cmd_running: Arc::new(Mutex::new(false)),
            status_banner: Arc::new(Mutex::new(String::new())),
            ram_snapshots: Arc::new(Mutex::new(Vec::new())),
            restored_vm: Arc::new(Mutex::new(None)),
            clipboard: ClipboardBridge::new(),
            desktop_state: Arc::new(Mutex::new(DesktopLaunchState::default())),
            desktop_running: Arc::new(AtomicBool::new(false)),
            force_console: false,
            #[cfg(feature = "vulkan")]
            vk_demo: None,
        };
        if let Some(dcfg) = desktop_cfg {
            app.spawn_wayland_desktop(dcfg);
        }
        app
    }

    fn spawn_wayland_desktop(&self, cfg: WaylandDesktopConfig) {
        if self
            .desktop_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let vm = self.vm.clone();
        let state = self.desktop_state.clone();
        let banner = self.status_banner.clone();
        let running = self.desktop_running.clone();
        {
            let mut st = state.lock().unwrap();
            st.phase = DesktopPhase::Checking;
            st.headline = "Starting Debian Wayland desktop...".to_string();
            st.log.clear();
        }
        *banner.lock().unwrap() = "Starting Wayland desktop...".to_string();
        let spawn = std::thread::Builder::new()
            .name("unkernel-ui-wayland".into())
            .spawn(move || {
                struct ResetFlag(Arc<AtomicBool>);
                impl Drop for ResetFlag {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = ResetFlag(running);

                let res = provision_and_start_wayland_desktop(&vm, &cfg, |phase, headline, log| {
                    let mut st = state.lock().unwrap();
                    st.phase = phase;
                    st.headline = headline.to_string();
                    if !log.is_empty() {
                        st.log = log.to_string();
                    }
                    *banner.lock().unwrap() = if phase == DesktopPhase::Running {
                        String::new()
                    } else {
                        headline.to_string()
                    };
                });
                if let Err(e) = res {
                    let msg = format!("{e:#}");
                    let mut st = state.lock().unwrap();
                    st.phase = DesktopPhase::Failed;
                    st.headline = "Wayland desktop startup failed".to_string();
                    st.log = msg.clone();
                    *banner.lock().unwrap() = "Wayland desktop failed (see log)".to_string();
                }
            });
        if spawn.is_err() {
            self.desktop_running.store(false, Ordering::Release);
        }
    }

    fn spawn_guest_cmd(&self, cmd: String, as_root: bool) {
        let mut running = self.cmd_running.lock().unwrap();
        if *running {
            return;
        }
        *running = true;
        drop(running);

        let vm = self.vm.clone();
        let out_arc = self.cmd_output.clone();
        let run_arc = self.cmd_running.clone();
        let banner_arc = self.status_banner.clone();
        std::thread::Builder::new()
            .name("unkernel-ui-exec".into())
            .spawn(move || {
                let t0 = Instant::now();
                let mut opts = ExecOptions::shell(&cmd);
                if as_root {
                    opts.user = Some("root".to_string());
                }
                opts.timeout_ms = Some(30_000);
                let text = match vm.exec(&opts) {
                    Ok(res) => {
                        let code = res.exit_code.unwrap_or(-1);
                        *banner_arc.lock().unwrap() =
                            format!("Command exited {code} in {} ms", t0.elapsed().as_millis());
                        let mut s = res.stdout_lossy();
                        let err = res.stderr_lossy();
                        if !err.is_empty() {
                            if !s.is_empty() && !s.ends_with('\n') {
                                s.push('\n');
                            }
                            s.push_str(&err);
                        }
                        s
                    }
                    Err(e) => {
                        *banner_arc.lock().unwrap() = format!("Exec error: {e:#}");
                        format!("error: {e:#}")
                    }
                };
                *out_arc.lock().unwrap() = text;
                *run_arc.lock().unwrap() = false;
            })
            .ok();
    }

    fn spawn_fb0_test_pattern(&self) {
        // Draws a live color gradient into /dev/fb0 at the active mode's exact dimensions
        // using pure POSIX sh + busybox awk (avoiding NUL bytes) and holds /dev/fb0 open for 8s.
        let script = r#"
if [ ! -c /dev/fb0 ]; then echo "/dev/fb0 not present"; exit 1; fi
exec 3<>/dev/fb0
IFS=, read W H < /sys/class/graphics/fb0/virtual_size 2>/dev/null || { W=1024; H=768; }
awk -v W="$W" -v H="$H" 'BEGIN{
  for (y = 0; y < H; y++) {
    row = "";
    b = 1 + int((y * 254) / (H > 1 ? H - 1 : 1));
    for (x = 0; x < W; x++) {
      r = 1 + int((x * 254) / (W > 1 ? W - 1 : 1));
      g = 1 + int(((x + y) * 254) / (W + H));
      row = row sprintf("%c%c%c%c", b, g, r, 255);
    }
    printf "%s", row;
  }
}' >&3
echo "Rendered ${W}x${H} XRGB8888 gradient to /dev/fb0 (holding 8s)..."
sleep 8
exec 3>&-
"#;
        self.spawn_guest_cmd(script.to_string(), true);
    }

    fn spawn_ram_snapshot(&self) {
        let vm = self.vm.clone();
        let snaps = self.ram_snapshots.clone();
        let banner = self.status_banner.clone();
        std::thread::Builder::new()
            .name("unkernel-ui-snapshot".into())
            .spawn(move || {
                let t0 = Instant::now();
                match vm.ram_snapshot() {
                    Ok(snap) => {
                        let bytes = snap.saved_bytes();
                        let label = format!("snap-{}", snaps.lock().unwrap().len() + 1);
                        snaps.lock().unwrap().push((label.clone(), bytes, snap));
                        *banner.lock().unwrap() = format!(
                            "Captured {label} ({:.1} MiB in {} ms)",
                            bytes as f64 / (1024.0 * 1024.0),
                            t0.elapsed().as_millis()
                        );
                    }
                    Err(e) => {
                        *banner.lock().unwrap() = format!("RAM snapshot failed: {e:#}");
                    }
                }
            })
            .ok();
    }

    fn spawn_restore_snapshot(&self, idx: usize) {
        let entry = {
            let guard = self.ram_snapshots.lock().unwrap();
            guard.get(idx).map(|(n, _, s)| (n.clone(), s.clone()))
        };
        let Some((name, snap)) = entry else {
            return;
        };
        let slot = self.restored_vm.clone();
        let banner = self.status_banner.clone();
        *banner.lock().unwrap() = format!("Restoring {name}...");
        std::thread::Builder::new()
            .name("unkernel-ui-restore".into())
            .spawn(move || {
                let t0 = Instant::now();
                match snap.restore(None, None) {
                    Ok(new_vm) => {
                        let ms = t0.elapsed().as_millis();
                        *slot.lock().unwrap() = Some(RestoredVm {
                            label: format!("{name} ({ms} ms)"),
                            vm: Arc::new(new_vm),
                        });
                    }
                    Err(e) => {
                        *banner.lock().unwrap() = format!("Restore {name} failed: {e:#}");
                    }
                }
            })
            .ok();
    }

    fn render_frame(&mut self) {
        // Hot-swap restored VM if a background RAM snapshot restore just completed.
        if let Some(RestoredVm { label, vm: new_vm }) = self.restored_vm.lock().unwrap().take() {
            #[cfg(feature = "vulkan")]
            {
                self.vk_demo = None;
            }
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.guest_blit.invalidate();
            }
            let old_vm = std::mem::replace(&mut self.vm, new_vm);
            std::thread::spawn(move || old_vm.terminate());
            self.last_poll = Instant::now() - Duration::from_secs(1);
            *self.status_banner.lock().unwrap() = format!("Restored live VM from {label}");
        }

        // Advance native Tier-3 ash Vulkan SPIR-V compute demo frame if toggled on.
        #[cfg(feature = "vulkan")]
        if let Some((ref mut demo, started)) = self.vk_demo
            && let Err(e) = demo.render_frame(started.elapsed().as_secs_f32())
        {
            *self.status_banner.lock().unwrap() = format!("Vulkan demo stopped: {e:#}");
            self.vk_demo = None;
        }

        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };

        let now = Instant::now();
        self.frame_times.push_back(now);
        while let Some(&front) = self.frame_times.front() {
            if now.duration_since(front) > Duration::from_secs(1) {
                self.frame_times.pop_front();
            } else {
                break;
            }
        }
        self.fps = self.frame_times.len() as f32;

        if now.duration_since(self.last_poll) >= Duration::from_millis(250) {
            self.last_poll = now;
            self.procs = self.vm.active_processes();
            let next_console = self.vm.console_log_snapshot();
            if next_console != self.console_cache {
                self.console_job = ansi_to_layout_job(&next_console);
                self.console_cache = next_console;
            }
        }

        let frame = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                let sz = gpu.window.inner_size();
                gpu.resize(sz.width, sz.height);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };
        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        // Window creation can enqueue several transient sizes. Preserve the boot mode
        // until the size of an actually drawable window changes.
        let size = (frame.texture.width(), frame.texture.height());
        if self
            .last_window_size
            .replace(size)
            .is_some_and(|s| s != size)
        {
            self.window_resize_at = Some(now);
        }

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unkernel-ui-encoder"),
            });

        // 1. Pull guest framebuffer / virtio-gpu / Vulkan frame & blit + cursor composite on GPU.
        let hw_cursor = self.vm.display().cursor();
        let cached_key = gpu.guest_blit.cached_frame_key();
        let frame_read = self
            .vm
            .read_frame_if_changed_into(&mut self.staging, cached_key);
        let guest_meta = frame_read.map(|(m, _)| m);
        self.last_meta = guest_meta;
        let guest_tex = if let Some((meta, changed)) = frame_read {
            gpu.guest_blit.upload_and_blit(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &mut gpu.egui_renderer,
                meta,
                changed.then_some(self.staging.as_slice()),
                hw_cursor.as_ref(),
            )
        } else {
            None
        };
        let last_cursor_pos = self.last_cursor;

        // 2. Build egui HUD & Inspector UI.
        let raw_input = gpu.egui_winit.take_egui_input(&gpu.window);
        let vm = self.vm.clone();
        let show_inspector = &mut self.show_inspector;
        let adapter_name = gpu.adapter_name.clone();
        let adapter_backend = gpu.adapter_backend.clone();
        let fps = self.fps;
        let procs = &self.procs;
        let console_job = &self.console_job;
        let cmd_input = &mut self.cmd_input;
        let console_input = &mut self.console_input;
        let cmd_output_text = self.cmd_output.lock().unwrap().clone();
        let cmd_running = *self.cmd_running.lock().unwrap();
        let banner_text = self.status_banner.lock().unwrap().clone();
        let snap_summary: Vec<(String, usize)> = self
            .ram_snapshots
            .lock()
            .unwrap()
            .iter()
            .map(|(n, b, _)| (n.clone(), *b))
            .collect();
        #[cfg(feature = "vulkan")]
        let vk_demo_active = self.vk_demo.is_some();

        let mut action_run_cmd: Option<String> = None;
        let mut action_fb_test = false;
        #[cfg(feature = "vulkan")]
        let mut action_toggle_vk_demo = false;
        let mut action_snapshot = false;
        let mut action_restore_snap: Option<usize> = None;
        let mut action_resize: Option<(u32, u32)> = None;
        let mut action_clip_push = false;
        let mut action_clip_pull = false;
        let clip_status = self.clipboard.status();
        let clip_auto_sync = &mut self.clipboard.auto_sync;
        let desktop_snapshot = self.desktop_state.lock().unwrap().clone();
        let has_desktop_cfg = self.config.desktop.is_some();
        let force_console = &mut self.force_console;
        let mut action_retry_desktop = false;
        // A window drag can generate dozens of sizes. Negotiate the settled drawable area once.
        let fit_window = self
            .window_resize_at
            .is_some_and(|t| now.duration_since(t) >= Duration::from_millis(200));
        let mut window_mode = None;
        let mut new_canvas = None;

        let full_output = gpu.egui_ctx.run_ui(raw_input, |ui| {
            // Top HUD bar
            egui::Panel::top("unkernel_hud").show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong("unkernel-rs");
                    ui.separator();

                    let paused = vm.is_paused();
                    let status_color = if paused {
                        egui::Color32::from_rgb(245, 158, 11)
                    } else {
                        egui::Color32::from_rgb(34, 197, 94)
                    };
                    ui.colored_label(status_color, if paused { "● PAUSED" } else { "● RUNNING" });
                    if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                        if paused {
                            vm.resume();
                        } else {
                            vm.pause();
                        }
                    }

                    if ui.button("RAM Snapshot").clicked() {
                        action_snapshot = true;
                    }
                    if ui
                        .add_enabled(!cmd_running, egui::Button::new("FB0 Test Pattern"))
                        .clicked()
                    {
                        action_fb_test = true;
                    }
                    #[cfg(feature = "vulkan")]
                    if vm.vulkan().is_some() {
                        let label = if vk_demo_active {
                            "Stop Vulkan Demo"
                        } else {
                            "Vulkan SPIR-V Demo"
                        };
                        if ui.selectable_label(vk_demo_active, label).clicked() {
                            action_toggle_vk_demo = true;
                        }
                    }

                    let snd = vm.sound();
                    if snd.is_enabled() {
                        let muted = snd.is_muted();
                        let label = if muted { "Audio: Muted" } else { "Audio: ON" };
                        if ui.selectable_label(!muted, label).clicked() {
                            snd.set_muted(!muted);
                        }
                    }

                    ui.separator();
                    let wanted = vm.display().wanted_size();
                    egui::ComboBox::from_id_salt("res_preset")
                        .selected_text(format!("{}x{}", wanted.width, wanted.height))
                        .show_ui(ui, |ui| {
                            for &(w, h) in &[
                                (640, 480),
                                (800, 600),
                                (1024, 768),
                                (1280, 720),
                                (1600, 900),
                                (1920, 1080),
                            ] {
                                if ui
                                    .selectable_label(
                                        wanted.width == w && wanted.height == h,
                                        format!("{w}x{h}"),
                                    )
                                    .clicked()
                                {
                                    action_resize = Some((w, h));
                                }
                            }
                        });

                    ui.separator();
                    let src_badge = match guest_meta.map(|m| m.source) {
                        Some(DisplaySourceKind::VulkanPresent) => "Vulkan (ash)",
                        Some(DisplaySourceKind::VirtioGpu) => "virtio-gpu",
                        Some(DisplaySourceKind::Framebuffer) => "/dev/fb0",
                        None if has_desktop_cfg
                            && matches!(
                                desktop_snapshot.phase,
                                DesktopPhase::Checking
                                    | DesktopPhase::Installing
                                    | DesktopPhase::Starting
                            ) =>
                        {
                            "Wayland (starting...)"
                        }
                        None => "Console (hvc0)",
                    };
                    ui.label(format!("Source: {src_badge}"));
                    ui.separator();
                    ui.label(format!("{fps:.0} FPS · {adapter_backend}"));
                    if !banner_text.is_empty() {
                        ui.separator();
                        ui.weak(&banner_text);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.toggle_value(show_inspector, "Inspector (F12)");
                        if guest_tex.is_some() || has_desktop_cfg {
                            let label = if *force_console { "Desktop" } else { "Console" };
                            if ui.selectable_label(*force_console, label).clicked() {
                                *force_console = !*force_console;
                            }
                        }
                    });
                });
            });

            // Right live inspector panel
            if *show_inspector {
                egui::Panel::right("unkernel_inspector")
                    .default_size(360.0)
                    .resizable(true)
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            ui.heading("Host & Guest Telemetry");
                            let timings = vm.timings();
                            let jit = vm.jit_stats();
                            let disp_stats = vm.display().stats();
                            let inp_state = vm.input().state();
                            let inp_stats = vm.input().stats();

                            egui::Grid::new("telemetry_grid")
                                .num_columns(2)
                                .spacing([12.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label("GPU Renderer");
                                    ui.label(format!("{adapter_name} ({adapter_backend})"));
                                    ui.end_row();

                                    ui.label("vCPUs / Boot");
                                    ui.label(format!(
                                        "{} vCPU · {} ms",
                                        timings.cpus, timings.total_boot_ms
                                    ));
                                    ui.end_row();

                                    ui.label("Peak Host RSS");
                                    ui.label(format!("{:.1} MiB", peak_rss_mib()));
                                    ui.end_row();

                                    ui.label("Guest JIT");
                                    ui.label(format!(
                                        "{} blocks ({:.1} ms)",
                                        jit.compiled, jit.compile_ms
                                    ));
                                    ui.end_row();

                                    ui.label("Display");
                                    ui.label(format!(
                                        "attaches={} flushes={} vk={}",
                                        disp_stats.attaches,
                                        disp_stats.scanout_flushes,
                                        disp_stats.vulkan_presents
                                    ));
                                    ui.end_row();

                                    if let Some(gpu_dev) = vm.virtio_gpu() {
                                        let gs = gpu_dev.stats();
                                        let cur_str = match &hw_cursor {
                                            Some(c) => format!(
                                                "cur={}x{}@({},{})",
                                                c.image.width, c.image.height, c.x, c.y
                                            ),
                                            None => format!("cur=off ({})", gs.cursor_cmds),
                                        };
                                        ui.label("virtio-gpu");
                                        ui.label(format!(
                                            "cmds={} xfers={} ({:.1} MiB) · {cur_str}",
                                            gs.commands,
                                            gs.transfers,
                                            gs.transfer_bytes as f64 / (1024.0 * 1024.0)
                                        ));
                                        ui.end_row();
                                    }

                                    ui.label("Input (evdev)");
                                    ui.label(format!(
                                        "kbd:{} mouse:{} tab:{} (ev={})",
                                        if inp_state.keyboard { "ON" } else { "-" },
                                        if inp_state.mouse { "ON" } else { "-" },
                                        if inp_state.tablet { "ON" } else { "-" },
                                        inp_stats.delivered
                                    ));
                                    ui.end_row();

                                    let shm_stats = vm.shm().stats();
                                    ui.label("SharedMem (kwshm)");
                                    ui.label(format!(
                                        "{} · exports={} rw={}K/{}K",
                                        if shm_stats.probed { "ACTIVE" } else { "off" },
                                        shm_stats.exports,
                                        shm_stats.bytes_read / 1024,
                                        shm_stats.bytes_written / 1024
                                    ));
                                    ui.end_row();

                                    let snd = vm.sound();
                                    if snd.is_enabled() {
                                        let st = snd.state();
                                        let ss = snd.stats();
                                        let mode_str = match (st.playing, st.open, st.format) {
                                            (true, _, Some(f)) => format!(
                                                "PLAYING {}Hz {}ch {}",
                                                f.rate,
                                                f.channels,
                                                f.format_label()
                                            ),
                                            (false, true, Some(f)) => format!(
                                                "OPEN {}Hz {}ch {}",
                                                f.rate,
                                                f.channels,
                                                f.format_label()
                                            ),
                                            (false, true, None) => "OPEN".to_string(),
                                            _ if ss.probed => {
                                                format!("IDLE (frames={})", ss.frames)
                                            }
                                            _ => "pending".to_string(),
                                        };
                                        ui.label("Audio (kwsnd)");
                                        ui.label(mode_str);
                                        ui.end_row();
                                    }
                                });

                            let snd = vm.sound();
                            if snd.is_enabled() {
                                ui.horizontal(|ui| {
                                    let mut muted = snd.is_muted();
                                    if ui.checkbox(&mut muted, "Mute").changed() {
                                        snd.set_muted(muted);
                                    }
                                    let mut vol_pct = (snd.volume() * 100.0).round() as u32;
                                    if ui
                                        .add(egui::Slider::new(&mut vol_pct, 0..=100).suffix("%"))
                                        .changed()
                                    {
                                        snd.set_volume(vol_pct as f32 / 100.0);
                                    }
                                });
                                let peak = snd.peak_level();
                                ui.add(
                                    egui::ProgressBar::new(peak)
                                        .desired_height(6.0)
                                        .animate(false),
                                );
                            }

                            ui.separator();
                            ui.heading("Clipboard (Host ↔ Guest)");
                            ui.horizontal_wrapped(|ui| {
                                if ui.button("Paste → Guest").clicked() {
                                    action_clip_push = true;
                                }
                                if ui.button("Copy ← Guest").clicked() {
                                    action_clip_pull = true;
                                }
                                ui.checkbox(clip_auto_sync, "Auto-sync");
                            });
                            ui.weak(&clip_status);

                            #[cfg(feature = "vulkan")]
                            if let Some(vk) = vm.vulkan() {
                                ui.separator();
                                ui.heading("Native Vulkan (Tier 3 ash)");
                                let info = vk.adapter_info();
                                let vs = vk.stats();
                                ui.label(format!(
                                    "{} · Vulkan {} (sg={})",
                                    info.device_name, info.api_version, info.subgroup_size
                                ));
                                ui.weak(format!(
                                    "conns={} submits={} draws={} dispatches={} presents={} shaders={} pipes={}",
                                    vs.active_connections,
                                    vs.submits,
                                    vs.draws,
                                    vs.dispatches,
                                    vs.presents,
                                    vs.shaders,
                                    vs.pipelines
                                ));
                            }

                            if !snap_summary.is_empty() {
                                ui.separator();
                                ui.heading("RAM Snapshots");
                                for (idx, (name, bytes)) in snap_summary.iter().enumerate() {
                                    ui.horizontal(|ui| {
                                        ui.label(format!(
                                            "• {name} ({:.1} MiB)",
                                            *bytes as f64 / (1024.0 * 1024.0)
                                        ));
                                        if ui.small_button("Restore").clicked() {
                                            action_restore_snap = Some(idx);
                                        }
                                    });
                                }
                            }

                            ui.separator();
                            ui.heading(format!("Live VMI Processes ({})", procs.len()));
                            if procs.is_empty() {
                                ui.weak("VMI idle or uncalibrated");
                            } else {
                                egui::Grid::new("vmi_procs_grid")
                                    .striped(true)
                                    .num_columns(3)
                                    .show(ui, |ui| {
                                        ui.strong("PID");
                                        ui.strong("PPID");
                                        ui.strong("COMM");
                                        ui.end_row();
                                        for p in procs {
                                            ui.label(format!("{}", p.pid));
                                            ui.label(format!("{}", p.ppid));
                                            ui.monospace(&p.comm);
                                            ui.end_row();
                                        }
                                    });
                            }

                            ui.separator();
                            ui.heading("Guest Command Runner");
                            ui.horizontal(|ui| {
                                let resp = ui.text_edit_singleline(cmd_input);
                                let enter =
                                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                if (ui.add_enabled(!cmd_running, egui::Button::new("Run")).clicked()
                                    || enter)
                                    && !cmd_input.trim().is_empty()
                                {
                                    action_run_cmd = Some(cmd_input.clone());
                                }
                            });
                            if cmd_running {
                                ui.weak("Running command in guest...");
                            }
                            if !cmd_output_text.is_empty() {
                                egui::ScrollArea::vertical()
                                    .id_salt("cmd_out_scroll")
                                    .max_height(180.0)
                                    .show(ui, |ui| {
                                        ui.add(
                                            egui::TextEdit::multiline(&mut cmd_output_text.as_str())
                                                .font(egui::TextStyle::Monospace)
                                                .desired_width(f32::INFINITY),
                                        );
                                    });
                            }
                        });
                    });
            }

            // Central guest display / desktop startup / fallback console canvas
            let show_desktop_frame = guest_tex.is_some() && !*force_console;
            let central_frame = if show_desktop_frame {
                egui::Frame::NONE.fill(egui::Color32::from_rgb(15, 18, 24))
            } else {
                egui::Frame::central_panel(ui.style())
            };
            egui::CentralPanel::default()
                .frame(central_frame)
                .show(ui, |ui| {
                    if fit_window {
                        let pixels = ui.available_size() * ui.ctx().pixels_per_point();
                        if pixels.x >= 64.0 && pixels.y >= 64.0 {
                            window_mode = Some((pixels.x.round() as u32, pixels.y.round() as u32));
                        }
                    }
                    if let Some((tex_id, [w, h])) = guest_tex
                        && !*force_console
                    {
                        let canvas = GuestCanvas::fit(ui, w, h);
                        egui::Image::new((tex_id, canvas.rect.size())).paint_at(ui, canvas.rect);
                        let hide_host_cursor = guest_meta
                            .is_some_and(|m| m.source == DisplaySourceKind::VirtioGpu)
                            && hw_cursor.is_some()
                            && last_cursor_pos
                                .is_some_and(|pt| canvas.pointer_at(ui.ctx(), pt).is_some());
                        if hide_host_cursor {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                        }
                        new_canvas = Some(canvas);
                    } else if has_desktop_cfg
                        && !*force_console
                        && desktop_snapshot.phase != DesktopPhase::Idle
                    {
                        ui.vertical_centered(|ui| {
                            ui.add_space((ui.available_height() * 0.14).max(24.0));
                            egui::Frame::new()
                                .fill(egui::Color32::from_rgb(22, 27, 34))
                                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(48, 54, 61)))
                                .inner_margin(egui::Margin::same(20))
                                .corner_radius(8.0)
                                .show(ui, |ui| {
                                    ui.set_max_width(720.0);
                                    ui.horizontal(|ui| {
                                        if desktop_snapshot.phase != DesktopPhase::Failed {
                                            ui.spinner();
                                        }
                                        ui.heading(&desktop_snapshot.headline);
                                    });
                                    ui.add_space(6.0);
                                    match desktop_snapshot.phase {
                                        DesktopPhase::Installing => {
                                            ui.weak(
                                                "Downloading and installing Sway, Thunar, Foot, clipboard, audio, and Vulkan tools onto your persistent Debian disk. Future launches boot straight into the desktop in ~2 seconds.",
                                            );
                                        }
                                        DesktopPhase::Failed => {
                                            ui.colored_label(
                                                egui::Color32::from_rgb(248, 81, 73),
                                                "Could not start the Wayland desktop. Review the log below, retry, or switch to the hvc0 console.",
                                            );
                                        }
                                        _ => {
                                            ui.weak(
                                                "Connecting Wayland (Sway) to virtio-gpu (/dev/dri/card0), hardware cursor, audio, and native Vulkan...",
                                            );
                                        }
                                    }
                                    if !desktop_snapshot.log.is_empty() {
                                        ui.add_space(10.0);
                                        egui::Frame::new()
                                            .fill(egui::Color32::from_rgb(13, 17, 23))
                                            .inner_margin(egui::Margin::same(10))
                                            .corner_radius(4.0)
                                            .show(ui, |ui| {
                                                egui::ScrollArea::vertical()
                                                    .id_salt("desktop_setup_log")
                                                    .stick_to_bottom(true)
                                                    .max_height(260.0)
                                                    .show(ui, |ui| {
                                                        ui.set_min_width(ui.available_width());
                                                        ui.add(
                                                            egui::Label::new(
                                                                egui::RichText::new(
                                                                    &desktop_snapshot.log,
                                                                )
                                                                .monospace()
                                                                .size(12.0),
                                                            )
                                                            .selectable(true)
                                                            .wrap(),
                                                        );
                                                    });
                                            });
                                    }
                                    ui.add_space(12.0);
                                    ui.horizontal(|ui| {
                                        if desktop_snapshot.phase == DesktopPhase::Failed
                                            && ui.button("Retry Wayland Desktop").clicked()
                                        {
                                            action_retry_desktop = true;
                                        }
                                        if ui.button("Show Console (hvc0)").clicked() {
                                            *force_console = true;
                                        }
                                    });
                                });
                        });
                    } else {
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                ui.heading("Guest Console (hvc0)");
                                if guest_tex.is_some() {
                                    if ui.button("Back to Desktop").clicked() {
                                        *force_console = false;
                                    }
                                } else if has_desktop_cfg {
                                    if ui.button("Launch Wayland Desktop").clicked() {
                                        *force_console = false;
                                        action_retry_desktop = true;
                                    }
                                } else {
                                    ui.weak(
                                        "— Click \"Vulkan SPIR-V Demo\" or \"FB0 Test Pattern\" above, or run any DRM/FB/Vulkan guest app",
                                    );
                                }
                            });
                            ui.separator();
                            egui::Frame::new()
                                .fill(egui::Color32::from_rgb(13, 17, 23))
                                .inner_margin(egui::Margin::same(8))
                                .corner_radius(4.0)
                                .show(ui, |ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt("console_scroll")
                                        .stick_to_bottom(true)
                                        .max_height((ui.available_height() - 42.0).max(120.0))
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());
                                            ui.add(
                                                egui::Label::new(console_job.clone())
                                                    .selectable(true)
                                                    .wrap(),
                                            );
                                        });
                                });
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.monospace("hvc0>");
                                let r = ui.add(
                                    egui::TextEdit::singleline(console_input)
                                        .font(egui::TextStyle::Monospace)
                                        .desired_width((ui.available_width() - 180.0).max(160.0)),
                                );
                                let enter = r.lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                if enter || ui.button("Send").clicked() {
                                    let mut line = std::mem::take(console_input);
                                    line.push('\n');
                                    vm.push_console_input(line.as_bytes());
                                    r.request_focus();
                                }
                                if ui.button("Ctrl+C").clicked() {
                                    vm.push_console_input(&[0x03]);
                                }
                                if ui.button("Ctrl+D").clicked() {
                                    vm.push_console_input(&[0x04]);
                                }
                            });
                        });
                    }
                });
        });

        self.guest_canvas = new_canvas;
        gpu.egui_winit
            .handle_platform_output(&gpu.window, full_output.platform_output);

        // 3. Upload egui textures & render egui overlay to swapchain.
        let tris = gpu
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                gpu.egui_renderer
                    .update_texture(&gpu.device, &gpu.queue, *id, delta);
            }
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [gpu.surface_config.width, gpu.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        let extra_cmds = gpu.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("unkernel-egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.06,
                            g: 0.07,
                            b: 0.09,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            gpu.egui_renderer
                .render(&mut rpass_static, &tris, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            gpu.egui_renderer.free_texture(id);
        }

        gpu.queue.submit(
            extra_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        gpu.queue.present(frame);

        // Execute deferred UI actions outside borrow of `self.gpu`.
        if action_retry_desktop && let Some(dcfg) = self.config.desktop.clone() {
            self.spawn_wayland_desktop(dcfg);
        }
        if let Some(cmd) = action_run_cmd {
            self.spawn_guest_cmd(cmd, false);
        }
        if action_fb_test {
            #[cfg(feature = "vulkan")]
            {
                self.vk_demo = None;
                self.vm.display().clear_vulkan_frame();
            }
            self.spawn_fb0_test_pattern();
        }
        #[cfg(feature = "vulkan")]
        if action_toggle_vk_demo {
            if self.vk_demo.is_some() {
                self.vk_demo = None;
                self.vm.display().clear_vulkan_frame();
                *self.status_banner.lock().unwrap() = "Vulkan SPIR-V demo stopped".to_string();
            } else if let Some(vk) = self.vm.vulkan() {
                let wanted = self.vm.display().wanted_size();
                match vk.create_plasma_demo(wanted.width.min(1280), wanted.height.min(720)) {
                    Ok(demo) => {
                        let (w, h) = demo.dimensions();
                        self.vk_demo = Some((demo, Instant::now()));
                        *self.status_banner.lock().unwrap() = format!(
                            "Running native ash Vulkan SPIR-V compute ({w}x{h} on {})",
                            vk.adapter_info().device_name
                        );
                    }
                    Err(e) => {
                        *self.status_banner.lock().unwrap() =
                            format!("Vulkan SPIR-V demo error: {e:#}");
                    }
                }
            }
        }
        if action_snapshot {
            self.spawn_ram_snapshot();
        }
        if let Some(idx) = action_restore_snap {
            self.spawn_restore_snapshot(idx);
        }
        if action_clip_push {
            self.clipboard.sync_host_to_guest(
                &self.vm,
                &self.status_banner,
                true,
                self.last_meta.is_none(),
            );
        }
        if action_clip_pull {
            self.clipboard
                .sync_guest_to_host(&self.vm, &self.status_banner, true);
        }
        if fit_window || action_resize.is_some() {
            self.window_resize_at = None;
        }
        if let Some((w, h)) = action_resize.or(window_mode) {
            self.vm.resize_display(DisplaySize {
                width: w,
                height: h,
                dpi: Some(96),
            });
        }
    }

    fn guest_pointer(&self) -> Option<(f32, f32)> {
        self.guest_canvas?
            .pointer_at(&self.gpu.as_ref()?.egui_ctx, self.last_cursor?)
    }
}

impl ApplicationHandler for UiApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(&self.config.title)
            .with_inner_size(LogicalSize::new(
                self.config.window_width,
                self.config.window_height,
            ));
        match event_loop.create_window(attrs) {
            Ok(win) => {
                let win = Arc::new(win);
                match GpuState::new(win) {
                    Ok(gpu) => {
                        self.gpu = Some(gpu);
                    }
                    Err(e) => {
                        eprintln!("[unkernel-rs ui] GPU initialization failed: {e:#}");
                        event_loop.exit();
                    }
                }
            }
            Err(e) => {
                eprintln!("[unkernel-rs ui] create window failed: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let mut egui_wants_kb = false;
        if let Some(gpu) = self.gpu.as_mut() {
            let _ = gpu.egui_winit.on_window_event(&gpu.window, &event);
            egui_wants_kb = gpu.egui_ctx.egui_wants_keyboard_input();
        }

        match event {
            WindowEvent::CloseRequested => {
                self.vm.input().release_all();
                event_loop.exit();
            }
            WindowEvent::Focused(true) => {
                if self.clipboard.auto_sync && self.last_meta.is_some() {
                    self.clipboard
                        .sync_host_to_guest(&self.vm, &self.status_banner, false, false);
                }
            }
            WindowEvent::Focused(false) => {
                self.vm.input().release_all();
                self.last_cursor = None;
                if self.clipboard.auto_sync && self.last_meta.is_some() {
                    self.clipboard
                        .sync_guest_to_host(&self.vm, &self.status_banner, false);
                }
            }
            WindowEvent::CursorLeft { .. } => self.last_cursor = None,
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = self.gpu.as_mut()
                    && new_size.width > 0
                    && new_size.height > 0
                    && (new_size.width, new_size.height)
                        != (gpu.surface_config.width, gpu.surface_config.height)
                {
                    gpu.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::KeyboardInput { event: ke, .. } => {
                if let PhysicalKey::Code(KeyCode::F12) = ke.physical_key
                    && ke.state == ElementState::Pressed
                    && !ke.repeat
                {
                    self.show_inspector = !self.show_inspector;
                    return;
                }
                if !egui_wants_kb
                    && (!self.force_console || ke.state == ElementState::Released)
                    && let PhysicalKey::Code(code) = ke.physical_key
                    && let Some(linux_code) = keycode_to_linux(code)
                {
                    self.vm
                        .input()
                        .key(linux_code, ke.state == ElementState::Pressed);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let previous = self.last_cursor.replace((position.x, position.y));
                if let Some((nx, ny)) = self.guest_pointer() {
                    let inp = self.vm.input();
                    if inp.state().tablet {
                        inp.move_abs(nx, ny);
                    } else if let Some((lx, ly)) = previous {
                        inp.move_rel(
                            (position.x - lx).round() as i32,
                            (position.y - ly).round() as i32,
                        );
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                let btn = match button {
                    MouseButton::Left => Some(BTN_LEFT),
                    MouseButton::Right => Some(BTN_RIGHT),
                    MouseButton::Middle => Some(BTN_MIDDLE),
                    _ => None,
                };
                if let Some(b) = btn {
                    let inp = self.vm.input();
                    if !down {
                        // Finish a guest drag even if the pointer was released over the HUD.
                        // Each device only releases buttons it actually pressed.
                        inp.tablet_button(b, false);
                        inp.mouse_button(b, false);
                    } else if let Some((nx, ny)) = self.guest_pointer() {
                        if inp.state().tablet {
                            inp.move_abs(nx, ny);
                            inp.tablet_button(b, true);
                        } else {
                            inp.mouse_button(b, true);
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } if self.guest_pointer().is_some() => {
                let clicks = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y.round() as i32,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 32.0).round() as i32,
                };
                if clicks != 0 {
                    self.vm.input().wheel(clicks);
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let interval = Duration::from_secs_f64(1.0 / self.config.target_fps.max(1) as f64);
        event_loop.set_control_flow(ControlFlow::WaitUntil(Instant::now() + interval));
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}

/// Map a `winit` physical key code to a Linux evdev keycode (`<linux/input-event-codes.h>`).
pub fn keycode_to_linux(code: KeyCode) -> Option<u16> {
    Some(match code {
        KeyCode::Escape => 1,
        KeyCode::Digit1 => 2,
        KeyCode::Digit2 => 3,
        KeyCode::Digit3 => 4,
        KeyCode::Digit4 => 5,
        KeyCode::Digit5 => 6,
        KeyCode::Digit6 => 7,
        KeyCode::Digit7 => 8,
        KeyCode::Digit8 => 9,
        KeyCode::Digit9 => 10,
        KeyCode::Digit0 => 11,
        KeyCode::Minus => 12,
        KeyCode::Equal => 13,
        KeyCode::Backspace => 14,
        KeyCode::Tab => 15,
        KeyCode::KeyQ => 16,
        KeyCode::KeyW => 17,
        KeyCode::KeyE => 18,
        KeyCode::KeyR => 19,
        KeyCode::KeyT => 20,
        KeyCode::KeyY => 21,
        KeyCode::KeyU => 22,
        KeyCode::KeyI => 23,
        KeyCode::KeyO => 24,
        KeyCode::KeyP => 25,
        KeyCode::BracketLeft => 26,
        KeyCode::BracketRight => 27,
        KeyCode::Enter => 28,
        KeyCode::ControlLeft => 29,
        KeyCode::KeyA => 30,
        KeyCode::KeyS => 31,
        KeyCode::KeyD => 32,
        KeyCode::KeyF => 33,
        KeyCode::KeyG => 34,
        KeyCode::KeyH => 35,
        KeyCode::KeyJ => 36,
        KeyCode::KeyK => 37,
        KeyCode::KeyL => 38,
        KeyCode::Semicolon => 39,
        KeyCode::Quote => 40,
        KeyCode::Backquote => 41,
        KeyCode::ShiftLeft => 42,
        KeyCode::Backslash => 43,
        KeyCode::KeyZ => 44,
        KeyCode::KeyX => 45,
        KeyCode::KeyC => 46,
        KeyCode::KeyV => 47,
        KeyCode::KeyB => 48,
        KeyCode::KeyN => 49,
        KeyCode::KeyM => 50,
        KeyCode::Comma => 51,
        KeyCode::Period => 52,
        KeyCode::Slash => 53,
        KeyCode::ShiftRight => 54,
        KeyCode::NumpadMultiply => 55,
        KeyCode::AltLeft => 56,
        KeyCode::Space => 57,
        KeyCode::CapsLock => 58,
        KeyCode::F1 => 59,
        KeyCode::F2 => 60,
        KeyCode::F3 => 61,
        KeyCode::F4 => 62,
        KeyCode::F5 => 63,
        KeyCode::F6 => 64,
        KeyCode::F7 => 65,
        KeyCode::F8 => 66,
        KeyCode::F9 => 67,
        KeyCode::F10 => 68,
        KeyCode::NumLock => 69,
        KeyCode::ScrollLock => 70,
        KeyCode::Numpad7 => 71,
        KeyCode::Numpad8 => 72,
        KeyCode::Numpad9 => 73,
        KeyCode::NumpadSubtract => 74,
        KeyCode::Numpad4 => 75,
        KeyCode::Numpad5 => 76,
        KeyCode::Numpad6 => 77,
        KeyCode::NumpadAdd => 78,
        KeyCode::Numpad1 => 79,
        KeyCode::Numpad2 => 80,
        KeyCode::Numpad3 => 81,
        KeyCode::Numpad0 => 82,
        KeyCode::NumpadDecimal => 83,
        KeyCode::IntlBackslash => 86,
        KeyCode::F11 => 87,
        KeyCode::F12 => 88,
        KeyCode::NumpadEnter => 96,
        KeyCode::ControlRight => 97,
        KeyCode::NumpadDivide => 98,
        KeyCode::PrintScreen => 99,
        KeyCode::AltRight => 100,
        KeyCode::Home => 102,
        KeyCode::ArrowUp => 103,
        KeyCode::PageUp => 104,
        KeyCode::ArrowLeft => 105,
        KeyCode::ArrowRight => 106,
        KeyCode::End => 107,
        KeyCode::ArrowDown => 108,
        KeyCode::PageDown => 109,
        KeyCode::Insert => 110,
        KeyCode::Delete => 111,
        KeyCode::SuperLeft => 125,
        KeyCode::SuperRight => 126,
        KeyCode::ContextMenu => 127,
        _ => return None,
    })
}

/// Load native OS UI + monospace + symbol fonts into `egui` (`egui 0.38` ships with no
/// bundled default fonts by default, so registering system TTFs avoids missing-glyph tofu boxes).
fn build_system_font_definitions() -> egui::FontDefinitions {
    let mut defs = egui::FontDefinitions::default();

    #[cfg(target_os = "windows")]
    let (prop_candidates, mono_candidates, sym_candidates): (&[&str], &[&str], &[&str]) = (
        &["segoeui.ttf", "arial.ttf", "tahoma.ttf", "calibri.ttf"],
        &["consola.ttf", "CascadiaMono.ttf", "lucon.ttf", "cour.ttf"],
        &["seguisym.ttf"],
    );

    #[cfg(target_os = "macos")]
    let (prop_candidates, mono_candidates, sym_candidates): (&[&str], &[&str], &[&str]) = (
        &[
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ],
        &[
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Monaco.ttf",
        ],
        &["/System/Library/Fonts/Apple Symbols.ttf"],
    );

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let (prop_candidates, mono_candidates, sym_candidates): (&[&str], &[&str], &[&str]) = (
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        ],
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
            "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
        ],
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ],
    );

    let load_first = |candidates: &[&str]| -> Option<Vec<u8>> {
        #[cfg(target_os = "windows")]
        let win_fonts = std::path::PathBuf::from(
            std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string()),
        )
        .join("Fonts");

        for &cand in candidates {
            #[cfg(target_os = "windows")]
            let path = win_fonts.join(cand);
            #[cfg(not(target_os = "windows"))]
            let path = std::path::PathBuf::from(cand);

            if let Ok(bytes) = std::fs::read(&path)
                && !bytes.is_empty()
            {
                return Some(bytes);
            }
        }
        None
    };

    let has_prop = if let Some(bytes) = load_first(prop_candidates) {
        defs.font_data.insert(
            "sys-proportional".to_string(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        true
    } else {
        false
    };
    let has_mono = if let Some(bytes) = load_first(mono_candidates) {
        defs.font_data.insert(
            "sys-monospace".to_string(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        true
    } else {
        false
    };
    let has_sym = if let Some(bytes) = load_first(sym_candidates) {
        defs.font_data.insert(
            "sys-symbols".to_string(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        true
    } else {
        false
    };

    if let Some(prop_list) = defs.families.get_mut(&egui::FontFamily::Proportional) {
        if has_prop {
            prop_list.insert(0, "sys-proportional".to_string());
        } else if has_mono {
            prop_list.insert(0, "sys-monospace".to_string());
        }
        if has_sym {
            prop_list.push("sys-symbols".to_string());
        }
    }
    if let Some(mono_list) = defs.families.get_mut(&egui::FontFamily::Monospace) {
        if has_mono {
            mono_list.insert(0, "sys-monospace".to_string());
        } else if has_prop {
            mono_list.insert(0, "sys-proportional".to_string());
        }
        if has_sym {
            mono_list.push("sys-symbols".to_string());
        }
    }
    defs
}

fn install_system_fonts(ctx: &egui::Context) {
    ctx.set_fonts(build_system_font_definitions());
}

/// Convert raw guest serial/PTY bytes containing ANSI SGR color codes (`ESC[...m`) and
/// VT100 control sequences (`ESC[6n`, OSC, `\r`) into a syntax-colored `egui::text::LayoutJob`.
fn ansi_to_layout_job(raw: &str) -> egui::text::LayoutJob {
    const DEFAULT_FG: egui::Color32 = egui::Color32::from_rgb(218, 224, 232);
    const PALETTE_16: [egui::Color32; 16] = [
        egui::Color32::from_rgb(36, 41, 47),    // 0 black
        egui::Color32::from_rgb(248, 81, 73),   // 1 red
        egui::Color32::from_rgb(63, 185, 80),   // 2 green
        egui::Color32::from_rgb(210, 153, 34),  // 3 yellow
        egui::Color32::from_rgb(88, 166, 255),  // 4 blue
        egui::Color32::from_rgb(188, 140, 255), // 5 magenta
        egui::Color32::from_rgb(57, 197, 207),  // 6 cyan
        egui::Color32::from_rgb(201, 209, 217), // 7 white
        egui::Color32::from_rgb(110, 118, 129), // 8 bright black
        egui::Color32::from_rgb(255, 123, 114), // 9 bright red
        egui::Color32::from_rgb(86, 211, 100),  // 10 bright green
        egui::Color32::from_rgb(227, 179, 65),  // 11 bright yellow
        egui::Color32::from_rgb(121, 192, 255), // 12 bright blue
        egui::Color32::from_rgb(210, 168, 255), // 13 bright magenta
        egui::Color32::from_rgb(86, 212, 221),  // 14 bright cyan
        egui::Color32::from_rgb(240, 246, 252), // 15 bright white
    ];

    fn color_256(n: u32) -> egui::Color32 {
        match n {
            0..=15 => PALETTE_16[n as usize],
            16..=231 => {
                let idx = n - 16;
                let r = idx / 36;
                let g = (idx % 36) / 6;
                let b = idx % 6;
                let to_u8 = |v: u32| if v == 0 { 0 } else { (55 + v * 40) as u8 };
                egui::Color32::from_rgb(to_u8(r), to_u8(g), to_u8(b))
            }
            232..=255 => {
                let v = (8 + (n - 232) * 10) as u8;
                egui::Color32::from_rgb(v, v, v)
            }
            _ => DEFAULT_FG,
        }
    }

    let mut job = egui::text::LayoutJob::default();
    let mut fg = DEFAULT_FG;
    let mut bg = egui::Color32::TRANSPARENT;
    let mut bold = false;
    let mut underline = false;
    let mut italic = false;

    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut seg = String::new();

    let flush = |job: &mut egui::text::LayoutJob,
                 seg: &mut String,
                 fg: egui::Color32,
                 bg: egui::Color32,
                 bold: bool,
                 underline: bool,
                 italic: bool| {
        if seg.is_empty() {
            return;
        }
        let color = if bold && fg == DEFAULT_FG {
            egui::Color32::from_rgb(245, 248, 252)
        } else {
            fg
        };
        let mut fmt = egui::TextFormat {
            font_id: egui::FontId::monospace(13.0),
            color,
            background: bg,
            italics: italic,
            ..Default::default()
        };
        if underline {
            fmt.underline = egui::Stroke::new(1.0, color);
        }
        job.append(seg, 0.0, fmt);
        seg.clear();
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b == 0x1b {
            flush(&mut job, &mut seg, fg, bg, bold, underline, italic);
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'[' => {
                    // CSI sequence: ESC [ params... final_byte (0x40..=0x7e)
                    i += 1;
                    let start = i;
                    while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() {
                        let final_b = bytes[i];
                        let params = &raw[start..i];
                        i += 1;
                        if final_b == b'm' {
                            let nums: Vec<u32> = if params.is_empty() {
                                vec![0]
                            } else {
                                params
                                    .split(';')
                                    .map(|p| p.parse::<u32>().unwrap_or(0))
                                    .collect()
                            };
                            let mut k = 0;
                            while k < nums.len() {
                                match nums[k] {
                                    0 => {
                                        fg = DEFAULT_FG;
                                        bg = egui::Color32::TRANSPARENT;
                                        bold = false;
                                        underline = false;
                                        italic = false;
                                    }
                                    1 => bold = true,
                                    3 => italic = true,
                                    4 => underline = true,
                                    22 => bold = false,
                                    23 => italic = false,
                                    24 => underline = false,
                                    30..=37 => fg = PALETTE_16[(nums[k] - 30) as usize],
                                    39 => fg = DEFAULT_FG,
                                    40..=47 => bg = PALETTE_16[(nums[k] - 40) as usize],
                                    49 => bg = egui::Color32::TRANSPARENT,
                                    90..=97 => fg = PALETTE_16[(nums[k] - 90 + 8) as usize],
                                    100..=107 => bg = PALETTE_16[(nums[k] - 100 + 8) as usize],
                                    38 if k + 2 < nums.len() && nums[k + 1] == 5 => {
                                        fg = color_256(nums[k + 2]);
                                        k += 2;
                                    }
                                    48 if k + 2 < nums.len() && nums[k + 1] == 5 => {
                                        bg = color_256(nums[k + 2]);
                                        k += 2;
                                    }
                                    38 if k + 4 < nums.len() && nums[k + 1] == 2 => {
                                        fg = egui::Color32::from_rgb(
                                            nums[k + 2].min(255) as u8,
                                            nums[k + 3].min(255) as u8,
                                            nums[k + 4].min(255) as u8,
                                        );
                                        k += 4;
                                    }
                                    48 if k + 4 < nums.len() && nums[k + 1] == 2 => {
                                        bg = egui::Color32::from_rgb(
                                            nums[k + 2].min(255) as u8,
                                            nums[k + 3].min(255) as u8,
                                            nums[k + 4].min(255) as u8,
                                        );
                                        k += 4;
                                    }
                                    _ => {}
                                }
                                k += 1;
                            }
                        }
                        // All other CSI sequences (e.g. ESC[6n DSR, ESC[K, ESC[?2004h) are stripped cleanly.
                    }
                }
                b']' => {
                    // OSC sequence: ESC ] ... BEL (0x07) or ST (ESC \)
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                _ => {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'\r' {
            i += 1;
            continue;
        }
        if b < 0x20 && b != b'\n' && b != b'\t' {
            i += 1;
            continue;
        }
        // Copy valid UTF-8 scalar cleanly.
        let ch = raw[i..].chars().next().unwrap();
        seg.push(ch);
        i += ch.len_utf8();
    }
    flush(&mut job, &mut seg, fg, bg, bold, underline, italic);
    job
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointer_hits_the_guest_image_and_skips_letterboxing_and_menus() {
        let ctx = egui::Context::default();
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(400.0, 200.0),
            )),
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(2.0);
        let mut canvas = None;
        let _ = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                canvas = Some(GuestCanvas::fit(ui, 100, 100));
            });
        });
        let canvas = canvas.unwrap();
        assert_eq!(ctx.pixels_per_point(), 2.0);
        let (x, y) = (400.0, 200.0);
        assert_eq!(canvas.pointer_at(&ctx, (x, y)), Some((0.5, 0.5)));
        assert_eq!(canvas.pointer_at(&ctx, (20.0, y)), None);
        egui::Popup::open_id(&ctx, egui::Id::unique("resolution menu"));
        assert_eq!(canvas.pointer_at(&ctx, (x, y)), None);
    }

    #[test]
    fn system_fonts_register_proportional_and_monospace() {
        let defs = build_system_font_definitions();
        assert!(
            !defs.font_data.is_empty(),
            "expected at least one OS font to be loaded"
        );
        assert!(
            !defs.families[&egui::FontFamily::Proportional].is_empty(),
            "proportional font family should not be empty"
        );
        assert!(
            !defs.families[&egui::FontFamily::Monospace].is_empty(),
            "monospace font family should not be empty"
        );
    }

    #[test]
    fn ansi_parser_strips_dsr_and_preserves_sgr_colors() {
        let sample = "\x1b[36m~ \x1b[35m⇒\x1b[0m \x1b[6npwd\r\n/home/user\r\n";
        let job = ansi_to_layout_job(sample);
        assert_eq!(job.text, "~ ⇒ pwd\n/home/user\n");
        assert!(
            job.sections.len() >= 3,
            "expected multiple colored SGR spans, got {}",
            job.sections.len()
        );
        assert_eq!(
            job.sections[0].format.color,
            egui::Color32::from_rgb(57, 197, 207)
        );
        assert_eq!(
            job.sections[1].format.color,
            egui::Color32::from_rgb(188, 140, 255)
        );
    }

    #[test]
    fn display_blit_pipeline_with_hardware_cursor_compiles_and_blits() {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("unkernel-ui-test-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            }))
        else {
            return;
        };

        let mut egui_renderer = egui_wgpu::Renderer::new(
            &device,
            wgpu::TextureFormat::Rgba8Unorm,
            egui_wgpu::RendererOptions::default(),
        );
        let mut blit = GuestTexturePipeline::new(&device);
        let meta = FrameMeta {
            width: 32,
            height: 32,
            stride: 32 * 4,
            format: crate::display::FOURCC_XRGB8888,
            source: DisplaySourceKind::VirtioGpu,
            generation: 1,
        };
        let pixels = vec![0x40u8; 32 * 32 * 4];
        let cursor = CursorState {
            x: 8,
            y: 8,
            hot_x: 0,
            hot_y: 0,
            image_generation: 1,
            position_generation: 1,
            image: Arc::new(crate::display::CursorImage {
                width: 16,
                height: 16,
                pixels: vec![0xffu8; 16 * 16 * 4],
            }),
        };

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let res = blit.upload_and_blit(
            &device,
            &queue,
            &mut enc,
            &mut egui_renderer,
            meta,
            Some(&pixels),
            Some(&cursor),
        );
        assert!(res.is_some());
        assert_eq!(blit.cursor_tex_w, 16);
        assert_eq!(blit.cursor_tex_h, 16);
        assert_eq!(blit.last_cursor_img_gen, 1);

        // Moving cursor only (pixels=None) must keep cursor_tex intact and re-blit via uniform update.
        let mut moved = cursor.clone();
        moved.x = -2;
        moved.y = 4;
        moved.position_generation = 2;
        let res2 = blit.upload_and_blit(
            &device,
            &queue,
            &mut enc,
            &mut egui_renderer,
            meta,
            None,
            Some(&moved),
        );
        assert!(res2.is_some());
        queue.submit(std::iter::once(enc.finish()));
    }

    #[test]
    fn wayland_desktop_paths_and_scripts_are_well_formed() {
        let root = Path::new("/tmp/unkernel-cache");
        let disk = default_wayland_desktop_disk(root);
        assert_eq!(disk, root.join("desktop-debian.ext4"));
        let marker = wayland_ready_marker_path(&disk);
        assert_eq!(marker, root.join("desktop-debian.ext4.wayland-v1.ready"));

        assert!(DEFAULT_SWAY_CONFIG.contains("set $mod Mod1"));
        assert!(DEFAULT_SWAY_CONFIG.contains("xwayland disable"));
        assert!(DEFAULT_SWAY_CONFIG.contains("exec thunar"));
        assert!(DEFAULT_SWAY_CONFIG.contains("exec foot"));
        assert!(DEFAULT_WAYLAND_LAUNCHER.contains("WLR_BACKENDS=drm,libinput"));
        assert!(DEFAULT_WAYLAND_LAUNCHER.contains("WLR_RENDERER=pixman"));
        assert!(!DEFAULT_WAYLAND_LAUNCHER.contains("WLR_NO_HARDWARE_CURSORS"));

        let script = build_wayland_install_configs_script();
        assert!(script.contains("/etc/sway/unkernel.conf"));
        assert!(script.contains("/usr/local/bin/start-unkernel-wayland"));
        assert!(script.contains("sync"));
    }
}
