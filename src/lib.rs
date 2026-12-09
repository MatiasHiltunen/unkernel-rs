//! Native Rust + `wasmtime` host library for [`pithings/unkernel`](https://github.com/pithings/unkernel)
//! — boot an unmodified Linux 7.x Wasm kernel and `aarch64` Alpine/Debian rootfs with zero
//! Node.js, zero V8, zero JSPI, and zero `/dev/kvm`.

pub mod cache;
pub mod disk;
pub mod display;
pub mod fs9p;
pub mod host;
pub mod input;
pub mod jit;
mod kernel_wait;
pub mod kwpatch;
pub mod kwtty;
mod limits;
pub mod machine;
pub mod mcp;
pub mod monitor;
pub mod net;
pub mod oci;
pub mod sandbox;
pub mod shm;
mod snapshot;
pub mod sound;
pub mod switch;
pub mod tls_inspect;
#[cfg(feature = "ui")]
pub mod ui;
pub mod virtio;
pub mod virtio_gpu;
pub mod vmi;
pub mod vsock;
#[cfg(feature = "vulkan")]
pub mod vulkan;

pub use cache::{
    DEFAULT_ALPINE_SHA256, DEFAULT_BUNDLE_SHA256, DEFAULT_DEBIAN_SHA256, DEFAULT_SMP_SHA256,
    DEFAULT_UNKERNEL_VERSION, default_cache_dir,
};
pub use disk::DiskSnapshot;
pub use display::{
    CursorImage, CursorState, DisplayFrame, DisplayHost, DisplayMode, DisplaySize,
    DisplaySourceKind, DisplayStats, FOURCC_ABGR8888, FOURCC_XRGB8888, FrameMeta,
};
pub use fs9p::{WorkspaceDiff, WorkspaceSnapshot};
pub use host::{BootTimings, MountSpec, RamSnapshot, Vm, VmConfig, VmPool, VmSnapshot};
pub use input::{InputHost, InputState, InputStats};
pub use jit::JitStats;
pub use kwtty::{ExecOptions, ExecResult};
pub use mcp::{run_mcp_stdio, run_mcp_with_io};
pub use monitor::{
    ApprovalCallback, ApprovalDecision, ApprovalKind, ApprovalRequest, AuditCallback, AuditEvent,
    Monitor, MonitorConfig, PauseController, is_sensitive_path, open_audit_file,
    terminal_approval_callback,
};
pub use net::{NetConfig, NetDevice, PortForward};
pub use sandbox::{SandboxPathGrant, SandboxStatus, peak_rss_mib};
pub use shm::{SHM_PAGE_SIZE, ShmHost, ShmInfo, ShmStats};
pub use sound::{
    NATIVE_AUDIO_RATE, NativeAudioSink, RecordingSoundSink, SOUND_FORMAT_S16_LE, SOUND_FORMAT_U8,
    SoundCaptureStats, SoundEvent, SoundFormat, SoundHost, SoundSink, SoundSnapshot, SoundSource,
    SoundState, SoundStats, float_to_pcm, pcm_to_float, wav_header,
};
pub use switch::{MacTableEntry, SwitchAttachment, SwitchPort, SwitchPortStats, VirtualSwitch};
pub use tls_inspect::{MitmCa, VmiTlsContext};
#[cfg(feature = "ui")]
pub use ui::{
    UiConfig, WaylandDesktopConfig, default_wayland_desktop_disk, run_ui, wayland_ready_marker_path,
};
pub use virtio::{VirtioDeviceModel, VirtioHost, VirtioStats};
pub use virtio_gpu::{Gpu3dBackend, VirtioGpu, VirtioGpuStats};
pub use vmi::{ProcInfo, TaskStructOffsets, VmiTracker};
pub use vsock::{VsockListener, VsockStream};
#[cfg(feature = "vulkan")]
pub use vulkan::{
    KWVK_VSOCK_PORT, VulkanAdapterInfo, VulkanDevice, VulkanHost, VulkanPlasmaDemo, VulkanSession,
    VulkanStats,
};
