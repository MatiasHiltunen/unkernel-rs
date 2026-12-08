//! Core `wasmtime` Linux VM host: `SharedMemory`, cooperative multi-`Store` task switching,
//! WASI, block disk, atomic IRQ delivery, `vsock`, `kwtty`, `9p2000.L`, Cranelift guest JIT,
//! `StoreLimits`, `epoch_interruption`, and optional Landlock self-sandboxing.

use crate::cache::{
    DEFAULT_UNKERNEL_VERSION, KernelCacheMode, default_cache_dir, prepare_artifacts_for_cpus,
};
use crate::disk::{BlockDevice, DiskSnapshot, ReadOnlyBacking, create_disk_from_kwsparse};
use crate::display::{DisplayFrame, DisplayHost, DisplaySize, FrameMeta, FramebufferSnapshot};
use crate::fs9p::{P9_VSOCK_PORT, P9Server, WorkspaceDiff, WorkspaceSnapshot};
use crate::input::InputHost;
use crate::jit::{JitStats, SharedJitState, TaskJitState};
use crate::kwtty::{
    ExecOptions, ExecResult, exec_subprocess, run_interactive_pty, run_stdio_pipes,
};
use crate::monitor::{ApprovalDecision, ApprovalRequest, Monitor, MonitorConfig, PauseController};
use crate::net::{
    GUEST_IP, GUEST_MAC_DEFAULT, NetConfig, NetDevice, NetStack, NetStackDevice,
    bind_port_forwards, load_host_resolvers,
};
use crate::sandbox::{
    SandboxPathGrant, SandboxStatus, apply_landlock, fill_random, init_rss_handle, peak_rss_mib,
};
use crate::shm::{ShmHost, ShmSnapshot};
use crate::snapshot::{MAX_ARCHIVE_BYTES, MAX_QUOTED_BYTES, SnapshotArchive};
use crate::sound::{NATIVE_AUDIO_RATE, SoundHost, SoundSink, SoundSnapshot, SoundSource};
use crate::switch::SwitchAttachment;
use crate::tls_inspect::{MitmCa, VmiTlsContext};
use crate::virtio::VirtioHost;
use crate::virtio_gpu::VirtioGpu;
use crate::vmi::{ProcInfo, TaskStructOffsets, VmiTracker};
use crate::vsock::VsockHost;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Write;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wasmtime::error::Context;
use wasmtime::{
    Caller, Config, Engine, Global, Instance, InstancePre, Linker, MemoryType, Module, Result,
    SharedMemory, Store, StoreLimits, StoreLimitsBuilder, UpdateDeadline, Val, bail, format_err,
};

// WASI constants
const ESUCCESS: i32 = 0;
const EAGAIN: i32 = 6;
const EBADF: i32 = 8;
const EFAULT: i32 = 21;
const EINVAL: i32 = 28;
const EMFILE: i32 = 33;
const ENOENT: i32 = 44;
const ENOTDIR: i32 = 54;
const EROFS: i32 = 69;

const EVENTTYPE_CLOCK: u8 = 0;
const EVENTTYPE_FD_READ: u8 = 1;
const EVENTTYPE_FD_WRITE: u8 = 2;
const SUBCLOCK_ABSTIME: u16 = 1;

const FILETYPE_CHARACTER_DEVICE: u8 = 2;
const FILETYPE_DIRECTORY: u8 = 3;
const FILETYPE_REGULAR_FILE: u8 = 4;

// Linux errno
const EIO: i32 = 5;
const ENODEV: i32 = 19;
const EROFS_LINUX: i32 = 30;
const EOPNOTSUPP: i32 = 95;

/// CONFIG_NR_CPUS in the bundled upstream SMP kernel.
pub const MAX_VCPUS: u32 = 16;
const fn default_cpus() -> u32 {
    1
}

// Block driver ops
const OP_READ: u32 = 0;
const OP_WRITE: u32 = 1;
const OP_FLUSH: u32 = 2;
const OP_DISCARD: u32 = 3;
const OP_WRITE_ZEROES: u32 = 4;
const REQ_SEGS: usize = 32;
const MIN_MEMORY_MIB: u32 = 48;
const MAX_MEMORY_MIB: u32 = 2048;
const PAGE_BYTES: usize = 4096;
const MAX_IO_BYTES: usize = 16 << 20;
const MAX_IOVECS: usize = 1024;
const MAX_PACKET_BYTES: usize = 65536;
// Includes parked Linux tasks, secondary vCPUs and the boot and timer threads.
const MAX_HOST_WORKERS: usize = 256;

fn guest_range(memory: usize, addr: u64, len: u64, limit: usize) -> Option<Range<usize>> {
    let start = usize::try_from(addr).ok()?;
    let len = usize::try_from(len).ok()?;
    let end = start.checked_add(len)?;
    (len <= limit && end <= memory).then_some(start..end)
}

// Host IRQ bits (matching unkernel core.mjs / arch/wasm/include/asm/irq.h)
const IRQ_CONSOLE_BIT: u32 = 1 << 1;
const IRQ_NET_BIT: u32 = 1 << 2;
const IRQ_INPUT_BIT: u32 = 1 << 5;
const IRQ_VSOCK_BIT: u32 = 1 << 6;
const IRQ_SHM_BIT: u32 = 1 << 7;
const IRQ_SNAPSHOT_BIT: u32 = 1 << 8;
const IRQ_VIRTIO_BIT: u32 = 1 << 10;
const IRQ_DROP_CACHES_BIT: u32 = 1 << 11;

/// Specification for mounting a host directory into the guest via 9P2000.L over vsock.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct MountSpec {
    pub host_path: PathBuf,
    pub guest_path: String,
    pub read_only: bool,
    /// Stage all guest writes/deletes/renames in a pure-Rust in-memory Copy-on-Write overlay
    /// without mutating `host_path` (supports `diff`, `snapshot`, `commit`, and `discard`).
    pub copy_on_write: bool,
}

impl MountSpec {
    /// Parse `HOST_DIR:GUEST_PATH[:ro|rw|cow]` (supports Windows drive letters like `C:\work:/workspace:cow`).
    pub fn parse(spec: &str) -> Result<Self> {
        let bytes = spec.as_bytes();
        let prefix_len = if bytes.len() >= 6
            && &bytes[..4] == b"\\\\?\\"
            && bytes[4].is_ascii_alphabetic()
            && bytes[5] == b':'
        {
            6
        } else if bytes.len() >= 2
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes.len() == 2 || bytes[2] == b'\\' || bytes[2] == b'/')
        {
            2
        } else {
            0
        };

        let parts: Vec<&str> = spec[prefix_len..].split(':').collect();
        if parts.len() < 2 || parts.len() > 3 {
            bail!("invalid mount spec {spec:?} (expected HOST_DIR:GUEST_PATH[:ro|rw|cow])");
        }
        let (read_only, copy_on_write) = match parts.get(2).copied() {
            None | Some("rw") => (false, false),
            Some("ro") => (true, false),
            Some("cow") => (false, true),
            Some(other) => {
                bail!("invalid mount mode {other:?} (expected 'ro', 'rw', or 'cow')")
            }
        };
        let host_path = format!("{}{}", &spec[..prefix_len], parts[0]);
        Ok(Self {
            host_path: PathBuf::from(host_path),
            guest_path: parts[1].to_string(),
            read_only,
            copy_on_write,
        })
    }
}

/// Configuration for booting a Linux VM inside `wasmtime`.
#[derive(Debug, Clone)]
pub struct VmConfig {
    pub memory_mib: u32,
    /// Number of guest vCPUs sharing Linux RAM (1..=16).
    pub cpus: u32,
    pub distro: Option<String>,
    pub distro_file: Option<PathBuf>,
    /// Optional OCI/Docker image reference (e.g. `"alpine:3.21"`, `"python:3.13-alpine"`).
    /// Pulled over HTTPS without Docker, cached locally, mounted `:cow` at `/mnt/oci`, and
    /// used as the chroot rootfs for `vm.exec()`.
    pub image: Option<String>,
    pub bundle_file: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub unkernel_version: String,
    pub offline: bool,
    pub rebuild_cache: bool,
    /// Compile solely from Wasm, bypassing native code stored on disk.
    pub no_disk_cache: bool,
    pub jit: bool,
    pub mounts: Vec<MountSpec>,
    /// Optional persistent ext4 overlay disk path (`/dev/wdb`), auto-created (sparse 4 GiB) from
    /// the bundled `unkernel.datadisk` template if it does not yet exist.
    pub data_disk: Option<PathBuf>,
    /// Attach `data_disk` read-only.
    pub data_disk_ro: bool,
    /// Keep writes to `data_disk` in an in-memory 4 KiB COW overlay (never mutates host file).
    pub data_disk_snapshot: bool,
    /// Optional pre-populated [`DiskSnapshot`] used to branch a VM from an existing ext4 COW state.
    pub data_disk_snapshot_state: Option<DiskSnapshot>,
    /// Optional pre-populated [`WorkspaceSnapshot`] overlays seeded onto matching `:cow` mounts.
    pub workspace_snapshots: Vec<WorkspaceSnapshot>,
    /// Opt-in outbound user-space networking (air-gapped by default).
    pub net: NetConfig,
    /// Optional virtual Layer-2 switch port for multi-VM labs (enables guest `eth0` even when
    /// outbound NAT `net.enabled` is false).
    pub switch: Option<SwitchAttachment>,
    /// Host-side audit telemetry, interactive approval gates, and freeze-on-ask policy.
    pub monitor: MonitorConfig,
    pub vm_timeout: Option<Duration>,
    /// Fast-forward idle guest clock waits (`sleep()`, `nanosleep()`, `setTimeout()`) by advancing
    /// a virtual clock offset in `clock_time_get` / `poll_oneoff` (defeats malware time-bombs).
    pub time_warp: bool,
    pub sandbox: bool,
    pub require_sandbox: bool,
    pub forward_console: bool,
    /// Optional TCP bind address (e.g. `"127.0.0.1:2323"`) bridging raw guest console stdin/stdout
    /// so external terminals can attach via `socat -,raw,echo=0 TCP:127.0.0.1:2323`.
    pub tcp_console: Option<String>,
    /// Enable the paravirtualized Linux framebuffer (`/dev/fb0`, `kwfb`) with the given geometry.
    pub display: Option<DisplaySize>,
    /// Enable paravirtualized evdev input devices (`/dev/input/event0..2`: keyboard, mouse, tablet).
    pub input: bool,
    /// Enable `kwvirtio` + `virtio-gpu` (`/dev/dri/card0`, 2D KMS + EDID hotplug).
    pub virtio_gpu: bool,
    /// Enable the native `ash` Vulkan host (`kwvk` over `AF_VSOCK:1018`, requires `--features vulkan`).
    pub vulkan: bool,
    /// Enable the `kwshm` zero-copy shared-memory driver (`/dev/kwshm` + host `/dev/shm` pinning).
    pub shm: bool,
    /// Enable the `kwsnd` ALSA sound card (`/dev/snd/pcmC0D0p`).
    pub sound: bool,
    /// Enable ALSA capture substream (`/dev/snd/pcmC0D0c`; implies `sound`).
    pub sound_capture: bool,
    /// Preferred host playback sample rate reported to `kwsnd` at boot (default `48000` Hz).
    pub sound_rate: u32,
    /// Optional playback consumer receiving PCM chunks from `kwsnd` (e.g. [`NativeAudioSink`]).
    pub sound_sink: Option<Arc<dyn SoundSink>>,
    /// Optional capture producer supplying mono `f32` samples to `kwsnd`.
    pub sound_source: Option<Arc<dyn SoundSource>>,
}

impl VmConfig {
    fn display_enabled(&self) -> bool {
        self.display.is_some() || self.virtio_gpu || self.vulkan
    }
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            memory_mib: 128,
            cpus: default_cpus(),
            distro: Some("alpine".to_string()),
            distro_file: None,
            image: None,
            bundle_file: None,
            cache_dir: None,
            unkernel_version: DEFAULT_UNKERNEL_VERSION.to_string(),
            offline: false,
            rebuild_cache: false,
            no_disk_cache: false,
            jit: true,
            mounts: Vec::new(),
            data_disk: None,
            data_disk_ro: false,
            data_disk_snapshot: false,
            data_disk_snapshot_state: None,
            workspace_snapshots: Vec::new(),
            net: NetConfig::default(),
            switch: None,
            monitor: MonitorConfig::default(),
            vm_timeout: None,
            time_warp: false,
            sandbox: false,
            require_sandbox: false,
            forward_console: false,
            tcp_console: None,
            display: None,
            input: false,
            virtio_gpu: false,
            vulkan: false,
            shm: false,
            sound: false,
            sound_capture: false,
            sound_rate: NATIVE_AUDIO_RATE,
            sound_sink: None,
            sound_source: None,
        }
    }
}

/// Forkable Tier-A snapshot of a VM's persistent ext4 disk overlay and all `:cow` 9P workspaces.
///
/// Cloning a `VmSnapshot` is an in-memory copy of dirty 4 KiB disk blocks and staged workspace
/// entries. Calling [`VmSnapshot::boot_branch`] (or [`Vm::branch_from_snapshot`]) launches an
/// independent Linux VM from that exact filesystem state without mutating the parent VM, the host
/// disk image, or any host workspace directory.
#[derive(Clone)]
pub struct VmSnapshot {
    base_config: VmConfig,
    pub disk: Option<DiskSnapshot>,
    pub workspaces: Vec<WorkspaceSnapshot>,
}

impl std::fmt::Debug for VmSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmSnapshot")
            .field("disk", &self.disk)
            .field("workspaces", &self.workspaces)
            .finish()
    }
}

const SNAPSHOT_MAGIC: &[u8; 6] = b"UKSP1\0";
const SNAPSHOT_MAGIC_V2: &[u8; 6] = b"UKSP2\0";

#[derive(Serialize, serde::Deserialize)]
struct PortableVmMetaV2 {
    memory_mib: u32,
    #[serde(default = "default_cpus")]
    cpus: u32,
    #[serde(default)]
    policy: PortableVmPolicy,
}

#[derive(Serialize, serde::Deserialize)]
struct PortableVmSnapshot {
    memory_mib: u32,
    #[serde(default = "default_cpus")]
    cpus: u32,
    #[serde(skip_deserializing)]
    distro: Option<String>,
    #[serde(skip_deserializing)]
    image: Option<String>,
    #[serde(skip_deserializing)]
    distro_file: Option<PathBuf>,
    #[serde(skip_deserializing)]
    bundle_file: Option<PathBuf>,
    #[serde(skip_deserializing)]
    unkernel_version: String,
    #[serde(skip_deserializing)]
    mounts: Vec<MountSpec>,
    #[serde(skip_deserializing)]
    data_disk: Option<PathBuf>,
    #[serde(skip_deserializing)]
    data_disk_ro: bool,
    #[serde(skip_deserializing)]
    data_disk_snapshot: bool,
    disk: Option<DiskSnapshot>,
    #[serde(
        serialize_with = "crate::fs9p::serialize_workspace_snapshots",
        deserialize_with = "crate::fs9p::deserialize_workspace_snapshots"
    )]
    workspaces: Vec<WorkspaceSnapshot>,
    #[serde(default)]
    policy: PortableVmPolicy,
}

#[derive(Default, Serialize, serde::Deserialize)]
#[serde(default)]
struct PortableVmPolicy {
    offline: bool,
    no_disk_cache: bool,
    #[serde(skip_deserializing)]
    sandbox: bool,
    #[serde(skip_deserializing)]
    require_sandbox: bool,
    vm_timeout: Option<Duration>,
    #[serde(skip_deserializing)]
    net: NetConfig,
    #[serde(skip_deserializing)]
    monitor: MonitorConfig,
}

impl VmSnapshot {
    /// Boot an independent branch VM from this snapshot, optionally overriding network or
    /// host monitoring/approval policies (e.g., to compare agent behavior when a sensitive read
    /// or outbound domain is allowed vs. blocked).
    pub fn boot_branch(
        &self,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<Vm> {
        Vm::branch_from_snapshot(self, net, monitor)
    }

    pub(crate) fn boot_with_runtime_policy(
        &self,
        local: &VmConfig,
        snapshot_dir: &std::path::Path,
    ) -> Result<Vm> {
        Vm::boot_for_mcp(self.runtime_branch_config(local)?, snapshot_dir)
    }

    fn runtime_branch_config(&self, local: &VmConfig) -> Result<VmConfig> {
        let mut cfg = local.clone();
        cfg.memory_mib = cfg.memory_mib.min(self.base_config.memory_mib);
        cfg.cpus = cfg.cpus.min(self.base_config.cpus);
        cfg.offline |= self.base_config.offline;
        cfg.no_disk_cache |= self.base_config.no_disk_cache;
        cfg.vm_timeout = cfg
            .vm_timeout
            .into_iter()
            .chain(self.base_config.vm_timeout)
            .min();

        cfg.data_disk = None;
        cfg.data_disk_snapshot_state = self
            .disk
            .as_ref()
            .map(|disk| disk.with_runtime_backing(local.data_disk.as_deref()))
            .transpose()?;

        cfg.workspace_snapshots.clear();
        let mut seen = HashSet::new();
        for workspace in &self.workspaces {
            let guest_path = workspace.guest_path.trim_end_matches('/');
            if !seen.insert(guest_path) {
                bail!("duplicate snapshot workspace {guest_path:?}");
            }
            let mut candidates = cfg
                .mounts
                .iter()
                .filter(|mount| mount.guest_path.trim_end_matches('/') == guest_path);
            if guest_path == "/mnt/oci"
                && cfg.image.is_some()
                && candidates.clone().next().is_none()
            {
                let mut workspace = workspace.clone();
                workspace.host_root.clear();
                cfg.workspace_snapshots.push(workspace);
                continue;
            }
            let mount = candidates
                .next()
                .filter(|mount| mount.copy_on_write && !mount.read_only)
                .ok_or_else(|| {
                    format_err!("snapshot workspace {guest_path:?} needs a configured :cow mount")
                })?;
            if candidates.next().is_some() {
                bail!("multiple mounts configured for snapshot workspace {guest_path:?}");
            }
            let mut workspace = workspace.clone();
            workspace.host_root.clone_from(&mount.host_path);
            workspace.guest_path.clone_from(&mount.guest_path);
            cfg.workspace_snapshots.push(workspace);
        }
        Ok(cfg)
    }

    fn branch_config(&self) -> VmConfig {
        let mut cfg = self.base_config.clone();
        if let Some(disk) = &self.disk {
            cfg.data_disk = Some(disk.base_path.clone());
            cfg.data_disk_snapshot = true;
            cfg.data_disk_snapshot_state = Some(disk.clone());
        }
        cfg.workspace_snapshots.clone_from(&self.workspaces);
        for workspace in &self.workspaces {
            let guest_path = workspace.guest_path.trim_end_matches('/');
            if let Some(mount) = cfg
                .mounts
                .iter_mut()
                .find(|mount| mount.guest_path.trim_end_matches('/') == guest_path)
            {
                mount.copy_on_write = true;
                mount.read_only = false;
            } else if !(guest_path == "/mnt/oci" && cfg.image.is_some()) {
                cfg.mounts.push(MountSpec {
                    host_path: workspace.host_root.clone(),
                    guest_path: workspace.guest_path.clone(),
                    read_only: false,
                    copy_on_write: true,
                });
            }
        }
        cfg
    }

    /// Create a pre-warmed [`VmPool`] of `size` ready-to-exec branch VMs from this snapshot.
    ///
    /// Calling [`VmPool::acquire`] hands out a warm Linux micro-VM in sub-millisecond time while
    /// a background replenisher boots replacement branches asynchronously.
    pub fn warm_pool(
        &self,
        size: usize,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<VmPool> {
        VmPool::new(self.clone(), size, net, monitor)
    }

    /// Return a cloned snapshot with `time_warp` overridden for subsequent `boot_branch()` calls.
    pub fn with_time_warp(&self, enabled: bool) -> Self {
        let mut copy = self.clone();
        copy.base_config.time_warp = enabled;
        copy
    }

    /// Save this snapshot to a portable gzip-compressed `.uksnap` file on disk so it can be
    /// reloaded and branched in a later process or shared across machines.
    /// The archive embeds the captured data disk as sparse blocks.
    /// A process loading the archive supplies the host resources and permissions for its branch.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let mut out = tempfile::NamedTempFile::new_in(parent)?;
        self.write_archive(&mut out)?;
        out.persist(path)?;
        Ok(())
    }

    pub(crate) fn write_archive(&self, out: &mut impl Write) -> Result<()> {
        use flate2::{Compression, write::GzEncoder};
        let meta = PortableVmMetaV2 {
            memory_mib: self.base_config.memory_mib,
            cpus: self.base_config.cpus,
            policy: PortableVmPolicy {
                offline: self.base_config.offline,
                no_disk_cache: self.base_config.no_disk_cache,
                sandbox: self.base_config.sandbox,
                require_sandbox: self.base_config.require_sandbox,
                vm_timeout: self.base_config.vm_timeout,
                net: self.base_config.net.clone(),
                monitor: self.base_config.monitor.clone(),
            },
        };
        let meta_bytes = serde_json::to_vec(&meta)?;
        if meta_bytes.len() > MAX_QUOTED_BYTES {
            bail!("snapshot metadata exceeds archive budget");
        }
        out.write_all(SNAPSHOT_MAGIC_V2)?;
        let mut enc = GzEncoder::new(std::io::BufWriter::new(out), Compression::fast());
        enc.write_all(&(meta_bytes.len() as u32).to_le_bytes())?;
        enc.write_all(&meta_bytes)?;
        match &self.disk {
            Some(disk) => {
                enc.write_all(&[1u8])?;
                disk.write_binary(&mut enc)?;
            }
            None => {
                enc.write_all(&[0u8])?;
            }
        }
        crate::fs9p::write_workspace_snapshots_binary(&self.workspaces, &mut enc)?;
        enc.finish()?.flush()?;
        Ok(())
    }

    /// Load a portable `.uksnap` file previously created by [`VmSnapshot::save`].
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let mut snapshot = Self::read_archive(std::fs::File::open(path)?)?;
        let defaults = VmConfig::default();
        snapshot.base_config.memory_mib = snapshot.base_config.memory_mib.min(defaults.memory_mib);
        snapshot.base_config.cpus = snapshot.base_config.cpus.min(defaults.cpus);
        snapshot.base_config.offline = true;
        Ok(snapshot)
    }

    /// Bind an imported snapshot to this process's mounts, artifacts and policy.
    pub fn load_with_config(path: impl AsRef<std::path::Path>, local: &VmConfig) -> Result<Self> {
        let mut snapshot = Self::read_archive(std::fs::File::open(path)?)?;
        let mut config = snapshot.runtime_branch_config(local)?;
        snapshot.workspaces = std::mem::take(&mut config.workspace_snapshots);
        for workspace in &mut snapshot.workspaces {
            workspace.bind_local_root()?;
        }
        snapshot.disk = config.data_disk_snapshot_state.take();
        snapshot.base_config = config;
        Ok(snapshot)
    }

    pub(crate) fn read_archive(mut file: std::fs::File) -> Result<Self> {
        use flate2::bufread::GzDecoder;
        use std::io::Read;

        let mut header = [0; SNAPSHOT_MAGIC.len()];
        if file.read_exact(&mut header).is_err()
            || (&header != SNAPSHOT_MAGIC && &header != SNAPSHOT_MAGIC_V2)
        {
            bail!("invalid snapshot file (missing UKSP1/UKSP2 magic header)");
        }
        let mut dec = GzDecoder::new(std::io::BufReader::new(file).take(1 << 20));
        if dec.header().is_none() {
            bail!("invalid or oversized gzip snapshot header");
        }
        dec.get_mut().set_limit(u64::MAX);
        if &header == SNAPSHOT_MAGIC_V2 {
            let mut limited = dec.take(MAX_ARCHIVE_BYTES + 1);
            let mut len_buf = [0u8; 4];
            limited.read_exact(&mut len_buf)?;
            let meta_len = u32::from_le_bytes(len_buf) as usize;
            if meta_len > MAX_QUOTED_BYTES {
                bail!("snapshot metadata exceeds archive budget");
            }
            let mut meta_bytes = vec![0u8; meta_len];
            limited.read_exact(&mut meta_bytes)?;
            let meta: PortableVmMetaV2 = serde_json::from_slice(&meta_bytes)?;
            let mut has_disk = [0u8; 1];
            limited.read_exact(&mut has_disk)?;
            let disk = match has_disk[0] {
                0 => None,
                1 => Some(DiskSnapshot::read_binary(&mut limited)?),
                _ => bail!("invalid snapshot disk presence flag"),
            };
            let workspaces = crate::fs9p::read_workspace_snapshots_binary(&mut limited)?;
            if limited.read(&mut [0u8; 1])? != 0
                || limited.into_inner().into_inner().read(&mut [0u8; 1])? != 0
            {
                bail!("unexpected trailing data in UKSP2 snapshot archive");
            }
            let base_config = VmConfig {
                memory_mib: meta.memory_mib,
                cpus: meta.cpus,
                offline: meta.policy.offline,
                no_disk_cache: meta.policy.no_disk_cache,
                sandbox: meta.policy.sandbox,
                require_sandbox: meta.policy.require_sandbox,
                vm_timeout: meta.policy.vm_timeout,
                // Host I/O, network access, logs and approvals are local authorities.
                net: NetConfig::default(),
                monitor: MonitorConfig::default(),
                ..VmConfig::default()
            };
            return Ok(Self {
                base_config,
                disk,
                workspaces,
            });
        }

        let json = std::io::BufReader::new(SnapshotArchive::new(dec));
        let portable: PortableVmSnapshot = serde_json::from_reader(json)?;
        let base_config = VmConfig {
            memory_mib: portable.memory_mib,
            cpus: portable.cpus,
            offline: portable.policy.offline,
            no_disk_cache: portable.policy.no_disk_cache,
            sandbox: portable.policy.sandbox,
            require_sandbox: portable.policy.require_sandbox,
            vm_timeout: portable.policy.vm_timeout,
            // Host I/O, network access, logs and approvals are local authorities.
            net: NetConfig::default(),
            monitor: MonitorConfig::default(),
            ..VmConfig::default()
        };
        Ok(Self {
            base_config,
            disk: portable.disk,
            workspaces: portable.workspaces,
        })
    }
}

fn block_result(result: std::io::Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) if e.kind() == std::io::ErrorKind::StorageFull => -28, // Linux ENOSPC
        Err(_) => -EIO,
    }
}

const RAM_SNAPSHOT_MAGIC: &[u8; 6] = b"UKRM1\0";
// A single-CPU reader would silently discard the secondary CPUs' state.
const SMP_RAM_SNAPSHOT_MAGIC: &[u8; 6] = b"UKRM2\0";
// Fits alternating used/free 4 KiB pages at the maximum supported VM size.
const MAX_RAM_HEADER_BYTES: usize = 8 << 20;

#[derive(Clone, Default, Serialize, serde::Deserialize)]
struct RamDevices {
    framebuffer: Option<FramebufferSnapshot>,
    shm: Option<ShmSnapshot>,
    #[serde(default)]
    sound: Option<SoundSnapshot>,
}

impl RamDevices {
    fn validate(&self, memory_bytes: usize) -> Result<()> {
        if let Some(fb) = self.framebuffer {
            fb.validate(memory_bytes)?;
        }
        if let Some(shm) = &self.shm {
            shm.validate(memory_bytes)?;
        }
        if let Some(sound) = &self.sound {
            sound.validate()?;
        }
        Ok(())
    }
}

#[derive(Serialize, serde::Deserialize)]
struct PortableRamHeader {
    #[serde(default)]
    no_disk_cache: bool,
    #[serde(default = "default_cpus")]
    cpus: u32,
    kernel_version: String,
    memory_bytes: usize,
    monotonic_ns: u64,
    vsock_init: Option<(u32, u32)>,
    #[serde(default)]
    devices: RamDevices,
    #[serde(skip_deserializing)]
    distro: Option<String>,
    #[serde(skip_deserializing)]
    distro_file: Option<PathBuf>,
    #[serde(skip_deserializing)]
    bundle_file: Option<PathBuf>,
    run_meta: Vec<(u64, usize)>,
}

impl PortableRamHeader {
    fn validate_pages(&self) -> Result<()> {
        let mib = self.memory_bytes >> 20;
        if !(MIN_MEMORY_MIB as usize..=MAX_MEMORY_MIB as usize).contains(&mib)
            || self.memory_bytes != mib << 20
            || self.run_meta.len() > self.memory_bytes / PAGE_BYTES
        {
            bail!("invalid RAM snapshot memory size or page count");
        }
        let mut previous_end = 0;
        for &(offset, len) in &self.run_meta {
            let range = guest_range(self.memory_bytes, offset, len as u64, self.memory_bytes)
                .ok_or_else(|| format_err!("RAM snapshot page run out of bounds"))?;
            if range.start < previous_end
                || range.is_empty()
                || !range.start.is_multiple_of(PAGE_BYTES)
                || !len.is_multiple_of(PAGE_BYTES)
            {
                bail!("invalid or overlapping RAM snapshot page runs");
            }
            previous_end = range.end;
        }
        Ok(())
    }
}

/// Full live-RAM kernel checkpoint captured via `unkernel`'s cooperative `wasm_snapshot_point`
/// ABI and restored directly via `kw_resume` (skipping Linux kernel boot and `/init`).
///
/// Preserves guest `tmpfs`, `/tmp/*`, installed packages in RAM, running processes, and monotonic
/// clock. Non-free 4 KiB pages are stored in compact contiguous runs (~3–5 MiB compressed).
#[derive(Clone)]
pub struct RamSnapshot {
    base_config: VmConfig,
    devices: RamDevices,
    pub memory_bytes: usize,
    pub monotonic_ns: u64,
    pub vsock_init: Option<(u32, u32)>,
    pub pages: Vec<(u64, Vec<u8>)>,
}

impl std::fmt::Debug for RamSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RamSnapshot")
            .field("memory_bytes", &self.memory_bytes)
            .field("saved_bytes", &self.saved_bytes())
            .field("page_runs", &self.pages.len())
            .field("monotonic_ns", &self.monotonic_ns)
            .finish()
    }
}

impl RamSnapshot {
    /// Total uncompressed bytes stored across non-free 4 KiB page runs.
    pub fn saved_bytes(&self) -> usize {
        self.pages.iter().map(|(_, b)| b.len()).sum()
    }

    /// Restore a live Linux VM from this RAM checkpoint via `kw_resume` (skips kernel boot).
    pub fn restore(&self, net: Option<NetConfig>, monitor: Option<MonitorConfig>) -> Result<Vm> {
        Vm::restore_ram_snapshot(self, net, monitor)
    }

    /// Create a pre-warmed [`VmPool`] backed by this live-RAM checkpoint for ~5 ms replenishment.
    pub fn warm_pool(
        &self,
        size: usize,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<VmPool> {
        VmPool::from_ram_snapshot(self.clone(), size, net, monitor)
    }

    /// Save this live-RAM checkpoint to a gzip-compressed `.ukram` file on disk.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        use flate2::Compression;
        use flate2::write::GzEncoder;

        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let header = PortableRamHeader {
            no_disk_cache: self.base_config.no_disk_cache,
            cpus: self.base_config.cpus,
            kernel_version: self.base_config.unkernel_version.clone(),
            memory_bytes: self.memory_bytes,
            monotonic_ns: self.monotonic_ns,
            vsock_init: self.vsock_init,
            devices: self.devices.clone(),
            distro: self.base_config.distro.clone(),
            distro_file: self.base_config.distro_file.clone(),
            bundle_file: self.base_config.bundle_file.clone(),
            run_meta: self.pages.iter().map(|(off, b)| (*off, b.len())).collect(),
        };
        header.validate_pages()?;
        header.devices.validate(header.memory_bytes)?;
        let header_bytes = serde_json::to_vec(&header)?;
        if header_bytes.len() > MAX_RAM_HEADER_BYTES {
            bail!("RAM snapshot header exceeds format limit");
        }
        let f = std::fs::File::create(path)
            .with_context(|| format!("create RAM snapshot file {}", path.display()))?;
        let mut gz = GzEncoder::new(std::io::BufWriter::new(f), Compression::fast());
        gz.write_all(if self.base_config.cpus > 1 {
            SMP_RAM_SNAPSHOT_MAGIC
        } else {
            RAM_SNAPSHOT_MAGIC
        })?;
        gz.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
        gz.write_all(&header_bytes)?;
        for (_, data) in &self.pages {
            gz.write_all(data)?;
        }
        gz.finish()?.flush()?;
        Ok(())
    }

    /// Load a portable `.ukram` checkpoint, including its guest-memory framebuffer and shmem exports.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let mut snapshot = Self::read_file(
            path.as_ref(),
            &VmConfig {
                offline: true,
                cpus: MAX_VCPUS,
                memory_mib: MAX_MEMORY_MIB,
                ..VmConfig::default()
            },
        )?;
        snapshot.base_config.display = snapshot.devices.framebuffer.map(|fb| fb.wanted);
        snapshot.base_config.shm = snapshot.devices.shm.is_some();
        Ok(snapshot)
    }

    /// Restore host capabilities exclusively from the caller's configuration.
    pub fn load_with_config(path: impl AsRef<std::path::Path>, local: &VmConfig) -> Result<Self> {
        let mut snapshot = Self::read_file(path.as_ref(), local)?;
        if !local.display_enabled() {
            snapshot.devices.framebuffer = None;
            if !local.shm {
                snapshot.devices.shm = None;
            }
        }
        Ok(snapshot)
    }

    fn read_file(path: &std::path::Path, local: &VmConfig) -> Result<Self> {
        use flate2::bufread::GzDecoder;
        use std::io::Read;

        let f = std::fs::File::open(path)
            .with_context(|| format!("open RAM snapshot file {}", path.display()))?;
        // Also bound the optional filename and comment in the outer gzip header.
        let mut gz = GzDecoder::new(std::io::BufReader::new(f).take(1 << 20));
        if gz.header().is_none() {
            bail!("invalid or oversized gzip RAM snapshot header");
        }
        gz.get_mut().set_limit(u64::MAX);
        let mut magic = [0u8; 6];
        gz.read_exact(&mut magic)?;
        if &magic != RAM_SNAPSHOT_MAGIC && &magic != SMP_RAM_SNAPSHOT_MAGIC {
            bail!(
                "invalid RAM snapshot file {} (bad magic header)",
                path.display()
            );
        }
        let mut len_buf = [0u8; 4];
        gz.read_exact(&mut len_buf)?;
        let header_len = u32::from_le_bytes(len_buf) as usize;
        if header_len > MAX_RAM_HEADER_BYTES {
            bail!("RAM snapshot header exceeds format limit");
        }
        let mut header_bytes = vec![0u8; header_len];
        gz.read_exact(&mut header_bytes)?;
        let header: PortableRamHeader = serde_json::from_slice(&header_bytes)?;
        if !(1..=MAX_VCPUS).contains(&header.cpus)
            || (header.cpus > 1) != (&magic == SMP_RAM_SNAPSHOT_MAGIC)
        {
            bail!("invalid CPU count {} for RAM snapshot format", header.cpus);
        }

        if header.kernel_version != local.unkernel_version {
            bail!("RAM checkpoint requires a matching locally selected kernel version");
        }
        header.validate_pages()?;
        header.devices.validate(header.memory_bytes)?;
        if header.cpus > local.cpus || header.memory_bytes >> 20 > local.memory_mib as usize {
            bail!("RAM checkpoint exceeds the configured CPU or memory limit");
        }
        let mut pages = Vec::with_capacity(header.run_meta.len());
        for (off, len) in header.run_meta {
            let mut buf = vec![0u8; len];
            gz.read_exact(&mut buf)
                .map_err(|_| format_err!("truncated RAM snapshot page run"))?;
            pages.push((off, buf));
        }
        if gz.read(&mut [0u8; 1])? != 0 || gz.into_inner().read(&mut [0u8; 1])? != 0 {
            bail!("unexpected data after RAM snapshot page runs");
        }

        let base_config = VmConfig {
            cpus: header.cpus,
            no_disk_cache: local.no_disk_cache || header.no_disk_cache,
            memory_mib: (header.memory_bytes / (1024 * 1024)) as u32,
            ..local.clone()
        };
        Ok(Self {
            base_config,
            devices: header.devices,
            memory_bytes: header.memory_bytes,
            monotonic_ns: header.monotonic_ns,
            vsock_init: header.vsock_init,
            pages,
        })
    }
}

/// Boot and load timing telemetry.
#[derive(Debug, Clone, Serialize)]
pub struct BootTimings {
    pub cpus: u32,
    pub module_load_ms: u64,
    pub from_cwasm_cache: bool,
    pub ready_ms: u64,
    pub total_boot_ms: u64,
    pub peak_rss_mib: f64,
}

#[derive(Clone, Copy, Debug)]
enum GlobalVal {
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
}

impl GlobalVal {
    fn from_wasm(v: Val) -> Option<Self> {
        match v {
            Val::I32(x) => Some(Self::I32(x)),
            Val::I64(x) => Some(Self::I64(x)),
            Val::F32(x) => Some(Self::F32(x)),
            Val::F64(x) => Some(Self::F64(x)),
            _ => None,
        }
    }

    fn to_wasm(self) -> Val {
        match self {
            Self::I32(x) => Val::I32(x),
            Self::I64(x) => Val::I64(x),
            Self::F32(x) => Val::F32(x),
            Self::F64(x) => Val::F64(x),
        }
    }
}

#[derive(Clone, Debug)]
enum CpuGlobals {
    Inline { values: [GlobalVal; 8], len: u8 },
    Heap(Vec<GlobalVal>),
}

impl Default for CpuGlobals {
    fn default() -> Self {
        Self::Inline {
            values: [GlobalVal::I32(0); 8],
            len: 0,
        }
    }
}

#[derive(Clone)]
enum GlobalHandles {
    Inline {
        globals: [Option<Global>; 8],
        len: u8,
    },
    Heap(Arc<[Global]>),
}

impl GlobalHandles {
    fn from_instance(inst: &Instance, store: &mut Store<TaskStore>) -> Result<Self> {
        let exported: Vec<Global> = inst
            .exports(&mut *store)
            .filter_map(|e| e.into_global())
            .collect();
        let mut globals = Vec::new();
        for g in exported {
            if matches!(g.ty(&*store).mutability(), wasmtime::Mutability::Var) {
                globals.push(g);
            }
        }
        if globals.is_empty() {
            bail!("wasm module exports no mutable globals for context switching");
        }
        if globals.len() <= 8 {
            let mut arr = [None; 8];
            for (slot, g) in arr.iter_mut().zip(globals.iter().copied()) {
                *slot = Some(g);
            }
            Ok(Self::Inline {
                globals: arr,
                len: globals.len() as u8,
            })
        } else {
            Ok(Self::Heap(Arc::from(globals)))
        }
    }

    #[inline]
    fn save(&self, caller: &mut Caller<'_, TaskStore>) -> CpuGlobals {
        match self {
            Self::Inline { globals, len } => {
                let mut values = [GlobalVal::I32(0); 8];
                let mut out_len = 0u8;
                for g in globals[..*len as usize].iter().flatten() {
                    if let Some(v) = GlobalVal::from_wasm(g.get(&mut *caller)) {
                        values[out_len as usize] = v;
                        out_len += 1;
                    }
                }
                CpuGlobals::Inline {
                    values,
                    len: out_len,
                }
            }
            Self::Heap(globals) => {
                let values = globals
                    .iter()
                    .filter_map(|g| GlobalVal::from_wasm(g.get(&mut *caller)))
                    .collect();
                CpuGlobals::Heap(values)
            }
        }
    }

    #[inline]
    fn restore_caller(&self, caller: &mut Caller<'_, TaskStore>, g: CpuGlobals) {
        match (self, g) {
            (
                Self::Inline { globals, len },
                CpuGlobals::Inline {
                    values,
                    len: val_len,
                },
            ) => {
                let n = (*len).min(val_len) as usize;
                for i in 0..n {
                    if let Some(handle) = globals[i] {
                        let _ = handle.set(&mut *caller, values[i].to_wasm());
                    }
                }
            }
            (Self::Heap(globals), CpuGlobals::Heap(values)) => {
                for (handle, val) in globals.iter().zip(values) {
                    let _ = handle.set(&mut *caller, val.to_wasm());
                }
            }
            (Self::Inline { globals, len }, CpuGlobals::Heap(values)) => {
                for (handle, val) in globals[..*len as usize].iter().flatten().zip(values) {
                    let _ = handle.set(&mut *caller, val.to_wasm());
                }
            }
            (
                Self::Heap(globals),
                CpuGlobals::Inline {
                    values,
                    len: val_len,
                },
            ) => {
                for (handle, val) in globals.iter().zip(&values[..val_len as usize]) {
                    let _ = handle.set(&mut *caller, val.to_wasm());
                }
            }
        }
    }

    #[inline]
    fn restore_store(&self, store: &mut Store<TaskStore>, g: CpuGlobals) {
        match (self, g) {
            (
                Self::Inline { globals, len },
                CpuGlobals::Inline {
                    values,
                    len: val_len,
                },
            ) => {
                let n = (*len).min(val_len) as usize;
                for i in 0..n {
                    if let Some(handle) = globals[i] {
                        let _ = handle.set(&mut *store, values[i].to_wasm());
                    }
                }
            }
            (Self::Heap(globals), CpuGlobals::Heap(values)) => {
                for (handle, val) in globals.iter().zip(values) {
                    let _ = handle.set(&mut *store, val.to_wasm());
                }
            }
            (Self::Inline { globals, len }, CpuGlobals::Heap(values)) => {
                for (handle, val) in globals[..*len as usize].iter().flatten().zip(values) {
                    let _ = handle.set(&mut *store, val.to_wasm());
                }
            }
            (
                Self::Heap(globals),
                CpuGlobals::Inline {
                    values,
                    len: val_len,
                },
            ) => {
                for (handle, val) in globals.iter().zip(&values[..val_len as usize]) {
                    let _ = handle.set(&mut *store, val.to_wasm());
                }
            }
        }
    }
}

struct ResumeMsg {
    prev_task: i64,
    globals: CpuGlobals,
}

enum SlotState {
    Empty,
    Resumed(ResumeMsg),
    Dead,
}

/// Persistent per-task park/resume slot eliminating per-switch `mpsc::sync_channel` allocations.
struct TaskSlot {
    state: Mutex<SlotState>,
    cv: Condvar,
}

impl TaskSlot {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlotState::Empty),
            cv: Condvar::new(),
        }
    }

    #[inline]
    fn resume(&self, msg: ResumeMsg) {
        let mut g = self.state.lock().unwrap();
        if !matches!(*g, SlotState::Dead) {
            *g = SlotState::Resumed(msg);
            self.cv.notify_one();
        }
    }

    #[inline]
    fn kill(&self) {
        let mut g = self.state.lock().unwrap();
        *g = SlotState::Dead;
        self.cv.notify_one();
    }

    #[inline]
    fn wait(&self) -> Option<ResumeMsg> {
        let mut g = self.state.lock().unwrap();
        loop {
            match std::mem::replace(&mut *g, SlotState::Empty) {
                SlotState::Empty => {
                    g = self.cv.wait(g).unwrap();
                }
                SlotState::Resumed(msg) => return Some(msg),
                SlotState::Dead => {
                    *g = SlotState::Dead;
                    return None;
                }
            }
        }
    }
}

struct ForkAssignment {
    prev: i64,
    next: i64,
    globals: CpuGlobals,
}

enum IdleSlotState {
    Waiting,
    Work(ForkAssignment),
    Exit,
}

struct IdleSlot {
    state: Mutex<IdleSlotState>,
    cv: Condvar,
}

impl IdleSlot {
    fn new() -> Self {
        Self {
            state: Mutex::new(IdleSlotState::Waiting),
            cv: Condvar::new(),
        }
    }

    fn assign(&self, work: ForkAssignment) {
        let mut g = self.state.lock().unwrap();
        if matches!(*g, IdleSlotState::Waiting) {
            *g = IdleSlotState::Work(work);
            self.cv.notify_one();
        }
    }

    fn close(&self) {
        let mut g = self.state.lock().unwrap();
        *g = IdleSlotState::Exit;
        self.cv.notify_one();
    }

    fn wait(&self) -> Option<ForkAssignment> {
        let mut g = self.state.lock().unwrap();
        loop {
            match std::mem::replace(&mut *g, IdleSlotState::Waiting) {
                IdleSlotState::Waiting => {
                    g = self.cv.wait(g).unwrap();
                }
                IdleSlotState::Work(work) => return Some(work),
                IdleSlotState::Exit => {
                    *g = IdleSlotState::Exit;
                    return None;
                }
            }
        }
    }
}

struct OpenFile {
    data: Arc<Vec<u8>>,
    pos: usize,
}

// kwemu reuses the same JIT slot numbers on different CPUs. Linux also drops a
// migrated task's old stack on its original CPU after it has started elsewhere.
struct Vcpu {
    started: AtomicBool,
    resumers: Mutex<HashMap<i64, Arc<TaskSlot>>>,
    idle_workers: Mutex<Vec<Arc<IdleSlot>>>,
    jit: SharedJitState,
    wait_addr: AtomicU64,
}

const NO_WAIT: u64 = u64::MAX;

struct CapturedRam {
    memory_bytes: usize,
    monotonic_ns: u64,
    devices: RamDevices,
    pages: Vec<(u64, Vec<u8>)>,
}

struct VmState {
    engine: Engine,
    module: Module,
    instance_pre: OnceLock<InstancePre<TaskStore>>,
    memory: SharedMemory,
    memory_bytes: usize,
    boot_instant: Instant,
    monotonic_base_ns: u64,
    args: Vec<Vec<u8>>,
    initrd: Arc<Vec<u8>>,
    disks: Vec<BlockDevice>,
    forward_console: bool,
    console_clients: Mutex<Vec<std::net::TcpStream>>,
    time_warp: bool,
    virtual_offset_ns: AtomicU64,
    vm_deadline: Option<Instant>,
    ram_restore: bool,
    pending_snapshot: Mutex<Option<mpsc::SyncSender<Result<CapturedRam>>>>,

    // Exported linear-memory address of `wasm_host_irqs` (0 until boot instance attaches)
    irq_addr: AtomicUsize,

    // At most one task executes guest instructions on each vCPU.
    cpus: Vec<Vcpu>,
    switches: AtomicI32,

    // Console stdin. CPU 0 waits on the kernel's shared interrupt word.
    wake_mu: Mutex<VecDeque<u8>>,

    // Open virtual initrd files (fd >= 4)
    open_files: Mutex<HashMap<u32, OpenFile>>,

    // Subsystems
    vsock: Mutex<Option<Arc<VsockHost>>>,
    net: Mutex<Option<Arc<dyn NetDevice>>>,
    display: Arc<DisplayHost>,
    input: Mutex<Option<Arc<InputHost>>>,
    virtio: Mutex<Option<Arc<VirtioHost>>>,
    virtio_gpu: Mutex<Option<(Arc<VirtioGpu>, usize)>>,
    shm: Mutex<Option<Arc<ShmHost>>>,
    sound: Arc<SoundHost>,
    #[cfg(feature = "vulkan")]
    vulkan: Mutex<Option<Arc<crate::vulkan::VulkanHost>>>,
    console_log: Option<Mutex<VecDeque<u8>>>,
    pause: Arc<PauseController>,
    monitor: Arc<Monitor>,
    vmi: Arc<VmiTracker>,
    last_monotonic_ns: AtomicU64,

    // Shutdown coordination
    // Each worker holds one sender until it has released its VM state.
    // Closing the original sender at exit makes disconnection a join barrier.
    workers: Mutex<Option<Arc<mpsc::Sender<()>>>>,
    workers_done: Mutex<mpsc::Receiver<()>>,
    exit_mu: Mutex<()>,
    exit_cv: Condvar,
    exited: AtomicBool,
    timed_out: AtomicBool,
    exit_code: AtomicI32,
}

struct TaskStore {
    vm: Arc<VmState>,
    cpu_id: usize,
    globals: Option<GlobalHandles>,
    slot: Arc<TaskSlot>,
    init_flag_val: i64,
    jit: TaskJitState,
    limits: StoreLimits,
}

/// Relaxed-atomic bulk read from `wasmtime::SharedMemory` using aligned `AtomicU64` loads
/// (unrolled 4x for 32 bytes/iter) with `AtomicU8` edges. Sound under Rust's atomic memory model.
#[inline]
pub(crate) fn shared_mem_read(data: &[std::cell::UnsafeCell<u8>], addr: usize, dst: &mut [u8]) {
    let len = dst.len();
    if len == 0 || addr.saturating_add(len) > data.len() {
        return;
    }
    let base = unsafe { data.as_ptr().add(addr) as *mut u8 };
    if len < 16 {
        for (i, b) in dst.iter_mut().enumerate() {
            unsafe {
                *b = AtomicU8::from_ptr(base.add(i)).load(Ordering::Relaxed);
            }
        }
        return;
    }
    let prefix = base.align_offset(8).min(len);
    for (i, b) in dst[..prefix].iter_mut().enumerate() {
        unsafe {
            *b = AtomicU8::from_ptr(base.add(i)).load(Ordering::Relaxed);
        }
    }
    let mut pos = prefix;
    let rem = len - prefix;
    let words = rem / 8;
    let aligned = unsafe { base.add(prefix) as *mut u64 };
    let mut w = 0usize;
    while w + 4 <= words {
        unsafe {
            let v0 = AtomicU64::from_ptr(aligned.add(w)).load(Ordering::Relaxed);
            let v1 = AtomicU64::from_ptr(aligned.add(w + 1)).load(Ordering::Relaxed);
            let v2 = AtomicU64::from_ptr(aligned.add(w + 2)).load(Ordering::Relaxed);
            let v3 = AtomicU64::from_ptr(aligned.add(w + 3)).load(Ordering::Relaxed);
            dst[pos..pos + 8].copy_from_slice(&v0.to_ne_bytes());
            dst[pos + 8..pos + 16].copy_from_slice(&v1.to_ne_bytes());
            dst[pos + 16..pos + 24].copy_from_slice(&v2.to_ne_bytes());
            dst[pos + 24..pos + 32].copy_from_slice(&v3.to_ne_bytes());
        }
        w += 4;
        pos += 32;
    }
    while w < words {
        unsafe {
            let v = AtomicU64::from_ptr(aligned.add(w)).load(Ordering::Relaxed);
            dst[pos..pos + 8].copy_from_slice(&v.to_ne_bytes());
        }
        w += 1;
        pos += 8;
    }
    for (i, b) in dst.iter_mut().enumerate().skip(pos) {
        unsafe {
            *b = AtomicU8::from_ptr(base.add(i)).load(Ordering::Relaxed);
        }
    }
}

/// Relaxed-atomic bulk write to `wasmtime::SharedMemory` using aligned `AtomicU64` stores
/// (unrolled 4x for 32 bytes/iter) with `AtomicU8` edges. Sound under Rust's atomic memory model.
#[inline]
pub(crate) fn shared_mem_write(data: &[std::cell::UnsafeCell<u8>], addr: usize, src: &[u8]) {
    let len = src.len();
    if len == 0 || addr.saturating_add(len) > data.len() {
        return;
    }
    let base = unsafe { data.as_ptr().add(addr) as *mut u8 };
    if len < 16 {
        for (i, &b) in src.iter().enumerate() {
            unsafe {
                AtomicU8::from_ptr(base.add(i)).store(b, Ordering::Relaxed);
            }
        }
        return;
    }
    let prefix = base.align_offset(8).min(len);
    for (i, &b) in src[..prefix].iter().enumerate() {
        unsafe {
            AtomicU8::from_ptr(base.add(i)).store(b, Ordering::Relaxed);
        }
    }
    let mut pos = prefix;
    let rem = len - prefix;
    let words = rem / 8;
    let aligned = unsafe { base.add(prefix) as *mut u64 };
    let mut w = 0usize;
    while w + 4 <= words {
        let v0 = u64::from_ne_bytes(src[pos..pos + 8].try_into().unwrap());
        let v1 = u64::from_ne_bytes(src[pos + 8..pos + 16].try_into().unwrap());
        let v2 = u64::from_ne_bytes(src[pos + 16..pos + 24].try_into().unwrap());
        let v3 = u64::from_ne_bytes(src[pos + 24..pos + 32].try_into().unwrap());
        unsafe {
            AtomicU64::from_ptr(aligned.add(w)).store(v0, Ordering::Relaxed);
            AtomicU64::from_ptr(aligned.add(w + 1)).store(v1, Ordering::Relaxed);
            AtomicU64::from_ptr(aligned.add(w + 2)).store(v2, Ordering::Relaxed);
            AtomicU64::from_ptr(aligned.add(w + 3)).store(v3, Ordering::Relaxed);
        }
        w += 4;
        pos += 32;
    }
    while w < words {
        let v = u64::from_ne_bytes(src[pos..pos + 8].try_into().unwrap());
        unsafe {
            AtomicU64::from_ptr(aligned.add(w)).store(v, Ordering::Relaxed);
        }
        w += 1;
        pos += 8;
    }
    for (i, &b) in src.iter().enumerate().skip(pos) {
        unsafe {
            AtomicU8::from_ptr(base.add(i)).store(b, Ordering::Relaxed);
        }
    }
}

impl VmState {
    fn capture_ram_pages(&self, free_map: i64, free_bits: i64) -> Vec<(u64, Vec<u8>)> {
        let total_pages = self.memory_bytes / PAGE_BYTES;
        let bits = (free_bits.max(0) as usize).min(total_pages);
        let mut bitmap = vec![0; bits.div_ceil(8)];
        if !bitmap.is_empty() && free_map > 0 {
            self.mem_read(free_map as usize, &mut bitmap);
        }

        let mut pages = Vec::new();
        let mut run_start = 0;
        // The extra iteration closes a used run at the end of RAM.
        for page in 0..=total_pages {
            let free = page < bits && bitmap[page / 8] & (1 << (page % 8)) != 0;
            if free || page == total_pages {
                if run_start < page {
                    let offset = run_start * PAGE_BYTES;
                    let mut data = vec![0; (page - run_start) * PAGE_BYTES];
                    self.mem_read(offset, &mut data);
                    pages.push((offset as u64, data));
                }
                run_start = page + 1;
            }
        }
        pages
    }

    fn buffer(&self, addr: u64, len: u64, limit: usize) -> Option<Range<usize>> {
        guest_range(self.memory_bytes, addr, len, limit)
    }

    // Copy descriptors once, before making any changes to a disk or stream. Another
    // vCPU can change guest memory at any time, including between validation and I/O.
    fn io_vectors(
        &self,
        table: u64,
        count: u32,
        wide: bool,
        budget: usize,
    ) -> Option<(Vec<Range<usize>>, usize)> {
        let count = count as usize;
        if count > MAX_IOVECS {
            return None;
        }
        let stride = if wide { 16 } else { 8 };
        let table = self.buffer(table, (count * stride) as u64, MAX_IOVECS * stride)?;
        let mut vectors = Vec::with_capacity(count);
        let mut total = 0;
        for row in table.step_by(stride) {
            let (addr, len) = if wide {
                (self.mem_read_u64(row), self.mem_read_u64(row + 8))
            } else {
                (
                    self.mem_read_u32(row).into(),
                    self.mem_read_u32(row + 4).into(),
                )
            };
            let range = self.buffer(addr, len, budget - total)?;
            total += range.len();
            vectors.push(range);
        }
        Some((vectors, total))
    }

    fn spawn_worker(
        self: &Arc<Self>,
        name: String,
        stack_bytes: usize,
        run: impl FnOnce(&Arc<Self>) -> Result<()> + Send + 'static,
    ) -> Result<()> {
        let worker = {
            let workers = self.workers.lock().unwrap();
            let sender = workers.as_ref().ok_or_else(|| format_err!("vm_exited"))?;
            if Arc::strong_count(sender) > MAX_HOST_WORKERS {
                bail!("guest reached its host worker limit");
            }
            Arc::clone(sender)
        };
        let vm = self.clone();
        std::thread::Builder::new()
            .name(name)
            .stack_size(stack_bytes)
            .spawn(move || {
                let result = run(&vm);
                if !vm.exited.load(Ordering::SeqCst) {
                    let err = result
                        .err()
                        .unwrap_or_else(|| format_err!("kernel entry returned"));
                    if err.root_cause().to_string() != "task_dead" {
                        eprintln!(
                            "[unkernel-rs] {}: {err:#}",
                            std::thread::current().name().unwrap()
                        );
                        vm.trigger_exit(254);
                    }
                }
                drop(vm);
                drop(worker);
            })
            .context("spawn guest worker")?;
        Ok(())
    }

    fn mem_read(&self, addr: usize, dst: &mut [u8]) {
        shared_mem_read(self.memory.data(), addr, dst);
    }

    fn mem_write(&self, addr: usize, src: &[u8]) {
        shared_mem_write(self.memory.data(), addr, src);
    }

    fn mem_read_u16(&self, addr: usize) -> u16 {
        let mut buf = [0u8; 2];
        self.mem_read(addr, &mut buf);
        u16::from_le_bytes(buf)
    }

    fn mem_read_u32(&self, addr: usize) -> u32 {
        let mut buf = [0u8; 4];
        self.mem_read(addr, &mut buf);
        u32::from_le_bytes(buf)
    }

    fn mem_read_u64(&self, addr: usize) -> u64 {
        let mut buf = [0u8; 8];
        self.mem_read(addr, &mut buf);
        u64::from_le_bytes(buf)
    }

    fn mem_write_u32(&self, addr: usize, v: u32) {
        self.mem_write(addr, &v.to_le_bytes());
    }

    fn mem_write_u64(&self, addr: usize, v: u64) {
        self.mem_write(addr, &v.to_le_bytes());
    }

    fn monotonic_ns(&self) -> u64 {
        let paused = self.pause.paused_ns();
        let warp = self.virtual_offset_ns.load(Ordering::Relaxed);
        let raw = self
            .monotonic_base_ns
            .saturating_add(self.boot_instant.elapsed().as_nanos() as u64)
            .saturating_sub(paused)
            .saturating_add(warp);
        let prev = self.last_monotonic_ns.fetch_max(raw, Ordering::Relaxed);
        prev.max(raw)
    }

    fn realtime_ns(&self) -> u64 {
        let warp = self.virtual_offset_ns.load(Ordering::Relaxed);
        (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64)
            .saturating_add(warp)
    }

    fn atomic_word(&self, addr: usize) -> Option<&AtomicU32> {
        let data = self.memory.data();
        if addr == 0 || !addr.is_multiple_of(4) || addr > data.len().checked_sub(4)? {
            return None;
        }
        // Shared Wasm memory is page-aligned and never shrinks.
        Some(unsafe { AtomicU32::from_ptr(data[addr].get().cast()) })
    }

    fn clear_irqs(&self) {
        if let Some(word) = self.atomic_word(self.irq_addr.load(Ordering::Acquire)) {
            word.store(0, Ordering::SeqCst);
        }
    }

    fn set_irq_bits(&self, bits: u32) {
        let addr = self.irq_addr.load(Ordering::Acquire);
        if let Some(word) = self.atomic_word(addr) {
            word.fetch_or(bits.to_le(), Ordering::SeqCst);
            let _ = self.memory.atomic_notify(addr as u64, u32::MAX);
        }
    }

    fn irq_callback(self: &Arc<Self>, bits: u32) -> Arc<dyn Fn() + Send + Sync> {
        let state = Arc::downgrade(self);
        Arc::new(move || {
            if let Some(state) = state.upgrade() {
                state.set_irq_bits(bits);
            }
        })
    }

    fn push_console_input(&self, bytes: &[u8]) {
        {
            let mut q = self.wake_mu.lock().unwrap();
            q.extend(bytes);
        }
        self.set_irq_bits(IRQ_CONSOLE_BIT);
    }

    fn trigger_exit(&self, code: i32) {
        if !self.exited.swap(true, Ordering::SeqCst) {
            self.workers.lock().unwrap().take();
            self.exit_code.store(code, Ordering::SeqCst);
            self.monitor.shutdown();
            if let Some(vsock) = self.vsock.lock().unwrap().as_ref() {
                vsock.shutdown();
            }
            if let Some(net) = self.net.lock().unwrap().as_ref() {
                net.shutdown();
            }
            if let Some(shm) = self.shm.lock().unwrap().as_ref() {
                shm.shutdown();
            }
            self.sound.close_streams();
            #[cfg(feature = "vulkan")]
            if let Some(vk) = self.vulkan.lock().unwrap().as_ref() {
                vk.shutdown();
            }
            self.engine.increment_epoch();
            for cpu in &self.cpus {
                let parked: Vec<Arc<TaskSlot>> = {
                    cpu.resumers
                        .lock()
                        .unwrap()
                        .drain()
                        .map(|(_, s)| s)
                        .collect()
                };
                for slot in parked {
                    slot.kill();
                }
                let idle: Vec<Arc<IdleSlot>> =
                    { cpu.idle_workers.lock().unwrap().drain(..).collect() };
                for slot in idle {
                    slot.close();
                }
            }
            {
                let _g = self.exit_mu.lock().unwrap();
                self.exit_cv.notify_all();
            }
            // An epoch cannot interrupt a native Wasm atomic wait. Repeat the
            // notify if shutdown raced the interval between publishing its
            // address and actually parking. No new wait can park after exit.
            loop {
                let mut waiting = false;
                for cpu in &self.cpus {
                    let addr = cpu.wait_addr.load(Ordering::SeqCst);
                    if addr != NO_WAIT {
                        let _ = self.memory.atomic_notify(addr, u32::MAX);
                        waiting = true;
                    }
                }
                if !waiting {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    fn stop_workers(&self, code: i32) {
        self.trigger_exit(code);
        let _ = self.workers_done.lock().unwrap().recv();
    }

    fn wait32(
        &self,
        cpu: usize,
        addr: u64,
        expected: u32,
        timeout: Option<Duration>,
    ) -> Result<i32> {
        let slot = &self.cpus[cpu].wait_addr;
        slot.store(addr, Ordering::SeqCst);
        let result = if self.exited.load(Ordering::SeqCst) {
            Err(format_err!("vm_exited"))
        } else {
            self.memory
                .atomic_wait32(addr, expected, timeout)
                .map(|r| r as i32)
                .map_err(Into::into)
        };
        slot.store(NO_WAIT, Ordering::SeqCst);
        result
    }
}

fn build_linker(vm: &Arc<VmState>, store: &Store<TaskStore>) -> Result<Linker<TaskStore>> {
    let mut linker: Linker<TaskStore> = Linker::new(&vm.engine);

    // 1. Shared linear memory
    linker.define(store, "env", "memory", vm.memory.clone())?;

    // 2. Cooperative kernel task switching & core runtime imports
    linker.func_wrap(
        "unkernel",
        "wasm_switch_to",
        |mut caller: Caller<'_, TaskStore>,
         prev: i64,
         next: i64,
         is_new: i32,
         prev_dead: i32|
         -> Result<i64> {
            let vm = caller.data().vm.clone();
            if vm.exited.load(Ordering::SeqCst) || !vm.pause.wait_if_paused() {
                return Err(format_err!("vm_exited"));
            }
            vm.switches.fetch_add(1, Ordering::Relaxed);
            let cpu_id = caller.data().cpu_id;
            let cpu = &vm.cpus[cpu_id];
            vm.vmi
                .on_cpu_switch(cpu_id, prev, next, prev_dead, &vm.monitor);

            let handles = caller
                .data()
                .globals
                .as_ref()
                .expect("globals attached")
                .clone();
            let my_slot = caller.data().slot.clone();
            let saved_globals = handles.save(&mut caller);

            let mut stale_slots: [Option<Arc<TaskSlot>>; 3] = [None, None, None];
            let mut next_slot: Option<Arc<TaskSlot>> = None;
            {
                let mut parked = cpu.resumers.lock().unwrap();
                if vm.exited.load(Ordering::SeqCst) {
                    bail!("vm_exited");
                }
                if prev_dead == 0 {
                    if let Some(old) = parked.insert(prev, Arc::clone(&my_slot))
                        && !Arc::ptr_eq(&old, &my_slot)
                    {
                        stale_slots[0] = Some(old);
                    }
                } else {
                    stale_slots[0] = parked.remove(&prev);
                }
                if is_new != 0 {
                    stale_slots[1] = parked.remove(&next);
                } else {
                    next_slot = parked.remove(&next);
                }
            }
            for stale in stale_slots.into_iter().flatten() {
                stale.kill();
            }

            if is_new != 0 {
                let recycled = { cpu.idle_workers.lock().unwrap().pop() };
                let assignment = ForkAssignment {
                    prev,
                    next,
                    globals: saved_globals,
                };
                if let Some(idle) = recycled {
                    idle.assign(assignment);
                } else {
                    vm.spawn_worker(format!("kthread-{cpu_id}-{next:x}"), 2 << 20, move |vm| {
                        run_forked_task(vm, cpu_id, assignment)
                    })?;
                }
            } else {
                match next_slot {
                    Some(slot) => {
                        slot.resume(ResumeMsg {
                            prev_task: prev,
                            globals: saved_globals,
                        });
                    }
                    None => {
                        if !vm.exited.load(Ordering::SeqCst) {
                            eprintln!("[unkernel-rs] fatal: switch to unknown task {next:#x}");
                            vm.trigger_exit(254);
                        }
                        return Err(format_err!("vm_exited"));
                    }
                }
            }

            if prev_dead != 0 {
                return Err(format_err!("task_dead"));
            }

            match my_slot.wait() {
                Some(msg) => {
                    if vm.exited.load(Ordering::SeqCst) || !vm.pause.wait_if_paused() {
                        return Err(format_err!("vm_exited"));
                    }
                    handles.restore_caller(&mut caller, msg.globals);
                    // Fast lock-free JIT epoch sync on resume
                    let mut task_jit = std::mem::take(&mut caller.data_mut().jit);
                    let sync_res =
                        cpu.jit
                            .sync_task(&mut caller, &vm.engine, &vm.memory, &mut task_jit);
                    caller.data_mut().jit = task_jit;
                    sync_res?;
                    Ok(msg.prev_task)
                }
                None => Err(format_err!("task_dead")),
            }
        },
    )?;

    linker.func_wrap(
        "unkernel",
        "wasm_stack_drop",
        |caller: Caller<'_, TaskStore>, task: i64| {
            // Linux restarted this task on another CPU. Only its old stack dies.
            let data = caller.data();
            let dropped = data.vm.cpus[data.cpu_id]
                .resumers
                .lock()
                .unwrap()
                .remove(&task);
            if let Some(slot) = dropped {
                slot.kill();
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_init_flag",
        |caller: Caller<'_, TaskStore>| -> i64 { caller.data().init_flag_val },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_cpu_count",
        |caller: Caller<'_, TaskStore>| caller.data().vm.cpus.len() as i32,
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_cpu_start",
        |caller: Caller<'_, TaskStore>, id: i32, idle: i64| -> Result<i32> {
            let data = caller.data();
            let vm = &data.vm;
            let cpu_id = id as usize;
            let Some(cpu) = vm.cpus.get(cpu_id) else {
                return Ok(-ENODEV);
            };
            if data.cpu_id != 0 || cpu_id == 0 || cpu.started.swap(true, Ordering::SeqCst) {
                return Ok(-ENODEV);
            }
            // A fresh instance runs the Wasm data-segment initializer. CPU 0
            // reserves this word at boot and wasm-ld sets it to 2 on completion.
            if !vm
                .atomic_word(data.init_flag_val as usize)
                .is_some_and(|word| word.load(Ordering::Acquire) == 2u32.to_le())
            {
                bail!("cannot start vCPU {id}: shared kernel data is not initialized");
            }
            vm.spawn_worker(format!("unkernel-cpu-{id}"), 2 << 20, move |vm| {
                let (mut store, instance, _) = instantiate_for_task(vm, cpu_id)?;
                let entry = if vm.ram_restore {
                    "kw_secondary_resume"
                } else {
                    "kw_secondary_entry"
                };
                instance
                    .get_typed_func::<i64, ()>(&mut store, entry)?
                    .call(&mut store, idle)
            })?;
            Ok(0)
        },
    )?;
    linker.func_wrap(
        "unkernel_rs",
        "atomic_wait32",
        |caller: Caller<'_, TaskStore>,
         base: u32,
         expected: u32,
         ns: i64,
         offset: u64|
         -> Result<i32> {
            let addr = u64::from(base)
                .checked_add(offset)
                .ok_or(wasmtime::Trap::MemoryOutOfBounds)?;
            let data = caller.data();
            data.vm.wait32(
                data.cpu_id,
                addr,
                expected,
                (ns >= 0).then(|| Duration::from_nanos(ns as u64)),
            )
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_snapshot_point",
        |caller: Caller<'_, TaskStore>,
         result: i32,
         blocker: i64,
         free_map: i64,
         free_bits: i64|
         -> i32 {
            let vm = &caller.data().vm;
            let tx = vm.pending_snapshot.lock().unwrap().take();
            let Some(tx) = tx else {
                return 0;
            };
            if result != 0 {
                let mut blocker_name = String::new();
                if blocker != 0 {
                    let mut buf = [0u8; 64];
                    vm.mem_read(blocker as usize, &mut buf);
                    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    blocker_name = String::from_utf8_lossy(&buf[..nul]).into_owned();
                }
                let _ = tx.send(Err(format_err!(
                    "snapshot park failed (errno={}, blocker={blocker_name:?})",
                    -i64::from(result)
                )));
                return 0;
            }

            let shm = vm
                .shm
                .lock()
                .unwrap()
                .clone()
                .expect("shm initialized before boot");
            let snapshot = shm.with_snapshot(|shm| CapturedRam {
                memory_bytes: vm.memory_bytes,
                monotonic_ns: vm.monotonic_ns(),
                devices: RamDevices {
                    framebuffer: vm.display.framebuffer_snapshot(),
                    shm,
                    sound: vm.sound.snapshot(),
                },
                pages: vm.capture_ram_pages(free_map, free_bits),
            });
            let _ = tx.send(snapshot);
            0
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_dump_stacktrace",
        |caller: Caller<'_, TaskStore>, buf: i64, max: i64| {
            if max > 0 {
                caller.data().vm.mem_write(buf as usize, &[0u8]);
            }
        },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_console_size", || -> i32 {
        (120 << 16) | 40
    })?;

    // 3. Multi-disk block driver (dev 0 = RO distro EROFS, dev 1 = optional RW/COW persistent ext4)
    linker.func_wrap(
        "unkernel",
        "wasm_driver_block_info",
        |caller: Caller<'_, TaskStore>, dev: i32, info_ptr: i64| -> i32 {
            let vm = &caller.data().vm;
            if dev < 0 {
                return -ENODEV;
            }
            let Some(disk) = vm.disks.get(dev as usize) else {
                return -ENODEV;
            };
            let Some(info) = vm.buffer(info_ptr as u64, 16, 16) else {
                return -EIO;
            };
            let p = info.start;
            vm.mem_write_u64(p, disk.size);
            vm.mem_write_u32(p + 8, disk.flags());
            vm.mem_write_u32(p + 12, 512);
            0
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_block_submit",
        |caller: Caller<'_, TaskStore>, req_ptr: i64| -> i32 {
            let vm = &caller.data().vm;
            let Some(header) = vm.buffer(req_ptr as u64, REQ_SEGS as u64, REQ_SEGS) else {
                return -EIO;
            };
            let p = header.start;
            let dev = vm.mem_read_u32(p) as usize;
            let op = vm.mem_read_u32(p + 4);
            let bytes = vm.mem_read_u64(p + 16);
            let nseg = vm.mem_read_u32(p + 24);
            let Some(disk) = vm.disks.get(dev) else {
                return -ENODEV;
            };
            // A flush has no data range and the guest can leave its sector unset.
            let off = if op == OP_FLUSH {
                0
            } else {
                if bytes > MAX_IO_BYTES as u64 {
                    return -EIO;
                }
                let Some(offset) = vm
                    .mem_read_u64(p + 8)
                    .checked_mul(512)
                    .filter(|&offset| offset <= disk.size && bytes <= disk.size - offset)
                else {
                    return -EIO;
                };
                offset
            };
            match op {
                OP_READ | OP_WRITE => {
                    if op == OP_WRITE && disk.read_only {
                        return -EROFS_LINUX;
                    }
                    let Some((segments, total)) =
                        vm.io_vectors(header.end as u64, nseg, true, bytes as usize)
                    else {
                        return -EIO;
                    };
                    if total as u64 != bytes {
                        return -EIO;
                    }
                    if op == OP_WRITE {
                        return block_result(disk.write_segments(
                            off,
                            bytes,
                            &segments,
                            |addr, buf| vm.mem_read(addr, buf),
                        ));
                    }
                    let mut cur_off = off;
                    if let Some(slice) = disk.readonly_slice(cur_off, total) {
                        let mut pos = 0usize;
                        for range in segments {
                            let len = range.len();
                            vm.mem_write(range.start, &slice[pos..pos + len]);
                            pos += len;
                        }
                        return 0;
                    }
                    let mut scratch = vec![0u8; total.min(65536)];
                    for range in segments {
                        for addr in range.clone().step_by(65536) {
                            let chunk = &mut scratch[..(range.end - addr).min(65536)];
                            if disk.read_at(cur_off, chunk).is_err() {
                                return -EIO;
                            }
                            vm.mem_write(addr, chunk);
                            cur_off += chunk.len() as u64;
                        }
                    }
                    0
                }
                OP_FLUSH => {
                    if disk.flush().is_err() {
                        -EIO
                    } else {
                        0
                    }
                }
                OP_DISCARD => {
                    if disk.read_only {
                        return -EROFS_LINUX;
                    }
                    block_result(disk.discard(off, bytes))
                }
                OP_WRITE_ZEROES => {
                    if disk.read_only {
                        return -EROFS_LINUX;
                    }
                    block_result(disk.write_zeroes(off, bytes))
                }
                _ => -EOPNOTSUPP,
            }
        },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_block_reap", || -> i64 { 0 })?;

    // 4. Virtio-vsock host bridge (used by kwtty exec/PTY and 9P2000.L mounts)
    linker.func_wrap(
        "unkernel",
        "wasm_driver_vsock_init",
        |caller: Caller<'_, TaskStore>, guest_cid: i32, rx_max: i32| -> i32 {
            let guard = caller.data().vm.vsock.lock().unwrap();
            match guard.as_ref() {
                Some(vsock) => vsock.driver_init(guest_cid as u32, rx_max as u32),
                None => -ENODEV,
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_vsock_send",
        |caller: Caller<'_, TaskStore>, hdr_ptr: i64, data_ptr: i64, len: i32| -> i32 {
            let vm = &caller.data().vm;
            let vsock = { vm.vsock.lock().unwrap().clone() };
            let Some(vsock) = vsock else {
                return -ENODEV;
            };
            let h = crate::vsock::VSOCK_HEADER_SIZE;
            let Some(header) = vm.buffer(hdr_ptr as u64, h as u64, h) else {
                return -EIO;
            };
            let Some(data) = vm.buffer(data_ptr as u64, len as u64, MAX_PACKET_BYTES) else {
                return -EIO;
            };
            let mut hdr = [0u8; crate::vsock::VSOCK_HEADER_SIZE];
            vm.mem_read(header.start, &mut hdr);
            let dst_port = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
            if dst_port == P9_VSOCK_PORT && vm.monitor.is_active() {
                vm.vmi.record_p9_tx(&vm.monitor);
            }
            if data.is_empty() {
                vsock.driver_send_parts(&hdr, &[])
            } else if data.len() <= 16_384 {
                let mut stack_buf = [0u8; 16_384];
                let slice = &mut stack_buf[..data.len()];
                vm.mem_read(data.start, slice);
                vsock.driver_send_parts(&hdr, slice)
            } else {
                let mut payload = vec![0u8; data.len()];
                vm.mem_read(data.start, &mut payload);
                vsock.driver_send_parts(&hdr, &payload)
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_vsock_rx_len",
        |caller: Caller<'_, TaskStore>| -> i32 {
            let guard = caller.data().vm.vsock.lock().unwrap();
            guard.as_ref().map(|v| v.driver_rx_len()).unwrap_or(0)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_vsock_recv",
        |caller: Caller<'_, TaskStore>, buf_ptr: i64, max: i32| -> i32 {
            let vm = &caller.data().vm;
            let limit = MAX_PACKET_BYTES + crate::vsock::VSOCK_HEADER_SIZE;
            if max < 0
                || (buf_ptr != 0
                    && vm
                        .buffer(buf_ptr as u64, (max as u64).min(limit as u64), limit)
                        .is_none())
            {
                return -EIO;
            }
            let pkt = {
                let guard = vm.vsock.lock().unwrap();
                guard.as_ref().and_then(|v| v.driver_recv())
            };
            let Some(pkt) = pkt else {
                return 0;
            };
            if buf_ptr != 0 {
                let n = pkt.len().min(max as usize).min(limit);
                vm.mem_write(buf_ptr as usize, &pkt[..n]);
            }
            pkt.len() as i32
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_vsock_keep",
        |_: i32, _: i32| -> i32 { 0 },
    )?;

    // 5. Cranelift guest JIT (kw_host_jit_*)
    linker.func_wrap(
        "unkernel",
        "kw_host_jit_caps",
        |caller: Caller<'_, TaskStore>| -> i32 {
            let has_table = caller.data().jit.table.is_some();
            let data = caller.data();
            data.vm.cpus[data.cpu_id].jit.caps(has_table, false)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "kw_host_jit_compile",
        |mut caller: Caller<'_, TaskStore>, ptr: i64, len: i64, slot: i32, flags: i32| -> i32 {
            let vm = caller.data().vm.clone();
            let Some(range) = vm.buffer(ptr as u64, len as u64, crate::jit::MAX_JIT_MODULE_BYTES)
            else {
                return -1;
            };
            if !vm.cpus[caller.data().cpu_id].jit.accepts(range.len()) {
                return -1;
            }
            let mut wasm_bytes = vec![0u8; range.len()];
            vm.mem_read(range.start, &mut wasm_bytes);
            let mut task_jit = std::mem::take(&mut caller.data_mut().jit);
            let rc = vm.cpus[caller.data().cpu_id].jit.compile(
                &mut caller,
                &vm.engine,
                &vm.memory,
                &mut task_jit,
                &wasm_bytes,
                slot as u32,
                flags,
            );
            caller.data_mut().jit = task_jit;
            rc
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "kw_host_jit_free",
        |mut caller: Caller<'_, TaskStore>, slot: i32| {
            let vm = caller.data().vm.clone();
            let mut task_jit = std::mem::take(&mut caller.data_mut().jit);
            vm.cpus[caller.data().cpu_id]
                .jit
                .free(&mut caller, &mut task_jit, slot as u32);
            caller.data_mut().jit = task_jit;
        },
    )?;

    // 6. Display (kwfb), Virtio (kwvirtio / virtio-gpu), Input (kwinput), and optional stubs
    linker.func_wrap(
        "unkernel",
        "wasm_driver_fb_init",
        |caller: Caller<'_, TaskStore>| -> i64 { caller.data().vm.display.driver_init() },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_fb_mode",
        |caller: Caller<'_, TaskStore>| -> i32 { caller.data().vm.display.driver_mode() },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_fb_attach",
        |caller: Caller<'_, TaskStore>,
         pixels: i64,
         w: i32,
         h: i32,
         stride: i32,
         fmt: i32|
         -> i32 {
            let vm = &caller.data().vm;
            vm.display.driver_attach(
                vm.memory_bytes,
                pixels as u64,
                w as u32,
                h as u32,
                stride as u32,
                fmt as u32,
            )
        },
    )?;

    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_init",
        |caller: Caller<'_, TaskStore>, index: i32| -> i32 {
            let guard = caller.data().vm.virtio.lock().unwrap();
            guard.as_ref().map(|v| v.driver_init(index)).unwrap_or(0)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_features",
        |caller: Caller<'_, TaskStore>, dev: i32| -> i64 {
            let guard = caller.data().vm.virtio.lock().unwrap();
            guard.as_ref().map(|v| v.driver_features(dev)).unwrap_or(0)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_set_features",
        |caller: Caller<'_, TaskStore>, dev: i32, feat: i64| -> i32 {
            let guard = caller.data().vm.virtio.lock().unwrap();
            guard
                .as_ref()
                .map(|v| v.driver_set_features(dev, feat))
                .unwrap_or(-ENODEV)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_config",
        |caller: Caller<'_, TaskStore>, dev: i32, off: i32, ptr: i64, len: i32, write: i32| {
            let v = { caller.data().vm.virtio.lock().unwrap().clone() };
            if let Some(v) = v {
                v.driver_config(dev, off, ptr, len, write);
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_status",
        |caller: Caller<'_, TaskStore>, dev: i32, status: i32| {
            let v = { caller.data().vm.virtio.lock().unwrap().clone() };
            if let Some(v) = v {
                v.driver_status(dev, status);
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_queue_max",
        |caller: Caller<'_, TaskStore>, dev: i32, q: i32| -> i32 {
            let guard = caller.data().vm.virtio.lock().unwrap();
            guard
                .as_ref()
                .map(|v| v.driver_queue_max(dev, q))
                .unwrap_or(0)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_queue_set",
        |caller: Caller<'_, TaskStore>,
         dev: i32,
         q: i32,
         num: i32,
         desc: i64,
         avail: i64,
         used: i64|
         -> i32 {
            let v = { caller.data().vm.virtio.lock().unwrap().clone() };
            match v {
                Some(v) => v.driver_queue_set(dev, q, num, desc, avail, used),
                None => -ENODEV,
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_notify",
        |caller: Caller<'_, TaskStore>, dev: i32, q: i32| {
            let v = { caller.data().vm.virtio.lock().unwrap().clone() };
            if let Some(v) = v {
                v.driver_notify(dev, q);
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_interrupt",
        |caller: Caller<'_, TaskStore>, dev: i32| -> i32 {
            let guard = caller.data().vm.virtio.lock().unwrap();
            guard.as_ref().map(|v| v.driver_interrupt(dev)).unwrap_or(0)
        },
    )?;

    linker.func_wrap(
        "unkernel",
        "wasm_driver_shm_init",
        |caller: Caller<'_, TaskStore>, req_size: i32| -> i32 {
            let guard = caller.data().vm.shm.lock().unwrap();
            guard
                .as_ref()
                .map(|s| s.driver_init(req_size))
                .unwrap_or(-ENODEV)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_shm_request",
        |caller: Caller<'_, TaskStore>, buf: i64, max: i32| -> i32 {
            let shm = { caller.data().vm.shm.lock().unwrap().clone() };
            shm.map(|s| s.driver_request(buf, max)).unwrap_or(0)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_shm_reply",
        |caller: Caller<'_, TaskStore>, tag: i32, result: i32| {
            let shm = { caller.data().vm.shm.lock().unwrap().clone() };
            if let Some(s) = shm {
                s.driver_reply(tag, result);
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_shm_attach",
        |caller: Caller<'_, TaskStore>,
         id: i32,
         flags: i32,
         generation: i32,
         size: i64,
         pages: i64,
         npages: i32| {
            let shm = { caller.data().vm.shm.lock().unwrap().clone() };
            if let Some(s) = shm {
                s.driver_attach(id, flags, generation, size, pages, npages);
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_shm_detach",
        |caller: Caller<'_, TaskStore>, id: i32| {
            let shm = { caller.data().vm.shm.lock().unwrap().clone() };
            if let Some(s) = shm {
                s.driver_detach(id);
            }
        },
    )?;

    // 6b. Opt-in user-space NAT networking (air-gapped when cfg.net.enabled == false)
    linker.func_wrap(
        "unkernel",
        "wasm_driver_net_init",
        |caller: Caller<'_, TaskStore>, mac_ptr: i64| -> i64 {
            let vm = &caller.data().vm;
            let guard = vm.net.lock().unwrap();
            let Some(net) = guard.as_ref() else {
                return -1;
            };
            vm.mem_write(mac_ptr as usize, &net.mac());
            0
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_net_rx_len",
        |caller: Caller<'_, TaskStore>| -> i64 {
            let guard = caller.data().vm.net.lock().unwrap();
            guard.as_ref().map(|n| n.rx_len() as i64).unwrap_or(0)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_net_recv",
        |caller: Caller<'_, TaskStore>, buf_ptr: i64, max: i64| -> i64 {
            let vm = &caller.data().vm;
            if max < 0
                || (buf_ptr != 0
                    && vm
                        .buffer(
                            buf_ptr as u64,
                            (max as u64).min(MAX_PACKET_BYTES as u64),
                            MAX_PACKET_BYTES,
                        )
                        .is_none())
            {
                return -i64::from(EIO);
            }
            let frame = { vm.net.lock().unwrap().as_ref().and_then(|n| n.recv_frame()) };
            let Some(frame) = frame else {
                return 0;
            };
            if buf_ptr != 0 {
                let n = frame.len().min(max as usize).min(MAX_PACKET_BYTES);
                vm.mem_write(buf_ptr as usize, &frame[..n]);
            }
            frame.len() as i64
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_net_send",
        |caller: Caller<'_, TaskStore>, buf_ptr: i64, len: i64| -> i64 {
            let vm = &caller.data().vm;
            let net = { vm.net.lock().unwrap().clone() };
            let Some(net) = net else {
                return -1;
            };
            let Some(range) = vm.buffer(buf_ptr as u64, len as u64, MAX_PACKET_BYTES) else {
                return -EIO as i64;
            };
            if vm.monitor.is_active() {
                vm.vmi.record_net_tx(&vm.monitor);
            }
            if range.len() <= 2048 {
                let mut stack_buf = [0u8; 2048];
                let frame = &mut stack_buf[..range.len()];
                vm.mem_read(range.start, frame);
                net.send_frame(frame);
            } else {
                let mut frame = vec![0u8; range.len()];
                vm.mem_read(range.start, &mut frame);
                net.send_frame(&frame);
            }
            len
        },
    )?;

    linker.func_wrap(
        "unkernel",
        "wasm_driver_input_init",
        |caller: Caller<'_, TaskStore>| -> i64 {
            let guard = caller.data().vm.input.lock().unwrap();
            guard
                .as_ref()
                .map(|inp| inp.driver_init())
                .unwrap_or(-ENODEV as i64)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_input_read",
        |caller: Caller<'_, TaskStore>, buf: i64, max: i64| -> i64 {
            let vm = &caller.data().vm;
            let inp = { vm.input.lock().unwrap().clone() };
            match inp {
                Some(inp) => inp.driver_read(&vm.memory, buf as u64, max),
                None => 0,
            }
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_input_state",
        |caller: Caller<'_, TaskStore>, state: i32| {
            let inp = { caller.data().vm.input.lock().unwrap().clone() };
            if let Some(inp) = inp {
                inp.driver_state(state as u32);
            }
        },
    )?;

    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_init",
        |caller: Caller<'_, TaskStore>| -> i64 { caller.data().vm.sound.driver_init() },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_event",
        |caller: Caller<'_, TaskStore>, event: i32, rate: i32, channels: i32, format: i32| {
            caller
                .data()
                .vm
                .sound
                .driver_event(event, rate, channels, format);
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_write",
        |caller: Caller<'_, TaskStore>, buf: i64, bytes: i64| -> i64 {
            let vm = &caller.data().vm;
            vm.sound.driver_write(&vm.memory, buf as u64, bytes)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_capture_event",
        |caller: Caller<'_, TaskStore>, event: i32, rate: i32, channels: i32, format: i32| {
            caller
                .data()
                .vm
                .sound
                .driver_capture_event(event, rate, channels, format);
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_read",
        |caller: Caller<'_, TaskStore>, buf: i64, bytes: i64| -> i64 {
            let vm = &caller.data().vm;
            vm.sound.driver_read(&vm.memory, buf as u64, bytes)
        },
    )?;

    // Optional peripheral drivers added in unkernel v0.3.0 (WebSerial, WebUSB,
    // Camera, WebBluetooth). Returning -ENODEV on init cleanly disables each
    // driver inside the headless guest kernel.
    linker.func_wrap("unkernel", "wasm_driver_serial_init", || -> i32 { -ENODEV })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_serial_set_signals",
        |_: i32, _: i32| {},
    )?;
    linker.func_wrap("unkernel", "wasm_driver_serial_status", |_: i32| -> i32 {
        0
    })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_serial_read",
        |_: i32, _: i64, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_serial_write",
        |_: i32, _: i64, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_serial_open", |_: i32| -> i32 {
        -ENODEV
    })?;
    linker.func_wrap("unkernel", "wasm_driver_serial_close", |_: i32| {})?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_serial_config",
        |_: i32, _: i32, _: i32| {},
    )?;

    linker.func_wrap("unkernel", "wasm_driver_usb_init", || -> i32 { -ENODEV })?;
    linker.func_wrap("unkernel", "wasm_driver_usb_port", |_: i32| -> i32 { 0 })?;
    linker.func_wrap("unkernel", "wasm_driver_usb_cancel", |_: i32| {})?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_usb_port_op",
        |_: i32, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_usb_reap",
        |_: i64, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_usb_changed", || -> i32 { 0 })?;
    linker.func_wrap("unkernel", "wasm_driver_usb_submit", |_: i64| -> i32 {
        -ENODEV
    })?;

    linker.func_wrap("unkernel", "wasm_driver_camera_init", || -> i64 {
        -ENODEV as i64
    })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_camera_frame",
        |_: i64, _: i64, _: i64, _: i64| -> i64 { 0 },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_camera_stream",
        |_: i32, _: i32, _: i32, _: i32, _: i32, _: i32, _: i32| {},
    )?;

    linker.func_wrap("unkernel", "wasm_driver_bt_init", || -> i32 { -ENODEV })?;
    linker.func_wrap("unkernel", "wasm_driver_bt_status", || -> i32 { 0 })?;
    linker.func_wrap("unkernel", "wasm_driver_bt_info", |_: i32| -> i32 { 0 })?;
    linker.func_wrap("unkernel", "wasm_driver_bt_rx_len", |_: i32| -> i32 { 0 })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_bt_recv",
        |_: i32, _: i64, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_bt_open", |_: i32| -> i32 {
        -ENODEV
    })?;
    linker.func_wrap("unkernel", "wasm_driver_bt_close", |_: i32| {})?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_bt_send",
        |_: i32, _: i64, _: i32| -> i32 { -ENODEV },
    )?;

    // 7. Minimal WASI (13 imports)
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "args_sizes_get",
        |caller: Caller<'_, TaskStore>, argc_ptr: u32, size_ptr: u32| -> i32 {
            let vm = &caller.data().vm;
            if vm.buffer(argc_ptr.into(), 4, 4).is_none()
                || vm.buffer(size_ptr.into(), 4, 4).is_none()
            {
                return EFAULT;
            }
            let total: usize = vm.args.iter().map(|a| a.len()).sum();
            vm.mem_write_u32(argc_ptr as usize, vm.args.len() as u32);
            vm.mem_write_u32(size_ptr as usize, total as u32);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "args_get",
        |caller: Caller<'_, TaskStore>, argv_ptr: u32, buf_ptr: u32| -> i32 {
            let vm = &caller.data().vm;
            let total: usize = vm.args.iter().map(|arg| arg.len()).sum();
            if vm
                .buffer(argv_ptr.into(), (4 * vm.args.len()) as u64, vm.memory_bytes)
                .is_none()
                || vm
                    .buffer(buf_ptr.into(), total as u64, vm.memory_bytes)
                    .is_none()
            {
                return EFAULT;
            }
            let mut buf_ptr = buf_ptr as usize;
            for (i, a) in vm.args.iter().enumerate() {
                vm.mem_write_u32(argv_ptr as usize + 4 * i, buf_ptr as u32);
                vm.mem_write(buf_ptr, a);
                buf_ptr += a.len();
            }
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "clock_time_get",
        |caller: Caller<'_, TaskStore>, id: i32, _prec: i64, time_ptr: u32| -> i32 {
            let vm = &caller.data().vm;
            if vm.buffer(time_ptr.into(), 8, 8).is_none() {
                return EFAULT;
            }
            let ns = match id {
                0 => vm.realtime_ns(),
                1..=3 => vm.monotonic_ns(),
                _ => return EINVAL,
            };
            vm.mem_write_u64(time_ptr as usize, ns);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "random_get",
        |caller: Caller<'_, TaskStore>, buf: u32, len: u32| -> i32 {
            let vm = &caller.data().vm;
            let Some(range) = vm.buffer(buf.into(), len.into(), MAX_IO_BYTES) else {
                return EFAULT;
            };
            let mut scratch = [0u8; 4096];
            for addr in range.clone().step_by(4096) {
                let chunk = &mut scratch[..(range.end - addr).min(4096)];
                fill_random(chunk);
                vm.mem_write(addr, chunk);
            }
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_write",
        |caller: Caller<'_, TaskStore>, fd: i32, iovs: u32, n: u32, nwritten: u32| -> i32 {
            if fd != 1 && fd != 2 {
                return EBADF;
            }
            let vm = &caller.data().vm;
            if vm.buffer(nwritten.into(), 4, 4).is_none() {
                return EFAULT;
            }
            let Some((vectors, total)) = vm.io_vectors(iovs.into(), n, false, MAX_IO_BYTES) else {
                return EFAULT;
            };
            let mut chunk = Vec::new();
            for range in vectors {
                let len = range.len();
                if len == 0 {
                    continue;
                }
                let has_tcp_console = !vm.console_clients.lock().unwrap().is_empty();
                let has_console_log = vm.console_log.is_some();
                if vm.forward_console || has_tcp_console || has_console_log {
                    chunk.resize(len, 0);
                    vm.mem_read(range.start, &mut chunk);
                    if vm.forward_console {
                        let mut err = std::io::stderr().lock();
                        let _ = err.write_all(&chunk);
                        let _ = err.flush();
                    }
                    if has_tcp_console {
                        let mut clients = vm.console_clients.lock().unwrap();
                        clients.retain_mut(|stream| stream.write_all(&chunk).is_ok());
                    }
                    if let Some(log) = &vm.console_log {
                        let mut ring = log.lock().unwrap();
                        const MAX_CONSOLE_RING: usize = 65_536;
                        if chunk.len() >= MAX_CONSOLE_RING {
                            ring.clear();
                            ring.extend(&chunk[chunk.len() - MAX_CONSOLE_RING..]);
                        } else {
                            let overflow =
                                (ring.len() + chunk.len()).saturating_sub(MAX_CONSOLE_RING);
                            if overflow > 0 {
                                ring.drain(..overflow);
                            }
                            ring.extend(&chunk);
                        }
                    }
                }
            }
            vm.mem_write_u32(nwritten as usize, total as u32);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_read",
        |caller: Caller<'_, TaskStore>, fd: i32, iovs: u32, n: u32, nread: u32| -> i32 {
            let vm = &caller.data().vm;
            if vm.buffer(nread.into(), 4, 4).is_none() {
                return EFAULT;
            }
            let Some((vectors, _)) = vm.io_vectors(iovs.into(), n, false, MAX_IO_BYTES) else {
                return EFAULT;
            };
            let mut total = 0u32;
            if fd == 0 {
                let mut q = vm.wake_mu.lock().unwrap();
                for range in vectors {
                    let len = range.len();
                    let take = len.min(q.len());
                    if take == 0 {
                        break;
                    }
                    let bytes: Vec<u8> = q.drain(..take).collect();
                    vm.mem_write(range.start, &bytes);
                    total += take as u32;
                    if take < len {
                        break;
                    }
                }
                if total == 0 && n > 0 {
                    return EAGAIN;
                }
            } else {
                let mut files = vm.open_files.lock().unwrap();
                let Some(f) = files.get_mut(&(fd as u32)) else {
                    return EBADF;
                };
                for range in vectors {
                    let len = range.len();
                    let avail = f.data.len().saturating_sub(f.pos);
                    let take = len.min(avail);
                    if take > 0 {
                        vm.mem_write(range.start, &f.data[f.pos..f.pos + take]);
                        f.pos += take;
                        total += take as u32;
                    }
                    if take < len {
                        break;
                    }
                }
            }
            vm.mem_write_u32(nread as usize, total);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_close",
        |caller: Caller<'_, TaskStore>, fd: i32| -> i32 {
            if caller
                .data()
                .vm
                .open_files
                .lock()
                .unwrap()
                .remove(&(fd as u32))
                .is_some()
            {
                ESUCCESS
            } else {
                EBADF
            }
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_filestat_get",
        |caller: Caller<'_, TaskStore>, fd: i32, buf: u32| -> i32 {
            let vm = &caller.data().vm;
            if vm.buffer(buf.into(), 64, 64).is_none() {
                return EFAULT;
            }
            let (ftype, size) = match fd {
                0..=2 => (FILETYPE_CHARACTER_DEVICE, 0u64),
                3 => (FILETYPE_DIRECTORY, 0u64),
                _ => {
                    let files = vm.open_files.lock().unwrap();
                    let Some(f) = files.get(&(fd as u32)) else {
                        return EBADF;
                    };
                    (FILETYPE_REGULAR_FILE, f.data.len() as u64)
                }
            };
            let mut stat = [0u8; 64];
            stat[16] = ftype;
            stat[24..32].copy_from_slice(&1u64.to_le_bytes());
            stat[32..40].copy_from_slice(&size.to_le_bytes());
            vm.mem_write(buf as usize, &stat);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_prestat_get",
        |caller: Caller<'_, TaskStore>, fd: i32, buf: u32| -> i32 {
            if fd != 3 {
                return EBADF;
            }
            let vm = &caller.data().vm;
            let Some(range) = vm.buffer(buf.into(), 8, 8) else {
                return EFAULT;
            };
            vm.mem_write_u32(range.start, 0);
            vm.mem_write_u32(range.start + 4, 1);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "path_open",
        |caller: Caller<'_, TaskStore>,
         dirfd: i32,
         _dirflags: i32,
         path_ptr: u32,
         path_len: u32,
         oflags: i32,
         _rb: i64,
         _ri: i64,
         _fdflags: i32,
         opened_ptr: u32|
         -> i32 {
            if dirfd != 3 {
                return EBADF;
            }
            if (oflags & 9) != 0 {
                return EROFS;
            }
            let vm = &caller.data().vm;
            let Some(path) = vm.buffer(path_ptr.into(), path_len.into(), 4096) else {
                return EFAULT;
            };
            if vm.buffer(opened_ptr.into(), 4, 4).is_none() {
                return EFAULT;
            }
            let mut name_bytes = vec![0u8; path.len()];
            vm.mem_read(path.start, &mut name_bytes);
            let name = String::from_utf8_lossy(&name_bytes);
            let clean = name.trim_start_matches(['/', '.']);
            if clean != "initrd" || vm.initrd.is_empty() {
                return ENOENT;
            }
            if (oflags & 2) != 0 {
                return ENOTDIR;
            }
            let mut files = vm.open_files.lock().unwrap();
            if files.len() >= 1024 {
                return EMFILE;
            }
            let mut new_fd = 4u32;
            while files.contains_key(&new_fd) {
                new_fd += 1;
            }
            files.insert(
                new_fd,
                OpenFile {
                    data: vm.initrd.clone(),
                    pos: 0,
                },
            );
            vm.mem_write_u32(opened_ptr as usize, new_fd);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "poll_oneoff",
        |caller: Caller<'_, TaskStore>,
         inp: u32,
         out: u32,
         nsubs: i32,
         nevents: u32|
         -> Result<i32> {
            let vm = &caller.data().vm;
            if vm.exited.load(Ordering::SeqCst) || !vm.pause.wait_if_paused() {
                return Err(format_err!("vm_exited"));
            }
            if !(1..=1024).contains(&nsubs) {
                return Ok(EINVAL);
            }
            if vm
                .buffer(inp.into(), 48 * nsubs as u64, 48 * 1024)
                .is_none()
                || vm
                    .buffer(out.into(), 32 * nsubs as u64, 32 * 1024)
                    .is_none()
                || vm.buffer(nevents.into(), 4, 4).is_none()
            {
                return Ok(EFAULT);
            }
            struct Sub {
                userdata: u64,
                tag: u8,
                clock_or_fd: u32,
                deadline: u64,
            }
            let mut subs = Vec::with_capacity(nsubs as usize);
            for i in 0..(nsubs as usize) {
                let b = inp as usize + 48 * i;
                let userdata = vm.mem_read_u64(b);
                let mut t = [0u8; 1];
                vm.mem_read(b + 8, &mut t);
                let tag = t[0];
                let clock_or_fd = vm.mem_read_u32(b + 16);
                let deadline = if tag == EVENTTYPE_CLOCK {
                    let timeout = vm.mem_read_u64(b + 24);
                    let flags = vm.mem_read_u16(b + 40);
                    let now = if clock_or_fd == 0 {
                        vm.realtime_ns()
                    } else {
                        vm.monotonic_ns()
                    };
                    if (flags & SUBCLOCK_ABSTIME) != 0 {
                        timeout
                    } else {
                        now.saturating_add(timeout)
                    }
                } else {
                    0
                };
                subs.push(Sub {
                    userdata,
                    tag,
                    clock_or_fd,
                    deadline,
                });
            }

            let collect_ready = |stdin_len: usize| -> Vec<(u64, u16, u8, u64)> {
                let mut evs = Vec::new();
                for s in &subs {
                    if s.tag == EVENTTYPE_CLOCK {
                        let now = if s.clock_or_fd == 0 {
                            vm.realtime_ns()
                        } else {
                            vm.monotonic_ns()
                        };
                        if now >= s.deadline {
                            evs.push((s.userdata, 0, s.tag, 0));
                        }
                    } else if s.tag == EVENTTYPE_FD_READ && s.clock_or_fd == 0 {
                        if stdin_len > 0 {
                            evs.push((s.userdata, 0, s.tag, stdin_len as u64));
                        }
                    } else if s.tag == EVENTTYPE_FD_WRITE
                        && (s.clock_or_fd == 1 || s.clock_or_fd == 2)
                    {
                        evs.push((s.userdata, 0, s.tag, 0));
                    } else {
                        evs.push((s.userdata, EBADF as u16, s.tag, 0));
                    }
                }
                evs
            };

            let mut events = collect_ready(vm.wake_mu.lock().unwrap().len());
            if events.is_empty() && !vm.exited.load(Ordering::SeqCst) {
                let mut min_wait_ns = u64::MAX;
                for s in &subs {
                    if s.tag == EVENTTYPE_CLOCK {
                        let now = if s.clock_or_fd == 0 {
                            vm.realtime_ns()
                        } else {
                            vm.monotonic_ns()
                        };
                        min_wait_ns = min_wait_ns.min(s.deadline.saturating_sub(now));
                    }
                }
                let warp_start = (vm.time_warp && min_wait_ns != u64::MAX).then(Instant::now);
                let wait = if warp_start.is_some() {
                    // Linux can divide a long sleep into thousands of short timers.
                    // Check IRQs on every poll, but yield to host I/O once per
                    // 100 ms of skipped guest time instead of sleeping on every tick.
                    const IO_INTERVAL_NS: u64 = 100_000_000;
                    let offset = vm.virtual_offset_ns.load(Ordering::Relaxed);
                    if min_wait_ns >= IO_INTERVAL_NS - offset % IO_INTERVAL_NS {
                        Duration::from_nanos(min_wait_ns.min(1_000_000))
                    } else {
                        Duration::ZERO
                    }
                } else {
                    Duration::from_nanos(min_wait_ns.min(50_000_000))
                };
                let addr = vm.irq_addr.load(Ordering::Acquire);
                let timed_out = if wait.is_zero() {
                    true
                } else if addr != 0 {
                    // Devices and other CPUs wake CPU 0 on the same IRQ word.
                    vm.wait32(caller.data().cpu_id, addr as u64, 0, Some(wait))?
                        == wasmtime::WaitResult::TimedOut as i32
                } else {
                    std::thread::sleep(wait);
                    true
                };
                let stdin_len = vm.wake_mu.lock().unwrap().len();
                if let Some(start) = warp_start
                    && timed_out
                    && stdin_len == 0
                    && vm
                        .atomic_word(addr)
                        .is_some_and(|word| word.load(Ordering::SeqCst) == 0)
                    && !vm.exited.load(Ordering::SeqCst)
                {
                    let remaining = min_wait_ns.saturating_sub(start.elapsed().as_nanos() as u64);
                    vm.virtual_offset_ns
                        .fetch_add(remaining.min(10_000_000_000), Ordering::Relaxed);
                }
                events = collect_ready(stdin_len);
            }

            if vm.exited.load(Ordering::SeqCst) || !vm.pause.wait_if_paused() {
                return Err(format_err!("vm_exited"));
            }

            for (i, (ud, err, ty, nb)) in events.iter().enumerate() {
                let b = out as usize + 32 * i;
                let mut ev = [0u8; 32];
                ev[0..8].copy_from_slice(&ud.to_le_bytes());
                ev[8..10].copy_from_slice(&err.to_le_bytes());
                ev[10] = *ty;
                ev[16..24].copy_from_slice(&nb.to_le_bytes());
                vm.mem_write(b, &ev);
            }
            vm.mem_write_u32(nevents as usize, events.len() as u32);
            Ok(ESUCCESS)
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "sched_yield",
        |caller: Caller<'_, TaskStore>| -> Result<i32> {
            let vm = &caller.data().vm;
            if vm.exited.load(Ordering::SeqCst) || !vm.pause.wait_if_paused() {
                return Err(format_err!("vm_exited"));
            }
            Ok(ESUCCESS)
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "proc_exit",
        |caller: Caller<'_, TaskStore>, code: i32| -> Result<()> {
            caller.data().vm.trigger_exit(code);
            Err(format_err!("vm_exited"))
        },
    )?;

    Ok(linker)
}

fn instantiate_for_task(
    vm: &Arc<VmState>,
    cpu_id: usize,
) -> Result<(Store<TaskStore>, Instance, GlobalHandles)> {
    let limits = StoreLimitsBuilder::new()
        .memory_size(vm.memory_bytes + (64 << 20))
        .tables(64)
        .instances(32_768)
        .build();

    let mut store = Store::new(
        &vm.engine,
        TaskStore {
            vm: vm.clone(),
            cpu_id,
            globals: None,
            slot: Arc::new(TaskSlot::new()),
            init_flag_val: 0,
            jit: TaskJitState::default(),
            limits,
        },
    );
    store.limiter(|data| &mut data.limits);
    store.set_epoch_deadline(1);
    store.epoch_deadline_callback(|store_ctx| {
        let vm = &store_ctx.data().vm;
        if vm.exited.load(Ordering::SeqCst) {
            return Err(format_err!("vm_exited"));
        }
        if !vm.pause.wait_if_paused() {
            return Err(format_err!("vm_exited"));
        }
        if let Some(dl) = vm.vm_deadline
            && Instant::now() >= dl
        {
            vm.timed_out.store(true, Ordering::SeqCst);
            vm.trigger_exit(124);
            return Err(format_err!("vm_timeout"));
        }
        Ok(UpdateDeadline::Continue(1))
    });

    // A worker can start after shutdown advanced the epoch. Check after
    // arming this Store's deadline, before it executes any guest code.
    if vm.exited.load(Ordering::SeqCst) {
        bail!("vm_exited");
    }
    let instance = if let Some(pre) = vm.instance_pre.get() {
        pre.instantiate(&mut store)?
    } else {
        let linker = build_linker(vm, &store)?;
        let pre = linker.instantiate_pre(&vm.module)?;
        let inst = pre.instantiate(&mut store)?;
        let _ = vm.instance_pre.set(pre);
        inst
    };
    let init_flag_val = instance
        .get_global(&mut store, "__wasm_init_memory_flag")
        .map(|g| match g.get(&mut store) {
            Val::I32(v) => v as i64,
            Val::I64(v) => v,
            _ => 0,
        })
        .unwrap_or(0);
    if vm.irq_addr.load(Ordering::Acquire) == 0
        && let Some(g) = instance.get_global(&mut store, "wasm_host_irqs")
    {
        let addr = match g.get(&mut store) {
            Val::I32(v) => v as u32 as usize,
            Val::I64(v) => v as usize,
            _ => 0,
        };
        if addr != 0 {
            vm.irq_addr.store(addr, Ordering::Release);
        }
    }

    let handles = GlobalHandles::from_instance(&instance, &mut store)?;
    let table = instance.get_table(&mut store, "__indirect_function_table");
    store.data_mut().globals = Some(handles.clone());
    store.data_mut().init_flag_val = init_flag_val;
    store.data_mut().jit.table = table;

    let mut task_jit = std::mem::take(&mut store.data_mut().jit);
    vm.cpus[cpu_id]
        .jit
        .sync_task(&mut store, &vm.engine, &vm.memory, &mut task_jit)?;
    store.data_mut().jit = task_jit;

    Ok((store, instance, handles))
}

fn run_forked_task(vm: &Arc<VmState>, cpu_id: usize, mut work: ForkAssignment) -> Result<()> {
    let (mut store, instance, handles) = instantiate_for_task(vm, cpu_id)?;
    let ret_from_fork = instance.get_typed_func::<(i64, i64), ()>(&mut store, "ret_from_fork")?;
    let max_idle = if vm.cpus.len() == 1 { 8 } else { 4 };
    let mut first = true;
    loop {
        if vm.exited.load(Ordering::SeqCst) {
            return Err(format_err!("vm_exited"));
        }
        if !first {
            store.data_mut().slot = Arc::new(TaskSlot::new());
            let mut task_jit = std::mem::take(&mut store.data_mut().jit);
            let sync_res =
                vm.cpus[cpu_id]
                    .jit
                    .sync_task(&mut store, &vm.engine, &vm.memory, &mut task_jit);
            store.data_mut().jit = task_jit;
            sync_res?;
        }
        first = false;
        handles.restore_store(&mut store, work.globals);
        store.set_epoch_deadline(1);
        match ret_from_fork.call(&mut store, (work.prev, work.next)) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if vm.exited.load(Ordering::SeqCst) || err.root_cause().to_string() != "task_dead" {
                    return Err(err);
                }
                // Recycle this Store + OS thread (and its populated JIT table) for the next fork.
                let slot = {
                    let mut idle = vm.cpus[cpu_id].idle_workers.lock().unwrap();
                    if vm.exited.load(Ordering::SeqCst) || idle.len() >= max_idle {
                        return Err(err);
                    }
                    let slot = Arc::new(IdleSlot::new());
                    idle.push(Arc::clone(&slot));
                    slot
                };
                match slot.wait() {
                    Some(next_work) => {
                        work = next_work;
                    }
                    None => return Err(err),
                }
            }
        }
    }
}

/// Process-wide shared Wasmtime `Engine` configured for `unkernel` micro-VMs.
///
/// Sharing one `Engine` across boots/branches avoids repeated Cranelift/runtime initialization
/// and allows compiled `Module`s to be reused directly from memory.
fn shared_engine() -> Result<Engine> {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    if let Some(eng) = ENGINE.get() {
        return Ok(eng.clone());
    }
    let mut wt_cfg = Config::new();
    wt_cfg.wasm_threads(true);
    wt_cfg.shared_memory(true);
    wt_cfg.wasm_simd(true);
    wt_cfg.epoch_interruption(true);
    let eng = Engine::new(&wt_cfg)?;
    Ok(ENGINE.get_or_init(|| eng).clone())
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct ArtifactCacheKey {
    smp: bool,
    // A memory-only boot may reuse only modules compiled under the same policy.
    no_disk_cache: bool,
    bundle_file: Option<PathBuf>,
    distro: Option<String>,
    distro_file: Option<PathBuf>,
    cache_root: PathBuf,
    unkernel_version: String,
    bundle_pin: Option<String>,
    distro_pin: Option<String>,
}

#[derive(Clone)]
struct CachedArtifacts {
    module: Module,
    from_cwasm_cache: bool,
    initrd: Arc<Vec<u8>>,
    datadisk_template: Arc<Vec<u8>>,
    cmdline: String,
    distro_disk: Option<(PathBuf, ReadOnlyBacking)>,
}

fn load_cached_artifacts(
    engine: &Engine,
    cfg: &VmConfig,
    cache_root: &std::path::Path,
) -> Result<(CachedArtifacts, u64)> {
    static CACHE: OnceLock<Mutex<HashMap<ArtifactCacheKey, CachedArtifacts>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = ArtifactCacheKey {
        smp: cfg.cpus > 1,
        no_disk_cache: cfg.no_disk_cache,
        bundle_file: cfg.bundle_file.clone(),
        distro: cfg.distro.clone(),
        distro_file: cfg.distro_file.clone(),
        cache_root: cache_root.to_path_buf(),
        unkernel_version: cfg.unkernel_version.clone(),
        distro_pin: std::env::var("UNKERNEL_RS_DISTRO_SHA256").ok(),
        bundle_pin: std::env::var("UNKERNEL_RS_BUNDLE_SHA256").ok(),
    };

    if !cfg.rebuild_cache
        && let Some(hit) = cache.lock().unwrap().get(&key).cloned()
    {
        return Ok((hit, 0));
    }

    let resolved = prepare_artifacts_for_cpus(
        engine,
        cfg.bundle_file.as_deref(),
        cfg.distro.as_deref(),
        cfg.distro_file.as_deref(),
        cache_root,
        &cfg.unkernel_version,
        cfg.offline,
        true,
        KernelCacheMode::from_options(cfg.rebuild_cache, cfg.no_disk_cache),
        cfg.cpus,
    )?;
    let load_ms = resolved.load_ms;
    let entry = CachedArtifacts {
        module: resolved.module,
        from_cwasm_cache: resolved.from_cwasm_cache,
        initrd: Arc::new(resolved.initrd),
        datadisk_template: Arc::new(resolved.datadisk_template),
        cmdline: resolved.cmdline,
        distro_disk: resolved.distro_path.zip(resolved.distro_disk),
    };
    cache.lock().unwrap().insert(key, entry.clone());
    Ok((entry, load_ms))
}

/// A live `unkernel` Linux VM running inside `wasmtime`.
pub struct Vm {
    state: Arc<VmState>,
    vsock: Arc<VsockHost>,
    p9: Arc<P9Server>,
    monitor: Arc<Monitor>,
    vmi: Arc<VmiTracker>,
    mitm_ca_pem: Option<String>,
    oci_config: Option<crate::oci::OciImageConfig>,
    _oci_staging: Option<Arc<tempfile::TempDir>>,
    boot_config: VmConfig,
    has_data_disk: bool,
    sandbox_status: SandboxStatus,
    timings: BootTimings,
}

impl Vm {
    /// Fetch and compile the kernel and boot payloads into the process cache for later boots.
    pub fn preload(cfg: &VmConfig) -> Result<()> {
        let cache_dir = cfg.cache_dir.clone().unwrap_or_else(default_cache_dir);
        load_cached_artifacts(&shared_engine()?, cfg, &cache_dir)?;
        Ok(())
    }

    /// Boot an air-gapped Linux VM with the given [`VmConfig`], waiting until `kwtty` is ready
    /// and mounting any configured host directories over 9P2000.L.
    pub fn boot(cfg: VmConfig) -> Result<Self> {
        Self::boot_internal(cfg, None, None)
    }

    pub(crate) fn boot_for_mcp(cfg: VmConfig, snapshot_dir: &std::path::Path) -> Result<Self> {
        Self::boot_internal(cfg, None, Some(snapshot_dir))
    }

    /// Restore a live Linux VM from a [`RamSnapshot`] via `kw_resume`, skipping Linux kernel boot
    /// and `/init` while preserving `tmpfs`, `/tmp/*`, installed packages in RAM, and running tasks.
    pub fn restore_ram_snapshot(
        snap: &RamSnapshot,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<Self> {
        let mut cfg = snap.base_config.clone();
        if let Some(n) = net {
            cfg.net = n;
        }
        if let Some(m) = monitor {
            cfg.monitor = m;
        }
        Self::boot_internal(cfg, Some(snap), None)
    }

    fn boot_internal(
        mut cfg: VmConfig,
        ram_restore: Option<&RamSnapshot>,
        snapshot_dir: Option<&std::path::Path>,
    ) -> Result<Self> {
        let t_total = Instant::now();
        if !(1..=MAX_VCPUS).contains(&cfg.cpus) {
            bail!("cpus {} out of supported range (1..={MAX_VCPUS})", cfg.cpus);
        }
        if !(MIN_MEMORY_MIB..=MAX_MEMORY_MIB).contains(&cfg.memory_mib) {
            bail!(
                "memory_mib {} out of supported range (48..=2048)",
                cfg.memory_mib
            );
        }
        let forwards = bind_port_forwards(&cfg.net.port_forwards)?;

        // Keep the effective runtime policy and clear transient snapshot payloads.
        let mut boot_config = cfg.clone();
        boot_config.data_disk_snapshot_state = None;
        boot_config.workspace_snapshots.clear();

        let engine = shared_engine()?;

        let cache_root = cfg.cache_dir.clone().unwrap_or_else(default_cache_dir);
        let mut oci_config: Option<crate::oci::OciImageConfig> = None;
        let mut image_mount = None;
        let mut oci_staging = None;
        if let Some(image_ref) = &cfg.image {
            let oci = crate::oci::fetch_oci_rootfs(image_ref, "arm64", &cache_root, cfg.offline)?;
            let existing = cfg
                .mounts
                .iter()
                .position(|m| m.guest_path.trim_end_matches('/') == "/mnt/oci");
            if let Some(metadata) = oci.metadata() {
                let index = existing.unwrap_or(cfg.mounts.len());
                if existing.is_none()
                    || (cfg.mounts[index].copy_on_write
                        && std::fs::canonicalize(&cfg.mounts[index].host_path)?
                            == std::fs::canonicalize(&oci.rootfs_dir)?)
                {
                    image_mount = Some((index, metadata));
                }
            }
            oci_staging = Some(oci.staging);
            oci_config = Some(oci.config);
            if existing.is_none() {
                cfg.mounts.push(MountSpec {
                    host_path: oci.rootfs_dir,
                    guest_path: "/mnt/oci".to_string(),
                    read_only: false,
                    copy_on_write: true,
                });
            }
        }
        let (artifacts, module_load_ms) = load_cached_artifacts(&engine, &cfg, &cache_root)?;

        let mut disks = Vec::new();
        if let Some((path, backing)) = &artifacts.distro_disk {
            disks.push(BlockDevice::from_readonly_backing(path, backing.clone())?);
        }
        let mut has_data_disk = false;
        if let Some(disk_snap) = &cfg.data_disk_snapshot_state {
            let mut disk = BlockDevice::from_snapshot(disk_snap)?;
            disk.read_only = cfg.data_disk_ro;
            disks.push(disk);
            boot_config.data_disk = Some(disk_snap.base_path.clone());
            boot_config.data_disk_snapshot = true;
            has_data_disk = true;
        } else if let Some(data_path) = &cfg.data_disk {
            if !data_path.exists() {
                if cfg.data_disk_ro {
                    bail!(
                        "read-only data disk does not exist: {}",
                        data_path.display()
                    );
                }
                create_disk_from_kwsparse(data_path, &artifacts.datadisk_template)?;
            }
            disks.push(BlockDevice::open_data_disk(
                data_path,
                cfg.data_disk_ro,
                cfg.data_disk_snapshot,
            )?);
            has_data_disk = true;
        }

        // Pre-read host DNS resolvers BEFORE Landlock locks down /etc
        let net_enabled = cfg.net.enabled
            || cfg.net.deny_all_egress
            || cfg.net.sinkhole
            || !cfg.net.allow_hosts.is_empty()
            || !forwards.is_empty()
            || cfg.net.vmi_tls
            || cfg.net.mitm_tls
            || cfg.monitor.ask_net;
        let host_resolvers = if net_enabled {
            load_host_resolvers()
        } else {
            Vec::new()
        };

        // Ensure mounted host directories exist before Landlock locks down filesystem opens
        let mut grants = Vec::with_capacity(cfg.mounts.len());
        if let Some(dir) = snapshot_dir {
            grants.push(SandboxPathGrant {
                path: dir.to_owned(),
                read_only: false,
            });
        }
        for m in &cfg.mounts {
            if !m.host_path.exists() {
                if !m.read_only && !m.copy_on_write {
                    std::fs::create_dir_all(&m.host_path).with_context(|| {
                        format!("create mount directory {}", m.host_path.display())
                    })?;
                } else {
                    bail!("mount directory does not exist: {}", m.host_path.display());
                }
            }
            grants.push(SandboxPathGrant {
                path: m.host_path.clone(),
                read_only: m.read_only || m.copy_on_write,
            });
        }

        // Pre-open /proc/self/status before Landlock so peak_rss_mib() stays accurate without /proc opens
        init_rss_handle();

        // Apply optional Linux Landlock self-sandboxing BEFORE booting any Wasm code or spawning kthreads
        let sandbox_status = if cfg.sandbox || cfg.require_sandbox {
            match apply_landlock(&grants, net_enabled) {
                Ok(st) => {
                    if cfg.require_sandbox && !st.enabled {
                        bail!(
                            "Landlock sandbox required but unavailable: {}",
                            st.reason.unwrap_or_else(|| "unsupported kernel".into())
                        );
                    }
                    st
                }
                Err(e) => bail!("failed to apply Landlock sandbox: {e}"),
            }
        } else {
            SandboxStatus {
                enabled: false,
                landlock_abi: None,
                net_blocked: false,
                reason: Some("disabled by config".into()),
            }
        };

        let pages = cfg.memory_mib * 16; // 64 KiB Wasm pages
        let memory_bytes = (pages as usize) * 65536;
        if let Some(snap) = ram_restore
            && snap.memory_bytes != memory_bytes
        {
            bail!(
                "RAM snapshot memory size ({} bytes) does not match VM config ({memory_bytes} bytes)",
                snap.memory_bytes
            );
        }
        let memory = SharedMemory::new(&engine, MemoryType::shared(pages, pages))?;

        let pause = PauseController::new(engine.clone());
        let monitor = Monitor::new(cfg.monitor, pause.clone());
        let vmi = VmiTracker::new(memory.clone(), memory_bytes);
        monitor.attach_vmi(vmi.clone());

        let vm_deadline = cfg
            .vm_timeout
            .map(|d| {
                Instant::now()
                    .checked_add(d)
                    .ok_or_else(|| format_err!("VM timeout exceeds clock range"))
            })
            .transpose()?;
        let (workers, workers_done) = mpsc::channel();
        let jit_budget = Arc::default();
        let display_enabled = boot_config.display_enabled();
        let display_size = cfg.display.unwrap_or_default();
        let display = DisplayHost::new(display_enabled, display_size);
        if let Some(fb) = ram_restore.and_then(|snap| snap.devices.framebuffer) {
            display.restore_framebuffer(fb);
        }
        let sound = SoundHost::new(
            cfg.sound,
            cfg.sound_capture,
            cfg.sound_rate,
            cfg.sound_sink,
            cfg.sound_source,
        );
        if let Some(snd) = ram_restore.and_then(|snap| snap.devices.sound) {
            sound.restore(snd);
        }
        let state = Arc::new(VmState {
            engine: engine.clone(),
            module: artifacts.module,
            instance_pre: OnceLock::new(),
            memory,
            memory_bytes,
            boot_instant: Instant::now(),
            monotonic_base_ns: ram_restore.map(|s| s.monotonic_ns).unwrap_or(0),
            args: vec![
                b"vmlinux\0".to_vec(),
                format!("{}\0", artifacts.cmdline).into_bytes(),
            ],
            initrd: artifacts.initrd,
            disks,
            forward_console: cfg.forward_console,
            console_clients: Mutex::new(Vec::new()),
            time_warp: cfg.time_warp,
            virtual_offset_ns: AtomicU64::new(0),
            vm_deadline,
            ram_restore: ram_restore.is_some(),
            pending_snapshot: Mutex::new(None),
            irq_addr: AtomicUsize::new(0),
            cpus: (0..cfg.cpus)
                .map(|id| Vcpu {
                    started: AtomicBool::new(id == 0),
                    resumers: Mutex::new(HashMap::new()),
                    idle_workers: Mutex::new(Vec::new()),
                    jit: SharedJitState::with_budget(cfg.jit, Arc::clone(&jit_budget)),
                    wait_addr: AtomicU64::new(NO_WAIT),
                })
                .collect(),
            switches: AtomicI32::new(0),
            wake_mu: Mutex::new(VecDeque::new()),
            open_files: Mutex::new(HashMap::new()),
            vsock: Mutex::new(None),
            net: Mutex::new(None),
            display: display.clone(),
            input: Mutex::new(None),
            virtio: Mutex::new(None),
            virtio_gpu: Mutex::new(None),
            shm: Mutex::new(None),
            sound,
            #[cfg(feature = "vulkan")]
            vulkan: Mutex::new(None),
            console_log: display_enabled.then(|| Mutex::new(VecDeque::with_capacity(8192))),
            pause,
            monitor: monitor.clone(),
            vmi: vmi.clone(),
            last_monotonic_ns: AtomicU64::new(ram_restore.map(|s| s.monotonic_ns).unwrap_or(0)),
            workers: Mutex::new(Some(Arc::new(workers))),
            workers_done: Mutex::new(workers_done),
            exit_mu: Mutex::new(()),
            exit_cv: Condvar::new(),
            exited: AtomicBool::new(false),
            timed_out: AtomicBool::new(false),
            exit_code: AtomicI32::new(0),
        });

        let input_host = InputHost::new(cfg.input, state.irq_callback(IRQ_INPUT_BIT));
        *state.input.lock().unwrap() = Some(input_host);

        let shm_enabled = cfg.shm || display_enabled;
        let shm_host = ShmHost::new(
            shm_enabled,
            state.memory.clone(),
            state.irq_callback(IRQ_SHM_BIT),
        );
        if let Some(shm) = ram_restore.and_then(|snap| snap.devices.shm.as_ref()) {
            shm_host.restore_exports(shm);
        }
        *state.shm.lock().unwrap() = Some(shm_host);

        if cfg.virtio_gpu {
            let virtio_host =
                VirtioHost::new(state.memory.clone(), state.irq_callback(IRQ_VIRTIO_BIT));
            let gpu = VirtioGpu::new(display.clone(), None);
            let dev_idx = virtio_host.add_device(gpu.clone());
            let vh_weak = Arc::downgrade(&virtio_host);
            gpu.set_config_notifier(Arc::new(move || {
                if let Some(vh) = vh_weak.upgrade() {
                    vh.config_changed(dev_idx);
                }
            }));
            *state.virtio.lock().unwrap() = Some(virtio_host);
            *state.virtio_gpu.lock().unwrap() = Some((gpu, dev_idx));
        }

        // Restore non-free 4 KiB page runs into SharedMemory before starting kw_resume
        if let Some(snap) = ram_restore {
            for (off, data) in &snap.pages {
                state.mem_write(*off as usize, data);
            }
        }

        // Optional TCP console bridge (`--tcp-console 127.0.0.1:2323`)
        if let Some(bind_addr) = &cfg.tcp_console {
            let listener = std::net::TcpListener::bind(bind_addr)
                .with_context(|| format!("bind tcp_console on {bind_addr}"))?;
            listener.set_nonblocking(true)?;
            let st_con = Arc::downgrade(&state);
            std::thread::Builder::new()
                .name("unkernel-tcp-console".into())
                .spawn(move || {
                    use std::io::Read;
                    while let Some(st) = st_con.upgrade() {
                        if st.exited.load(Ordering::SeqCst) {
                            break;
                        }
                        match listener.accept() {
                            Ok((mut stream, _)) => {
                                let _ = stream.set_nonblocking(false);
                                if let Ok(writer) = stream.try_clone() {
                                    st.console_clients.lock().unwrap().push(writer);
                                }
                                let st_rx = Arc::downgrade(&st);
                                std::thread::Builder::new()
                                    .name("unkernel-tcp-console-rx".into())
                                    .spawn(move || {
                                        let mut buf = [0u8; 1024];
                                        while let Ok(n) = stream.read(&mut buf) {
                                            if n == 0 {
                                                break;
                                            }
                                            let Some(st_live) = st_rx.upgrade() else {
                                                break;
                                            };
                                            if st_live.exited.load(Ordering::SeqCst) {
                                                break;
                                            }
                                            st_live.push_console_input(&buf[..n]);
                                        }
                                    })
                                    .ok();
                            }
                            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                std::thread::sleep(Duration::from_millis(25));
                            }
                            Err(_) => break,
                        }
                    }
                })
                .ok();
        }

        let vsock = VsockHost::new(state.irq_callback(IRQ_VSOCK_BIT));
        if let Some(snap) = ram_restore
            && let Some((cid, rx_max)) = snap.vsock_init
        {
            vsock.driver_init(cid, rx_max);
        }
        *state.vsock.lock().unwrap() = Some(vsock.clone());

        let mitm_ca = if cfg.net.mitm_tls || cfg.net.sinkhole {
            Some(MitmCa::generate(cfg.net.mitm_insecure_upstream)?)
        } else {
            None
        };
        let mitm_ca_pem = mitm_ca.as_ref().map(|ca| ca.ca_cert_pem().to_string());

        if let Some(att) = cfg.switch.clone() {
            let raise_irq = state.irq_callback(IRQ_NET_BIT);
            let port = att.switch.add_port(
                att.node_name.clone(),
                att.mac,
                att.ip,
                raise_irq.clone(),
                None,
            );
            if net_enabled {
                let mut net_cfg = cfg.net.clone();
                net_cfg.enabled = true;
                let vmi_tls_ctx = if net_cfg.vmi_tls {
                    Some(VmiTlsContext::new(
                        state.memory.clone(),
                        state.memory_bytes,
                        net_cfg.tls_keylog_file.clone(),
                    ))
                } else {
                    None
                };
                let sw_sink = Arc::downgrade(&att.switch);
                let pid = port.port_id();
                let uplink = NetStack::with_bound_forwards(
                    net_cfg,
                    host_resolvers,
                    Some(monitor.clone()),
                    vmi_tls_ctx,
                    mitm_ca.clone(),
                    att.mac,
                    u32::from_be_bytes(att.ip),
                    true,
                    Some(Arc::new(move |frame| {
                        if let Some(switch) = sw_sink.upgrade() {
                            switch.inject_uplink_reply(pid, frame);
                        }
                    })),
                    raise_irq,
                    forwards,
                )?;
                port.attach_uplink(uplink);
            }
            *state.net.lock().unwrap() = Some(port);
        } else if net_enabled {
            let mut net_cfg = cfg.net.clone();
            net_cfg.enabled = true;
            let vmi_tls_ctx = if net_cfg.vmi_tls {
                Some(VmiTlsContext::new(
                    state.memory.clone(),
                    state.memory_bytes,
                    net_cfg.tls_keylog_file.clone(),
                ))
            } else {
                None
            };
            let net = NetStack::with_bound_forwards(
                net_cfg,
                host_resolvers,
                Some(monitor.clone()),
                vmi_tls_ctx,
                mitm_ca.clone(),
                GUEST_MAC_DEFAULT,
                GUEST_IP,
                false,
                None,
                state.irq_callback(IRQ_NET_BIT),
                forwards,
            )?;
            *state.net.lock().unwrap() = Some(Arc::new(NetStackDevice(net)));
        }

        let p9 = P9Server::attach(&vsock, Some(monitor.clone()));

        if cfg.vulkan {
            #[cfg(feature = "vulkan")]
            {
                let vk_host = crate::vulkan::VulkanHost::attach(&vsock, display.clone())
                    .context("initialize native ash Vulkan host")?;
                *state.vulkan.lock().unwrap() = Some(vk_host);
            }
            #[cfg(not(feature = "vulkan"))]
            {
                bail!("VmConfig::vulkan requires building unkernel-rs with `--features vulkan`");
            }
        }

        // Background epoch ticker enforces hard VM timeout even during tight infinite loops
        if let Some(deadline) = vm_deadline {
            state.spawn_worker("unkernel-epoch-ticker".into(), 2 << 20, move |st_tick| {
                while !st_tick.exited.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(50));
                    if st_tick.exited.load(Ordering::SeqCst) {
                        break;
                    }
                    st_tick.engine.increment_epoch();
                    if Instant::now() >= deadline {
                        st_tick.timed_out.store(true, Ordering::SeqCst);
                        st_tick.trigger_exit(124);
                        break;
                    }
                }
                Ok(())
            })?;
        }

        let is_ram_restore = ram_restore.is_some();
        let entry_name = if is_ram_restore {
            "kw_resume"
        } else {
            "_start"
        };
        let (init_tx, init_rx) = mpsc::sync_channel::<()>(1);
        let t_boot = Instant::now();
        state
            .spawn_worker("unkernel-boot".into(), 4 << 20, move |vm| {
                let (mut store, instance, _) = instantiate_for_task(vm, 0)?;
                if is_ram_restore {
                    vm.clear_irqs();
                }
                let _ = init_tx.send(());
                instance
                    .get_typed_func::<(), ()>(&mut store, entry_name)?
                    .call(&mut store, ())
            })
            .inspect_err(|_| state.stop_workers(254))?;

        // Wait until the boot instance has attached `irq_addr` (and cleared stale IRQs on restore)
        // before sending the first vsock probe so `clear_irqs()` can never race with `IRQ_VSOCK_BIT`.
        init_rx
            .recv_timeout(cfg.vm_timeout.unwrap_or(Duration::from_secs(30)))
            .context("boot instance failed to initialize")
            .inspect_err(|_| state.stop_workers(1))?;

        // Wait for guest kwtty readiness by running `true` (skip for non-Linux kernels like FreeBSD
        // that boot directly to serial/TCP console without kwbox/kwtty).
        let is_freebsd = cfg.distro.as_deref() == Some("freebsd");
        if !is_freebsd {
            // On SMP, Linux may continue booting after a CPU bring-up failure.
            // Verify the actual online set in the same kwtty readiness round trip.
            let mut ready_probe = if cfg.cpus > 1 {
                ExecOptions::new("cat", ["/sys/devices/system/cpu/online"])
            } else {
                ExecOptions::new("true", Vec::<String>::new())
            };
            ready_probe.timeout_ms = Some(
                cfg.vm_timeout
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(30_000),
            );
            let probe = exec_subprocess(&vsock, &ready_probe)
                .context("guest failed to reach kwtty readiness")
                .inspect_err(|_| state.stop_workers(1))?;
            if cfg.cpus > 1 {
                let online = probe.stdout_lossy();
                if probe.exit_code != Some(0) || online.trim() != format!("0-{}", cfg.cpus - 1) {
                    state.stop_workers(1);
                    bail!(
                        "requested {} vCPUs, Linux reports online CPUs {:?}. Check guest RAM and SMP kernel support",
                        cfg.cpus,
                        online.trim()
                    );
                }
            }
        }
        let ready_ms = t_boot.elapsed().as_millis() as u64;

        // If transparent MITM TLS inspection is enabled, install the ephemeral lab Root CA into
        // the disposable guest trust store (never touches host files).
        if let Some(ca_pem) = &mitm_ca_pem {
            let mut install_ca = ExecOptions::shell(
                "mkdir -p /etc/ssl/certs && printf '\\n' >> /etc/ssl/certs/ca-certificates.crt && cat >> /etc/ssl/certs/ca-certificates.crt",
            );
            install_ca.user = Some("root".to_string());
            install_ca.stdin = Some(ca_pem.as_bytes().to_vec());
            install_ca.timeout_ms = Some(5_000);
            if let Err(e) = exec_subprocess(&vsock, &install_ca) {
                state.stop_workers(1);
                return Err(e.context("install ephemeral MITM Root CA in guest"));
            }
        }

        // Mount configured host directories via 9P2000.L over vsock (including :cow overlays)
        for (index, m) in cfg.mounts.iter().enumerate() {
            let want = m.guest_path.trim_end_matches('/');
            let snap = cfg
                .workspace_snapshots
                .iter()
                .find(|s| s.guest_path.trim_end_matches('/') == want);
            let metadata = image_mount
                .as_ref()
                .filter(|(i, _)| *i == index)
                .map(|(_, metadata)| metadata.clone());
            if let Err(e) = p9.mount_with_image_metadata(
                &vsock,
                &m.host_path,
                &m.guest_path,
                m.read_only,
                m.copy_on_write || snap.is_some(),
                snap,
                metadata,
                15_000,
            ) {
                state.stop_workers(1);
                return Err(e);
            }
        }

        if oci_config.is_some() {
            let mut prep_oci = ExecOptions::shell(
                "mkdir -p /mnt/oci/proc /mnt/oci/dev /mnt/oci/sys /mnt/oci/etc/ssl/certs && \
                 mount -t proc proc /mnt/oci/proc 2>/dev/null || true; \
                 mount --bind /dev /mnt/oci/dev 2>/dev/null || true; \
                 mount --bind /sys /mnt/oci/sys 2>/dev/null || true; \
                 cp /etc/resolv.conf /mnt/oci/etc/resolv.conf 2>/dev/null || true; \
                 if [ -f /etc/ssl/certs/ca-certificates.crt ]; then \
                   cat /etc/ssl/certs/ca-certificates.crt >> /mnt/oci/etc/ssl/certs/ca-certificates.crt 2>/dev/null || true; \
                 fi",
            );
            prep_oci.user = Some("root".to_string());
            prep_oci.timeout_ms = Some(15_000);
            let _ = exec_subprocess(&vsock, &prep_oci);
        }

        // Auto-calibrate Level-3 VMI task_struct offsets directly from SharedMemory once boot +
        // initial mounts have settled so boot-time helper processes don't spam proc.exec events.
        let _ = vmi.calibrate();

        let timings = BootTimings {
            cpus: cfg.cpus,
            module_load_ms,
            from_cwasm_cache: artifacts.from_cwasm_cache,
            ready_ms,
            total_boot_ms: t_total.elapsed().as_millis() as u64,
            peak_rss_mib: peak_rss_mib(),
        };

        Ok(Self {
            state,
            vsock,
            p9,
            monitor,
            vmi,
            mitm_ca_pem,
            oci_config,
            _oci_staging: oci_staging,
            boot_config,
            has_data_disk,
            sandbox_status,
            timings,
        })
    }

    /// Execute a command inside the guest Linux VM and capture stdout, stderr, and exit status.
    pub fn exec(&self, opts: &ExecOptions) -> Result<ExecResult> {
        if self.state.exited.load(Ordering::SeqCst) {
            if self.state.timed_out.load(Ordering::SeqCst) {
                bail!("VM timed out");
            }
            bail!("VM has already exited");
        }
        let res = if let Some(oci) = &self.oci_config {
            let mut wrapped = opts.clone();
            let mut chroot_args = vec!["/mnt/oci".to_string(), opts.program.clone()];
            chroot_args.extend(opts.args.iter().cloned());
            wrapped.program = "chroot".to_string();
            wrapped.args = chroot_args;
            wrapped.user = Some("root".to_string());
            for (k, v) in &oci.env {
                wrapped.env.entry(k.clone()).or_insert_with(|| v.clone());
            }
            if wrapped.cwd.is_none() {
                wrapped.cwd = oci.working_dir.clone();
            }
            exec_subprocess(&self.vsock, &wrapped)
        } else {
            exec_subprocess(&self.vsock, opts)
        };
        if res.is_err() && self.state.timed_out.load(Ordering::SeqCst) {
            bail!("VM timed out (epoch interrupted)");
        }
        res
    }

    /// Dynamically mount an additional host directory at runtime via 9P2000.L.
    pub fn mount(
        &self,
        host_path: &std::path::Path,
        guest_path: &str,
        read_only: bool,
    ) -> Result<()> {
        self.p9
            .mount_in_guest(&self.vsock, host_path, guest_path, read_only, 15_000)
    }

    /// Dynamically mount an additional host directory in copy-on-write (`:cow`) staging mode.
    pub fn mount_cow(&self, host_path: &std::path::Path, guest_path: &str) -> Result<()> {
        self.p9.mount_in_guest_ext(
            &self.vsock,
            host_path,
            guest_path,
            false,
            true,
            None,
            15_000,
        )
    }

    /// Capture a full live-RAM kernel checkpoint via `unkernel`'s cooperative `wasm_snapshot_point`
    /// ABI (`IRQ_SNAPSHOT_BIT | IRQ_DROP_CACHES_BIT`).
    ///
    /// Preserves guest `tmpfs`, `/tmp/*`, installed packages in RAM, running processes, and
    /// monotonic clock. Only non-free 4 KiB pages are copied (~3–5 MiB compressed).
    pub fn ram_snapshot(&self) -> Result<RamSnapshot> {
        if self.state.exited.load(Ordering::SeqCst) {
            bail!("cannot take RAM snapshot: VM has already exited");
        }
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut last_err = format_err!("timed out waiting for kernel wasm_snapshot_point");
        while Instant::now() < deadline {
            if self.state.exited.load(Ordering::SeqCst) {
                bail!("VM exited while taking RAM snapshot");
            }
            let (tx, rx) = mpsc::sync_channel(1);
            {
                let mut slot = self.state.pending_snapshot.lock().unwrap();
                if slot.is_some() {
                    bail!("another RAM snapshot is already in progress");
                }
                *slot = Some(tx);
            }
            self.state
                .set_irq_bits(IRQ_SNAPSHOT_BIT | IRQ_DROP_CACHES_BIT);

            let wait = deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_secs(5));
            match rx.recv_timeout(wait) {
                Ok(Ok(captured)) => {
                    return Ok(RamSnapshot {
                        base_config: self.boot_config.clone(),
                        devices: captured.devices,
                        memory_bytes: captured.memory_bytes,
                        monotonic_ns: captured.monotonic_ns,
                        vsock_init: self.vsock.driver_params(),
                        pages: captured.pages,
                    });
                }
                Ok(Err(e)) => {
                    last_err = e;
                    std::thread::sleep(Duration::from_millis(75));
                }
                Err(_) => {
                    self.state.pending_snapshot.lock().unwrap().take();
                    last_err = format_err!("timed out waiting for kernel wasm_snapshot_point");
                }
            }
        }
        Err(last_err)
    }

    /// Connect directly to a TCP port listening on guest `127.0.0.1:guest_port` through `kwtty`
    /// over `vsock` — works even when the VM is completely air-gapped (`--net` off).
    pub fn connect_guest_tcp(
        &self,
        guest_port: u16,
        timeout: Duration,
    ) -> Result<crate::vsock::VsockStream> {
        crate::kwtty::connect_guest_tcp(&self.vsock, guest_port, timeout)
    }

    /// Open a raw host→guest `vsock` stream to `guest_port` (CID 3).
    pub fn vsock_connect(
        &self,
        guest_port: u32,
        timeout: Duration,
    ) -> Result<crate::vsock::VsockStream> {
        self.vsock
            .connect(guest_port, timeout)
            .map_err(|e| format_err!("vsock connect(port={guest_port}): {e}"))
    }

    /// Listen on host `vsock` `port` (CID 2) for incoming connections from guest programs
    /// (e.g. `kwbox vsock connect <port>`).
    pub fn vsock_listen(&self, port: u32) -> crate::vsock::VsockListener {
        crate::vsock::VsockListener::bind(&self.vsock, port)
    }

    /// Access the unified host display (`kwfb` `/dev/fb0`, `virtio-gpu` scanout, or Vulkan present).
    pub fn display(&self) -> &Arc<DisplayHost> {
        &self.state.display
    }

    /// Access the paravirtualized `kwinput` evdev injector (keyboard, relative mouse, tablet).
    pub fn input(&self) -> Arc<InputHost> {
        self.state
            .input
            .lock()
            .unwrap()
            .as_ref()
            .expect("input host initialized")
            .clone()
    }

    /// Access the `kwshm` zero-copy shared-memory host (`/dev/kwshm` + `/dev/shm` page pinning).
    pub fn shm(&self) -> Arc<ShmHost> {
        self.state
            .shm
            .lock()
            .unwrap()
            .as_ref()
            .expect("shm host initialized")
            .clone()
    }

    /// Access the `kwsnd` ALSA playback & capture host (`/dev/snd/pcmC0D0p`).
    pub fn sound(&self) -> Arc<SoundHost> {
        self.state.sound.clone()
    }

    /// Access the `virtio-gpu` (`/dev/dri/card0`) device if enabled in [`VmConfig`].
    pub fn virtio_gpu(&self) -> Option<Arc<VirtioGpu>> {
        self.state
            .virtio_gpu
            .lock()
            .unwrap()
            .as_ref()
            .map(|(g, _)| g.clone())
    }

    /// Access the native `ash` Vulkan (`kwvk`) host if enabled in [`VmConfig`].
    #[cfg(feature = "vulkan")]
    pub fn vulkan(&self) -> Option<Arc<crate::vulkan::VulkanHost>> {
        self.state.vulkan.lock().unwrap().clone()
    }

    /// Capture an owned copy of the currently active guest frame (`kwfb`, `virtio-gpu`, or `kwvk`).
    pub fn capture_frame(&self) -> Option<DisplayFrame> {
        self.state.display.capture_frame(&self.state.memory)
    }

    /// Copy the currently active guest frame into a reusable host buffer (zero steady-state allocs).
    pub fn read_frame_into(&self, dst: &mut Vec<u8>) -> Option<FrameMeta> {
        self.state.display.read_frame_into(&self.state.memory, dst)
    }

    /// Copy the active guest frame into `dst` only when its source/generation/size changed.
    pub fn read_frame_if_changed_into(
        &self,
        dst: &mut Vec<u8>,
        last: Option<(crate::display::DisplaySourceKind, u64, u32, u32)>,
    ) -> Option<(FrameMeta, bool)> {
        self.state
            .display
            .read_frame_if_changed_into(&self.state.memory, dst, last)
    }

    /// Update the desired display geometry and emit a `virtio-gpu` EDID hotplug event when enabled.
    pub fn resize_display(&self, size: DisplaySize) {
        self.state.display.set_wanted_size(size);
        if let Some((gpu, _)) = self.state.virtio_gpu.lock().unwrap().as_ref() {
            gpu.display_changed(false);
        }
    }

    /// Inject raw bytes into the guest's `hvc0` serial console (`fd 0` + `IRQ_CONSOLE_BIT`).
    pub fn push_console_input(&self, bytes: &[u8]) {
        self.state.push_console_input(bytes);
    }

    /// Snapshot captured guest console output (populated when `display` / `virtio_gpu` / `vulkan` is enabled).
    pub fn console_log_snapshot(&self) -> String {
        let Some(log) = &self.state.console_log else {
            return String::new();
        };
        let ring = log.lock().unwrap();
        let (a, b) = ring.as_slices();
        let mut bytes = Vec::with_capacity(a.len() + b.len());
        bytes.extend_from_slice(a);
        bytes.extend_from_slice(b);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Capture a forkable Tier-A [`VmSnapshot`] of the persistent ext4 data disk (if attached)
    /// and every `:cow` 9P workspace overlay.
    ///
    /// When a writable data disk is attached and the VM is running, flushes the guest ext4 page
    /// cache with `sync` first so all OS/package writes are persisted in the snapshot.
    pub fn snapshot(&self) -> Result<VmSnapshot> {
        let disk = if self.has_data_disk {
            let data_dev = self
                .state
                .disks
                .last()
                .ok_or_else(|| format_err!("missing data disk device"))?;
            if !data_dev.read_only && !self.is_paused() && !self.state.exited.load(Ordering::SeqCst)
            {
                let mut opts = ExecOptions::new("sync", Vec::<String>::new());
                opts.user = Some("root".to_string());
                opts.timeout_ms = Some(5_000);
                let result = self
                    .exec(&opts)
                    .context("flush guest disk before snapshot")?;
                if result.exit_code != Some(0) || result.signal.is_some() {
                    bail!(
                        "guest disk sync failed before snapshot: {}",
                        result.stderr_lossy()
                    );
                }
            }
            Some(data_dev.snapshot()?)
        } else {
            None
        };
        let workspaces = self.p9.snapshot_all_workspaces();
        Ok(VmSnapshot {
            base_config: self.boot_config.clone(),
            disk,
            workspaces,
        })
    }

    /// Boot an independent branch VM from an existing [`VmSnapshot`].
    ///
    /// Both the branch's ext4 disk overlay and all `:cow` workspaces start from the exact captured
    /// state and diverge completely independently without touching the host disk or host files.
    pub fn branch_from_snapshot(
        snap: &VmSnapshot,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<Self> {
        if snap.workspaces.iter().any(|w| {
            w.host_root.as_os_str().is_empty()
                && !(w.guest_path.trim_end_matches('/') == "/mnt/oci"
                    && snap.base_config.image.is_some())
        }) {
            bail!("snapshot workspace requires an explicit local :cow mount (load_with_config)");
        }
        let mut cfg = snap.branch_config();
        if let Some(n) = net {
            cfg.net = n;
        }
        if let Some(m) = monitor {
            cfg.monitor = m;
        }
        Self::boot(cfg)
    }

    /// Return the pending created/modified/deleted file diff for a `:cow` workspace mount.
    pub fn workspace_diff(&self, guest_path: &str) -> Result<WorkspaceDiff> {
        self.p9.diff_workspace(guest_path)
    }

    /// Return pending diffs for all `:cow` workspace mounts.
    pub fn diff_all_workspaces(&self) -> Vec<WorkspaceDiff> {
        self.p9.diff_all_cow_workspaces()
    }

    /// Read the staged (or underlying host) bytes of `rel_path` inside a `:cow` workspace mount.
    pub fn read_workspace_file(&self, guest_path: &str, rel_path: &str) -> Result<Option<Vec<u8>>> {
        self.p9.read_workspace_file(guest_path, rel_path)
    }

    /// Commit staged `:cow` changes for `guest_path` back to the real host directory and return
    /// the diff that was applied.
    pub fn commit_workspace(&self, guest_path: &str) -> Result<WorkspaceDiff> {
        self.p9.commit_workspace(guest_path)
    }

    /// Discard all staged `:cow` mutations for `guest_path`, rolling the workspace back to the
    /// unmodified host directory contents and invalidating guest VFS dentries/page caches.
    pub fn discard_workspace(&self, guest_path: &str) -> Result<()> {
        self.p9.discard_workspace(guest_path)?;
        if !self.is_paused() && !self.state.exited.load(Ordering::SeqCst) {
            let mut opts = ExecOptions::shell("echo 3 > /proc/sys/vm/drop_caches");
            opts.user = Some("root".to_string());
            opts.timeout_ms = Some(3_000);
            let _ = exec_subprocess(&self.vsock, &opts);
        }
        Ok(())
    }

    /// List live guest Linux processes via untamperable host-side `SharedMemory` VMI.
    ///
    /// Works even while the VM is completely frozen via [`Vm::pause`].
    pub fn active_processes(&self) -> Vec<ProcInfo> {
        self.vmi.active_processes()
    }

    /// Return the guest Linux process scheduled on CPU 0 via host-side VMI (if calibrated).
    pub fn current_process(&self) -> Option<ProcInfo> {
        self.vmi.current_proc()
    }

    /// Return the dynamically auto-calibrated Linux `task_struct` offsets (if calibration succeeded).
    pub fn vmi_offsets(&self) -> Option<TaskStructOffsets> {
        self.vmi.offsets()
    }

    /// Return the ephemeral MITM Root CA PEM certificate if `--mitm-tls` is active on this VM.
    pub fn mitm_ca_pem(&self) -> Option<&str> {
        self.mitm_ca_pem.as_deref()
    }

    /// Attach an interactive PTY shell to host stdin/stdout.
    pub fn interactive_pty(
        &self,
        cols: u16,
        rows: u16,
        user: Option<&str>,
        cwd: Option<&str>,
        program: Option<&str>,
        args: &[String],
    ) -> Result<i32> {
        run_interactive_pty(&self.vsock, cols, rows, user, cwd, program, args)
    }

    /// Run a guest command with raw non-PTY bidirectional stdio pipes bridged directly to host
    /// stdin/stdout/stderr (ideal for sandboxing stdio JSON-RPC MCP servers via `wrap-mcp`).
    pub fn run_stdio_pipes(&self, opts: &ExecOptions) -> Result<i32> {
        run_stdio_pipes(&self.vsock, opts)
    }

    pub fn jit_stats(&self) -> JitStats {
        self.state.cpus.iter().map(|cpu| cpu.jit.stats()).sum()
    }

    pub fn timings(&self) -> BootTimings {
        let mut t = self.timings.clone();
        t.peak_rss_mib = peak_rss_mib();
        t
    }

    pub fn sandbox_status(&self) -> &SandboxStatus {
        &self.sandbox_status
    }

    pub fn switches(&self) -> i32 {
        self.state.switches.load(Ordering::Relaxed)
    }

    pub fn timed_out(&self) -> bool {
        self.state.timed_out.load(Ordering::SeqCst)
    }

    /// Freeze the entire guest Linux VM immediately via Wasmtime epoch interruption
    /// (also pauses guest monotonic time). Returns `true` if transitioned running -> paused.
    pub fn pause(&self) -> bool {
        self.monitor.pause_vm("host_request")
    }

    /// Resume a previously paused guest Linux VM. Returns `Some(paused_ms)` if transitioned
    /// paused -> running.
    pub fn resume(&self) -> Option<u64> {
        self.monitor.resume_vm()
    }

    /// Whether the guest Linux VM is currently frozen.
    pub fn is_paused(&self) -> bool {
        self.monitor.pause_controller().is_paused()
    }

    /// Snapshot pending interactive approval requests currently waiting on host judgment.
    pub fn pending_approvals(&self) -> Vec<ApprovalRequest> {
        self.monitor.pending_approvals()
    }

    /// Resolve a pending approval request by `approval_id`.
    pub fn resolve_approval(&self, approval_id: u64, decision: ApprovalDecision) -> bool {
        self.monitor.resolve_approval(approval_id, decision)
    }

    /// Access the underlying host [`Monitor`] for advanced telemetry/approval integration.
    pub fn monitor(&self) -> &Arc<Monitor> {
        &self.monitor
    }

    /// Immediately tear down the VM without running guest `poweroff` (ideal for ephemeral
    /// read-only VMs or COW branches that have no persistent host disk writes to flush).
    pub fn terminate(&self) {
        self.state.stop_workers(0);
        self.state.console_clients.lock().unwrap().clear();
        for d in &self.state.disks {
            let _ = d.flush();
        }
    }

    /// Gracefully power off the guest Linux kernel and flush persistent disks.
    pub fn shutdown(&self) {
        if self.is_paused() || !self.monitor.pending_approvals().is_empty() {
            self.state.trigger_exit(0);
        }
        if !self.state.exited.load(Ordering::SeqCst) {
            let has_writable_disk = self.state.disks.iter().any(|d| !d.read_only);
            let mut opts = if has_writable_disk {
                ExecOptions::shell("sync; poweroff")
            } else {
                ExecOptions::new("poweroff", Vec::<String>::new())
            };
            opts.user = Some("root".to_string());
            opts.timeout_ms = Some(if has_writable_disk { 4000 } else { 1500 });
            let _ = exec_subprocess(&self.vsock, &opts);

            let wait_ms = if has_writable_disk { 3000 } else { 800 };
            let wait_until = Instant::now() + Duration::from_millis(wait_ms);
            let mut g = self.state.exit_mu.lock().unwrap();
            while !self.state.exited.load(Ordering::SeqCst) {
                let rem = wait_until.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (next, _) = self.state.exit_cv.wait_timeout(g, rem).unwrap();
                g = next;
            }
        }
        self.terminate();
    }
}

impl Drop for Vm {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Clone)]
enum PoolSource {
    Disk(VmSnapshot),
    Ram(RamSnapshot),
}

impl PoolSource {
    fn spawn(&self, net: Option<NetConfig>, monitor: Option<MonitorConfig>) -> Result<Vm> {
        match self {
            Self::Disk(snap) => Vm::branch_from_snapshot(snap, net, monitor),
            Self::Ram(snap) => Vm::restore_ram_snapshot(snap, net, monitor),
        }
    }
}

struct VmPoolQueue {
    ready: VecDeque<Vm>,
    inflight: usize,
    closed: bool,
}

struct VmPoolInner {
    source: PoolSource,
    net: Option<NetConfig>,
    monitor: Option<MonitorConfig>,
    target_size: usize,
    queue: Mutex<VmPoolQueue>,
    cv: Condvar,
}

/// Pool of pre-warmed branch [`Vm`]s created from a [`VmSnapshot`] or [`RamSnapshot`].
///
/// [`VmPool::acquire`] returns a ready-to-exec Linux micro-VM in sub-millisecond time while a
/// background thread replenishes the pool asynchronously. Dropping or calling
/// [`VmPool::shutdown`] cleanly shuts down every pre-warmed VM and stops replenishment.
pub struct VmPool {
    inner: Arc<VmPoolInner>,
    replenisher: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl VmPool {
    /// Pre-boot `size` warm branch VMs from `snapshot` in parallel and start background
    /// replenishment.
    pub fn new(
        snapshot: VmSnapshot,
        size: usize,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<Self> {
        Self::from_source(PoolSource::Disk(snapshot), size, net, monitor)
    }

    /// Pre-restore `size` warm VMs from a [`RamSnapshot`] in parallel and replenish via `kw_resume`.
    pub fn from_ram_snapshot(
        snapshot: RamSnapshot,
        size: usize,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<Self> {
        Self::from_source(PoolSource::Ram(snapshot), size, net, monitor)
    }

    fn from_source(
        source: PoolSource,
        size: usize,
        net: Option<NetConfig>,
        monitor: Option<MonitorConfig>,
    ) -> Result<Self> {
        if size == 0 {
            bail!("VmPool size must be at least 1");
        }

        // Pre-warm the initial `size` branches in parallel so the first `acquire()` is instant.
        let mut handles = Vec::with_capacity(size);
        for i in 0..size {
            let src = source.clone();
            let n = net.clone();
            let m = monitor.clone();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("unkernel-pool-init-{i}"))
                    .spawn(move || src.spawn(n, m))
                    .context("spawn VmPool warmup thread")?,
            );
        }

        let mut initial = VecDeque::with_capacity(size);
        let mut first_err: Option<wasmtime::Error> = None;
        for h in handles {
            match h.join() {
                Ok(Ok(vm)) => initial.push_back(vm),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(format_err!("VmPool warmup thread panicked"));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            for vm in initial {
                vm.terminate();
            }
            return Err(err);
        }

        let inner = Arc::new(VmPoolInner {
            source,
            net,
            monitor,
            target_size: size,
            queue: Mutex::new(VmPoolQueue {
                ready: initial,
                inflight: 0,
                closed: false,
            }),
            cv: Condvar::new(),
        });

        let bg = inner.clone();
        let replenisher = std::thread::Builder::new()
            .name("unkernel-pool-replenish".into())
            .spawn(move || {
                loop {
                    {
                        let mut q = bg.queue.lock().unwrap();
                        while !q.closed && (q.ready.len() + q.inflight) >= bg.target_size {
                            q = bg.cv.wait(q).unwrap();
                        }
                        if q.closed {
                            break;
                        }
                        q.inflight += 1;
                    }

                    let booted = bg.source.spawn(bg.net.clone(), bg.monitor.clone());

                    let mut discard: Option<Vm> = None;
                    {
                        let mut q = bg.queue.lock().unwrap();
                        q.inflight = q.inflight.saturating_sub(1);
                        match booted {
                            Ok(vm) if !q.closed => {
                                q.ready.push_back(vm);
                                bg.cv.notify_all();
                            }
                            Ok(vm) => {
                                discard = Some(vm);
                            }
                            Err(e) => {
                                if !q.closed {
                                    eprintln!("[unkernel-rs] VmPool replenish failed: {e:#}");
                                    drop(q);
                                    std::thread::sleep(Duration::from_millis(250));
                                    continue;
                                }
                            }
                        }
                    }
                    if let Some(vm) = discard {
                        vm.terminate();
                    }
                }
            })
            .context("spawn VmPool replenisher thread")?;

        Ok(Self {
            inner,
            replenisher: Mutex::new(Some(replenisher)),
        })
    }

    /// Acquire a ready-to-exec warm [`Vm`] from the pool.
    ///
    /// Returns immediately (< 1 ms) whenever a pre-warmed branch is queued, and wakes the
    /// background replenisher. If the pool is temporarily drained by burst callers, falls back
    /// to booting a fresh branch directly without blocking the replenisher.
    pub fn acquire(&self) -> Result<Vm> {
        {
            let mut q = self.inner.queue.lock().unwrap();
            if q.closed {
                bail!("VmPool has been shut down");
            }
            if let Some(vm) = q.ready.pop_front() {
                self.inner.cv.notify_all();
                return Ok(vm);
            }
        }
        self.inner
            .source
            .spawn(self.inner.net.clone(), self.inner.monitor.clone())
    }

    /// Number of pre-warmed [`Vm`] instances currently queued and ready for instant [`VmPool::acquire`].
    pub fn available(&self) -> usize {
        self.inner.queue.lock().unwrap().ready.len()
    }

    /// Configured target number of pre-warmed [`Vm`] instances maintained by this pool.
    pub fn target_size(&self) -> usize {
        self.inner.target_size
    }

    /// Stop background replenishment and cleanly shut down all pre-warmed [`Vm`] instances.
    pub fn shutdown(&self) {
        let drained: Vec<Vm> = {
            let mut q = self.inner.queue.lock().unwrap();
            q.closed = true;
            self.inner.cv.notify_all();
            q.ready.drain(..).collect()
        };
        for vm in drained {
            vm.terminate();
        }
        if let Some(h) = self.replenisher.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

impl Drop for VmPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_buffers_respect_memory_and_per_call_limits() {
        assert_eq!(guest_range(128, 120, 8, 8), Some(120..128));
        assert_eq!(guest_range(128, 128, 0, 8), Some(128..128));
        for (addr, len) in [(121, 8), (0, 9), (u64::MAX, 1), (10, u64::MAX)] {
            assert!(guest_range(128, addr, len, 8).is_none());
        }
    }

    #[test]
    fn ram_runs_must_fit_the_declared_guest_once() -> Result<()> {
        let mut header: PortableRamHeader = serde_json::from_value(serde_json::json!({
            "kernel_version": DEFAULT_UNKERNEL_VERSION, "memory_bytes": 48 << 20,
            "monotonic_ns": 10, "run_meta": []
        }))?;
        header.run_meta = vec![
            (0, PAGE_BYTES),
            ((48 << 20) - PAGE_BYTES as u64, PAGE_BYTES),
        ];
        header.validate_pages()?;
        for runs in [
            vec![(0, 0)],
            vec![(1, PAGE_BYTES)],
            vec![(0, PAGE_BYTES + 1)],
            vec![(48 << 20, PAGE_BYTES)],
            vec![(0, PAGE_BYTES), (0, PAGE_BYTES)],
        ] {
            header.run_meta = runs;
            assert!(header.validate_pages().is_err());
        }
        header.run_meta.clear();
        for bytes in [0, (48 << 20) + 1, (MAX_MEMORY_MIB as usize + 1) << 20] {
            header.memory_bytes = bytes;
            assert!(header.validate_pages().is_err());
        }
        Ok(())
    }

    #[test]
    fn ram_archive_requires_one_complete_gzip_member() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("small.ukram");
        let snap = RamSnapshot {
            base_config: VmConfig::default(),
            devices: RamDevices::default(),
            memory_bytes: 48 << 20,
            monotonic_ns: 0,
            vsock_init: None,
            pages: vec![(0, vec![7; PAGE_BYTES])],
        };
        snap.save(&path)?;
        assert_eq!(RamSnapshot::load(&path)?.pages, snap.pages);
        let mut bytes = std::fs::read(&path)?;
        let end = bytes.len();
        bytes.extend_from_slice(b"trailing");
        std::fs::write(&path, &bytes)?;
        assert!(RamSnapshot::load(&path).is_err());
        std::fs::write(&path, &bytes[..end - 1])?;
        assert!(RamSnapshot::load(&path).is_err());
        Ok(())
    }

    #[test]
    fn state_is_released_after_vm_shutdown() -> Result<()> {
        let cached = default_cache_dir().join(format!("v{DEFAULT_UNKERNEL_VERSION}"));
        if !cached.join("unkernel.wasm").is_file() || !cached.join("alpine.erofs").is_file() {
            return Ok(());
        }
        for (cpus, paused) in [(1, false), (2, false), (2, true)] {
            let vm = Vm::boot(VmConfig {
                offline: true,
                cpus,
                ..VmConfig::default()
            })?;
            let state = Arc::downgrade(&vm.state);
            if paused {
                assert!(vm.pause());
            }
            vm.shutdown();
            drop(vm);
            assert!(
                state.upgrade().is_none(),
                "{cpus}-CPU VM state retained after shutdown"
            );
        }
        Ok(())
    }

    #[test]
    fn validates_cpu_count_before_boot() {
        for cpus in [0, MAX_VCPUS + 1] {
            let result = Vm::boot(VmConfig {
                cpus,
                ..VmConfig::default()
            });
            assert!(result.err().unwrap().to_string().contains("cpus"));
        }
    }

    #[test]
    fn snapshots_without_a_cpu_count_default_to_one() -> Result<()> {
        let legacy: PortableVmSnapshot = serde_json::from_value(serde_json::json!({
            "memory_mib": 128, "unkernel_version": DEFAULT_UNKERNEL_VERSION,
            "mounts": [], "workspaces": [], "data_disk_ro": false, "data_disk_snapshot": false
        }))?;
        assert_eq!(legacy.cpus, 1);
        let legacy_ram: PortableRamHeader = serde_json::from_value(serde_json::json!({
            "kernel_version": DEFAULT_UNKERNEL_VERSION, "memory_bytes": 128 << 20,
            "monotonic_ns": 10, "run_meta": []
        }))?;
        assert_eq!(legacy_ram.cpus, 1);
        assert!(legacy_ram.devices.framebuffer.is_none());
        assert!(legacy_ram.devices.shm.is_none());
        Ok(())
    }

    #[test]
    fn imported_snapshot_releases_only_locally_bound_capabilities() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("checkpoint.uksnap");
        let snapshot = VmSnapshot {
            base_config: VmConfig {
                distro_file: Some("previous-rootfs".into()),
                bundle_file: Some("previous-kernel".into()),
                mounts: vec![MountSpec::parse("previous:/work:rw")?],
                offline: true,
                sandbox: true,
                require_sandbox: true,
                vm_timeout: Some(Duration::from_secs(8)),
                net: NetConfig {
                    enabled: true,
                    allow_hosts: vec!["example.org".to_string()],
                    ..NetConfig::default()
                },
                monitor: MonitorConfig {
                    audit_enabled: true,
                    ask_fs_write: true,
                    freeze_on_ask: true,
                    ..MonitorConfig::default()
                },
                ..VmConfig::default()
            },
            disk: None,
            workspaces: Vec::new(),
        };
        snapshot.save(&path)?;
        let config = VmSnapshot::load(&path)?.branch_config();
        assert!(config.offline && !config.sandbox && !config.require_sandbox);
        assert_eq!(config.vm_timeout, Some(Duration::from_secs(8)));
        assert!(
            config.mounts.is_empty()
                && config.distro_file.is_none()
                && config.bundle_file.is_none()
        );
        assert!(!config.net.enabled && config.net.allow_hosts.is_empty());
        assert!(config.monitor.audit_file.is_none());
        Ok(())
    }

    #[test]
    fn mcp_branch_rebinds_saved_workspaces_to_operator_mounts() -> Result<()> {
        let saved_workspace: WorkspaceSnapshot = serde_json::from_value(serde_json::json!({
            "host_root": "previous-workspace",
            "guest_path": "/work/",
            "layer": {"entries": {}, "opaque_dirs": [], "discard_gen": 0}
        }))?;
        let snapshot = VmSnapshot {
            base_config: VmConfig {
                distro_file: Some("previous-rootfs.erofs".into()),
                bundle_file: Some("previous-kernel.wasm".into()),
                memory_mib: 256,
                offline: true,
                ..VmConfig::default()
            },
            disk: None,
            workspaces: vec![saved_workspace],
        };
        let mut local = VmConfig {
            distro_file: Some("configured-rootfs.erofs".into()),
            bundle_file: Some("configured-kernel.wasm".into()),
            data_disk: Some("configured-disk.ext4".into()),
            mounts: vec![MountSpec::parse("configured-workspace:/work:cow")?],
            ..VmConfig::default()
        };
        let branch = snapshot.runtime_branch_config(&local)?;
        assert_eq!(branch.memory_mib, local.memory_mib);
        assert_eq!(branch.distro_file, local.distro_file);
        assert_eq!(branch.bundle_file, local.bundle_file);
        assert!(branch.offline && branch.data_disk.is_none());
        assert_eq!(branch.mounts.len(), 1);
        assert_eq!(
            branch.workspace_snapshots[0].host_root,
            local.mounts[0].host_path
        );
        assert_eq!(branch.workspace_snapshots[0].guest_path, "/work");

        local.mounts[0].copy_on_write = false;
        local.mounts[0].read_only = true;
        assert!(snapshot.runtime_branch_config(&local).is_err());
        Ok(())
    }

    mod properties {
        use super::*;
        use hegel::{TestCase, generators as gs};

        #[hegel::test(test_cases = 128)]
        fn mcp_restore_keeps_operator_authority_and_stricter_limits(tc: TestCase) {
            let draw_timeout = || {
                tc.draw(gs::booleans()).then(|| {
                    Duration::from_millis(
                        tc.draw(gs::integers::<u64>().min_value(1).max_value(60_000)),
                    )
                })
            };
            let saved = VmConfig {
                cpus: tc.draw(gs::integers::<u32>().min_value(1).max_value(MAX_VCPUS)),
                memory_mib: tc.draw(gs::integers::<u32>().min_value(48).max_value(2048)),
                no_disk_cache: tc.draw(gs::booleans()),
                offline: tc.draw(gs::booleans()),
                sandbox: tc.draw(gs::booleans()),
                require_sandbox: tc.draw(gs::booleans()),
                vm_timeout: draw_timeout(),
                net: NetConfig {
                    enabled: tc.draw(gs::booleans()),
                    allow_hosts: vec!["saved.example".into()],
                    ..NetConfig::default()
                },
                bundle_file: Some("saved/kernel.wasm".into()),
                distro_file: Some("saved/rootfs.erofs".into()),
                ..VmConfig::default()
            };
            let copy_on_write = tc.draw(gs::booleans());
            let guest_path = format!("/workspace-{}", tc.draw(gs::integers::<u16>()));
            let local = VmConfig {
                cpus: tc.draw(gs::integers::<u32>().min_value(1).max_value(MAX_VCPUS)),
                memory_mib: tc.draw(gs::integers::<u32>().min_value(48).max_value(2048)),
                no_disk_cache: tc.draw(gs::booleans()),
                offline: tc.draw(gs::booleans()),
                sandbox: tc.draw(gs::booleans()),
                require_sandbox: tc.draw(gs::booleans()),
                vm_timeout: draw_timeout(),
                net: NetConfig {
                    enabled: tc.draw(gs::booleans()),
                    allow_hosts: vec!["configured.example".into()],
                    ..NetConfig::default()
                },
                bundle_file: Some("configured/kernel.wasm".into()),
                distro_file: Some("configured/rootfs.erofs".into()),
                mounts: vec![MountSpec {
                    host_path: "configured/work".into(),
                    guest_path: guest_path.clone(),
                    read_only: !copy_on_write,
                    copy_on_write,
                }],
                ..VmConfig::default()
            };
            let workspace = serde_json::from_value(serde_json::json!({
                "host_root": "saved/work",
                "guest_path": format!("{guest_path}/"),
                "layer": {"entries": {}, "opaque_dirs": [], "discard_gen": 0}
            }))
            .unwrap();
            let snapshot = VmSnapshot {
                base_config: saved.clone(),
                disk: None,
                workspaces: vec![workspace],
            };
            let directory = tempfile::tempdir().unwrap();
            let archive = directory.path().join("checkpoint.uksnap");
            snapshot.save(&archive).unwrap();
            let loaded = VmSnapshot::read_archive(std::fs::File::open(&archive).unwrap()).unwrap();
            assert_eq!(loaded.branch_config().cpus, saved.cpus);
            let branch = loaded.runtime_branch_config(&local);
            if !copy_on_write {
                assert!(branch.is_err());
                return;
            }

            let branch = branch.unwrap();
            assert_eq!(branch.bundle_file, local.bundle_file);
            assert_eq!(branch.distro_file, local.distro_file);
            assert_eq!(branch.net.enabled, local.net.enabled);
            assert_eq!(branch.net.allow_hosts, local.net.allow_hosts);
            assert_eq!(branch.memory_mib, saved.memory_mib.min(local.memory_mib));
            assert_eq!(branch.cpus, saved.cpus.min(local.cpus));
            assert_eq!(branch.offline, saved.offline || local.offline);
            assert_eq!(
                branch.no_disk_cache,
                saved.no_disk_cache || local.no_disk_cache
            );
            assert_eq!(branch.sandbox, local.sandbox);
            assert_eq!(branch.require_sandbox, local.require_sandbox);
            let expected_timeout = match (saved.vm_timeout, local.vm_timeout) {
                (Some(saved), Some(local)) => Some(saved.min(local)),
                (saved, local) => saved.or(local),
            };
            assert_eq!(branch.vm_timeout, expected_timeout);
            assert_eq!(branch.mounts.len(), 1);
            assert_eq!(branch.mounts[0].host_path, local.mounts[0].host_path);
            assert!(branch.mounts[0].copy_on_write && !branch.mounts[0].read_only);
            assert_eq!(branch.workspace_snapshots.len(), 1);
            assert_eq!(
                branch.workspace_snapshots[0].host_root,
                local.mounts[0].host_path
            );
            assert_eq!(branch.workspace_snapshots[0].guest_path, guest_path);
        }
    }

    #[test]
    fn mount_spec_parsing() {
        let rw = MountSpec::parse("./work:/workspace").unwrap();
        assert_eq!(rw.host_path, PathBuf::from("./work"));
        assert_eq!(rw.guest_path, "/workspace");
        assert!(!rw.read_only);
        assert!(!rw.copy_on_write);

        let ro = MountSpec::parse("/tmp/src:/mnt/src:ro").unwrap();
        assert!(ro.read_only);
        assert!(!ro.copy_on_write);
        assert_eq!(ro.guest_path, "/mnt/src");

        let cow = MountSpec::parse("/tmp/src:/workspace:cow").unwrap();
        assert!(!cow.read_only);
        assert!(cow.copy_on_write);
        assert_eq!(cow.guest_path, "/workspace");

        let win_rw = MountSpec::parse(r"C:\work:/workspace").unwrap();
        assert_eq!(win_rw.host_path, PathBuf::from(r"C:\work"));
        assert_eq!(win_rw.guest_path, "/workspace");
        assert!(!win_rw.read_only);
        assert!(!win_rw.copy_on_write);

        let win_ro = MountSpec::parse("C:/Users/me/repo:/workspace:ro").unwrap();
        assert_eq!(win_ro.host_path, PathBuf::from("C:/Users/me/repo"));
        assert_eq!(win_ro.guest_path, "/workspace");
        assert!(win_ro.read_only);
        assert!(!win_ro.copy_on_write);

        let win_cow = MountSpec::parse(r"C:\work:/workspace:cow").unwrap();
        assert_eq!(win_cow.host_path, PathBuf::from(r"C:\work"));
        assert_eq!(win_cow.guest_path, "/workspace");
        assert!(!win_cow.read_only);
        assert!(win_cow.copy_on_write);

        let win_verbatim = MountSpec::parse(r"\\?\C:\work:/workspace:rw").unwrap();
        assert_eq!(win_verbatim.host_path, PathBuf::from(r"\\?\C:\work"));
        assert_eq!(win_verbatim.guest_path, "/workspace");
        assert!(!win_verbatim.read_only);
        assert!(!win_verbatim.copy_on_write);

        assert!(MountSpec::parse("/only-one").is_err());
        assert!(MountSpec::parse("a:b:invalid").is_err());
        assert!(MountSpec::parse(r"C:\only-drive").is_err());
    }

    #[test]
    fn shared_mem_read_write_preserves_bytes_across_all_alignments() {
        let engine = shared_engine().unwrap();
        let mem = SharedMemory::new(&engine, MemoryType::shared(1, 1)).unwrap();
        let data = mem.data();
        for addr in 0..16usize {
            for len in [
                0usize, 1, 3, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 63, 64, 95, 128, 4096,
            ] {
                let src: Vec<u8> = (0..len)
                    .map(|i| ((i.wrapping_mul(37).wrapping_add(addr * 13 + 7)) & 0xff) as u8)
                    .collect();
                shared_mem_write(data, 1024 + addr, &src);
                let mut dst = vec![0xaa; len];
                shared_mem_read(data, 1024 + addr, &mut dst);
                assert_eq!(dst, src, "mismatch at addr={addr} len={len}");
            }
        }
    }

    #[test]
    fn uksp2_archive_roundtrips_disk_and_workspace_and_rejects_trailing_bytes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let disk_path = dir.path().join("data.ext4");
        let base_size = 131_072u64;
        std::fs::File::create(&disk_path)?.set_len(base_size)?;
        let dev = BlockDevice::open_data_disk(&disk_path, false, true)?;
        dev.write_at(0, b"header-block")?;
        dev.write_at(base_size - 8, b"taildata")?;
        let disk_snap = dev.snapshot()?;

        let ws_dir = dir.path().join("work");
        std::fs::create_dir(&ws_dir)?;
        let mut ws: WorkspaceSnapshot = serde_json::from_value(serde_json::json!({
            "guest_path": "/workspace",
            "layer": {
                "entries": {
                    "dir": {"Dir": {"mode": 493, "mtime": 123}},
                    "dir/file.txt": {"File": {"data": {"len": 5, "blocks": {"0": [104, 101, 108, 108, 111]}}, "mode": 420, "mtime": 456}},
                    "link": {"Symlink": {"target": "dir/file.txt", "mtime": 789}},
                    "gone": "Whiteout"
                },
                "opaque_dirs": ["dir"],
                "discard_gen": 3
            }
        }))?;
        ws.host_root = ws_dir.clone();

        let snap = VmSnapshot {
            base_config: VmConfig {
                memory_mib: 128,
                cpus: 2,
                offline: true,
                ..VmConfig::default()
            },
            disk: Some(disk_snap),
            workspaces: vec![ws],
        };
        let archive_path = dir.path().join("state.uksnap");
        snap.save(&archive_path)?;
        let raw = std::fs::read(&archive_path)?;
        assert!(raw.starts_with(SNAPSHOT_MAGIC_V2));

        let loaded = VmSnapshot::read_archive(std::fs::File::open(&archive_path)?)?;
        assert_eq!(loaded.base_config.cpus, 2);
        assert_eq!(loaded.base_config.memory_mib, 128);
        let restored_dev = BlockDevice::from_snapshot(loaded.disk.as_ref().unwrap())?;
        let mut head = [0u8; 12];
        let mut tail = [0u8; 8];
        restored_dev.read_at(0, &mut head)?;
        restored_dev.read_at(base_size - 8, &mut tail)?;
        assert_eq!(&head, b"header-block");
        assert_eq!(&tail, b"taildata");
        assert_eq!(loaded.workspaces.len(), 1);

        // Appending trailing garbage must be rejected.
        let mut bad = raw;
        bad.push(0x42);
        let bad_path = dir.path().join("bad.uksnap");
        std::fs::write(&bad_path, bad)?;
        assert!(VmSnapshot::read_archive(std::fs::File::open(&bad_path)?).is_err());
        Ok(())
    }
}
