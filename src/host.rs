//! Core `wasmtime` Linux VM host: `SharedMemory`, cooperative multi-`Store` task switching,
//! WASI, block disk, atomic IRQ delivery, `vsock`, `kwtty`, `9p2000.L`, Cranelift guest JIT,
//! `StoreLimits`, `epoch_interruption`, and optional Landlock self-sandboxing.

use crate::cache::{DEFAULT_UNKERNEL_VERSION, default_cache_dir, prepare_artifacts};
use crate::disk::{BlockDevice, DiskSnapshot, create_disk_from_kwsparse};
use crate::fs9p::{P9_VSOCK_PORT, P9Server, WorkspaceDiff, WorkspaceSnapshot};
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
use crate::snapshot::SnapshotArchive;
use crate::switch::SwitchAttachment;
use crate::tls_inspect::{MitmCa, VmiTlsContext};
use crate::vmi::{ProcInfo, TaskStructOffsets, VmiTracker};
use crate::vsock::VsockHost;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Write;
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
const EINVAL: i32 = 28;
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

// Block driver ops
const OP_READ: u32 = 0;
const OP_WRITE: u32 = 1;
const OP_FLUSH: u32 = 2;
const OP_DISCARD: u32 = 3;
const OP_WRITE_ZEROES: u32 = 4;
const REQ_SEGS: usize = 32;

// Host IRQ bits (matching unkernel core.mjs)
const IRQ_CONSOLE_BIT: u32 = 1 << 1;
const IRQ_NET_BIT: u32 = 1 << 2;
const IRQ_VSOCK_BIT: u32 = 1 << 6;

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
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            memory_mib: 128,
            distro: Some("alpine".to_string()),
            distro_file: None,
            image: None,
            bundle_file: None,
            cache_dir: None,
            unkernel_version: DEFAULT_UNKERNEL_VERSION.to_string(),
            offline: false,
            rebuild_cache: false,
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

#[derive(Serialize, serde::Deserialize)]
struct PortableVmSnapshot {
    memory_mib: u32,
    distro: Option<String>,
    distro_file: Option<PathBuf>,
    bundle_file: Option<PathBuf>,
    unkernel_version: String,
    mounts: Vec<MountSpec>,
    data_disk: Option<PathBuf>,
    data_disk_ro: bool,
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
    sandbox: bool,
    require_sandbox: bool,
    vm_timeout: Option<Duration>,
    net: NetConfig,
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

    pub(crate) fn boot_with_runtime_policy(&self, local: &VmConfig) -> Result<Vm> {
        Vm::boot(self.runtime_branch_config(local)?)
    }

    fn runtime_branch_config(&self, local: &VmConfig) -> Result<VmConfig> {
        let mut cfg = local.clone();
        cfg.memory_mib = cfg.memory_mib.min(self.base_config.memory_mib);
        cfg.offline |= self.base_config.offline;
        cfg.sandbox |= self.base_config.sandbox;
        cfg.require_sandbox |= self.base_config.require_sandbox;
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
            cfg.data_disk_ro = false;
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
            } else {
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
    /// The archive records runtime policy. Open logs, callbacks, and host port forwards
    /// are supplied by the process that boots the branch.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write;

        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let portable = PortableVmSnapshot {
            memory_mib: self.base_config.memory_mib,
            distro: self.base_config.distro.clone(),
            distro_file: self.base_config.distro_file.clone(),
            bundle_file: self.base_config.bundle_file.clone(),
            unkernel_version: self.base_config.unkernel_version.clone(),
            mounts: self.base_config.mounts.clone(),
            data_disk: self.base_config.data_disk.clone(),
            data_disk_ro: self.base_config.data_disk_ro,
            data_disk_snapshot: self.base_config.data_disk_snapshot,
            disk: self.disk.clone(),
            workspaces: self.workspaces.clone(),
            policy: PortableVmPolicy {
                offline: self.base_config.offline,
                sandbox: self.base_config.sandbox,
                require_sandbox: self.base_config.require_sandbox,
                vm_timeout: self.base_config.vm_timeout,
                net: self.base_config.net.clone(),
                monitor: self.base_config.monitor.clone(),
            },
        };
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let mut out = tempfile::NamedTempFile::new_in(parent)?;
        out.write_all(SNAPSHOT_MAGIC)?;
        let mut enc = GzEncoder::new(out, Compression::fast());
        serde_json::to_writer(SnapshotArchive::new(&mut enc), &portable)?;
        enc.finish()?.persist(path)?;
        Ok(())
    }

    /// Load a portable `.uksnap` file previously created by [`VmSnapshot::save`].
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        use flate2::read::GzDecoder;
        use std::io::Read;

        let mut file = std::fs::File::open(path)?;
        let mut header = [0; SNAPSHOT_MAGIC.len()];
        if file.read_exact(&mut header).is_err() || &header != SNAPSHOT_MAGIC {
            bail!("invalid snapshot file (missing UKSP1 magic header)");
        }
        let mut dec = GzDecoder::new(std::io::BufReader::new(file).take(1 << 20));
        if dec.header().is_none() {
            bail!("invalid or oversized gzip snapshot header");
        }
        dec.get_mut().set_limit(u64::MAX);
        let json = std::io::BufReader::new(SnapshotArchive::new(dec));
        let portable: PortableVmSnapshot = serde_json::from_reader(json)?;
        let base_config = VmConfig {
            memory_mib: portable.memory_mib,
            distro: portable.distro,
            distro_file: portable.distro_file,
            bundle_file: portable.bundle_file,
            unkernel_version: portable.unkernel_version,
            mounts: portable.mounts,
            data_disk: portable.data_disk,
            data_disk_ro: portable.data_disk_ro,
            data_disk_snapshot: portable.data_disk_snapshot,
            offline: portable.policy.offline,
            sandbox: portable.policy.sandbox,
            require_sandbox: portable.policy.require_sandbox,
            vm_timeout: portable.policy.vm_timeout,
            net: portable.policy.net,
            monitor: portable.policy.monitor,
            ..VmConfig::default()
        };
        Ok(Self {
            base_config,
            disk: portable.disk,
            workspaces: portable.workspaces,
        })
    }
}

/// Boot and load timing telemetry.
#[derive(Debug, Clone, Serialize)]
pub struct BootTimings {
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

#[derive(Clone, Debug, Default)]
struct CpuGlobals {
    values: Vec<GlobalVal>,
}

#[derive(Clone)]
struct GlobalHandles {
    globals: Vec<Global>,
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
        Ok(Self { globals })
    }

    fn save(&self, caller: &mut Caller<'_, TaskStore>) -> CpuGlobals {
        let values = self
            .globals
            .iter()
            .filter_map(|g| GlobalVal::from_wasm(g.get(&mut *caller)))
            .collect();
        CpuGlobals { values }
    }

    fn restore_caller(&self, caller: &mut Caller<'_, TaskStore>, g: CpuGlobals) {
        for (handle, val) in self.globals.iter().zip(g.values) {
            let _ = handle.set(&mut *caller, val.to_wasm());
        }
    }

    fn restore_store(&self, store: &mut Store<TaskStore>, g: CpuGlobals) {
        for (handle, val) in self.globals.iter().zip(g.values) {
            let _ = handle.set(&mut *store, val.to_wasm());
        }
    }
}

struct ResumeMsg {
    prev_task: i64,
    globals: CpuGlobals,
}

struct OpenFile {
    data: Arc<Vec<u8>>,
    pos: usize,
}

struct VmState {
    engine: Engine,
    module: Module,
    instance_pre: OnceLock<InstancePre<TaskStore>>,
    memory: SharedMemory,
    memory_bytes: usize,
    boot_instant: Instant,
    args: Vec<Vec<u8>>,
    initrd: Arc<Vec<u8>>,
    disks: Vec<BlockDevice>,
    forward_console: bool,
    time_warp: bool,
    virtual_offset_ns: AtomicU64,
    vm_deadline: Option<Instant>,

    // Exported linear-memory address of `wasm_host_irqs` (0 until boot instance attaches)
    irq_addr: AtomicUsize,

    // Cooperative task scheduler (1 active kthread at a time)
    resumers: Mutex<HashMap<i64, mpsc::SyncSender<ResumeMsg>>>,
    switches: AtomicI32,

    // Console stdin + IRQ wakeup condvar
    wake_mu: Mutex<VecDeque<u8>>,
    wake_cv: Condvar,

    // Open virtual initrd files (fd >= 4)
    open_files: Mutex<HashMap<u32, OpenFile>>,

    // Subsystems
    jit: SharedJitState,
    vsock: Mutex<Option<Arc<VsockHost>>>,
    net: Mutex<Option<Arc<dyn NetDevice>>>,
    pause: Arc<PauseController>,
    monitor: Arc<Monitor>,
    vmi: Arc<VmiTracker>,
    last_monotonic_ns: AtomicU64,

    // Shutdown coordination
    active_kthreads: AtomicUsize,
    exited: AtomicBool,
    timed_out: AtomicBool,
    exit_code: AtomicI32,
}

struct TaskStore {
    vm: Arc<VmState>,
    globals: Option<GlobalHandles>,
    init_flag_val: i64,
    jit: TaskJitState,
    limits: StoreLimits,
}

impl VmState {
    fn mem_read(&self, addr: usize, dst: &mut [u8]) {
        let data = self.memory.data();
        if addr.saturating_add(dst.len()) > data.len() {
            return;
        }
        for (i, b) in dst.iter_mut().enumerate() {
            unsafe {
                *b = AtomicU8::from_ptr(data[addr + i].get()).load(Ordering::Relaxed);
            }
        }
    }

    fn mem_write(&self, addr: usize, src: &[u8]) {
        let data = self.memory.data();
        if addr.saturating_add(src.len()) > data.len() {
            return;
        }
        for (i, &b) in src.iter().enumerate() {
            unsafe {
                AtomicU8::from_ptr(data[addr + i].get()).store(b, Ordering::Relaxed);
            }
        }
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
        let raw = (self.boot_instant.elapsed().as_nanos() as u64)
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

    fn set_irq_bits(&self, bits: u32) {
        let addr = self.irq_addr.load(Ordering::Acquire);
        if addr == 0 {
            return;
        }
        let data = self.memory.data();
        if addr + 4 <= data.len() && (addr & 3) == 0 {
            unsafe {
                let ptr = data[addr].get() as *mut u32;
                AtomicU32::from_ptr(ptr).fetch_or(bits, Ordering::SeqCst);
            }
        }
        // Hold wake_mu briefly so poll_oneoff never misses a wakeup
        let _g = self.wake_mu.lock().unwrap();
        self.wake_cv.notify_all();
    }

    fn irq_callback(self: &Arc<Self>, bits: u32) -> Arc<dyn Fn() + Send + Sync> {
        let state = Arc::downgrade(self);
        Arc::new(move || {
            if let Some(state) = state.upgrade() {
                state.set_irq_bits(bits);
            }
        })
    }

    fn pending_irqs(&self) -> u32 {
        let addr = self.irq_addr.load(Ordering::Acquire);
        if addr == 0 {
            return 0;
        }
        let data = self.memory.data();
        if addr + 4 <= data.len() && (addr & 3) == 0 {
            unsafe {
                let ptr = data[addr].get() as *mut u32;
                return AtomicU32::from_ptr(ptr).load(Ordering::SeqCst);
            }
        }
        0
    }

    #[allow(dead_code)]
    fn push_console_stdin(&self, bytes: &[u8]) {
        {
            let mut q = self.wake_mu.lock().unwrap();
            q.extend(bytes);
        }
        self.set_irq_bits(IRQ_CONSOLE_BIT);
    }

    fn trigger_exit(&self, code: i32) {
        if !self.exited.swap(true, Ordering::SeqCst) {
            self.exit_code.store(code, Ordering::SeqCst);
            self.monitor.shutdown();
            if let Some(vsock) = self.vsock.lock().unwrap().as_ref() {
                vsock.shutdown();
            }
            if let Some(net) = self.net.lock().unwrap().as_ref() {
                net.shutdown();
            }
            self.resumers.lock().unwrap().clear();
            let _g = self.wake_mu.lock().unwrap();
            self.wake_cv.notify_all();
            self.engine.increment_epoch();
        }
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
            vm.vmi.on_switch(prev, next, prev_dead, &vm.monitor);

            let handles = caller
                .data()
                .globals
                .as_ref()
                .expect("globals attached")
                .clone();
            let saved_globals = handles.save(&mut caller);

            let my_rx = if prev_dead == 0 {
                let (tx, rx) = mpsc::sync_channel::<ResumeMsg>(1);
                vm.resumers.lock().unwrap().insert(prev, tx);
                Some(rx)
            } else {
                vm.resumers.lock().unwrap().remove(&prev);
                None
            };

            if is_new != 0 {
                vm.resumers.lock().unwrap().remove(&next);
                let vm_clone = vm.clone();
                vm_clone.active_kthreads.fetch_add(1, Ordering::SeqCst);
                let spawned = std::thread::Builder::new()
                    .name(format!("kthread-{next:x}"))
                    .stack_size(2 * 1024 * 1024)
                    .spawn(move || {
                        struct KthreadGuard(Arc<VmState>);
                        impl Drop for KthreadGuard {
                            fn drop(&mut self) {
                                self.0.active_kthreads.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        let _guard = KthreadGuard(vm_clone.clone());
                        if let Err(e) = run_forked_task(vm_clone.clone(), prev, next, saved_globals)
                        {
                            let msg = format!("{e:#}");
                            if !msg.contains("task_dead")
                                && !msg.contains("vm_exited")
                                && !msg.contains("vm_timeout")
                                && !vm_clone.exited.load(Ordering::SeqCst)
                            {
                                eprintln!("[unkernel-rs] kthread {next:#x} trap: {e:#}");
                                vm_clone.trigger_exit(254);
                            }
                        }
                    });
                if let Err(e) = spawned {
                    vm.active_kthreads.fetch_sub(1, Ordering::SeqCst);
                    return Err(format_err!("spawn kthread: {e}"));
                }
            } else {
                let tx = vm.resumers.lock().unwrap().remove(&next);
                match tx {
                    Some(tx) => {
                        let _ = tx.send(ResumeMsg {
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

            let rx = my_rx.unwrap();
            match rx.recv() {
                Ok(msg) => {
                    if vm.exited.load(Ordering::SeqCst) || !vm.pause.wait_if_paused() {
                        return Err(format_err!("vm_exited"));
                    }
                    handles.restore_caller(&mut caller, msg.globals);
                    // Fast lock-free JIT epoch sync on resume
                    let mut task_jit = std::mem::take(&mut caller.data_mut().jit);
                    let sync_res =
                        vm.jit
                            .sync_task(&mut caller, &vm.engine, &vm.memory, &mut task_jit);
                    caller.data_mut().jit = task_jit;
                    sync_res?;
                    Ok(msg.prev_task)
                }
                Err(_) => Err(format_err!("task_dead")),
            }
        },
    )?;

    linker.func_wrap(
        "unkernel",
        "wasm_stack_drop",
        |caller: Caller<'_, TaskStore>, task: i64| {
            let vm = &caller.data().vm;
            vm.resumers.lock().unwrap().remove(&task);
            vm.vmi.on_stack_drop(task, &vm.monitor);
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_init_flag",
        |caller: Caller<'_, TaskStore>| -> i64 { caller.data().init_flag_val },
    )?;
    linker.func_wrap("unkernel", "wasm_cpu_count", || -> i32 { 1 })?;
    linker.func_wrap("unkernel", "wasm_cpu_start", |_: i32, _: i64| -> i32 {
        -ENODEV
    })?;
    linker.func_wrap(
        "unkernel",
        "wasm_snapshot_point",
        |_: i32, _: i64, _: i64, _: i64| -> i32 { 0 },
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
            let p = info_ptr as usize;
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
            let p = req_ptr as usize;
            let dev = vm.mem_read_u32(p) as usize;
            let op = vm.mem_read_u32(p + 4);
            let bytes = vm.mem_read_u64(p + 16);
            let nseg = vm.mem_read_u32(p + 24) as usize;
            let Some(disk) = vm.disks.get(dev) else {
                return -ENODEV;
            };
            // A flush has no data range and the guest can leave its sector unset.
            let off = if op == OP_FLUSH {
                0
            } else {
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
                OP_READ => {
                    let mut cur_off = off;
                    let mut scratch = Vec::new();
                    for i in 0..nseg {
                        let a = vm.mem_read_u64(p + REQ_SEGS + 16 * i) as usize;
                        let l = vm.mem_read_u64(p + REQ_SEGS + 16 * i + 8) as usize;
                        scratch.resize(l, 0);
                        if disk.read_at(cur_off, &mut scratch).is_err() {
                            return -EIO;
                        }
                        vm.mem_write(a, &scratch);
                        cur_off += l as u64;
                    }
                    0
                }
                OP_WRITE => {
                    if disk.read_only {
                        return -EROFS_LINUX;
                    }
                    let mut cur_off = off;
                    let mut scratch = Vec::new();
                    for i in 0..nseg {
                        let a = vm.mem_read_u64(p + REQ_SEGS + 16 * i) as usize;
                        let l = vm.mem_read_u64(p + REQ_SEGS + 16 * i + 8) as usize;
                        scratch.resize(l, 0);
                        vm.mem_read(a, &mut scratch);
                        if disk.write_at(cur_off, &scratch).is_err() {
                            return -EIO;
                        }
                        cur_off += l as u64;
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
                    if disk.discard(off, bytes).is_err() {
                        -EIO
                    } else {
                        0
                    }
                }
                OP_WRITE_ZEROES => {
                    if disk.read_only {
                        return -EROFS_LINUX;
                    }
                    if disk.write_zeroes(off, bytes).is_err() {
                        -EIO
                    } else {
                        0
                    }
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
            let n = len as u32 as usize;
            let mut pkt = vec![0u8; 44 + n];
            vm.mem_read(hdr_ptr as usize, &mut pkt[0..44]);
            if n > 0 {
                vm.mem_read(data_ptr as usize, &mut pkt[44..]);
            }
            let dst_port = u32::from_le_bytes(pkt[20..24].try_into().unwrap());
            if dst_port == P9_VSOCK_PORT {
                vm.vmi.record_p9_tx(&vm.monitor);
            }
            vsock.driver_send(&pkt)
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
            let pkt = {
                let guard = vm.vsock.lock().unwrap();
                guard.as_ref().and_then(|v| v.driver_recv())
            };
            let Some(pkt) = pkt else {
                return 0;
            };
            if buf_ptr != 0 {
                let n = pkt.len().min(max as u32 as usize);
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
            caller.data().vm.jit.caps(has_table, false)
        },
    )?;
    linker.func_wrap(
        "unkernel",
        "kw_host_jit_compile",
        |mut caller: Caller<'_, TaskStore>, ptr: i64, len: i64, slot: i32, flags: i32| -> i32 {
            let vm = caller.data().vm.clone();
            let p = ptr as usize;
            let n = len as usize;
            if n == 0 || p.saturating_add(n) > vm.memory_bytes {
                return -1;
            }
            let mut wasm_bytes = vec![0u8; n];
            vm.mem_read(p, &mut wasm_bytes);
            let mut task_jit = std::mem::take(&mut caller.data_mut().jit);
            let rc = vm.jit.compile(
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
            vm.jit.free(&mut caller, &mut task_jit, slot as u32);
            caller.data_mut().jit = task_jit;
        },
    )?;

    // 6. Disabled air-gapped headless stubs (fb, virtio, shm, net, input, sound)
    linker.func_wrap("unkernel", "wasm_driver_fb_init", || -> i64 {
        -ENODEV as i64
    })?;
    linker.func_wrap("unkernel", "wasm_driver_fb_mode", || -> i32 { 0 })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_fb_attach",
        |_: i64, _: i32, _: i32, _: i32, _: i32| -> i32 { -ENODEV },
    )?;

    linker.func_wrap("unkernel", "wasm_driver_virtio_init", |_: i32| -> i32 { 0 })?;
    linker.func_wrap("unkernel", "wasm_driver_virtio_features", |_: i32| -> i64 {
        0
    })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_set_features",
        |_: i32, _: i64| -> i32 { 0 },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_config",
        |_: i32, _: i32, _: i64, _: i32, _: i32| {},
    )?;
    linker.func_wrap("unkernel", "wasm_driver_virtio_status", |_: i32, _: i32| {})?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_queue_max",
        |_: i32, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_queue_set",
        |_: i32, _: i32, _: i32, _: i64, _: i64, _: i64| -> i32 { -ENODEV },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_virtio_notify", |_: i32, _: i32| {})?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_virtio_interrupt",
        |_: i32| -> i32 { 0 },
    )?;

    linker.func_wrap("unkernel", "wasm_driver_shm_init", |_: i32| -> i32 {
        -ENODEV
    })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_shm_request",
        |_: i64, _: i32| -> i32 { 0 },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_shm_reply", |_: i32, _: i32| {})?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_shm_attach",
        |_: i32, _: i32, _: i32, _: i64, _: i64, _: i32| {},
    )?;
    linker.func_wrap("unkernel", "wasm_driver_shm_detach", |_: i32| {})?;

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
            let frame = { vm.net.lock().unwrap().as_ref().and_then(|n| n.recv_frame()) };
            let Some(frame) = frame else {
                return 0;
            };
            if buf_ptr != 0 {
                let n = frame.len().min(max.max(0) as usize);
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
            let n = len.max(0) as usize;
            let mut frame = vec![0u8; n];
            vm.mem_read(buf_ptr as usize, &mut frame);
            vm.vmi.record_net_tx(&vm.monitor);
            net.send_frame(&frame);
            len
        },
    )?;

    linker.func_wrap("unkernel", "wasm_driver_input_init", || -> i64 {
        -ENODEV as i64
    })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_input_read",
        |_: i64, _: i64| -> i64 { 0 },
    )?;
    linker.func_wrap("unkernel", "wasm_driver_input_state", |_: i32| {})?;

    linker.func_wrap("unkernel", "wasm_driver_sound_init", || -> i64 {
        -ENODEV as i64
    })?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_event",
        |_: i32, _: i32, _: i32, _: i32| {},
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_write",
        |_: i64, _: i64| -> i64 { 0 },
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_capture_event",
        |_: i32, _: i32, _: i32, _: i32| {},
    )?;
    linker.func_wrap(
        "unkernel",
        "wasm_driver_sound_read",
        |_: i64, _: i64| -> i64 { 0 },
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
        |caller: Caller<'_, TaskStore>, argc_ptr: i32, size_ptr: i32| -> i32 {
            let vm = &caller.data().vm;
            let total: usize = vm.args.iter().map(|a| a.len()).sum();
            vm.mem_write_u32(argc_ptr as usize, vm.args.len() as u32);
            vm.mem_write_u32(size_ptr as usize, total as u32);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "args_get",
        |caller: Caller<'_, TaskStore>, argv_ptr: i32, mut buf_ptr: i32| -> i32 {
            let vm = &caller.data().vm;
            for (i, a) in vm.args.iter().enumerate() {
                vm.mem_write_u32(argv_ptr as usize + 4 * i, buf_ptr as u32);
                vm.mem_write(buf_ptr as usize, a);
                buf_ptr += a.len() as i32;
            }
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "clock_time_get",
        |caller: Caller<'_, TaskStore>, id: i32, _prec: i64, time_ptr: i32| -> i32 {
            let vm = &caller.data().vm;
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
        |caller: Caller<'_, TaskStore>, buf: i32, len: i32| -> i32 {
            let vm = &caller.data().vm;
            let mut tmp = vec![0u8; len as usize];
            fill_random(&mut tmp);
            vm.mem_write(buf as usize, &tmp);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_write",
        |caller: Caller<'_, TaskStore>, fd: i32, iovs: i32, n: i32, nwritten: i32| -> i32 {
            if fd != 1 && fd != 2 {
                return EBADF;
            }
            let vm = &caller.data().vm;
            let mut total = 0u32;
            let mut chunk = Vec::new();
            for i in 0..(n as usize) {
                let ptr = vm.mem_read_u32(iovs as usize + 8 * i) as usize;
                let len = vm.mem_read_u32(iovs as usize + 8 * i + 4) as usize;
                if len == 0 {
                    continue;
                }
                if vm.forward_console {
                    chunk.resize(len, 0);
                    vm.mem_read(ptr, &mut chunk);
                    let mut err = std::io::stderr().lock();
                    let _ = err.write_all(&chunk);
                    let _ = err.flush();
                }
                total += len as u32;
            }
            vm.mem_write_u32(nwritten as usize, total);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_read",
        |caller: Caller<'_, TaskStore>, fd: i32, iovs: i32, n: i32, nread: i32| -> i32 {
            let vm = &caller.data().vm;
            let mut total = 0u32;
            if fd == 0 {
                let mut q = vm.wake_mu.lock().unwrap();
                for i in 0..(n as usize) {
                    let ptr = vm.mem_read_u32(iovs as usize + 8 * i) as usize;
                    let len = vm.mem_read_u32(iovs as usize + 8 * i + 4) as usize;
                    let take = len.min(q.len());
                    if take == 0 {
                        break;
                    }
                    let bytes: Vec<u8> = q.drain(..take).collect();
                    vm.mem_write(ptr, &bytes);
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
                for i in 0..(n as usize) {
                    let ptr = vm.mem_read_u32(iovs as usize + 8 * i) as usize;
                    let len = vm.mem_read_u32(iovs as usize + 8 * i + 4) as usize;
                    let avail = f.data.len().saturating_sub(f.pos);
                    let take = len.min(avail);
                    if take > 0 {
                        vm.mem_write(ptr, &f.data[f.pos..f.pos + take]);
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
        |caller: Caller<'_, TaskStore>, fd: i32, buf: i32| -> i32 {
            let vm = &caller.data().vm;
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
        |caller: Caller<'_, TaskStore>, fd: i32, buf: i32| -> i32 {
            if fd != 3 {
                return EBADF;
            }
            let vm = &caller.data().vm;
            vm.mem_write_u32(buf as usize, 0);
            vm.mem_write_u32(buf as usize + 4, 1);
            ESUCCESS
        },
    )?;
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "path_open",
        |caller: Caller<'_, TaskStore>,
         dirfd: i32,
         _dirflags: i32,
         path_ptr: i32,
         path_len: i32,
         oflags: i32,
         _rb: i64,
         _ri: i64,
         _fdflags: i32,
         opened_ptr: i32|
         -> i32 {
            if dirfd != 3 {
                return EBADF;
            }
            if (oflags & 9) != 0 {
                return EROFS;
            }
            let vm = &caller.data().vm;
            let mut name_bytes = vec![0u8; path_len as usize];
            vm.mem_read(path_ptr as usize, &mut name_bytes);
            let name = String::from_utf8_lossy(&name_bytes);
            let clean = name.trim_start_matches(['/', '.']);
            if clean != "initrd" || vm.initrd.is_empty() {
                return ENOENT;
            }
            if (oflags & 2) != 0 {
                return ENOTDIR;
            }
            let mut files = vm.open_files.lock().unwrap();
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
         inp: i32,
         out: i32,
         nsubs: i32,
         nevents: i32|
         -> Result<i32> {
            let vm = &caller.data().vm;
            if vm.exited.load(Ordering::SeqCst) || !vm.pause.wait_if_paused() {
                return Err(format_err!("vm_exited"));
            }
            if nsubs <= 0 {
                return Ok(EINVAL);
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

            let mut guard = vm.wake_mu.lock().unwrap();
            let mut events = collect_ready(guard.len());
            // Return immediately if any host IRQ (e.g. vsock) is already pending!
            if events.is_empty() && vm.pending_irqs() == 0 && !vm.exited.load(Ordering::SeqCst) {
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
                let wait = if min_wait_ns == u64::MAX {
                    Duration::from_millis(50)
                } else if vm.time_warp && min_wait_ns >= 20_000_000 {
                    // Brief 2ms yield lets host vsock/net IRQs wake immediately with ~0% idle CPU
                    Duration::from_millis(2)
                } else {
                    Duration::from_nanos(min_wait_ns.min(50_000_000))
                };
                let (g, wait_res) = vm.wake_cv.wait_timeout(guard, wait).unwrap();
                guard = g;
                if vm.time_warp
                    && wait_res.timed_out()
                    && min_wait_ns != u64::MAX
                    && min_wait_ns >= 20_000_000
                    && vm.pending_irqs() == 0
                    && guard.is_empty()
                    && !vm.exited.load(Ordering::SeqCst)
                {
                    // Advance virtual clock up to 10s per idle tick (~5,000x sleep speedup)
                    let advance = min_wait_ns.min(10_000_000_000);
                    vm.virtual_offset_ns.fetch_add(advance, Ordering::Relaxed);
                }
                events = collect_ready(guard.len());
            }
            drop(guard);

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

fn instantiate_for_task(vm: &Arc<VmState>) -> Result<(Store<TaskStore>, Instance, GlobalHandles)> {
    let limits = StoreLimitsBuilder::new()
        .memory_size(vm.memory_bytes + (64 << 20))
        .tables(64)
        .instances(32_768)
        .build();

    let mut store = Store::new(
        &vm.engine,
        TaskStore {
            vm: vm.clone(),
            globals: None,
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
    vm.jit
        .sync_task(&mut store, &vm.engine, &vm.memory, &mut task_jit)?;
    store.data_mut().jit = task_jit;

    Ok((store, instance, handles))
}

fn run_forked_task(vm: Arc<VmState>, prev: i64, next: i64, globals: CpuGlobals) -> Result<()> {
    let (mut store, instance, handles) = instantiate_for_task(&vm)?;
    handles.restore_store(&mut store, globals);
    let ret_from_fork = instance.get_typed_func::<(i64, i64), ()>(&mut store, "ret_from_fork")?;
    ret_from_fork.call(&mut store, (prev, next))?;
    Ok(())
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

/// A live `unkernel` Linux VM running inside `wasmtime`.
pub struct Vm {
    state: Arc<VmState>,
    vsock: Arc<VsockHost>,
    p9: Arc<P9Server>,
    monitor: Arc<Monitor>,
    vmi: Arc<VmiTracker>,
    mitm_ca_pem: Option<String>,
    oci_config: Option<crate::oci::OciImageConfig>,
    boot_config: VmConfig,
    has_data_disk: bool,
    sandbox_status: SandboxStatus,
    timings: BootTimings,
    boot_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Vm {
    /// Boot an air-gapped Linux VM with the given [`VmConfig`], waiting until `kwtty` is ready
    /// and mounting any configured host directories over 9P2000.L.
    pub fn boot(mut cfg: VmConfig) -> Result<Self> {
        let t_total = Instant::now();
        if cfg.memory_mib < 48 || cfg.memory_mib > 2048 {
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
        if let Some(image_ref) = &cfg.image {
            let oci = crate::oci::fetch_oci_rootfs(image_ref, "arm64", &cache_root, cfg.offline)?;
            oci_config = Some(oci.config);
            if !cfg.mounts.iter().any(|m| m.guest_path == "/mnt/oci") {
                cfg.mounts.push(MountSpec {
                    host_path: oci.rootfs_dir,
                    guest_path: "/mnt/oci".to_string(),
                    read_only: false,
                    copy_on_write: true,
                });
            }
        }
        // Re-run artifact resolution on every boot; a path-only cache would skip
        // pin verification and could reuse an online resolution in offline mode.
        let artifacts = prepare_artifacts(
            &engine,
            cfg.bundle_file.as_deref(),
            cfg.distro.as_deref(),
            cfg.distro_file.as_deref(),
            &cache_root,
            &cfg.unkernel_version,
            cfg.offline,
            true,
            cfg.rebuild_cache,
        )?;
        let module_load_ms = artifacts.load_ms;

        let mut disks = Vec::new();
        if let Some(dp) = &artifacts.distro_path {
            disks.push(BlockDevice::open_readonly(dp)?);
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
        let memory = SharedMemory::new(&engine, MemoryType::shared(pages, pages))?;

        let pause = PauseController::new(engine.clone());
        let monitor = Monitor::new(cfg.monitor, pause.clone());
        let vmi = VmiTracker::new(memory.clone(), memory_bytes);
        monitor.attach_vmi(vmi.clone());

        let vm_deadline = cfg.vm_timeout.map(|d| Instant::now() + d);
        let state = Arc::new(VmState {
            engine: engine.clone(),
            module: artifacts.module,
            instance_pre: OnceLock::new(),
            memory,
            memory_bytes,
            boot_instant: Instant::now(),
            args: vec![
                b"vmlinux\0".to_vec(),
                format!("{}\0", artifacts.cmdline).into_bytes(),
            ],
            initrd: Arc::new(artifacts.initrd),
            disks,
            forward_console: cfg.forward_console,
            time_warp: cfg.time_warp,
            virtual_offset_ns: AtomicU64::new(0),
            vm_deadline,
            irq_addr: AtomicUsize::new(0),
            resumers: Mutex::new(HashMap::new()),
            switches: AtomicI32::new(0),
            wake_mu: Mutex::new(VecDeque::new()),
            wake_cv: Condvar::new(),
            open_files: Mutex::new(HashMap::new()),
            jit: SharedJitState::new(cfg.jit),
            vsock: Mutex::new(None),
            net: Mutex::new(None),
            pause,
            monitor: monitor.clone(),
            vmi: vmi.clone(),
            last_monotonic_ns: AtomicU64::new(0),
            active_kthreads: AtomicUsize::new(0),
            exited: AtomicBool::new(false),
            timed_out: AtomicBool::new(false),
            exit_code: AtomicI32::new(0),
        });

        let vsock = VsockHost::new(state.irq_callback(IRQ_VSOCK_BIT));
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

        // Background epoch ticker enforces hard VM timeout even during tight infinite loops
        if cfg.vm_timeout.is_some() {
            let st_tick = state.clone();
            std::thread::Builder::new()
                .name("unkernel-epoch-ticker".into())
                .spawn(move || {
                    while !st_tick.exited.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(50));
                        st_tick.engine.increment_epoch();
                        if let Some(dl) = st_tick.vm_deadline
                            && Instant::now() >= dl
                        {
                            st_tick.timed_out.store(true, Ordering::SeqCst);
                            st_tick.trigger_exit(124);
                            break;
                        }
                    }
                })
                .ok();
        }

        let t_boot = Instant::now();
        let st_boot = state.clone();
        let boot_thread = std::thread::Builder::new()
            .name("unkernel-boot".into())
            .stack_size(4 * 1024 * 1024)
            .spawn(move || match instantiate_for_task(&st_boot) {
                Ok((mut store, instance, _)) => {
                    match instance.get_typed_func::<(), ()>(&mut store, "_start") {
                        Ok(start_fn) => {
                            if let Err(e) = start_fn.call(&mut store, ()) {
                                let msg = format!("{e:#}");
                                if !msg.contains("vm_exited")
                                    && !msg.contains("task_dead")
                                    && !msg.contains("vm_timeout")
                                    && !st_boot.exited.load(Ordering::SeqCst)
                                {
                                    eprintln!("[unkernel-rs] boot thread trap: {e:#}");
                                    st_boot.trigger_exit(254);
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!("[unkernel-rs] missing _start: {e:#}");
                            st_boot.trigger_exit(254);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[unkernel-rs] boot instantiate failed: {e:#}");
                    st_boot.trigger_exit(254);
                }
            })
            .context("spawn boot thread")
            .inspect_err(|_| state.trigger_exit(254))?;

        // Wait for guest kwtty readiness by running `true`
        let mut ready_probe = ExecOptions::new("true", Vec::<String>::new());
        ready_probe.timeout_ms = Some(
            cfg.vm_timeout
                .map(|d| d.as_millis() as u64)
                .unwrap_or(30_000),
        );
        let probe_res = exec_subprocess(&vsock, &ready_probe);
        if let Err(e) = probe_res {
            state.trigger_exit(1);
            return Err(e.context("guest failed to reach kwtty readiness"));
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
                state.trigger_exit(1);
                return Err(e.context("install ephemeral MITM Root CA in guest"));
            }
        }

        // Mount configured host directories via 9P2000.L over vsock (including :cow overlays)
        for m in &cfg.mounts {
            let want = m.guest_path.trim_end_matches('/');
            let snap = cfg
                .workspace_snapshots
                .iter()
                .find(|s| s.guest_path.trim_end_matches('/') == want);
            if let Err(e) = p9.mount_in_guest_ext(
                &vsock,
                &m.host_path,
                &m.guest_path,
                m.read_only,
                m.copy_on_write || snap.is_some(),
                snap,
                15_000,
            ) {
                state.trigger_exit(1);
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
            boot_config,
            has_data_disk,
            sandbox_status,
            timings,
            boot_thread: Mutex::new(Some(boot_thread)),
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

    /// Return the currently scheduled guest Linux process via host-side VMI (if calibrated).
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
        self.state.jit.stats()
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
            while !self.state.exited.load(Ordering::SeqCst) && Instant::now() < wait_until {
                std::thread::sleep(Duration::from_millis(10));
            }
            self.state.trigger_exit(0);
        }
        if let Some(h) = self.boot_thread.lock().unwrap().take() {
            let _ = h.join();
        }
        let drain_until = Instant::now() + Duration::from_millis(1500);
        while self.state.active_kthreads.load(Ordering::SeqCst) > 0 && Instant::now() < drain_until
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        // Release subsystem handles eagerly so SharedMemory and overlays drop immediately
        if let Some(vsock) = self.state.vsock.lock().unwrap().take() {
            vsock.shutdown();
        }
        if let Some(net) = self.state.net.lock().unwrap().take() {
            net.shutdown();
        }
        self.state.open_files.lock().unwrap().clear();
        self.state.resumers.lock().unwrap().clear();
        for d in &self.state.disks {
            let _ = d.flush();
        }
    }
}

impl Drop for Vm {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct VmPoolQueue {
    ready: VecDeque<Vm>,
    inflight: usize,
    closed: bool,
}

struct VmPoolInner {
    snapshot: VmSnapshot,
    net: Option<NetConfig>,
    monitor: Option<MonitorConfig>,
    target_size: usize,
    queue: Mutex<VmPoolQueue>,
    cv: Condvar,
}

/// Pool of pre-warmed branch [`Vm`]s created from a [`VmSnapshot`].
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
        if size == 0 {
            bail!("VmPool size must be at least 1");
        }

        // Pre-warm the initial `size` branches in parallel so the first `acquire()` is instant.
        let mut handles = Vec::with_capacity(size);
        for i in 0..size {
            let snap = snapshot.clone();
            let n = net.clone();
            let m = monitor.clone();
            handles.push(
                std::thread::Builder::new()
                    .name(format!("unkernel-pool-init-{i}"))
                    .spawn(move || Vm::branch_from_snapshot(&snap, n, m))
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
                vm.shutdown();
            }
            return Err(err);
        }

        let inner = Arc::new(VmPoolInner {
            snapshot,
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

                    let booted =
                        Vm::branch_from_snapshot(&bg.snapshot, bg.net.clone(), bg.monitor.clone());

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
                        vm.shutdown();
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
        Vm::branch_from_snapshot(
            &self.inner.snapshot,
            self.inner.net.clone(),
            self.inner.monitor.clone(),
        )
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
            vm.shutdown();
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
    fn state_is_released_after_vm_shutdown() -> Result<()> {
        let cached = default_cache_dir().join(format!("v{DEFAULT_UNKERNEL_VERSION}"));
        if !cached.join("unkernel.wasm").is_file() || !cached.join("alpine.erofs").is_file() {
            return Ok(());
        }
        let vm = Vm::boot(VmConfig {
            offline: true,
            ..VmConfig::default()
        })?;
        let state = Arc::downgrade(&vm.state);
        vm.shutdown();
        drop(vm);
        assert!(
            state.upgrade().is_none(),
            "VM state retained after shutdown"
        );
        Ok(())
    }

    #[test]
    fn snapshot_keeps_runtime_policy_across_save_and_load() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("checkpoint.uksnap");
        let snapshot = VmSnapshot {
            base_config: VmConfig {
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
        assert!(config.offline && config.sandbox && config.require_sandbox);
        assert_eq!(config.vm_timeout, Some(Duration::from_secs(8)));
        assert_eq!(config.net.allow_hosts, ["example.org"]);
        assert!(config.monitor.audit_enabled && config.monitor.ask_fs_write);
        assert!(config.monitor.freeze_on_ask);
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
                memory_mib: tc.draw(gs::integers::<u32>().min_value(48).max_value(2048)),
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
                memory_mib: tc.draw(gs::integers::<u32>().min_value(48).max_value(2048)),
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
            let loaded = VmSnapshot::load(&archive).unwrap();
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
            assert_eq!(branch.offline, saved.offline || local.offline);
            assert_eq!(branch.sandbox, saved.sandbox || local.sandbox);
            assert_eq!(
                branch.require_sandbox,
                saved.require_sandbox || local.require_sandbox
            );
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
}
