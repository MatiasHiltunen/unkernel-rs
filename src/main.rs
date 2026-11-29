use clap::{Args, Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use unkernel_rs::cache::{DEFAULT_UNKERNEL_VERSION, default_cache_dir, prepare_artifacts};
use unkernel_rs::{
    ApprovalDecision, AuditEvent, ExecOptions, MonitorConfig, MountSpec, NetConfig, Vm, VmConfig,
    VmSnapshot, open_audit_file, peak_rss_mib, terminal_approval_callback,
};
use wasmtime::{Config, Engine, Result, bail};

#[derive(Parser, Debug)]
#[command(
    name = "unkernel-rs",
    version,
    about = "Native Rust + Wasmtime Linux sandbox powered by unkernel (zero Node, zero JSPI, zero KVM)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct CommonVmArgs {
    /// Guest Linux RAM in MiB (48..=2048)
    #[arg(long, default_value_t = 128)]
    mem: u32,

    /// Distro image name to boot (e.g. "alpine", "debian", or "none")
    #[arg(long, default_value = "alpine")]
    distro: String,

    /// Explicit path to a local .erofs/.ext4 distro image
    #[arg(long)]
    distro_file: Option<PathBuf>,

    /// Explicit path to a local unkernel.wasm bundle
    #[arg(long)]
    bundle: Option<PathBuf>,

    /// Override cache directory (defaults to ~/.cache/unkernel-rs)
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Upstream unkernel release version to fetch/verify
    #[arg(long, default_value = DEFAULT_UNKERNEL_VERSION)]
    unkernel_version: String,

    /// Never access the network; fail if artifacts are not already cached
    #[arg(long)]
    offline: bool,

    /// Force recompiling the .cwasm AOT cache
    #[arg(long)]
    rebuild_cache: bool,

    /// Disable Cranelift guest aarch64 JIT (run kwemu interpreter-only)
    #[arg(long)]
    no_jit: bool,

    /// Mount host directory inside guest via 9P2000.L: HOST_DIR:GUEST_PATH[:ro|rw|cow]
    #[arg(short = 'm', long = "mount")]
    mounts: Vec<String>,

    /// Attach a persistent ext4 data/overlay disk (/dev/wdb; auto-created sparse 4 GiB if missing)
    #[arg(long = "disk", alias = "data")]
    data_disk: Option<PathBuf>,

    /// Attach --disk read-only
    #[arg(long)]
    disk_ro: bool,

    /// Keep writes to --disk in an in-memory COW overlay (never modifies the host image)
    #[arg(long)]
    disk_snapshot: bool,

    /// Enable opt-in user-space outbound networking (DHCP + DNS + TCP NAT; LAN/loopback blocked by default)
    #[arg(long)]
    net: bool,

    /// Restrict outbound DNS & TCP to allowed domain/subdomain(s) (repeatable; implies --net)
    #[arg(long = "allow-host")]
    allow_hosts: Vec<String>,

    /// Allow outbound connections to private/LAN/loopback IPv4 ranges when --net is enabled
    #[arg(long)]
    allow_lan: bool,

    /// Method 1: Zero-touch VMI SharedMemory TLS key extraction & HTTPS plaintext auditing (implies --net)
    #[arg(long)]
    vmi_tls: bool,

    /// Append Wireshark SSLKEYLOGFILE entries extracted via --vmi-tls to a host file (pre-opened before Landlock)
    #[arg(long)]
    tls_keylog: Option<PathBuf>,

    /// Method 2: Transparent host TLS MITM proxy with an ephemeral per-VM lab Root CA (implies --net)
    #[arg(long)]
    mitm_tls: bool,

    /// Skip upstream server certificate verification in --mitm-tls mode (for self-signed local lab servers)
    #[arg(long)]
    mitm_insecure_upstream: bool,

    /// Hard VM wall-clock timeout in milliseconds (enforced via Wasmtime epoch interruption)
    #[arg(long)]
    vm_timeout_ms: Option<u64>,

    /// Enable outer Linux Landlock + PR_SET_NO_NEW_PRIVS self-sandboxing
    #[arg(long)]
    sandbox: bool,

    /// Require Landlock sandboxing (fail closed if kernel lacks support)
    #[arg(long)]
    require_sandbox: bool,

    /// Forward raw Linux kernel dmesg/console output to host stderr
    #[arg(long)]
    console: bool,

    /// Stream structured host-side audit telemetry as JSONL (stderr in exec/shell, stdout in serve)
    #[arg(long)]
    audit: bool,

    /// Append structured host-side audit JSONL events to a file (pre-opened before Landlock)
    #[arg(long)]
    audit_file: Option<PathBuf>,

    /// Require host approval before opening outbound TCP connections (implies --net)
    #[arg(long)]
    ask_net: bool,

    /// Require host approval before mutating files on mounted 9P directories
    #[arg(long)]
    ask_fs_write: bool,

    /// Require host approval before reading sensitive credential paths (.env, .npmrc, .ssh/*, etc.) on mounted 9P dirs
    #[arg(long)]
    ask_sensitive: bool,

    /// Freeze the entire guest Linux VM (epoch interruption + paused guest clock) while awaiting approval
    #[arg(long)]
    freeze_on_ask: bool,
}

impl CommonVmArgs {
    fn to_vm_config(&self) -> Result<VmConfig> {
        self.to_vm_config_with_serve_out(None, None)
    }

    fn to_vm_config_with_serve_out(
        &self,
        serve_out: Option<Arc<Mutex<io::Stdout>>>,
        ready_gate: Option<Arc<AtomicBool>>,
    ) -> Result<VmConfig> {
        let mut mounts = Vec::with_capacity(self.mounts.len());
        for spec in &self.mounts {
            mounts.push(MountSpec::parse(spec)?);
        }

        let audit_file = match &self.audit_file {
            Some(path) => Some(open_audit_file(path)?),
            None => None,
        };
        let tls_keylog_file = match &self.tls_keylog {
            Some(path) => Some(open_audit_file(path)?),
            None => None,
        };
        let vmi_tls = self.vmi_tls || tls_keylog_file.is_some();
        let any_ask = self.ask_net || self.ask_fs_write || self.ask_sensitive;

        let (audit_callback, approval_callback) = if let Some(out) = serve_out {
            let emit_all = self.audit;
            let cb = if emit_all || any_ask {
                Some(Arc::new(move |ev: AuditEvent| {
                    if let Some(gate) = &ready_gate
                        && !gate.load(Ordering::Acquire)
                    {
                        return;
                    }
                    let should_emit = emit_all
                        || matches!(
                            ev,
                            AuditEvent::ApprovalRequired { .. }
                                | AuditEvent::ApprovalResolved { .. }
                                | AuditEvent::VmPaused { .. }
                                | AuditEvent::VmResumed { .. }
                        );
                    if should_emit && let Ok(line) = serde_json::to_string(&ev) {
                        let mut guard = out.lock().unwrap();
                        let _ = writeln!(guard, "{line}");
                        let _ = guard.flush();
                    }
                }) as unkernel_rs::AuditCallback)
            } else {
                None
            };
            (cb, None)
        } else {
            let audit_cb = if self.audit {
                Some(Arc::new(|ev: AuditEvent| {
                    if let Ok(line) = serde_json::to_string(&ev) {
                        let mut err = io::stderr().lock();
                        let _ = writeln!(err, "{line}");
                        let _ = err.flush();
                    }
                }) as unkernel_rs::AuditCallback)
            } else {
                None
            };
            let approval_cb = if any_ask {
                Some(terminal_approval_callback())
            } else {
                None
            };
            (audit_cb, approval_cb)
        };

        Ok(VmConfig {
            memory_mib: self.mem,
            distro: if self.distro == "none" {
                None
            } else {
                Some(self.distro.clone())
            },
            distro_file: self.distro_file.clone(),
            bundle_file: self.bundle.clone(),
            cache_dir: self.cache_dir.clone(),
            unkernel_version: self.unkernel_version.clone(),
            offline: self.offline,
            rebuild_cache: self.rebuild_cache,
            jit: !self.no_jit,
            mounts,
            data_disk: self.data_disk.clone(),
            data_disk_ro: self.disk_ro,
            data_disk_snapshot: self.disk_snapshot,
            data_disk_snapshot_state: None,
            workspace_snapshots: Vec::new(),
            net: NetConfig {
                enabled: self.net
                    || !self.allow_hosts.is_empty()
                    || vmi_tls
                    || self.mitm_tls
                    || self.ask_net,
                allow_lan: self.allow_lan,
                allow_hosts: self.allow_hosts.clone(),
                vmi_tls,
                tls_keylog_file,
                mitm_tls: self.mitm_tls,
                mitm_insecure_upstream: self.mitm_insecure_upstream,
            },
            monitor: MonitorConfig {
                audit_callback,
                audit_file,
                audit_enabled: self.audit,
                ask_net: self.ask_net,
                ask_fs_write: self.ask_fs_write,
                ask_sensitive_read: self.ask_sensitive,
                freeze_on_ask: self.freeze_on_ask,
                approval_callback,
            },
            vm_timeout: self.vm_timeout_ms.map(Duration::from_millis),
            sandbox: self.sandbox,
            require_sandbox: self.require_sandbox,
            forward_console: self.console,
        })
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Download/verify unkernel.wasm + distro image and precompile the .cwasm AOT cache
    Fetch {
        #[command(flatten)]
        vm: CommonVmArgs,
    },

    /// Boot a disposable Linux VM, execute a command, and exit with its status code
    Exec {
        #[command(flatten)]
        vm: CommonVmArgs,

        /// Guest user name or UID (default: "user"; use "root" for isolated fake-root)
        #[arg(short = 'u', long)]
        user: Option<String>,

        /// Guest working directory
        #[arg(short = 'w', long)]
        cwd: Option<String>,

        /// Environment variable KEY=VAL (repeatable)
        #[arg(short = 'e', long = "env")]
        env: Vec<String>,

        /// Per-command timeout in milliseconds
        #[arg(long, default_value_t = 30_000)]
        timeout_ms: u64,

        /// Pipe host stdin into the guest command
        #[arg(long)]
        stdin: bool,

        /// Emit structured JSON result to stdout instead of raw command output
        #[arg(long)]
        json: bool,

        /// Print pending created/modified/deleted file diffs for `:cow` mounts after command exit
        #[arg(long)]
        show_diff: bool,

        /// Commit `:cow` workspace changes back to the host directory if the command exits 0
        #[arg(long)]
        commit_cow: bool,

        /// Program and arguments to run inside Linux (pass after `--`)
        #[arg(required = true, trailing_var_arg = true)]
        cmd: Vec<String>,
    },

    /// Boot Linux and attach an interactive PTY shell
    Shell {
        #[command(flatten)]
        vm: CommonVmArgs,

        /// Guest user name or UID (default: "user")
        #[arg(short = 'u', long)]
        user: Option<String>,

        /// Guest working directory
        #[arg(short = 'w', long)]
        cwd: Option<String>,
    },

    /// Start a long-lived NDJSON stdin/stdout sandbox daemon for external AI agents
    Serve {
        #[command(flatten)]
        vm: CommonVmArgs,
    },

    /// Run reproducible startup, exec latency, peak RSS, and JIT-on vs JIT-off CPU benchmarks
    Bench {
        #[command(flatten)]
        vm: CommonVmArgs,

        /// Emit benchmark results as JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Deserialize)]
struct ServeRequest {
    #[serde(default)]
    id: Option<serde_json::Value>,
    #[serde(default)]
    shutdown: bool,
    #[serde(default)]
    pause: bool,
    #[serde(default)]
    resume: bool,
    #[serde(default)]
    pending: bool,
    #[serde(default)]
    procs: bool,
    #[serde(default)]
    diff: Option<String>,
    #[serde(default)]
    discard: Option<String>,
    #[serde(default)]
    commit: Option<String>,
    #[serde(default)]
    snapshot: Option<String>,
    #[serde(default)]
    restore: Option<String>,
    #[serde(default)]
    approve: Option<u64>,
    #[serde(default)]
    decision: Option<ApprovalDecision>,
    #[serde(default)]
    cmd: Option<String>,
    #[serde(default)]
    program: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    user: Option<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    input: Option<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

#[derive(Serialize)]
struct ServeResponse {
    id: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stdout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stderr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    signal: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
        Err(e) => {
            eprintln!("unkernel-rs error: {e:#}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<i32> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Fetch { vm } => cmd_fetch(vm),
        Commands::Exec {
            vm,
            user,
            cwd,
            env,
            timeout_ms,
            stdin,
            json,
            show_diff,
            commit_cow,
            cmd,
        } => cmd_exec(
            vm, user, cwd, env, timeout_ms, stdin, json, show_diff, commit_cow, cmd,
        ),
        Commands::Shell { vm, user, cwd } => cmd_shell(vm, user, cwd),
        Commands::Serve { vm } => cmd_serve(vm),
        Commands::Bench { vm, json } => cmd_bench(vm, json),
    }
}

fn cmd_fetch(args: CommonVmArgs) -> Result<i32> {
    let mut wt_cfg = Config::new();
    wt_cfg.wasm_threads(true);
    wt_cfg.shared_memory(true);
    wt_cfg.wasm_simd(true);
    wt_cfg.epoch_interruption(true);
    let engine = Engine::new(&wt_cfg)?;

    let cache_root = args.cache_dir.clone().unwrap_or_else(default_cache_dir);
    let distro = if args.distro == "none" {
        None
    } else {
        Some(args.distro.as_str())
    };
    let art = prepare_artifacts(
        &engine,
        args.bundle.as_deref(),
        distro,
        args.distro_file.as_deref(),
        &cache_root,
        &args.unkernel_version,
        args.offline,
        true,
        args.rebuild_cache,
    )?;

    println!(
        "Ready ({}) in {} ms\n  cache_dir: {}\n  cwasm:     {}\n  distro:    {}\n  initrd:    {} KiB",
        if art.from_cwasm_cache {
            "cached .cwasm"
        } else {
            "compiled & cached .cwasm"
        },
        art.load_ms,
        art.cache_dir.display(),
        art.cwasm_path.display(),
        art.distro_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".into()),
        art.initrd.len() / 1024
    );
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn cmd_exec(
    vm_args: CommonVmArgs,
    user: Option<String>,
    cwd: Option<String>,
    env_pairs: Vec<String>,
    timeout_ms: u64,
    read_stdin: bool,
    json: bool,
    show_diff: bool,
    commit_cow: bool,
    cmd: Vec<String>,
) -> Result<i32> {
    let mut env = BTreeMap::new();
    for pair in env_pairs {
        let Some((k, v)) = pair.split_once('=') else {
            bail!("invalid --env {pair:?} (expected KEY=VAL)");
        };
        env.insert(k.to_string(), v.to_string());
    }

    let stdin_bytes = if read_stdin {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        Some(buf)
    } else {
        None
    };

    let cfg = vm_args.to_vm_config()?;
    let vm = Vm::boot(cfg)?;

    let mut exec_opts = ExecOptions::new(&cmd[0], &cmd[1..]);
    exec_opts.user = user;
    exec_opts.cwd = cwd;
    exec_opts.env = env;
    exec_opts.stdin = stdin_bytes;
    exec_opts.timeout_ms = Some(timeout_ms);

    let res = vm.exec(&exec_opts)?;
    let timings = vm.timings();
    let jit = vm.jit_stats();
    let sb = vm.sandbox_status().clone();
    let cow_diffs = vm.diff_all_workspaces();
    let code = res
        .exit_code
        .unwrap_or_else(|| res.signal.map(|s| 128 + s).unwrap_or(1));
    let mut committed = false;
    if commit_cow && code == 0 && !cow_diffs.is_empty() {
        for d in &cow_diffs {
            vm.commit_workspace(&d.guest_path)?;
        }
        committed = true;
    }
    vm.shutdown();

    if json {
        let payload = serde_json::json!({
            "stdout": res.stdout_lossy(),
            "stderr": res.stderr_lossy(),
            "exit_code": res.exit_code,
            "signal": res.signal,
            "pid": res.pid,
            "timings": timings,
            "jit": jit,
            "workspace_diffs": cow_diffs,
            "committed": committed,
            "sandbox": {
                "enabled": sb.enabled,
                "landlock_abi": sb.landlock_abi,
                "net_blocked": sb.net_blocked,
                "reason": sb.reason,
            }
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        let mut out = io::stdout().lock();
        out.write_all(&res.stdout)?;
        out.flush()?;
        let mut err = io::stderr().lock();
        err.write_all(&res.stderr)?;
        if show_diff {
            for d in &cow_diffs {
                let status = if committed { "committed" } else { "staged" };
                let _ = writeln!(
                    err,
                    "[unkernel-rs :cow {} ({})]: +{} ~{} -{}",
                    d.guest_path,
                    status,
                    d.created.len(),
                    d.modified.len(),
                    d.deleted.len()
                );
                for p in &d.created {
                    let _ = writeln!(err, "  + {p}");
                }
                for p in &d.modified {
                    let _ = writeln!(err, "  ~ {p}");
                }
                for p in &d.deleted {
                    let _ = writeln!(err, "  - {p}");
                }
            }
        }
        err.flush()?;
    }

    Ok(code)
}

#[cfg(unix)]
struct RawModeGuard {
    fd: i32,
    orig: libc::termios,
    active: bool,
}

#[cfg(unix)]
impl RawModeGuard {
    fn enter() -> Self {
        let fd = libc::STDIN_FILENO;
        unsafe {
            let mut orig: libc::termios = std::mem::zeroed();
            if libc::isatty(fd) == 1 && libc::tcgetattr(fd, &mut orig) == 0 {
                let mut raw = orig;
                libc::cfmakeraw(&mut raw);
                let active = libc::tcsetattr(fd, libc::TCSANOW, &raw) == 0;
                return Self { fd, orig, active };
            }
            Self {
                fd,
                orig,
                active: false,
            }
        }
    }
}

#[cfg(unix)]
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        if self.active {
            unsafe {
                let _ = libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
            }
        }
    }
}

#[cfg(unix)]
fn terminal_size() -> (u16, u16) {
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) == 0
            && ws.ws_col > 0
            && ws.ws_row > 0
        {
            return (ws.ws_col, ws.ws_row);
        }
    }
    (80, 24)
}

#[cfg(not(unix))]
fn terminal_size() -> (u16, u16) {
    (80, 24)
}

fn cmd_shell(vm_args: CommonVmArgs, user: Option<String>, cwd: Option<String>) -> Result<i32> {
    let cfg = vm_args.to_vm_config()?;
    let vm = Vm::boot(cfg)?;
    let (cols, rows) = terminal_size();

    #[cfg(unix)]
    let _raw = RawModeGuard::enter();

    let code = vm.interactive_pty(cols, rows, user.as_deref(), cwd.as_deref(), None, &[])?;
    vm.shutdown();
    Ok(code)
}

fn write_json_line(out: &Arc<Mutex<io::Stdout>>, value: &impl Serialize) -> Result<()> {
    let line = serde_json::to_string(value)?;
    let mut guard = out.lock().unwrap();
    writeln!(guard, "{line}")?;
    guard.flush()?;
    Ok(())
}

fn cmd_serve(vm_args: CommonVmArgs) -> Result<i32> {
    let out = Arc::new(Mutex::new(io::stdout()));
    let ready_gate = Arc::new(AtomicBool::new(false));
    let cfg = vm_args.to_vm_config_with_serve_out(Some(out.clone()), Some(ready_gate.clone()))?;
    let mut vm = Arc::new(Vm::boot(cfg)?);
    let mut snapshots: HashMap<String, VmSnapshot> = HashMap::new();
    let timings = vm.timings();
    let sb = vm.sandbox_status().clone();

    let ready = serde_json::json!({
        "ready": true,
        "timings": timings,
        "vmi_calibrated": vm.vmi_offsets().is_some(),
        "sandbox": {
            "enabled": sb.enabled,
            "landlock_abi": sb.landlock_abi,
            "net_blocked": sb.net_blocked,
        },
        "monitor": {
            "audit": vm_args.audit,
            "ask_net": vm_args.ask_net,
            "ask_fs_write": vm_args.ask_fs_write,
            "ask_sensitive": vm_args.ask_sensitive,
            "freeze_on_ask": vm_args.freeze_on_ask,
        }
    });
    write_json_line(&out, &ready)?;
    ready_gate.store(true, Ordering::Release);

    let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        workers.retain(|h| !h.is_finished());

        let req: ServeRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let resp = ServeResponse {
                    id: None,
                    stdout: None,
                    stderr: None,
                    exit_code: None,
                    signal: None,
                    error: Some(format!("invalid JSON: {e}")),
                };
                write_json_line(&out, &resp)?;
                continue;
            }
        };
        if req.shutdown {
            break;
        }
        if req.pause {
            let changed = vm.pause();
            let resp = serde_json::json!({
                "id": req.id,
                "ok": true,
                "paused": vm.is_paused(),
                "changed": changed,
            });
            write_json_line(&out, &resp)?;
            continue;
        }
        if req.resume {
            let paused_ms = vm.resume();
            let resp = serde_json::json!({
                "id": req.id,
                "ok": true,
                "paused": vm.is_paused(),
                "paused_ms": paused_ms,
            });
            write_json_line(&out, &resp)?;
            continue;
        }
        if req.pending {
            let pending = vm.pending_approvals();
            let resp = serde_json::json!({
                "id": req.id,
                "ok": true,
                "pending": pending,
            });
            write_json_line(&out, &resp)?;
            continue;
        }
        if req.procs {
            let procs = vm.active_processes();
            let resp = serde_json::json!({
                "id": req.id,
                "ok": true,
                "paused": vm.is_paused(),
                "vmi_calibrated": vm.vmi_offsets().is_some(),
                "procs": procs,
            });
            write_json_line(&out, &resp)?;
            continue;
        }
        if let Some(guest_path) = req.diff {
            let resp = if guest_path == "*" || guest_path.is_empty() {
                serde_json::json!({
                    "id": req.id,
                    "ok": true,
                    "diffs": vm.diff_all_workspaces(),
                })
            } else {
                match vm.workspace_diff(&guest_path) {
                    Ok(diff) => serde_json::json!({
                        "id": req.id,
                        "ok": true,
                        "diff": diff,
                    }),
                    Err(e) => serde_json::json!({
                        "id": req.id,
                        "ok": false,
                        "error": format!("{e:#}"),
                    }),
                }
            };
            write_json_line(&out, &resp)?;
            continue;
        }
        if let Some(guest_path) = req.discard {
            let resp = match vm.discard_workspace(&guest_path) {
                Ok(()) => serde_json::json!({
                    "id": req.id,
                    "ok": true,
                    "guest_path": guest_path,
                }),
                Err(e) => serde_json::json!({
                    "id": req.id,
                    "ok": false,
                    "error": format!("{e:#}"),
                }),
            };
            write_json_line(&out, &resp)?;
            continue;
        }
        if let Some(guest_path) = req.commit {
            let resp = match vm.commit_workspace(&guest_path) {
                Ok(diff) => serde_json::json!({
                    "id": req.id,
                    "ok": true,
                    "diff": diff,
                }),
                Err(e) => serde_json::json!({
                    "id": req.id,
                    "ok": false,
                    "error": format!("{e:#}"),
                }),
            };
            write_json_line(&out, &resp)?;
            continue;
        }
        if let Some(name) = req.snapshot {
            let resp = match vm.snapshot() {
                Ok(snap) => {
                    let dirty_bytes = snap.disk.as_ref().map(|d| d.dirty_bytes()).unwrap_or(0);
                    let workspaces = snap.workspaces.len();
                    snapshots.insert(name.clone(), snap);
                    serde_json::json!({
                        "id": req.id,
                        "ok": true,
                        "snapshot": name,
                        "dirty_disk_bytes": dirty_bytes,
                        "cow_workspaces": workspaces,
                    })
                }
                Err(e) => serde_json::json!({
                    "id": req.id,
                    "ok": false,
                    "error": format!("{e:#}"),
                }),
            };
            write_json_line(&out, &resp)?;
            continue;
        }
        if let Some(name) = req.restore {
            let resp = match snapshots.get(&name).cloned() {
                Some(snap) => match vm_args
                    .to_vm_config_with_serve_out(Some(out.clone()), Some(ready_gate.clone()))
                {
                    Ok(mon_base) => match snap.boot_branch(None, Some(mon_base.monitor)) {
                        Ok(branch_vm) => {
                            let timings = branch_vm.timings();
                            let vmi_calibrated = branch_vm.vmi_offsets().is_some();
                            let old_vm = std::mem::replace(&mut vm, Arc::new(branch_vm));
                            if old_vm.is_paused() || !old_vm.pending_approvals().is_empty() {
                                old_vm.monitor().shutdown();
                            }
                            old_vm.shutdown();
                            serde_json::json!({
                                "id": req.id,
                                "ok": true,
                                "restored": name,
                                "vmi_calibrated": vmi_calibrated,
                                "timings": timings,
                            })
                        }
                        Err(e) => serde_json::json!({
                            "id": req.id,
                            "ok": false,
                            "error": format!("branch boot failed: {e:#}"),
                        }),
                    },
                    Err(e) => serde_json::json!({
                        "id": req.id,
                        "ok": false,
                        "error": format!("{e:#}"),
                    }),
                },
                None => serde_json::json!({
                    "id": req.id,
                    "ok": false,
                    "error": format!("unknown snapshot {name:?}"),
                }),
            };
            write_json_line(&out, &resp)?;
            continue;
        }
        if let Some(approval_id) = req.approve {
            let Some(decision) = req.decision else {
                let resp = serde_json::json!({
                    "id": req.id,
                    "ok": false,
                    "error": "missing 'decision' (allow_once|allow_always|deny_once|deny_always)",
                });
                write_json_line(&out, &resp)?;
                continue;
            };
            let ok = vm.resolve_approval(approval_id, decision);
            let resp = serde_json::json!({
                "id": req.id,
                "ok": ok,
                "approval_id": approval_id,
                "decision": decision,
                "error": if ok { None } else { Some(format!("no pending approval #{approval_id}")) },
            });
            write_json_line(&out, &resp)?;
            continue;
        }

        let mut opts = if let Some(prog) = req.program {
            ExecOptions::new(prog, req.args)
        } else if let Some(cmd) = req.cmd {
            ExecOptions::shell(cmd)
        } else {
            let resp = ServeResponse {
                id: req.id,
                stdout: None,
                stderr: None,
                exit_code: None,
                signal: None,
                error: Some(
                    "request must include 'cmd', 'program', 'procs', 'diff', 'discard', 'commit', 'snapshot', 'restore', 'approve', 'pause', 'resume', 'pending', or 'shutdown'"
                        .into(),
                ),
            };
            write_json_line(&out, &resp)?;
            continue;
        };
        opts.cwd = req.cwd;
        opts.user = req.user;
        opts.env = req.env;
        opts.stdin = req.input.map(|s| s.into_bytes());
        opts.timeout_ms = req.timeout_ms.or(Some(30_000));

        let vm_w = vm.clone();
        let out_w = out.clone();
        let req_id = req.id;
        let handle = std::thread::Builder::new()
            .name("serve-exec".into())
            .spawn(move || {
                let resp = match vm_w.exec(&opts) {
                    Ok(r) => ServeResponse {
                        id: req_id,
                        stdout: Some(r.stdout_lossy()),
                        stderr: Some(r.stderr_lossy()),
                        exit_code: r.exit_code,
                        signal: r.signal,
                        error: None,
                    },
                    Err(e) => ServeResponse {
                        id: req_id,
                        stdout: None,
                        stderr: None,
                        exit_code: None,
                        signal: None,
                        error: Some(format!("{e:#}")),
                    },
                };
                let _ = write_json_line(&out_w, &resp);
            })?;
        workers.push(handle);
    }

    if vm.is_paused() || !vm.pending_approvals().is_empty() {
        vm.monitor().shutdown();
    }
    for h in workers {
        let _ = h.join();
    }
    vm.shutdown();
    Ok(0)
}

fn cmd_bench(vm_args: CommonVmArgs, json: bool) -> Result<i32> {
    // 1. JIT ON benchmark
    let mut cfg_jit = vm_args.to_vm_config()?;
    cfg_jit.jit = true;
    let vm_jit = Vm::boot(cfg_jit)?;
    let timings_jit = vm_jit.timings();

    let mut exec_latencies_ms = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        let r = vm_jit.exec(&ExecOptions::new("true", Vec::<String>::new()))?;
        if r.exit_code != Some(0) {
            bail!("exec('true') failed");
        }
        exec_latencies_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let avg_exec_ms = exec_latencies_ms.iter().sum::<f64>() / exec_latencies_ms.len() as f64;

    let t_cpu_jit = Instant::now();
    let r_cpu_jit = vm_jit.exec(&ExecOptions::shell("seq 50000 | sort -r | head -n 1"))?;
    let cpu_jit_ms = t_cpu_jit.elapsed().as_millis() as u64;
    if r_cpu_jit.exit_code != Some(0) || r_cpu_jit.stdout_lossy().trim() != "9999" {
        bail!("JIT benchmark command returned unexpected output");
    }
    let jit_stats = vm_jit.jit_stats();
    let peak_rss = peak_rss_mib();
    vm_jit.shutdown();

    // 2. JIT OFF (interpreter-only) benchmark for apples-to-apples comparison
    let mut cfg_nojit = vm_args.to_vm_config()?;
    cfg_nojit.jit = false;
    cfg_nojit.rebuild_cache = false;
    let vm_nojit = Vm::boot(cfg_nojit)?;
    let t_cpu_nojit = Instant::now();
    let r_cpu_nojit = vm_nojit.exec(&ExecOptions::shell("seq 50000 | sort -r | head -n 1"))?;
    let cpu_nojit_ms = t_cpu_nojit.elapsed().as_millis() as u64;
    if r_cpu_nojit.exit_code != Some(0) {
        bail!("interpreter benchmark failed");
    }
    vm_nojit.shutdown();

    // 3. Native host baseline (when not Landlock-sandboxed)
    let native_ms = if !vm_args.sandbox && !vm_args.require_sandbox {
        let t_nat = Instant::now();
        let ok = std::process::Command::new("sh")
            .args(["-c", "seq 50000 | sort -r | head -n 1 >/dev/null"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            Some(t_nat.elapsed().as_millis() as u64)
        } else {
            None
        }
    } else {
        None
    };

    if json {
        let report = serde_json::json!({
            "timings": timings_jit,
            "exec_true_avg_ms": avg_exec_ms,
            "cpu_sort_50k_jit_ms": cpu_jit_ms,
            "cpu_sort_50k_interpreter_ms": cpu_nojit_ms,
            "cpu_sort_50k_native_ms": native_ms,
            "jit_speedup": (cpu_nojit_ms as f64) / (cpu_jit_ms.max(1) as f64),
            "jit_stats": jit_stats,
            "peak_rss_mib": peak_rss,
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "=== unkernel-rs Benchmark (Alpine / Linux 7.3.4+ aarch64, {} MiB) ===",
            vm_args.mem
        );
        println!(
            "Module load ({}):  {} ms",
            if timings_jit.from_cwasm_cache {
                "cached .cwasm"
            } else {
                "Cranelift AOT"
            },
            timings_jit.module_load_ms
        );
        println!(
            "Boot -> first exec('true'):   {} ms (total {} ms)",
            timings_jit.ready_ms, timings_jit.total_boot_ms
        );
        println!("exec('true') avg latency:     {avg_exec_ms:.2} ms (5 runs)");
        println!(
            "seq 50000 | sort -r (JIT ON): {} ms ({} blocks, {:.1} ms compile, {} KiB wasm)",
            cpu_jit_ms,
            jit_stats.compiled,
            jit_stats.compile_ms,
            jit_stats.bytes / 1024
        );
        println!("seq 50000 | sort -r (JIT OFF): {} ms", cpu_nojit_ms);
        println!(
            "Cranelift JIT speedup:        {:.2}x",
            (cpu_nojit_ms as f64) / (cpu_jit_ms.max(1) as f64)
        );
        if let Some(n) = native_ms {
            println!("Native host baseline:         {n} ms");
        }
        println!("Peak host RSS (VmHWM):        {peak_rss:.1} MiB");
    }
    Ok(0)
}
