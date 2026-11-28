use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use unkernel_rs::{ExecOptions, MountSpec, Vm, VmConfig};

fn test_vm_config() -> VmConfig {
    VmConfig {
        memory_mib: 128,
        offline: true,
        jit: true,
        ..VmConfig::default()
    }
}

#[test]
fn exec_stdout_stderr_stdin_env_cwd_exit_code() {
    let mut vm = Vm::boot(test_vm_config()).expect("boot VM");

    let mut opts = ExecOptions::shell(
        "echo OUT:$MY_VAR:$(pwd); echo ERR_LINE >&2; cat; exit 42",
    );
    opts.cwd = Some("/tmp".into());
    opts.env.insert("MY_VAR".into(), "rust_wasm".into());
    opts.stdin = Some(b"PIPED_INPUT\n".to_vec());

    let res = vm.exec(&opts).expect("exec");
    assert_eq!(res.exit_code, Some(42));
    assert_eq!(res.stdout_lossy(), "OUT:rust_wasm:/tmp\nPIPED_INPUT\n");
    assert_eq!(res.stderr_lossy(), "ERR_LINE\n");
    vm.shutdown();
}

#[test]
fn fake_root_and_airgap_isolation() {
    let mut vm = Vm::boot(test_vm_config()).expect("boot VM");

    let mut root_opts = ExecOptions::shell("id -u && touch /etc/isolated_test_file && ls /etc/isolated_test_file");
    root_opts.user = Some("root".into());
    let r = vm.exec(&root_opts).expect("root exec");
    assert_eq!(r.exit_code, Some(0));
    assert!(r.stdout_lossy().starts_with("0\n"));

    let net_res = vm
        .exec(&ExecOptions::shell("wget -q -T 2 -O - http://1.1.1.1 2>&1; echo RC=$?"))
        .expect("net probe");
    assert!(!net_res.stdout_lossy().contains("RC=0"));
    vm.shutdown();
}

#[test]
fn mount_9p_rw_ro_and_escape_prevention() {
    let outer = TempDir::new().expect("outer tempdir");
    let secret_file = outer.path().join("host_secret.txt");
    std::fs::write(&secret_file, "TOP_SECRET_OUTSIDE_MOUNT").unwrap();

    let workspace = outer.path().join("workspace");
    std::fs::create_dir(&workspace).unwrap();
    std::fs::write(workspace.join("from_host.txt"), "hello-host\n").unwrap();

    // Symlink pointing outside the mounted workspace
    #[cfg(unix)]
    std::os::unix::fs::symlink(&secret_file, workspace.join("escape_link")).unwrap();

    let mut cfg = test_vm_config();
    cfg.mounts.push(MountSpec {
        host_path: workspace.clone(),
        guest_path: "/workspace".into(),
        read_only: false,
    });
    cfg.mounts.push(MountSpec {
        host_path: workspace.clone(),
        guest_path: "/ro".into(),
        read_only: true,
    });

    let mut vm = Vm::boot(cfg).expect("boot VM with 9p mounts");

    // 1. RW mount read & write
    let rw = vm
        .exec(&ExecOptions::shell(
            "cat /workspace/from_host.txt && printf 'hello-guest\\n' > /workspace/from_guest.txt && mkdir /workspace/sub && echo nested > /workspace/sub/a.txt",
        ))
        .expect("rw mount exec");
    assert_eq!(rw.exit_code, Some(0), "stderr: {}", rw.stderr_lossy());
    assert_eq!(rw.stdout_lossy(), "hello-host\n");
    assert_eq!(
        std::fs::read_to_string(workspace.join("from_guest.txt")).unwrap(),
        "hello-guest\n"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.join("sub/a.txt")).unwrap(),
        "nested\n"
    );

    // 2. RO mount blocks mutation
    let ro = vm
        .exec(&ExecOptions::shell(
            "cat /ro/from_host.txt && (echo evil > /ro/blocked.txt 2>&1; echo RC=$?)",
        ))
        .expect("ro mount exec");
    assert!(ro.stdout_lossy().contains("hello-host"));
    assert!(!ro.stdout_lossy().contains("RC=0"));
    assert!(!workspace.join("blocked.txt").exists());

    // 3. Symlink escape must NOT reveal host_secret.txt
    let esc = vm
        .exec(&ExecOptions::shell("cat /workspace/escape_link 2>&1 || true"))
        .expect("escape test");
    assert!(
        !esc.stdout_lossy().contains("TOP_SECRET_OUTSIDE_MOUNT"),
        "symlink escape leaked secret: {}",
        esc.stdout_lossy()
    );

    vm.shutdown();
}

#[test]
fn cranelift_jit_compiles_blocks_without_errors() {
    let mut vm = Vm::boot(test_vm_config()).expect("boot VM");
    let res = vm
        .exec(&ExecOptions::shell("seq 15000 | sort -r | head -n 1"))
        .expect("sort exec");
    assert_eq!(res.exit_code, Some(0));
    assert_eq!(res.stdout_lossy().trim(), "9999");

    let stats = vm.jit_stats();
    assert!(stats.enabled);
    assert!(stats.requested);
    assert!(stats.compiled > 10, "expected JIT blocks compiled, got {:?}", stats);
    assert_eq!(stats.failed, 0, "expected 0 JIT compile failures: {:?}", stats);
    vm.shutdown();
}

#[test]
fn epoch_timeout_interrupts_infinite_loop() {
    let mut cfg = test_vm_config();
    cfg.vm_timeout = Some(Duration::from_millis(1200));
    let t0 = Instant::now();
    let mut vm = Vm::boot(cfg).expect("boot VM");
    let res = vm.exec(&ExecOptions::shell("while :; do :; done"));
    assert!(res.is_err(), "expected infinite loop to be interrupted by epoch timeout");
    assert!(vm.timed_out(), "expected vm.timed_out() == true");
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "timeout took too long: {:?}",
        t0.elapsed()
    );
    vm.shutdown();
}

#[test]
fn cli_serve_ndjson_with_landlock_sandbox() {
    let bin = env!("CARGO_BIN_EXE_unkernel-rs");
    let workspace = TempDir::new().expect("workspace");
    std::fs::write(workspace.path().join("note.txt"), "sandbox-ok\n").unwrap();

    let mut child = Command::new(bin)
        .args([
            "serve",
            "--offline",
            "--sandbox",
            "--mount",
            &format!("{}:/workspace:ro", workspace.path().display()),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn unkernel-rs serve");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    // 1. Ready handshake
    let mut line = String::new();
    reader.read_line(&mut line).expect("read ready");
    let ready: serde_json::Value = serde_json::from_str(&line).expect("parse ready JSON");
    assert_eq!(ready["ready"], true);
    #[cfg(target_os = "linux")]
    {
        assert_eq!(ready["sandbox"]["enabled"], true);
        assert!(ready["sandbox"]["landlock_abi"].as_i64().unwrap_or(0) >= 1);
    }

    // 2. Execute commands over NDJSON
    writeln!(
        stdin,
        "{{\"id\":1,\"cmd\":\"cat /workspace/note.txt\",\"cwd\":\"/workspace\"}}"
    )
    .unwrap();
    stdin.flush().unwrap();
    line.clear();
    reader.read_line(&mut line).expect("read resp 1");
    let r1: serde_json::Value = serde_json::from_str(&line).expect("parse resp 1");
    assert_eq!(r1["id"], 1);
    assert_eq!(r1["exit_code"], 0);
    assert_eq!(r1["stdout"], "sandbox-ok\n");

    // 3. Clean shutdown
    writeln!(stdin, "{{\"shutdown\":true}}").unwrap();
    stdin.flush().unwrap();
    let status = child.wait().expect("wait child");
    assert!(status.success());
}
