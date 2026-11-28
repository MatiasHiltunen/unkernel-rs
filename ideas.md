# Future Ideas & Design Notes (`v0.3.0+`)

Captured proposals and inspiration for evolving `unkernel-rs` as a fast, rootless, observable sandbox for AI coding agents (`nono-agent`, MCP/NDJSON controllers) and supply-chain malware analysis (e.g. Shai-Hulud style credential harvesters).

> **Note:** Items in this file are proposals/ideas for future milestones, not committed scope or shipped features.

---

## External Inspiration & Tradeoff Notes

### `tabc` / `tocker` — Browser Tabs as an OCI Container Runtime
- Reference: https://fzakaria.com/2026/11/25/browser-tabs-as-a-container-runtime
- Uses the same underlying `unkernel` Linux-in-Wasm kernel, hosted inside headless or visible Chromium tabs (`docker run --runtime tabc alpine`, `tocker compose up`).
- **Comparison vs. `unkernel-rs`:** Chromium adds ~540 MiB RAM and ~870 ms cold start per container vs. `unkernel-rs`'s ~73 MiB RAM and ~260 ms cold boot on `wasmtime` + Linux Landlock.
- **High-value ideas to borrow:** Arbitrary OCI image pulling (`--image`), host-to-guest port forwarding (`-p`), and potentially an OCI runtime shim.

### Drums — Shared-State Computer Gyms & Checkpointing
- Reference: https://drums.run/
- Runs parallel Ubuntu desktops for RL / computer-use agents with patched CRIU checkpointing (including nested namespaces), fast episode restore/forking, and per-episode integrity gate reports.
- **Comparison vs. `unkernel-rs`:** Drums targets full GUI desktops at native CPU speed; `unkernel-rs` targets headless, ultra-lightweight (~73 MiB), zero-KVM, untamperable sandboxes.
- **Honest architectural boundary:** Because `unkernel-rs` avoids JSPI by running each guest `kthread` on a native Rust OS thread (`src/host.rs`), mid-syscall RAM + thread-stack serialization/forking (CRIU-style) is **not** trivial. By contrast, **disk and 9P filesystem state** are 100% host-owned in pure Rust and can be snapshotted, diffed, rolled back, and forked cheaply and deterministically.
- **High-value ideas to borrow:** Copy-on-Write workspace staging (`--mount-cow`), forkable COW disk branches for parallel agent rollouts, and structured post-run integrity/verdict reports.

---

## Prioritized Candidate Features

### 1. Copy-on-Write 9P Workspace Staging (`--mount-cow`)
- **Problem:** Giving an untrusted agent or package install script `:rw` access to a host repo risks unwanted mutations, while `:ro` prevents realistic execution (`npm install`, build/edit turns).
- **Idea:** Add a COW mode in `src/fs9p.rs` (`--mount-cow ./repo:/workspace` or `-m ./repo:/workspace:cow`):
  - Reads fall through to the host directory; creates, writes, renames, unlinks, truncates, and whiteouts stay in a host-side staging layer (in-memory or temp dir).
  - Guest sees a completely normal writable `/workspace`.
  - After execution (or via NDJSON `serve` commands), the host can inspect a structured file diff (created / modified / deleted paths + unified diff) and explicitly **commit** or **discard** the changeset atomically.
- **Value:** Safe rollbackable coding turns for `nono-agent`, plus safe dynamic analysis of suspect packages (let them run to completion against staged/canary files without ever touching the real repo).

### 2. Structured Post-Run Security Verdict / Gate Report (`--report`)
- **Problem:** Raw JSONL streams (`--audit`) are great for live streaming and machine pipelines, but humans and agent orchestrators also want a concise end-of-run verdict (inspired by Drums' episode gate reports).
- **Idea:** Aggregate `src/monitor.rs` telemetry into an optional end-of-run summary (JSON + compact CLI table):
  - Isolation posture (`sandbox_enabled`, `landlock_abi`, `net_mode`, `disk_mode`).
  - Unique contacted domains, DNS queries (allowed vs. refused), TLS SNIs, plaintext HTTP hosts/paths, and total TX/RX bytes per target.
  - Sensitive credential paths touched or blocked (`.env`, `.npmrc`, `.ssh/*`, `.aws/*`, `.kube/*`, etc.).
  - Summary of 9P filesystem mutations (and COW diff summary when paired with `--mount-cow`).
  - Count of interactive approvals requested / allowed / denied and total frozen time.
- **Value:** One-command supply-chain triage ("what did `npm install <pkg>` try to read, modify, and exfiltrate?") and auditable per-turn receipts for `nono-agent`.

### 3. Direct OCI Image Support (`--image <ref>`)
- **Problem:** Currently `unkernel-rs` boots pre-built upstream `unkernel` `.erofs` distros (`alpine`, `debian`). Testing arbitrary language ecosystems (`node:22-alpine`, `python:3.12-slim`, custom Harbor images) requires manual image building or `apk`/`apt-get` into a `--disk`.
- **Idea:** Pull `linux/arm64` OCI images via Registry v2 HTTP API (reusing `ureq` + `sha2` + `flate2`), unpack layers with whiteout handling, and pack/cache an immutable `.erofs` (or ext4) rootfs under `~/.cache/unkernel-rs/images/<digest>/`.
- **Tradeoffs:** Needs careful handling of OCI `ENTRYPOINT`/`CMD`/`ENV`/`WORKDIR` defaults, whiteout files (`.wh.*`), and cross-platform image packing without requiring root or host `mkfs.erofs` binaries.

### 4. Host-to-Guest Port Forwarding (`-p [HOST_IP:]HOST_PORT:GUEST_PORT`)
- **Problem:** `src/net.rs` currently handles outbound guest → host TCP NAT (plus `10.0.2.2 -> 127.0.0.1` when `--allow-lan` is set), but does not expose guest servers to the host.
- **Idea:** Bind a host `TcpListener` (defaulting to `127.0.0.1`) per `-p` rule and inject inbound TCP `SYN` frames into guest `10.0.2.15:<guest_port>` through `NetStack`.
- **Value:** Lets an agent run a local dev server, test harness, or HTTP API inside the sandbox while the user or outer tool queries it on `localhost`.

### 5. Forkable In-Memory Disk Snapshots & Warm VM Pool
- **Problem:** Parallel agent rollouts (e.g., running 4–8 candidate patches or evaluations from the same installed dependency state) currently each re-open `--disk` with `--disk-snapshot`.
- **Idea:** Expose cloning of `CowBlockDevice`'s dirty 4 KiB block map (`src/disk.rs`) so a controller can snapshot an in-memory disk state after setup and branch multiple isolated VMs from it (~73 MiB each, ~260 ms boot), optionally backed by a small warm standby pool in `serve` mode.

### 6. Optional OCI Runtime Shim (`unkernel-rs oci ...`)
- **Idea:** Implement the minimal OCI runtime spec (`create`, `start`, `state`, `kill`, `delete`) if integrating directly with `docker --runtime`, `podman`, or `containerd` becomes useful.
- **Status:** Lower priority than native CLI / Rust library / `serve` NDJSON ergonomics.

---

## Explicit Non-Goals (For Now)

- **GUI / Wayland / X11 / Chrome desktops:** Out of scope for headless agent sandboxes; `kwemu` software CPU emulation is a poor fit for desktop browsers (prefer KVM microVMs or Drums-style containers there).
- **Live mid-syscall RAM/kthread checkpointing (CRIU-style):** Not cleanly supported with native OS-thread `kthread`s; prefer COW disk/workspace branching + fast ~260 ms clean boots unless Wasmtime stack-switching matures enough to make single-threaded snapshot/restore simple.
- **MITM TLS interception:** Deliberately avoided so guest root CAs never need patching; host-side DNS + TLS `ClientHello` SNI + IP/byte telemetry stays zero-touch and untamperable.
