# Linux seccomp verification

`seccomp-probe.rs` is a small freestanding ARM64 Linux executable used while
researching the Windows implementation plan. It sets `no_new_privs`, installs an
architecture-checked classic BPF filter that denies only `getpid` with `EPERM`,
and checks that the call is denied and the process reports filter mode.

This verifies guest Linux enforcement. It does not configure a host policy or
establish every seccomp feature. The program is a diagnostic probe, not a
production sandbox policy.

## Reproduce on a Linux development host

Run from the repository root with Rust available. Build `unkernel-rs` and fetch
its pinned runtime first if they are not already cached. The cross-compiled
probe uses Rust's bundled linker and requires no ARM C toolchain.

```bash
rustup target add aarch64-unknown-linux-gnu
probe_sysroot="$(rustc --print sysroot)"
probe_host="$(rustc -vV | sed -n 's/^host: //p')"
probe_dir="$(mktemp -d)"

rustc docs/research/seccomp-probe.rs \
  --edition=2024 --target aarch64-unknown-linux-gnu -O \
  -C panic=abort -C relocation-model=static \
  -C "linker=$probe_sysroot/lib/rustlib/$probe_host/bin/rust-lld" \
  -C linker-flavor=ld.lld \
  -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-e_start \
  -o "$probe_dir/seccomp-probe"

target/release/unkernel-rs exec --offline \
  --mount "$probe_dir:/probe:ro" -- /probe/seccomp-probe
```

The checked version was built with Rust 1.95.0 and run on 2026-12-08 against
runtime `0.3.0-261130-3ef745b` using the Rust host at
`225b08b81b0a99403c8a3863f17da235b1b7f977` (derived from the UI branch). It exited
with status zero and printed:

```text
getpid_before=100
prctl_get_seccomp_before=0
prctl_no_new_privs=0
seccomp_set_filter=0
getpid_after=-1
prctl_get_seccomp_after=2
```

The first PID varies. Setter return values of zero indicate success;
`prctl_no_new_privs=0` does not mean the flag is disabled. `getpid_after=-1` is
the raw Linux `-EPERM` result, and mode `2` means filter mode. The executable
returns status `1` when its checks fail. No compiled probe or runtime binary is
stored in this directory.
