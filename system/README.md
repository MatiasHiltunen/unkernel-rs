# ARM64 system-machine implementation

This directory builds a standalone kwemu Wasm runtime for the Windows ARM64
implementation track. It is an executable **bring-up profile**, not a
Windows-compatible machine yet. The existing Linux backend remains separate.

## Build and run

Install Rust 1.95 and Zig 0.16.0, then run from the repository root:

```sh
bash system/build.sh --test
cargo run --release -- machine \
  --runtime target/system/unkernel-machine.wasm --inspect --mem 16
```

The build checks the upstream commit, patch SHA-256, and resulting source tree.
It creates `target/system/unkernel-machine.wasm` and `artifact.json`, including
the Wasm digest and source/build identity. `ZIG` may name the Zig executable;
`UNKERNEL_SYSTEM_OUTPUT` selects a build/cache directory. For an offline build,
`UNKERNEL_SYSTEM_UPSTREAM` may point to a local Git repository containing the
pinned commit. An edited source cache is rejected rather than overwritten.
[`board.json`](board.json) describes the implemented profile and is included in
the artifact metadata. It is a description, not an input for changing hardware.

To execute an ARM64 flat binary at the RAM base:

```sh
cargo run --release -- machine \
  --runtime target/system/unkernel-machine.wasm \
  --payload payload.bin --mem 256 --cpus 2 --json
```

Use `--firmware firmware.bin` to load a read-only ROM at physical address zero.
`--entry 0x...` selects an explicit reset entry. `--instructions` and
`--timeout-ms` bound execution. `--runtime-sha256` verifies a supplied runtime
digest before compilation. Runtime serial output goes to stdout; the execution
report goes to stderr, or both are included in `--json`.

A small payload is included so the complete path can be tried without OS media:

```sh
zig cc -target aarch64-freestanding-none -nostdlib \
  -Wl,-e,_start -Wl,--build-id=none \
  system/examples/hello.S -o target/system/hello.elf
zig objcopy -O binary target/system/hello.elf target/system/hello.bin
cargo run --release -- machine \
  --runtime target/system/unkernel-machine.wasm \
  --payload target/system/hello.bin --mem 16
```

The CLI exits 0 on idle or PSCI system-off, 2 on a system-reset request, and
124 when the step/time budget expires. Idle means that all powered CPUs are
waiting for an external event; it does not mean an operating system booted.

## Architectural boundary

The runtime owns ARM64 CPU state and EL0/EL1 exception delivery. SVC enters the
guest's EL1 vector; it never becomes a Linux syscall or a host Windows API call.
One Wasmtime Store holds up to two cooperatively scheduled CPUs. Windows would
schedule its own threads inside this machine.

The machine uses fixed-size memory64. Its first 64 MiB hold private emulator
state. Guest RAM follows that region and is mapped at guest physical address
`0x40000000`; optional ROM is backed after RAM and mapped at physical zero.
Every CPU, page-table, atomic, and DMA address must go through the checked
physical bus. The same address is never implicitly both a guest PA and a Wasm
offset. RAM can be 16..8192 MiB. The Rust host reserves configured memory before
allocation and applies Wasmtime memory/table/instance limits.

The profile has no filesystem, networking, process-creation, QEMU, or guest
syscall host imports. Its only device host import is bounded serial output.
Wasm fuel and epoch deadlines bound execution even if a runtime ignores its
architectural instruction budget. Native compilation is bounded by the maximum
Wasm artifact size, but is synchronous and is not interrupted by Wasm epochs.
The wall deadline covers runtime getters and idle handling as well as CPU
execution. An interrupted or failed Wasm call makes the instance unusable for
execution, reset and RAM mutation, since interruption can occur inside an ARM64
instruction. Diagnostic reads remain available. On a timeout,
`diagnostics_complete=false` identifies the last completed observations; the
host does not extend the timeout to obtain a final snapshot.

The existing Linux JIT's Sv48/EL0 memory path is disabled for this system
profile. The reference executor shares the upstream ARM64 instruction
semantics; system-mode translation and privileged instructions use the new
paths. A system JIT must pass the same permission, invalidation, and control
memory tests before its capability bit is enabled.

The interrupt path includes a GICv3 wired-interrupt profile (two
redistributors, 128 interrupt IDs, SGI/PPI/SPI, priorities, acknowledgment and
EOI), physical/virtual architected timers, and CNTKCTL event-stream wakeups.
It advertises no ITS or LPIs. The deterministic counter runs at a declared
100 MHz with one virtual tick per execution step; idle advances to the next
timer/event-stream transition. PSCI 1.0 uses HVC #0, with CPU_ON/OFF, level-0
affinity queries, state-0 standby CPU_SUSPEND, system off/reset, and feature
queries. Other suspend states are rejected.

The current CPU profile has EL0/EL1, little-endian 4 KiB translation, 48-bit
physical addresses, 8-bit ASIDs and PAN. Hardware debug is not implemented:
DFR0 reads raise UNDEFINED instead of advertising unsupported debug behavior.
There is no EL2/EL3, PMU, SVE, pointer authentication or MTE. UART register
transactions are 32-bit and implement the transmit path; receive, DMA and UART
interrupt operation remain unavailable.

## Test gates

```sh
bash system/build.sh --test
UNKERNEL_SYSTEM_RUNTIME="$PWD/target/system/unkernel-machine.wasm" \
  cargo test --release --locked --test system_machine -- --ignored --test-threads=1
cargo test --release --locked --lib
```

The explicit system test suite executes real ARM64 payloads through the built
Wasm runtime. Its ignored marker separates artifact-dependent tests from the
ordinary Linux build; the dedicated system CI job builds the artifact and runs
these tests explicitly. Missing runtime input is an error in that suite.

## Remaining Windows gates

The complete dependency and acceptance plan is in
[`docs/windows-arm64-plan.md`](../docs/windows-arm64-plan.md). A Windows boot
claim additionally requires a frozen firmware/ACPI platform, working PCI and
storage drivers, display/input, the selected Windows media, and the Secure
Boot/TPM profile. The own Windows agent, file transfer, persistent disks,
snapshot format, system JIT, and UI integration follow their respective gates.
No Windows binaries, installer bypasses, or QEMU runtime are included.

## Source and licensing

`patches/0001-system-machine.patch` modifies the exact upstream revision in
`source-lock.json`. The kwemu modifications and new Zig runtime sources carry
**GPL-2.0-or-later** headers. The corresponding upstream source is
[pithings/unkernel](https://github.com/pithings/unkernel); the complete GPL v2
text is in [`COPYING`](COPYING). The reproducible source preparation is an
equivalent source patch workflow to maintaining a separate upstream fork.

The Rust host, build orchestration, and Rust tests retain this repository's
MIT OR Apache-2.0 licensing. The `system/` source bundle is excluded from the
published Rust crate. GPL Wasm binaries and guest OS images are build artifacts,
not committed repository files. No QEMU implementation code is copied here.
