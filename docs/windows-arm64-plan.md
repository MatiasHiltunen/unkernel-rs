# Windows ARM64 through unkernel's own Wasm runtime

Status: implementation proposal, researched 2026-12-08. Windows execution is not implemented by this document.

Implementation is underway in the standalone ARM64 bring-up runtime. See the
[implementation status](windows-implementation-status.md) for completed code,
validation, and remaining gates, and [build instructions](../system/README.md)
to run it. The Windows boot acceptance gates are still open.

## Decision and scope

Add an independent AArch64 **full-system execution mode** to kwemu and host it in Wasmtime from `unkernel-rs`. Reuse ARM64 decoding, interpretation, Wasm emission, and the host compilation/cache machinery where their contracts permit it. Boot Microsoft's existing ARM64 firmware-facing boot chain and Windows kernel binaries. Windows itself supplies NT system calls, process management, filesystems, and security behavior.

QEMU is permitted only as a developer reference, debugger, and differential-test oracle. Production artifacts, startup, CPU execution, devices, guest management, and snapshots must work without a QEMU executable or library. Do not introduce QEMU Guest Agent. Do not nest a system emulator inside the existing Linux guest. A reference-derived device interface or EDK2 firmware platform does not imply a QEMU runtime dependency.

The first product target is one pinned Windows 11 ARM64 build, with two vCPUs, an 8 GiB engineering configuration, a sparse virtual disk of at least 64 GiB, basic display/input, native ARM64 command execution, and persistent storage. Select the exact supported Windows build and media hashes in W01; do not silently follow a changing download URL. Linux x86-64 is the first development host, followed by Linux ARM64, macOS ARM64, and Windows hosts. Host expansion is a verification gate, not a change to the guest architecture.

Initial CPU and firmware bring-up can use one vCPU and a development firmware configuration. The Windows 11 release profile must separately pass the selected build's resource and security checks, including Secure Boot and TPM 2.0. Passing this project's functional tests does not establish Microsoft hardware certification or full graphics compliance. Microsoft's VM requirements and hardware requirements are distinct evidence sources. [S10]

Deferred capabilities are nested Hyper-V/VBS/WSL2, arbitrary physical ARM board images, x64 Windows kernels, GPU acceleration, passthrough, and Linux-style process introspection inside Windows. Each must remain explicitly unavailable until implemented. Windows' own application emulation can be evaluated later; initial correctness tests use ARM64 programs.

## 1. Audited baseline

| Component | Revision examined | Finding |
|---|---|---|
| `unkernel-rs` UI base | `da1cb49b245f34e15818a890c465e34c6c8c0f22`, branch `feat/perf-zero-copy-ui-vulkan` | Native UI, Wasmtime host, Linux task scheduler, and existing device/host services form the integration base. |
| Runtime pinned by that host | `0.3.0-261130-3ef745b`; upstream `3ef745b6d1bbe3c0af1f96cb0ed5591bf7ea2d56` | ARM64 EL0 emulation, Wasm Linux kernel, seccomp and ptrace architecture support. |
| Upstream current source | `8a09fc177abc18a8b5b92dba0ddb2f1ee2a0ae2f` | Same seccomp configuration and relevant architecture hooks; examine later changes explicitly when selecting a fork base. |
| Wasmtime | `48.0.10` | New system runtime needs a separate memory/runtime profile and shared-memory resource accounting. |

The implementation branch should start from the UI branch, as requested. Keep the existing OCI repair separate. This plan has no dependency on merging that repair: Windows uses boot media and system disks, not the Linux OCI rootfs path.

### 1.1 How upstream actually handles Linux syscalls and seccomp

The architecture patch implements this sequence:

1. `kwemu` encounters an ARM64 `SVC` and returns `KW_EV_SYSCALL`.
2. The Wasm Linux kernel's `do_syscall()` reads the ARM64 syscall number from x8 and saves the original first argument.
3. It calls Linux's generic syscall-entry helper and checks its result.
4. If entry processing permits the call, it invokes the generated Linux syscall table; otherwise it preserves the result supplied by seccomp or tracing.
5. It runs the normal syscall-exit path, including applicable tracing and signal work.

The port selects `GENERIC_ENTRY`, `HAVE_ARCH_SECCOMP_FILTER`, and the tracing architecture hooks. It reports `AUDIT_ARCH_AARCH64` and supplies ARM64 register/argument accessors. Most syscall behavior is compiled Linux code; architecture-dependent signal frames, memory interfaces, and register conversion are supplied by the port. [S2]

Seccomp is enabled in the shipped configuration. Classic BPF filters execute through Linux's BPF interpreter inside the Wasm kernel; the architecture does not supply a BPF JIT. Linux's per-filter cache can bypass evaluation for calls established to be always allowed. This is separate from the ARM64-to-Wasm application JIT. Disabling general `CONFIG_BPF_SYSCALL` does not disable seccomp filters. The SMP configuration additionally enables a deliberately restricted cgroup-device `bpf()` implementation, not general eBPF support. [S3, S4]

The practical lesson is to preserve actual kernel behavior and the architecture contract it depends on. For Windows machine mode, an `SVC` must enter the emulated architectural exception path and Windows' kernel. It must not be sent through Linux's syscall-number table or Linux seccomp hooks.

#### Evidence, rather than configuration alone

The pinned upstream `kwtest` contains architecture-guarded filtering, syscall and numeric-argument denial, `SIGSYS` trap metadata, kill actions, and strict-mode checks. It also exercises ptrace registers and syscall changes. The pinned release's CI reports successful JIT, interpreter-only, and two-CPU SMP `kwtest` steps. That establishes more than the presence of configuration symbols. [S5, S6]

A separate static ARM64 raw-syscall probe was run successfully through the existing Rust host and its pinned offline runtime on 2026-12-08:

```text
getpid_before=100
prctl_get_seccomp_before=0
prctl_no_new_privs=0
seccomp_set_filter=0
getpid_after=-1
prctl_get_seccomp_after=2
```

The PID before installation is variable. `prctl_no_new_privs=0` is the successful return value from setting `no_new_privs`, not a report that the flag remains zero. A raw syscall result of `-1` here is `-EPERM`, deliberately selected by the filter. The result demonstrates enforcement for this case, not just acceptance of a filter. The [source](research/seccomp-probe.rs) includes an AArch64 audit-architecture guard and returns a failing exit status if the expected behavior is absent; [reproduction instructions](research/README.md) are included.

Do not extend this evidence into untested claims: the upstream TSYNC test uses a single-threaded child; user notification, tracer/filter interaction, and an unprivileged before/after `no_new_privs` permission test need dedicated coverage if advertised. Plain seccomp filters inspect numeric syscall metadata, not pointed-to pathname strings. Strict mode permits raw `exit`, not `exit_group`. [S5, S7]

#### Three independent protection layers

| Layer | Existing Linux behavior | Windows plan |
|---|---|---|
| Guest process policy | Linux seccomp, credentials, namespaces, signals, and other enabled kernel facilities | Actual Windows kernel policy; agent-launched processes can use Windows accounts/tokens and Job Objects as appropriate. Do not claim these are a Linux seccomp equivalent. |
| Guest machine execution | Wasmtime bounds/type checks plus kwemu's user-mode memory model | Wasmtime plus a correct full-system CPU/MMU/device model. Guest physical addresses must never address emulator control state. |
| Host resource policy | Scoped files/mounts, network policy, budgets, optional Linux Landlock and host `no_new_privs` | Preserve those policies in the Windows host adapters, with per-host capability reporting. Guest seccomp does not install a host seccomp policy. |

The host-side boundary is visible in `src/sandbox.rs`; Linux-only capabilities must not silently become cross-platform guarantees. [S8]

## 2. Runtime architecture

### 2.1 Preserve the existing execution mode

Keep the current kernel-host ABI and Linux task scheduling intact. Introduce explicit execution modes:

- **Kernel-host mode:** existing Linux/FreeBSD Wasm kernel plus user-mode kwemu integration.
- **System-machine mode:** a standalone Wasm machine runtime containing the CPU interpreter/JIT, architectural memory translation, interrupts, and device models. Its guest is an ordinary ARM64 firmware/OS binary.

The system runtime owns vCPU state from reset onward. Windows schedules its own processes and threads. The Rust host must not create one Wasmtime Store or host thread for each Windows process, inspect Linux `task_struct`, or invoke `kw_resume` to restore Windows.

In the first deterministic implementation, run vCPUs cooperatively on one host executor with bounded instruction slices. This can present two guest CPUs before parallel host execution is enabled. Add parallel execution only after atomics, memory ordering, interrupts, and stop-the-world behavior pass their gates. One execution context per vCPU remains the model; the existing per-Linux-task scheduler is not reused.

Define a bounded `machine_run(vcpu, budget) -> exit_reason` interface. WFI/WFE and pending host I/O yield to the machine scheduler instead of blocking its sole executor. The scheduler advances virtual events, runs another ready vCPU or waits interruptibly when none can run. Wasmtime epoch interruption covers executing Wasm, not a blocking host callback or a synchronous compiler call.

### 2.2 Implementation ownership and proposed files

These are proposed paths, not existing APIs.

| Location | Responsibility |
|---|---|
| Upstream kwemu fork: `src/system/cpu.zig`, `sysregs.zig`, `exceptions.zig` | Full architectural CPU state, privilege/access rules, exception routing and return. |
| Upstream fork: `src/system/mmu.zig`, `bus.zig`, `clock.zig` | Guest VA-to-PA translation, RAM/MMIO dispatch, virtual time and events. |
| Upstream fork: `src/system/devices/` | GIC/ITS, UART, PCI, storage/network/serial transports, framebuffer, input and TPM interface. |
| Upstream fork: `src/a64/`, `src/emu/`, `src/libkwemu.zig`, `build.zig` | Reuse existing decoding/interpreter/JIT through an explicit execution-mode interface; produce a standalone system Wasm artifact. Preserve the existing Linux-facing ABI wrapper. |
| `unkernel-rs/src/machine/{mod,config,abi,runner,memory}.rs` | System runtime configuration, Wasmtime setup, vCPU run loop, typed address/buffer handling and stop/cancel behavior. |
| `src/machine/{artifacts,storage,net,display,input}.rs` | Verified runtime/firmware assets and capability-limited host I/O adapters. |
| `src/machine/{debug,snapshot}.rs` | Architectural diagnostics and a new machine-state format. |
| `src/backend.rs`, `src/lib.rs`, `src/main.rs`, `src/serve.rs` | Shared lifecycle/capability interface and explicit Windows configuration, preserving current Linux defaults. |
| `src/guest/windows.rs`, `guest/windows-agent/` | Own Windows agent protocol and ARM64 user-mode service; process/stream/ConPTY support. |
| `firmware/UnkernelArmVirt/` in a firmware project/fork | EDK2 platform configuration and board-specific table generation. |
| `tests/system/`, `tools/reference/`, `test-manifests/windows/` | Architecture/device payloads, optional QEMU reference tooling, and artifact manifests. No Windows binaries in Git. |

Keep GPL-derived kwemu changes in an appropriately licensed upstream fork and fetch the resulting pinned Wasm artifact at runtime. The Rust repository's existing licensing boundary forbids committing the GPL kernel bundle or distro images. Apply the same explicit artifact/source provenance to the new runtime and firmware. Do not copy QEMU implementation code into the permissively licensed host as a shortcut. [S1]

Specific reuse seams are `disk.rs::BlockDevice` for byte-addressed backing and COW, and `net.rs` for Ethernet/network policy. `virtio.rs` currently serves the custom Linux `kwvirtio` transport and assumes direct linear-memory addresses; it needs a standard PCI transport and checked guest-physical-address translation for this machine. `ui.rs::run_ui` is tied to `Arc<Vm>` and Linux input mapping; adapt its frame/input interfaces. `kwtty.rs`, `vmi.rs`, `kwshm` and `kwvk` remain guest-specific capabilities, not automatically registered Windows services. [S8]

### 2.3 Narrow host interface

The Wasm machine runtime should implement guest-visible CPU and device state. Host imports expose bounded services such as block I/O on an already-open VM disk, network frames through the configured virtual network, display updates, input events, entropy, and virtual-clock scheduling.

Use typed IDs and checked lengths, not arbitrary host paths or addresses supplied by the guest. Host callbacks must validate ranges before I/O, support cancellation, and avoid unbounded blocking. Completion events feed the virtual interrupt model. Do not make Windows system calls into host imports.

Retain Wasmtime validation and a strict generated-module import allowlist. Cache keys must distinguish execution mode, runtime ABI, feature profile, memory/table width, Wasmtime version, host architecture and relevant engine settings. Authentication of serialized native code remains required.

Version the generated-code ABI as well as the machine ABI. The current `src/jit.rs` linker accepts the existing `env.memory` and `env.table` contract; it is not a generic multi-memory linker. Separate control/RAM memories require coordinated changes to the upstream emitter, Wasm imports, address types, host instantiation and cache identity. Preserve the old contract for Linux modules.

### 2.4 Memory decision: an early blocking spike

The current host explicitly constructs a shared memory32 and limits guest RAM to 2,048 MiB. Its JIT capability negotiation, wait helpers, and some host imports also carry memory32 assumptions. Upstream starts from memory64 and normally lowers the distributable kernel to memory32 while retaining some i64 public pointer signatures. An i64 argument alone therefore does not prove a memory64 runtime. [S8, S9]

Preferred design: a dedicated memory64 system runtime, with guest RAM separated from emulator control data. Use separate memories if the selected Wasmtime/compiler/JIT combination supports the complete required path; otherwise use a protected RAM region with exhaustive GPA-to-backing checks. Reserve address types for `GuestVa`, `GuestPa`, `RamOffset`, and host slices. No implicit truncation or assumption that a guest address equals a Wasm offset is permitted.

W02 must prove shared memory64, atomics, generated-module instantiation, function-table use, and addresses on both sides of 4 GiB on the pinned toolchain. If that path fails, choose either a measured toolchain update or an explicit banked-RAM design in an ADR before proceeding. Raising the Linux memory-limit constant is not an alternative implementation.

Reserve each configured maximum RAM allocation before creating shared memory; do not enforce the limit using observed RSS alone. Account for guest RAM, device buffers, code caches, metadata and concurrent VMs outside `StoreLimits`. Wasmtime 48 documents that its memory-growth limiter is not called for shared memories. Allocate with a fixed maximum and enforce a host-level VM budget. [S20]

## 3. Initial machine contract: `unkernel-arm64-v1`

Adopt a versioned virtual board shaped around one proven ARM64 reference configuration. Freeze its externally observable behavior; do not define it as an unversioned QEMU `virt` machine or whatever `-cpu max` currently exposes. A machine profile is a contract, not a bag of best-effort stubs. QEMU documents both machine-version and CPU-feature variability. [S11]

W01 must produce a machine manifest containing addresses, sizes, IRQs, CPU ID-register values, timer frequency, reset state, firmware hashes, device feature bits, PCI IDs, interrupt routing, disk geometry, NVRAM layout and driver/media hashes.

| Component | Initial implementation decision | Required proof |
|---|---|---|
| CPU | Little-endian AArch64, EL0/EL1, FP/NEON, LSE atomics, explicit feature registers | Differential tests include architectural exceptions, flags, FP state and memory effects. |
| Optional CPU features | Implement only what is honestly advertised; determine PAC/BTI needs from specifications and the selected Windows build | No advertised instruction or protection is replaced by a success stub. |
| MMU | AArch64 stage-1 translation for the chosen profile; start with 4 KiB granules and supported block/page mappings | TTBR/TCR/MAIR/SCTLR, access permissions, XN, faults, ASIDs and invalidation tested. |
| RAM | Engineering profile 8 GiB with a 64-bit physical map | Exercise high physical addresses and distinguish RAM holes/MMIO from backing offsets. |
| Interrupts | GICv3 distributor, redistributors, CPU interface, and selected PCI interrupt route | SGI/PPI/SPI state, acknowledgment/EOI and interprocessor delivery; include ITS/MSI unless reference tests prove the chosen drivers work with a simpler route. |
| Time | Architected counter/timers with fixed documented frequency | Deadline, masking, WFI wakeup, pause/resume and clock monotonicity tests. |
| Power/SMP | Declared PSCI version and conduit | CPU_ON/OFF, affinity queries, reset/off and unsupported-call responses. |
| Firmware | Pinned EDK2 AArch64 build, with an explicit UnkernelArmVirt platform configuration | UEFI shell, persistent variables, GOP, boot/runtime services and correct handoff. |
| Discovery | UEFI + matching ACPI/SMBIOS; implement firmware-facing FDT/config data if the chosen EDK2 build consumes it | Firmware and OS enumerate the same memory, CPUs, interrupts, buses and devices. |
| Storage | Initial candidate: modern virtio-blk PCI with a pinned, signed ARM64 Windows driver | Firmware, WinPE, installed Windows and recovery image all access the same controller. |
| Networking | Initial candidate: virtio-net PCI plus the host's policy-controlled network | ARM64 driver availability, DHCP/DNS/basic TCP and denied destinations tested. |
| Agent channel | Initial candidate: virtio-serial plus own protocol and Windows service | Verify an appropriate signed ARM64 transport driver before freezing it. |
| Display | Linear GOP framebuffer, adapter into existing native UI | Boot display and desktop frame capture; no implied Direct3D acceleration. |
| Input | XHCI and USB HID subset proven sufficient for keyboard/pointer | Enumeration, event delivery, reset and reconnect tests. |
| Windows 11 security | UEFI Secure Boot and independent TPM 2.0 device/backend | Pin the TPM MMIO interface (TIS/CRB), ACPI start method, interrupt/presence interfaces and per-VM state contract in W01. Verify enforcement, provisioning and consistent persistent state; no setup bypass counts as acceptance. |

The candidate PCI storage/network/serial choices must be confirmed in W01. If a necessary ARM64 driver is unavailable or unsuitable, select and prove a different controller before writing that device model. The Windows ARM64 QEMU guide is useful feasibility evidence for PCI virtio storage/network, linear display, and USB input; it is not a specification for the new runtime. [S12]

### Firmware details that cannot be deferred until Windows boots

The EDK2 configuration and emulated board must agree about reset execution level, memory map, PSCI conduit, flash/variables, PCI configuration space and interrupts. Build an own platform configuration from the fixed contract. During investigation a pinned reference firmware is useful only when its required interfaces are reproduced exactly.

Generate matching ACPI tables: FADT, MADT, GTDT, DSDT/SSDT, MCFG and applicable debug, graphics and TPM tables. Confirm checksums, addresses and interrupt descriptors. Windows obtains the ACPI root through UEFI; a Linux-style device tree alone is insufficient. Verify `ExitBootServices` and UEFI runtime-service mapping changes explicitly. [S13, S14]

Do not assume reading a disk in the UEFI shell proves the Windows kernel has a storage driver. Provision ARM64 boot-critical drivers in the selected WinPE image and installed/recovery images, then test access after firmware boot services end. [S15]

### Security features and nested virtualization

Implement the architectural features advertised by the selected profile, including PAC keys/authentication/failure behavior if PAC is exposed. Windows uses pointer-authentication instructions, but the exact boot requirement must be established for the pinned build. Do not inherit the old user-mode engine's hint/NOP treatment for an advertised protection. QEMU's `pauth-impdef=on` is an implementation-defined noncryptographic reference algorithm, not a Windows requirement or a production security design. [S16, S17]

Use an independent TPM implementation rather than writing cryptography. W01/W02 should investigate a bounded Wasm component based on an established TPM 2.0 implementation, such as Microsoft's reference code, and measure its crypto/runtime/persistence requirements. A successful Wasm port is not assumed. This is a release blocker with its own owner; if a native isolated helper is proposed instead, record that changed host boundary explicitly before adopting it. No QEMU TPM backend is required. [S18]

The concrete candidate is one separate TPM Wasm instance/memory per VM, serialized command execution, and only entropy, clock and durable per-VM state capabilities. The reference command core is not itself a complete device and is not reentrant. Implement the chosen MMIO locality/status/cancel/reset protocol; match its ACPI TPM2 table and `MSFT0101` identification; integrate EDK2 TCG2 measurement/event logs and the selected physical-presence interface. Prove this complete path, rather than only compiling the TPM library. [S23]

Secure Boot also requires protected PK/KEK/db/dbx storage. A raw guest-writable variable flash can bypass authenticated-variable checks. W01/W02 must choose a protected firmware-variable service with authenticated updates and no raw guest-writable path to security state, or explicitly expand the machine to emulate the secure firmware environment required by the selected EDK2 platform. Test this boundary against guest kernel access; do not infer it from a successful signed boot. The host authenticates reset firmware, while firmware policy validates loaded EFI images. [S22]

The initial guest does not expose a nested virtualization platform. Firmware-startup requirements and PSCI service delivery may still require specific higher-level behavior or traps; establish them in the reference contract. Do not interpret 'EL0/EL1 target' as permission to ignore an HVC/SMC the selected firmware requires. Running Hyper-V/VBS later is a separate architectural milestone.

## 4. Work breakdown and acceptance gates

Every item below is intended to become a small group of reviewable PRs. Keep specification, interpreter correctness, JIT optimization and product integration independently reviewable. Owner labels are roles, not staffing commitments.

### M0 — Freeze a reproducible contract

| ID / owner | Deliverable and dependencies | Acceptance |
|---|---|---|
| **W01 / Platform** | Reference lab, versioned machine manifest, pinned Windows/WinPE/EDK2/driver artifacts, selected CPU feature profile, protected-variable design and complete TPM feasibility record. No dependencies. | Demonstrate both WinPE and an installed reference Windows system using the intended non-bypassed installation path; capture actual ID registers, ACPI tables and devices. Resolve boot-driver and PCI interrupt strategy. Record required security prerequisites and development versus release settings. All downloaded artifacts have provenance and hashes. |
| **W02 / Runtime** | Standalone kwemu/system-runtime skeleton and memory64/addressing spike. Parallel with W01. | Reset-to-test-payload execution works without a Linux kernel. The upstream emitter and Rust linker agree on a versioned single-/multi-memory and table ABI; generated Wasm imports and shared-memory atomics work. Tests cross 4 GiB without aliasing/truncation. Guest physical accesses cannot reach emulator control memory. Host termination interrupts CPU loops. |
| **W03 / Verification** | Baseline Linux regressions and reference-fixture format. Parallel with W01/W02. | Existing Linux JIT/interpreter execution, seccomp enforcement, ptrace boundary tests and SMP remain passing. Reference tests record deterministic seeds, expected state and the specification rule they test. |

**Stop gate:** do not commit to a Windows delivery date until the machine/driver contract and memory representation are demonstrated. If a selected firmware, driver or TPM approach fails, revise that explicit decision rather than adding silent compatibility stubs.

### M1 — Implement architectural CPU and memory semantics

| ID / owner | Deliverable and dependencies | Acceptance |
|---|---|---|
| **W04 / CPU** | System CPU state, reset, privilege checks, ID registers and exception entry/return. Depends W01/W02. | EL1 payload enters EL0, takes SVC/undefined-instruction/data/instruction-abort exceptions, and returns with ERET. PSTATE, SP selection, ESR/FAR/ELR/SPSR and vector selection match expected state. |
| **W05 / CPU-MMU** | ARM stage-1 MMU and bus classification. Depends W04. | Test page and block mappings, both translation bases, permissions, XN/PXN, access flags, ASIDs, TLBI, unaligned/cross-page access, exclusive accesses and physical holes. A fault performs no forbidden read/write or MMIO side effect. |
| **W06 / CPU-Platform** | Architected timer, GICv3 and PSCI with a deterministic event loop. Depends W04; integrates W05. | Bare-metal tests cover masked/pending/active IRQs, EOI, timer PPIs, SGIs, peripheral SPIs, WFI/WFE/SEV and second-CPU startup/reset. Required PCI MSI/ITS behavior is tested before depending on it. |

Implement correctness in the interpreter first. The interpreter is the local reference for later JIT work, but compare both against Arm specifications and independent reference fixtures; a shared bug is not a passing result.

### M2 — Adapt the JIT to full-system state

| ID / owner | Deliverable and dependencies | Acceptance |
|---|---|---|
| **W07 / JIT** | System-mode Wasm lowering and safe exits. Depends W04/W05. | Interpreter and JIT agree on registers, memory, flags and exception metadata for the same payloads. Loads/stores preserve precise faults and MMIO behavior. SVC enters architectural exceptions, never Linux dispatch. |
| **W08 / JIT-SMP** | Cache validity, atomics, barriers and cross-vCPU code invalidation. Depends W06/W07. | Test page remapping, privilege/address-space switches, self-modifying code, IC maintenance, DSB/ISB/TLBI sequences, exclusive monitors, LSE operations and instruction-budget expiration. No stale compiled mapping or skipped interrupt/cancellation boundary. |

A block's validity must account for the relevant execution level, address-space/translation state, feature configuration and physical code-page generations. Encode those dependencies in cache keys or invalidate on change; a guest virtual PC alone is insufficient. Keep the existing Linux mode's fast path and ABI stable. Early Windows bring-up can use validated JIT paths with interpreter fallback for implemented instructions; fallback must not disguise an unimplemented architectural operation.

### M3 — Make the machine boot firmware

| ID / owner | Deliverable and dependencies | Acceptance |
|---|---|---|
| **W09 / Devices** | Board map, UART, flash/variables, required firmware-config transport, PCI ECAM and interrupt routing. Depends W01/W05/W06. | Bare-metal device tests and enumeration agree with the manifest. Unknown accesses produce bounded diagnostics and defined architectural/device behavior, never generic success. |
| **W10 / Firmware** | Reproducible EDK2 platform build and ACPI/SMBIOS generation. Depends W09. | UEFI shell starts; memory map/tables validate; an EFI test program runs; variable changes survive restart; runtime services survive their virtual-address transition. |
| **W11 / Devices** | Boot/storage controller and minimal linear display plus input. Depends W09/W10. | Firmware reads a known file, block read/write/flush semantics pass corruption checks, GOP frame reaches the UI, keyboard/pointer input works. Prove interrupt and reset behavior, not only enumeration. |

**Gate:** boot the same firmware without QEMU and without a Wasm Linux kernel. Add a native ARM64 test kernel or small bare-metal OS payload for MMU, interrupt and device integration before debugging opaque Windows failures.

### M4 — Reach Windows PE, then installed Windows

| ID / owner | Deliverable and dependencies | Acceptance |
|---|---|---|
| **W12 / Windows-Platform** | ARM64 WinPE preparation and boot with required drivers. Depends W07/W10/W11. | Reach a WinPE command session after `ExitBootServices`, obtain a recognizable command result and read/write the target disk. Collect exceptions and device accesses at the first divergence from the reference. |
| **W13 / CPU-SMP** | Stable two-vCPU machine execution. Depends W06/W08; can run alongside W12. | Both CPUs online; scheduler/lock, atomic, timer, interprocessor and TLB-shootdown stress pass. First validate cooperative vCPU scheduling; parallel host execution is a later measured optimization. |
| **W14 / Windows-Platform** | Installed GPT/ESP Windows disk, provisioning and reboot lifecycle. Depends W12/W13 and the subset of W15 required by the installation path proven in W01. | Boot with installation media removed; ten cold boots and ten clean reboots complete with persistent-file hashes intact. Exercise memory above 4 GiB, native ARM64 process/thread creation, file I/O and network-independent services. An ARM64 program must handle a deliberate access violation through SEH and resume correctly; test blocking I/O and asynchronous cancellation/completion under interpreter and JIT. Record the exact Windows build. |
| **W15 / Firmware-Security** | Secure Boot, protected variables and independent TPM 2.0 component with persistent state. Feasibility starts W01; implementation depends W10. | Valid signed EFI images execute; invalid/revoked images and unauthorized security-variable updates are rejected. Direct guest attempts to alter backing security state fail; authorized updates survive restart. Separately, the host rejects a mismatched pinned firmware artifact. TPM enumeration, provisioning, measurements/event logs, command cancellation and restart persistence pass. Windows reports the intended security state. No requirement bypass is accepted. |

The repeat counts above are proposed minimum smoke gates, not statistical reliability claims. Record failures as minimized architectural or device fixtures. WinPE is a boot/deployment milestone, not a substitute for installed Windows qualification or Microsoft's validation tools. [S15]

### M5 — Integrate the existing CLI and UI

| ID / owner | Deliverable and dependencies | Acceptance |
|---|---|---|
| **W16 / Rust-API** | Backend/capability interface, explicit system-machine config and pinned artifact lifecycle. Skeleton can start W02; completion depends W14. | Existing Linux CLI/API defaults remain compatible. Windows options reject unsupported combinations before boot. No OCI rootfs is treated as a bootable Windows disk. A configured Windows VM starts with no QEMU installed. |
| **W17 / Windows-Agent** | Own ARM64 Windows service and bounded, versioned control protocol. Protocol starts early; depends on W01 transport choice and W14. | Readiness, process creation, arguments, cwd, environment, output, exit code, timeout and process-tree cleanup tested. Service execution identity is explicit. No arbitrary host file access is exposed. |
| **W18 / Windows-Agent** | Separate captured/streaming `CreateProcessW` pipes and interactive ConPTY sessions. Depends W17. | Pipe mode preserves binary stdin/stdout/stderr separately, including backpressure and EOF. ConPTY mode handles its UTF-8 terminal stream (merged terminal output), resize, cancellation and disconnect. `wrap-mcp` uses pipes and keeps protocol stdout separate from diagnostics. GUI/desktop interaction does not assume service Session 0 is the logged-in user session. |
| **W19 / Rust-UI** | Backend-neutral frame source and input sink. Starts W11, completes W14. | Existing native UI displays Windows, forwards input, and reports unsupported GPU capabilities honestly. Linux framebuffer/evdev paths continue to work. |
| **W20 / Files-Network** | File transfer, network adapter and explicit workspace semantics. Depends W17 and proven PCI transport drivers. | Transfer/hash/rename/large-file tests pass; host network policy is enforced. Validate Windows reparse points, drive/UNC paths and alternate data streams against the transfer policy. Initially advertise transfer only. Shared folders and `:ro`/`:cow`/diff/commit semantics require their own adapter and contract tests before becoming available. |

Microsoft's ConPTY API provides the Windows pseudoconsole primitive, but the service/protocol, process lifetime and streaming behavior still belong to this implementation. [S19]

### M6 — Persistence, performance and release qualification

| ID / owner | Deliverable and dependencies | Acceptance |
|---|---|---|
| **W21 / Storage** | Immutable base disk plus disposable overlays and transactional VM state. Starts W11, completes W14/W15. | Discard leaves the base unchanged; flush/crash/restart tests preserve the documented disk guarantees. Disk, firmware variables and TPM state have one lifecycle; independent rollback is rejected or explicitly handled. |
| **W22 / Snapshot** | New full-machine snapshot format. Depends W08/W13/W15/W21. | Capture all vCPUs, RAM, interrupt/timer/device state and pending I/O consistently. Restore validates machine/firmware/CPU/ABI compatibility and decoded sizes/budgets, rebuilds disposable translation caches, and resumes without duplicated/lost writes or stuck timers. Host handles, paths and authority are rebound only from current local grants. Specify reconnection/loss behavior for external TCP and agent sessions. Existing `.ukram` is not accepted as a Windows snapshot. |
| **W23 / Runtime-Security** | Host resource limits, import/device fuzzing and termination under load. Design starts W02 and gates every phase; completion depends W16/W20. | Malformed DMA/virtqueue/MMIO requests cannot access outside guest RAM or granted host resources. CPU loops, WFI waits and slow host I/O are cancellable. Bound shared memory, JIT source size, outstanding compiles, native-cache and device allocations. Compilation admission/worker handling must preserve responsiveness because epochs do not interrupt `Module::new`. Validate network/file denial cases on each host. |
| **W24 / Performance** | Measured optimization of known-correct execution. Depends W14/W18. | Publish cold boot, warm launch, command latency, CPU workload, disk throughput, memory use and pause time. Each optimization preserves interpreter/JIT equivalence and Linux regressions. Use measured budgets fixed in W01/W02, not an assumed subsecond Windows boot target. |
| **W25 / Release** | Host matrix, adjacent Windows servicing build, docs and feature reporting. Depends W15–W24 for advertised capabilities. | First release works on the declared host matrix with QEMU absent; pinned offline artifacts reproduce the result. Run Windows update/reboot, long process/IO stress and signed-driver checks. Deferred features remain disabled and documented. |

Snapshots and shared folders can be excluded from an earlier experimental release if its capability report and documentation say so. They are required before advertising parity with the existing Linux features. The Windows 11 security-profile gate is separate from that feature-parity decision.

## 5. QEMU's exact development role

Put reference tooling under `tools/reference/`, behind an explicit developer command. It may invoke pinned QEMU binaries to collect fixtures; normal build, package, fetch, boot, exec, UI and restore commands may not.

Capture:

- CPU registers and memory at named firmware/OS checkpoints through GDB.
- Instruction, system-register and MMIO traces around the first failure.
- ACPI/SMBIOS tables, device enumeration, feature negotiation and firmware variables.
- Small bare-metal instruction, fault and device payload results.
- Firmware/WinPE/installed-Windows milestone logs and test image hashes.

QEMU documents GDB inspection and its emulated platform interfaces. Use the architecture specification to resolve disagreement; QEMU is an independent implementation, not the authority for all behavior. [S11, S21]

The comparison protocol should record initial CPU state, page tables, input bytes, virtual time, interrupts, memory writes, resulting registers and exception metadata. Normalize undefined/implementation-defined fields according to the chosen profile. Compare short deterministic payloads instruction-by-instruction; compare Windows at named milestones, not an unrealistic whole-desktop lockstep.

A successful trace from one boot does not prove unused instructions, fault paths, resets, SMP ordering or updates. Seed fuzz/property tests from traces, then deliberately exercise negative cases. Do not derive production PAC/security semantics from a reference's convenience settings.

Package verification must inspect runtime dependencies and launch the release smoke test in an environment without QEMU. Reference snapshots are never a production bootstrap mechanism. Windows media, machine-memory dumps and proprietary driver packages remain local/pinned fixtures rather than committed source artifacts.

## 6. Capability and validation matrix

| Capability | First gate | Negative/regression test |
|---|---|---|
| Architectural CPU/MMU | W04/W05 | Illegal access, incorrect EL, permission/XN fault, high-address truncation, cross-page partial side effects. |
| JIT | W07/W08 | Faulting block, changed mapping, modified code, feature/privilege switch, budget expiration. |
| SMP | W13 | Lost SGI, wrong EOI, exclusive-monitor conflict, TLB shootdown race, cancellation while another CPU runs. |
| Firmware/boot | W10/W12 | Invalid ACPI/checksum, lost variables, mismatched device ID, boot-service/runtime transition. |
| Storage | W11/W14/W21 | Malformed descriptor, out-of-range DMA, flush failure, abrupt stop, discard touching base. |
| Security configuration | W15 | Invalid signature, broken TPM persistence, disk/TPM rollback mismatch, falsely advertised CPU protection. |
| Process execution | W17/W18 | Quoting, Unicode, cwd/env, large/binary streams, cancellation, child-process leakage, disconnected client. |
| Host isolation | W23 | Access outside grants, denied network destination, resource exhaustion, malformed guest buffers. |
| UI | W19 | Pixel layout/resolution change, input reset, unavailable GPU feature, continued Linux UI behavior. |
| Snapshot | W22 | Interrupted I/O, CPU/ABI mismatch, corrupt data, stale JIT state, timer/TPM/NVRAM inconsistency. |

Maintain three evidence labels in CI and docs: **implemented**, **configured**, and **verified on a named build/profile**. A feature flag or available generic implementation is not a verification result. The seccomp audit demonstrates why these distinctions matter.

## 7. Immediate implementation queue

Start the following in parallel, with no Windows production claim:

1. **Platform engineer:** W01 reference manifest and repeatable WinPE/installed-image preparation. Resolve drivers, PCI interrupt route, firmware entry level/conduit and CPU feature requirements first.
2. **Runtime engineer:** W02 standalone Wasm machine ABI, memory64/JIT spike, protected guest RAM and cancellation. Keep the current Linux runtime untouched.
3. **CPU/JIT engineer:** W04 architectural state/exception design, then W05 MMU tests. Reuse decoder/ALU operations through explicit mode-specific hooks.
4. **Verification engineer:** W03 deterministic fixtures and a preserved Linux baseline, including the observed seccomp behavior.

The first review checkpoint requires W01–W03 results and the W04 interface design. It decides the exact board/firmware profile, memory representation, artifact ownership, independent TPM route and first supported Windows build. Then sequence CPU/MMU, JIT parity and devices toward UEFI and WinPE. Estimate calendar delivery after that checkpoint from measured compiler/runtime constraints and confirmed device scope; the present evidence does not justify a reliable date.

## 8. Research limitations and open decisions

- Windows, WinPE and firmware were not booted in this research turn. W01 is an implementation gate, not completed work.
- The live Linux probe establishes one enforced filter on the pinned Rust runtime. Upstream CI supplies broader test evidence; this session did not rerun the full upstream kernel suite.
- Shared memory64 plus the complete generated-code/table/atomic path requires W02 validation. Current Wasmtime support alone is not proof that all existing host glue works unchanged.
- Driver availability/signing, PCI interrupt mode, PAC negotiation and the independent TPM build are explicit early decisions. Resolve them before treating the proposed board as frozen.
- No Windows kernel source port or NT syscall reimplementation is planned. The complete system execution environment lets Windows supply its own kernel behavior.
- This document changes documentation and retains a research probe only; it does not add a Windows runtime, firmware, drivers or guest agent.

## Sources

- **S1 — Repository base and licensing/integration instructions:** [UI base](https://github.com/MatiasHiltunen/unkernel-rs/tree/da1cb49b245f34e15818a890c465e34c6c8c0f22), [AGENTS.md](https://github.com/MatiasHiltunen/unkernel-rs/blob/da1cb49b245f34e15818a890c465e34c6c8c0f22/AGENTS.md).
- **S2 — Pinned Linux architecture implementation:** [Wasm architecture patch](https://github.com/pithings/unkernel/blob/3ef745b6d1bbe3c0af1f96cb0ed5591bf7ea2d56/kernel/patches/linux/wasm-add-the-Wasm-WebAssembly-architecture.patch), [generic Linux entry at the pinned base](https://github.com/gregkh/linux/blob/7595a62d45ee1a2297eafa5f2ef5d0a45142d84d/include/linux/entry-common.h), [kwemu contract](https://github.com/pithings/unkernel/blob/3ef745b6d1bbe3c0af1f96cb0ed5591bf7ea2d56/include/kw_emu.h).
- **S3 — Enabled kernel configuration:** [pinned defconfig/SMP fragment](https://github.com/pithings/unkernel/blob/3ef745b6d1bbe3c0af1f96cb0ed5591bf7ea2d56/kernel/patches/linux/wasm-add-kw_defconfig.patch), [current-main configuration](https://github.com/pithings/unkernel/blob/8a09fc177abc18a8b5b92dba0ddb2f1ee2a0ae2f/kernel/patches/linux/wasm-add-kw_defconfig.patch).
- **S4 — Restricted cgroup BPF:** [BPF_CGDEV_ONLY patch](https://github.com/pithings/unkernel/blob/3ef745b6d1bbe3c0af1f96cb0ed5591bf7ea2d56/kernel/patches/linux/bpf-add-BPF_CGDEV_ONLY-a-bpf-2-for-cgroup-device-fil.patch).
- **S5 — Upstream regression tests:** [pinned kwtest.c, seccomp_checks and ptrace_checks](https://github.com/pithings/unkernel/blob/3ef745b6d1bbe3c0af1f96cb0ed5591bf7ea2d56/guest/src/test/kwtest.c).
- **S6 — Observed test execution:** [pinned release build/test job](https://github.com/pithings/unkernel/actions/runs/46428360063/job/141881243306), [release workflow](https://github.com/pithings/unkernel/blob/3ef745b6d1bbe3c0af1f96cb0ed5591bf7ea2d56/.github/workflows/release.yml).
- **S7 — Linux filter semantics:** [Linux seccomp documentation](https://docs.kernel.org/userspace-api/seccomp_filter.html), [pinned seccomp implementation](https://github.com/gregkh/linux/blob/7595a62d45ee1a2297eafa5f2ef5d0a45142d84d/kernel/seccomp.c), [strict ABI](https://github.com/gregkh/linux/blob/7595a62d45ee1a2297eafa5f2ef5d0a45142d84d/include/asm-generic/seccomp.h).
- **S8 — Current Rust coupling:** [host.rs](https://github.com/MatiasHiltunen/unkernel-rs/blob/da1cb49b245f34e15818a890c465e34c6c8c0f22/src/host.rs), [jit.rs](https://github.com/MatiasHiltunen/unkernel-rs/blob/da1cb49b245f34e15818a890c465e34c6c8c0f22/src/jit.rs), [sandbox.rs](https://github.com/MatiasHiltunen/unkernel-rs/blob/da1cb49b245f34e15818a890c465e34c6c8c0f22/src/sandbox.rs), [display.rs](https://github.com/MatiasHiltunen/unkernel-rs/blob/da1cb49b245f34e15818a890c465e34c6c8c0f22/src/display.rs), [kernel_wait.rs](https://github.com/MatiasHiltunen/unkernel-rs/blob/da1cb49b245f34e15818a890c465e34c6c8c0f22/src/kernel_wait.rs).
- **S9 — Upstream build/runtime model:** [kernel documentation](https://github.com/pithings/unkernel/blob/8a09fc177abc18a8b5b92dba0ddb2f1ee2a0ae2f/.agents/kernel.md), [freestanding library](https://github.com/pithings/unkernel/blob/8a09fc177abc18a8b5b92dba0ddb2f1ee2a0ae2f/src/libkwemu.zig), [build targets](https://github.com/pithings/unkernel/blob/8a09fc177abc18a8b5b92dba0ddb2f1ee2a0ae2f/build.zig).
- **S10 — Windows resource/security requirements:** [Windows 11 requirements](https://learn.microsoft.com/en-us/windows/whats-new/windows-11-requirements), [minimum hardware specification entry point](https://learn.microsoft.com/en-us/windows-hardware/design/minimum/minimum-hardware-requirements-overview).
- **S11 — Reference platform versioning:** [QEMU ARM virt](https://www.qemu.org/docs/master/system/arm/virt.html).
- **S12 — Windows ARM64 reference feasibility:** [virtio-win Windows ARM64 guide](https://virtio-win.github.io/Knowledge-Base/Windows-arm64-vm-using-qemu.html). Its convenience installation bypasses are not release acceptance criteria for this plan.
- **S13 — Firmware interfaces:** [Microsoft UEFI requirements](https://learn.microsoft.com/en-us/windows-hardware/drivers/bringup/uefi-requirements-that-apply-to-all-windows-platforms).
- **S14 — Platform discovery:** [Microsoft ACPI tables](https://learn.microsoft.com/en-us/windows-hardware/drivers/bringup/acpi-system-description-tables).
- **S15 — ARM image/driver preparation:** [Windows on Arm manufacturing](https://learn.microsoft.com/en-us/windows-hardware/manufacture/desktop/arm64-device-manufacturing?view=windows-11), [WinPE introduction](https://learn.microsoft.com/en-us/windows-hardware/manufacture/desktop/winpe-intro?view=windows-11).
- **S16 — Windows ARM pointer authentication:** [Microsoft return-address protection explanation](https://devblogs.microsoft.com/oldnewthing/20220819-00/?p=107020).
- **S17 — Reference CPU feature behavior:** [QEMU A-profile emulation](https://www.qemu.org/docs/master/system/arm/emulation.html).
- **S18 — Independent TPM candidate:** [Microsoft TPM 2.0 reference implementation](https://github.com/microsoft/ms-tpm-20-ref). A suitable Wasm port remains to be demonstrated.
- **S19 — Interactive Windows terminals:** [Microsoft ConPTY session creation](https://learn.microsoft.com/en-us/windows/console/creating-a-pseudoconsole-session).
- **S20 — Shared-memory resource accounting:** [Wasmtime 48.0.10 ResourceLimiter at its recorded commit](https://github.com/bytecodealliance/wasmtime/blob/0a4c15b6890cc1aaa28d97e1a560b2dbd21dbd6d/crates/wasmtime/src/runtime/limits.rs).
- **S21 — Reference debugging:** [QEMU GDB interface](https://www.qemu.org/docs/master/system/gdb.html).
- **S22 — Secure-variable boundary:** [Microsoft Secure Boot guidance](https://learn.microsoft.com/en-us/windows-hardware/design/device-experiences/oem-secure-boot).
- **S23 — Complete TPM integration:** [Microsoft TPM library architecture](https://github.com/microsoft/ms-tpm-20-ref/blob/main/docs/architecture/Library.Architecture.md), [Windows TPM ACPI profile](https://learn.microsoft.com/en-us/windows-hardware/test/hlk/testref/trusted-execution-environment-acpi-profile). Validate the pinned Windows build against current protocol requirements rather than assuming this older platform profile is exhaustive.
