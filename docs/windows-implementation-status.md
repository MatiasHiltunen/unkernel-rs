# Windows ARM64 implementation status

The implementation branch is based on the UI branch revision
`da1cb49b245f34e15818a890c465e34c6c8c0f22`, with the accepted Windows plan on top.
It introduces a runnable standalone machine, not a Windows boot claim.

## Implemented code

| Area | Current behavior |
|---|---|
| Runtime artifact | Pinned upstream kwemu plus a separately licensed source patch set; Zig 0.16.0 builds a standalone memory64 Wasm module. |
| Rust host | `machine::Machine`, `MachineConfig`, `MachineBudget`, typed guest physical addresses, versioned ABI, fixed memory limits, fuel and wall deadlines. |
| CPU | Upstream integer/FP/NEON/crypto/LSE instruction semantics with new privileged EL0/EL1 state, banked SPs, PSTATE/DAIF/PAN, system-register access checks and exception vectors. |
| Exceptions | SVC enters EL1; ERET restores the guest context. Undefined instructions, BRK, permission/translation/physical/alignment faults and IRQ/FIQ are delivered inside the guest machine. |
| MMU and bus | 4 KiB stage-1 tables, TTBR0/TTBR1, page/block descriptors, access/table permissions, AF, XN/PXN, PAN, ASID metadata and checked RAM/ROM/MMIO/DMA ranges. |
| Memory64 | Up to 8 GiB guest RAM, protected emulator backing, actual guest instructions accessing addresses above 4 GiB without low-address aliasing. |
| Interrupts | GICv3 wired profile with two redistributors, SGI/PPI/SPI state, priorities, routing, IAR/EOI/DIR, IRQ/FIQ and no ITS/LPI advertisement. |
| Time and waits | Architected physical/virtual timers, CNTKCTL event stream, cooperative WFI/WFE, SEV/SEVL, deterministic idle event advancement. |
| Power/SMP | Two cooperative guest CPUs; PSCI HVC conduit, CPU_ON/OFF, standby CPU_SUSPEND, affinity and feature queries, system off/reset. |
| Diagnostics | Transmit-only PL011 console, architectural register inspection, instruction/step counts, explicit capability output and bounded serial capture. |
| CLI | `unkernel-rs machine --runtime … --payload …` or `--firmware …`; `--inspect`, runtime digest verification, step/time budgets and JSON reports. |

The [sample ARM64 program](../system/examples/hello.S) prints through UART and
calls PSCI SYSTEM_OFF. It requires no operating-system media or QEMU.

## Relationship to the plan

This completes executable parts of W02–W06 and introduces the host/CLI boundary
from W16. It does **not** close those milestones' full Windows acceptance
criteria. In particular:

- W01 still needs a selected Windows ARM64 build, media hashes, firmware and
  signed-driver profile. No Windows ISO, WinPE image or installed disk was
  available in the workspace.
- W02's protected memory64 reference path works. The existing Linux JIT is
  deliberately disabled for system mode; the complete generated system-code
  path remains W07/W08 work.
- W04's hardware debug model is not implemented. DFR0 is explicitly
  unsupported rather than advertising a reserved or unimplemented DebugVer.
- W05 covers the declared 4 KiB reference profile. Further translation
  features must be implemented and advertised together when required by the
  selected Windows build.
- W06's wired GIC/timer/PSCI behavior is tested with architectural payloads.
  Firmware and Windows interrupt/boot validation, including the selected PCI
  interrupt path, remain open.

## Remaining path to Windows

The next dependent work is to freeze and implement the EDK2/ACPI platform,
complete the Windows-required CPU profile, and add PCI/storage backed by the
selected signed ARM64 driver. That enables the WinPE gate. Installation and
reboot validation then require the selected Windows image and system disk.

Secure Boot with protected variable storage, TPM 2.0, display/input, networking,
the own Windows guest agent, process/ConPTY execution, file transfer, persistent
disk state, snapshots, system JIT, and UI integration retain the acceptance
criteria in the full plan. None is reported as present by this bring-up CLI.

QEMU has no runtime dependency or integration. The source and test workflow
allows independent developer reference comparisons; no QEMU results are
claimed for the architectural tests run in this change.

## Verification

The native system suite exercises CPU, MMU, GIC, UART and actual pair/SIMD
memory instructions, including late faults without partial writes. The Rust
integration suite executes real ARM64 payloads through the compiled Wasm
runtime, covering SVC/ERET, protection faults, high-memory access, two-CPU
startup/event delivery, timer wakeups, PSCI, resource limits and execution
budgets. The legacy native ARM64 and Rust/Linux suites check that the existing
backend remains intact.

Reproduce the architecture and Wasmtime tests with the commands in
[`system/README.md`](../system/README.md). The dedicated
[`system-machine.yml`](../.github/workflows/system-machine.yml) job builds the
pinned source and explicitly runs the artifact-dependent tests.

The [memory decision](decisions/0001-system-machine-memory.md) records the
protected-region design, its limits, and the requirements for a future system
JIT and parallel executor.
