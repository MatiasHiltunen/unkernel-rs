# System-machine memory and execution boundary

Status: implemented for the ARM64 bring-up profile. The production Windows
profile and system JIT remain separate acceptance gates.

## Decision

Use a new machine ABI and a fixed-size, nonshared Wasm memory64 in one Wasmtime
Store. Schedule up to two guest CPU contexts cooperatively. Keep the existing
Linux runtime, memory32 host assumptions, shared-memory scheduler, and JIT ABI
unchanged.

Partition memory into three host-selected ranges:

| Wasm backing | Guest physical mapping | Access |
|---|---|---|
| First 64 MiB | None | Emulator control, CPU state, stack, tables |
| Configured 16..8192 MiB after control | `0x40000000` onward | Guest RAM |
| Page-aligned region after RAM | `0x0` onward | Optional read-only firmware ROM |

Guest VA, guest PA, and Wasm backing offsets are distinct. CPU loads/stores,
instruction fetches, page-table walks, exclusive operations, and device DMA
must resolve complete ranges through `system/memory.zig`. Host debug and image
loading use checked `GuestPa` translation too. Overflow and cross-region
accesses fail before creating a host slice or performing a write.

## Why one memory initially

Wasmtime 48 supports multiple memories and memory64. Its memory64/table64 path
was exercised with fixed 8 GiB plus control backing, a generated module linked
through table64, high-address loads/stores, and atomic operations. This is not a
Wasmtime limitation.

The reused Zig interpreter currently uses ordinary pointers into its linear
memory. Splitting guest RAM into another memory requires coordinated changes
to all interpreter memory operations, the emitter, and generated-module
imports. The protected-region alternative in W02 lets architectural semantics
be tested now while retaining one checked address conversion boundary. The
system executor bypasses the legacy Sv48 TLB fast paths; accidental use of the
legacy walker in this build is a compile error.

This boundary relies on the system bus implementation. Wasmtime's outer
memory bounds alone do not distinguish guest RAM from emulator control data.
That distinction must remain covered by guest-executed tests when adding a
JIT, device DMA, caches, or new instruction families.

## Cooperative CPUs and interruption

Nonshared Wasmtime Memory belongs to one Store. All CPU contexts in this
profile therefore execute in that Store. A Windows thread does not create a
Store or a host thread. Per-CPU instruction slices yield on WFI/WFE and power
management exits; the scheduler checks readiness again after event delivery.

Exclusive monitors are conservatively cleared when execution moves between
guest CPUs. This allows spurious store-exclusive failure and prevents another
CPU's intervening write from escaping monitor invalidation. Parallel host
execution requires shared backing, atomic operations, a memory-ordering model,
and additional concurrency tests before this policy can change.

The host reserves configured memory before allocating it, including private
control/ROM regions and explicit host overhead. A shared `MachineBudget` limits
concurrent reservations. Wasmtime's ordinary-memory limiter additionally
enforces fixed maximum pages, table elements, and instance count. Fuel and an
epoch deadline apply to calls into the runtime. No blocking host device I/O is
present in this profile. `Module::new` is synchronous; compiler cancellation
and more precise native-code accounting remain W23 work.

## JIT gate

The existing Linux JIT expects EL0/Sv48 translations and kernel-controlled
state. The system build explicitly disables it. Its replacement must prove
the same high-address, fault precision, page permission, code invalidation,
MMIO, atomic, and control-memory tests as the reference executor, with a
versioned generated-code contract. A successful isolated table64 probe does
not establish that this complete system JIT path exists.

## Source ownership

The standalone runtime is an explicit GPL-2.0-or-later patch set against a
pinned upstream tree, built outside the Rust crate. The source lock records
the original commit, patch hash, and resulting tree. Rust host code remains
MIT OR Apache-2.0. No GPL runtime binary, Windows media, or QEMU implementation
is committed.
