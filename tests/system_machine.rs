//! Architectural integration tests for the standalone system runtime.
//!
//! Run with an explicitly built artifact; missing media is a failure, never a
//! successful skip: UNKERNEL_SYSTEM_RUNTIME=/path/unkernel-machine.wasm
//! cargo test --release --test system_machine -- --ignored --test-threads=1
//!
//! Payloads are ordinary A64 instructions, independent of the runtime's decoder.
//! Encodings follow Arm DDI 0602; representative words were also checked with
//! Zig 0.16's AArch64 assembler. PSCI IDs follow Arm DEN 0022 / Trusted Firmware-A
//! include/lib/psci/psci.h. No QEMU or guest OS image is needed for these tests.

use std::sync::OnceLock;
use std::time::{Duration, Instant};
use unkernel_rs::machine::{
    CONTROL_BYTES, CpuExit, GuestPa, Machine, MachineBudget, MachineConfig, MachineStop, RAM_BASE,
};

const CODE: u64 = RAM_BASE + 0x1000;
const VECTORS: u64 = RAM_BASE + 0x1_0000;
const USER: u64 = RAM_BASE + 0x2_0000;
const DATA: u64 = RAM_BASE + 0x3_0000;
const TABLES: u64 = RAM_BASE + 0x10_0000;
const UART: u64 = 0x0900_0000;
const PSCI_CPU_ON: u64 = 0xc400_0003;
const PSCI_SYSTEM_OFF: u64 = 0x8400_0008;
const HVC: u32 = 0xd400_0002;
const ERET: u32 = 0xd69f_03e0;
const WFI: u32 = 0xd503_207f;
const WFE: u32 = 0xd503_205f;
const SEV: u32 = 0xd503_209f;
const ISB: u32 = 0xd503_3fdf;
const DSB_SY: u32 = 0xd503_3f9f;
const B_SELF: u32 = 0x1400_0000;

// Architectural system-register encoding S3_op1_Cn_Cm_op2, not runtime IDs.
const fn sys(op1: u32, crn: u32, crm: u32, op2: u32) -> u32 {
    (3 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2
}
const SCTLR_EL1: u32 = sys(0, 1, 0, 0);
const TTBR0_EL1: u32 = sys(0, 2, 0, 0);
const TCR_EL1: u32 = sys(0, 2, 0, 2);
const SPSR_EL1: u32 = sys(0, 4, 0, 0);
const ELR_EL1: u32 = sys(0, 4, 0, 1);
const CURRENT_EL: u32 = sys(0, 4, 2, 2);
const ESR_EL1: u32 = sys(0, 5, 2, 0);
const FAR_EL1: u32 = sys(0, 6, 0, 0);
const MAIR_EL1: u32 = sys(0, 10, 2, 0);
const VBAR_EL1: u32 = sys(0, 12, 0, 0);

struct Program {
    base: u64,
    words: Vec<u32>,
}

impl Program {
    fn new(base: u64) -> Self {
        Self {
            base,
            words: Vec::new(),
        }
    }
    fn pc(&self) -> u64 {
        self.base + self.words.len() as u64 * 4
    }
    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }
    fn mov(&mut self, rd: u32, value: u64) {
        // MOVZ Xd, #imm16; three MOVK Xd, #imm16, LSL #16/#32/#48.
        for half in 0..4 {
            let opcode = if half == 0 { 0xd280_0000 } else { 0xf280_0000 };
            self.emit(opcode | (half << 21) | (((value >> (half * 16)) as u32 & 0xffff) << 5) | rd);
        }
    }
    fn add(&mut self, rd: u32, rn: u32, imm: u32) {
        assert!(imm < 4096);
        self.emit(0x9100_0000 | (imm << 10) | (rn << 5) | rd);
    }
    fn mrs(&mut self, rd: u32, register: u32) {
        self.emit(0xd520_0000 | (register << 5) | rd);
    }
    fn msr(&mut self, register: u32, rn: u32) {
        self.emit(0xd500_0000 | (register << 5) | rn);
    }
    fn set_sys(&mut self, register: u32, value: u64) {
        self.mov(7, value);
        self.msr(register, 7);
    }
    fn ldr(&mut self, rt: u32, rn: u32) {
        self.emit(0xf940_0000 | (rn << 5) | rt);
    }
    fn str(&mut self, rt: u32, rn: u32) {
        self.emit(0xf900_0000 | (rn << 5) | rt);
    }
    fn branch(&mut self, target: u64) {
        let delta = target as i64 - self.pc() as i64;
        assert!(delta & 3 == 0 && (-(1 << 27)..(1 << 27)).contains(&delta));
        self.emit(0x1400_0000 | ((delta / 4) as u32 & 0x03ff_ffff));
    }
    fn branch_not_equal(&mut self, target: u64) {
        let delta = target as i64 - self.pc() as i64;
        assert!(delta & 3 == 0 && (-(1 << 20)..(1 << 20)).contains(&delta));
        self.emit(0x5400_0001 | (((delta / 4) as u32 & 0x7ffff) << 5));
    }
    fn power_off(&mut self) {
        self.mov(0, PSCI_SYSTEM_OFF);
        self.emit(HVC);
    }
    fn cpu_on(&mut self, entry: u64, context: u64) {
        self.mov(0, PSCI_CPU_ON);
        self.mov(1, 1);
        self.mov(2, entry);
        self.mov(3, context);
        self.emit(HVC);
    }
    fn bytes(&self) -> Vec<u8> {
        self.words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }
}

fn runtime() -> &'static [u8] {
    static WASM: OnceLock<Vec<u8>> = OnceLock::new();
    WASM.get_or_init(|| {
        let path = std::env::var_os("UNKERNEL_SYSTEM_RUNTIME")
            .expect("set UNKERNEL_SYSTEM_RUNTIME to the real standalone unkernel-machine.wasm");
        std::fs::read(&path).unwrap_or_else(|error| panic!("read system runtime {path:?}: {error}"))
    })
}

fn config(cpus: u32) -> MachineConfig {
    MachineConfig {
        memory_mib: 16,
        cpus,
        ..MachineConfig::default()
    }
}

fn machine(cpus: u32) -> Machine {
    Machine::new(runtime(), &[], config(cpus)).expect("instantiate standalone ARM64 runtime")
}

fn install(machine: &mut Machine, program: &Program) {
    machine
        .write_ram(GuestPa(program.base), &program.bytes())
        .expect("install ARM64 payload");
}

fn word(machine: &Machine, pa: u64) -> u64 {
    let mut bytes = [0; 8];
    machine.read_physical(GuestPa(pa), &mut bytes).unwrap();
    u64::from_le_bytes(bytes)
}

fn write_word(machine: &mut Machine, pa: u64, value: u64) {
    machine
        .write_ram(GuestPa(pa), &value.to_le_bytes())
        .unwrap();
}

fn abort_handler(machine: &mut Machine, vector: u64) {
    let mut handler = Program::new(vector);
    handler.mrs(10, ESR_EL1);
    handler.mrs(11, FAR_EL1);
    handler.mrs(12, ELR_EL1);
    handler.mrs(13, SPSR_EL1);
    handler.emit(WFI);
    handler.emit(B_SELF);
    install(machine, &handler);
}

/// A real four-level, 4 KiB translation table. These fixtures fit under one
/// L3 table; descriptors are physical addresses plus architectural attributes.
fn map_pages(machine: &mut Machine, mappings: &[(u64, u64, u64)]) {
    for level in 0..4 {
        machine
            .write_ram(GuestPa(TABLES + level * 4096), &[0; 4096])
            .unwrap();
    }
    write_word(machine, TABLES, (TABLES + 0x1000) | 3);
    write_word(machine, TABLES + 0x1000 + 8, (TABLES + 0x2000) | 3);
    write_word(machine, TABLES + 0x2000, (TABLES + 0x3000) | 3);
    for &(va, pa, attributes) in mappings {
        assert!((RAM_BASE..RAM_BASE + 0x20_0000).contains(&va));
        assert_eq!((va | pa) & 4095, 0);
        let index = (va >> 12) & 511;
        // Page, AF=1, inner-shareable, MAIR[0]; AP/XN supplied by the test.
        write_word(
            machine,
            TABLES + 0x3000 + index * 8,
            pa | 3 | (1 << 10) | (3 << 8) | attributes,
        );
    }
}

fn enable_mmu(program: &mut Program) {
    program.set_sys(TTBR0_EL1, TABLES);
    // IPS=48 bits; T0SZ=T1SZ=16, 4K TG0, disable TTBR1 walks; inner WBWA.
    program.set_sys(
        TCR_EL1,
        (5 << 32) | (1 << 23) | (16 << 16) | (3 << 12) | (1 << 10) | (1 << 8) | 16,
    );
    program.set_sys(MAIR_EL1, 0xff); // Normal WBWA for descriptor AttrIndx=0.
    program.emit(DSB_SY);
    program.mrs(7, SCTLR_EL1);
    program.mov(8, 1);
    program.emit(0xaa08_00e7); // ORR X7, X7, X8: preserve SCTLR, set M.
    program.msr(SCTLR_EL1, 7);
    program.emit(ISB);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn firmware_rom_executes_uart_and_psci_shutdown() {
    let mut firmware = Program::new(0);
    firmware.mov(1, UART);
    firmware.mov(2, 0x301); // PL011 CR: UARTEN | TXE | RXE.
    firmware.emit(0xb900_3022); // STR W2, [X1, #0x30].
    for byte in b"ARM64\n" {
        firmware.mov(2, u64::from(*byte));
        firmware.emit(0xb900_0022); // STR W2, [X1]: PL011 word register access.
    }
    firmware.power_off();
    let bytes = firmware.bytes();
    let mut vm = Machine::new(runtime(), &bytes, config(1)).unwrap();
    assert!(vm.write_ram(GuestPa(0), &[0]).is_err());
    vm.reset(GuestPa(0)).unwrap();
    let report = vm.run(1000, Duration::from_secs(5)).unwrap();
    assert_eq!(report.stop, MachineStop::PoweredOff);
    assert_eq!(vm.take_serial(), b"ARM64\n");
    assert_eq!(report.serial_dropped_bytes, 0);
    assert!(report.retired_instructions > 0);
    let mut rom = vec![0; bytes.len()];
    vm.read_physical(GuestPa(0), &mut rom).unwrap();
    assert_eq!(rom, bytes);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn el0_svc_enters_el1_vector_and_eret_returns_after_the_svc() {
    let mut vm = machine(1);
    let mut boot = Program::new(CODE);
    boot.set_sys(VBAR_EL1, VECTORS);
    boot.set_sys(ELR_EL1, USER);
    boot.set_sys(SPSR_EL1, 0x3c0); // EL0t, asynchronous exception masks set.
    boot.emit(ERET);
    let mut user = Program::new(USER);
    user.mov(0, 5);
    let svc_pc = user.pc();
    user.emit(0xd400_0001 | (0x1234 << 5)); // SVC #0x1234.
    user.add(0, 0, 2);
    user.emit(B_SELF);
    let mut handler = Program::new(VECTORS + 0x400);
    handler.mrs(10, ESR_EL1);
    handler.mrs(11, ELR_EL1);
    handler.mrs(12, SPSR_EL1);
    handler.mrs(13, CURRENT_EL);
    handler.add(0, 0, 1);
    handler.emit(ERET);
    for program in [&boot, &user, &handler] {
        install(&mut vm, program);
    }
    vm.reset(GuestPa(CODE)).unwrap();
    assert_eq!(vm.run_slice(0, 200).unwrap(), CpuExit::Budget);
    assert_eq!(vm.register(0, 0).unwrap(), 8);
    assert_eq!(
        vm.register(0, 10).unwrap(),
        (0x15 << 26) | (1 << 25) | 0x1234
    );
    assert_eq!(vm.register(0, 11).unwrap(), svc_pc + 4);
    assert_eq!(vm.register(0, 12).unwrap() & 0x1f, 0);
    assert_eq!(vm.register(0, 13).unwrap(), 4); // CurrentEL reports EL1.
    assert_eq!(vm.register(0, 33).unwrap() & 0x1f, 0); // Back in EL0t.
    assert_eq!(vm.register(0, 32).unwrap(), user.pc() - 4);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn mmu_read_only_page_fault_is_precise_and_preserves_memory() {
    let mut vm = machine(1);
    map_pages(
        &mut vm,
        &[(CODE, CODE, 0), (VECTORS, VECTORS, 0), (DATA, DATA, 2 << 6)],
    );
    let sentinel = 0x8877_6655_4433_2211;
    write_word(&mut vm, DATA, sentinel);
    let mut boot = Program::new(CODE);
    boot.set_sys(VBAR_EL1, VECTORS);
    enable_mmu(&mut boot);
    boot.mov(1, DATA);
    boot.mov(2, 0x1122_3344_5566_7788);
    let fault_pc = boot.pc();
    boot.str(2, 1);
    boot.mov(3, 0xbad); // Must not execute before entering the handler.
    boot.emit(B_SELF);
    install(&mut vm, &boot);
    abort_handler(&mut vm, VECTORS + 0x200);
    vm.reset(GuestPa(CODE)).unwrap();
    assert_eq!(
        vm.run(1000, Duration::from_secs(5)).unwrap().stop,
        MachineStop::Idle
    );
    let esr = vm.register(0, 10).unwrap();
    assert_eq!(esr >> 26, 0x25); // Data Abort from the current EL.
    assert_ne!(esr & (1 << 25), 0);
    assert_eq!(esr & 0x7f, (1 << 6) | 0x0f); // Write, L3 permission fault.
    assert_eq!(vm.register(0, 11).unwrap(), DATA);
    assert_eq!(vm.register(0, 12).unwrap(), fault_pc);
    assert_eq!(vm.register(0, 3).unwrap(), 0);
    assert_eq!(word(&vm, DATA), sentinel);
    assert_eq!(vm.register(0, 38).unwrap() & 1, 1);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn mmu_el0_cannot_read_a_privileged_page() {
    let mut vm = machine(1);
    map_pages(
        &mut vm,
        &[
            (CODE, CODE, 0),
            (VECTORS, VECTORS, 0),
            (USER, USER, 1 << 6),
            (DATA, DATA, 0),
        ],
    );
    write_word(&mut vm, DATA, 0xfeed_face_dead_beef);
    let mut boot = Program::new(CODE);
    boot.set_sys(VBAR_EL1, VECTORS);
    boot.set_sys(ELR_EL1, USER);
    boot.set_sys(SPSR_EL1, 0x3c0);
    enable_mmu(&mut boot);
    boot.emit(ERET);
    let mut user = Program::new(USER);
    user.mov(1, DATA);
    user.mov(2, 0xcafe);
    let fault_pc = user.pc();
    user.ldr(2, 1);
    user.emit(B_SELF);
    install(&mut vm, &boot);
    install(&mut vm, &user);
    abort_handler(&mut vm, VECTORS + 0x400);
    vm.reset(GuestPa(CODE)).unwrap();
    assert_eq!(
        vm.run(1000, Duration::from_secs(5)).unwrap().stop,
        MachineStop::Idle
    );
    let esr = vm.register(0, 10).unwrap();
    assert_eq!(esr >> 26, 0x24); // Data Abort from lower EL.
    assert_eq!(esr & 0x7f, 0x0f); // Read, L3 permission fault.
    assert_eq!(vm.register(0, 11).unwrap(), DATA);
    assert_eq!(vm.register(0, 12).unwrap(), fault_pc);
    assert_eq!(vm.register(0, 13).unwrap() & 0x1f, 0);
    assert_eq!(vm.register(0, 2).unwrap(), 0xcafe);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn unknown_system_register_traps_instead_of_returning_a_stub_value() {
    let mut vm = machine(1);
    let mut code = Program::new(CODE);
    code.set_sys(VBAR_EL1, VECTORS);
    code.mov(0, 0xfeed);
    let fault_pc = code.pc();
    code.mrs(0, sys(0, 15, 15, 7)); // Unallocated S3_0_C15_C15_7 in this profile.
    code.mov(3, 0xbad);
    install(&mut vm, &code);
    abort_handler(&mut vm, VECTORS + 0x200);
    vm.reset(GuestPa(CODE)).unwrap();
    assert_eq!(
        vm.run(1000, Duration::from_secs(5)).unwrap().stop,
        MachineStop::Idle
    );
    assert_eq!(vm.register(0, 10).unwrap(), 1 << 25); // UNDEFINED, 32-bit instruction.
    assert_eq!(vm.register(0, 12).unwrap(), fault_pc);
    assert_eq!(vm.register(0, 0).unwrap(), 0xfeed);
    assert_eq!(vm.register(0, 3).unwrap(), 0);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn guest_physical_access_cannot_name_emulator_control_memory() {
    let mut vm = machine(1);
    let forbidden = CONTROL_BYTES / 2;
    let mut code = Program::new(CODE);
    code.set_sys(VBAR_EL1, VECTORS);
    code.mov(1, forbidden); // A control-memory offset is not a guest physical address.
    code.mov(2, u64::MAX);
    let fault_pc = code.pc();
    code.str(2, 1);
    code.mov(3, 0xbad);
    install(&mut vm, &code);
    abort_handler(&mut vm, VECTORS + 0x200);
    vm.reset(GuestPa(CODE)).unwrap();
    assert_eq!(
        vm.run(1000, Duration::from_secs(5)).unwrap().stop,
        MachineStop::Idle
    );
    assert_eq!(vm.register(0, 10).unwrap() >> 26, 0x25);
    assert_eq!(vm.register(0, 11).unwrap(), forbidden);
    assert_eq!(vm.register(0, 12).unwrap(), fault_pc);
    assert_eq!(vm.register(0, 3).unwrap(), 0);
    for offset in [0, forbidden, CONTROL_BYTES - 8] {
        assert!(vm.read_physical(GuestPa(offset), &mut [0; 8]).is_err());
        assert!(vm.write_ram(GuestPa(offset), &[0; 8]).is_err());
    }
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME; reserves 8 GiB guest RAM with sparse physical use"]
fn guest_loads_and_stores_above_4gib_do_not_alias_low_ram() {
    let mut vm = Machine::new(
        runtime(),
        &[],
        MachineConfig {
            memory_mib: 8192,
            ..config(1)
        },
    )
    .unwrap();
    let low = RAM_BASE + 0x20_0000;
    let high = low + (1 << 32);
    let low_value = 0x0123_4567_89ab_cdef;
    let high_value = 0xfedc_ba98_7654_3210;
    let changed = 0xdead_beef_feed_face;
    write_word(&mut vm, low, low_value);
    write_word(&mut vm, high, high_value);
    let mut code = Program::new(CODE);
    code.mov(1, low);
    code.ldr(2, 1);
    code.mov(3, high);
    code.ldr(4, 3);
    code.mov(5, changed);
    code.str(5, 3);
    code.ldr(6, 1);
    code.emit(WFI);
    install(&mut vm, &code);
    vm.reset(GuestPa(CODE)).unwrap();
    assert_eq!(vm.run_slice(0, 1000).unwrap(), CpuExit::WaitForInterrupt);
    assert_eq!(vm.register(0, 2).unwrap(), low_value);
    assert_eq!(vm.register(0, 4).unwrap(), high_value);
    assert_eq!(vm.register(0, 6).unwrap(), low_value);
    assert_eq!(word(&vm, low), low_value);
    assert_eq!(word(&vm, high), changed);
    let end = RAM_BASE + (8192u64 << 20);
    assert!(vm.write_ram(GuestPa(end - 4), &[0; 8]).is_err());
    assert!(
        vm.read_physical(GuestPa(u64::MAX - 2), &mut [0; 8])
            .is_err()
    );
    assert!(vm.reset(GuestPa(CODE + 1)).is_err());
    assert!(vm.reset(GuestPa(CONTROL_BYTES)).is_err());
    assert!(vm.run_slice(1, 1).is_err());
    assert!(vm.run_slice(0, 0).is_err());
    assert!(vm.register(0, 44).is_err());
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn psci_starts_a_second_cpu_and_both_receive_execution_slices() {
    let mut vm = machine(2);
    let context = 0x1234_5678_9abc_def0;
    let mut primary = Program::new(CODE);
    primary.cpu_on(USER, context);
    primary.add(19, 0, 0); // Preserve CPU_ON return code.
    primary.mov(20, 0);
    let first_loop = primary.pc();
    primary.add(20, 20, 1);
    primary.branch(first_loop);
    let mut secondary = Program::new(USER);
    secondary.mov(21, 0);
    let second_loop = secondary.pc();
    secondary.add(21, 21, 1);
    secondary.branch(second_loop);
    install(&mut vm, &primary);
    install(&mut vm, &secondary);
    vm.reset(GuestPa(CODE)).unwrap();
    let report = vm.run(100_000, Duration::from_secs(5)).unwrap();
    assert_eq!(report.stop, MachineStop::Budget);
    assert_eq!(vm.register(0, 19).unwrap(), 0);
    assert_eq!(vm.register(1, 0).unwrap(), context);
    assert!(vm.register(0, 20).unwrap() > 1000);
    assert!(vm.register(1, 21).unwrap() > 1000);
    assert_eq!(report.execution_steps, 100_000);
    assert_eq!(report.pc.len(), 2);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn psci_warm_cpu_restart_preserves_execution_accounting() {
    let mut vm = machine(2);
    let mut primary = Program::new(CODE);
    primary.cpu_on(USER, 1);
    let wait = primary.pc();
    primary.mov(0, 0xc400_0004); // PSCI_AFFINITY_INFO64, lowest affinity level.
    primary.mov(1, 1);
    primary.mov(2, 0);
    primary.emit(HVC);
    primary.emit(0xf100_041f); // CMP X0, #1: PSCI affinity state OFF.
    primary.branch_not_equal(wait);
    primary.cpu_on(USER + 0x2000, 2);
    primary.mov(23, 2);
    primary.emit(B_SELF);

    let mut first = Program::new(USER);
    first.mov(20, 0);
    for _ in 0..256 {
        first.add(20, 20, 1);
    }
    first.mov(0, 0x8400_0002); // PSCI_CPU_OFF does not return.
    first.emit(HVC);
    let mut second = Program::new(USER + 0x2000);
    second.add(22, 0, 0); // Capture the second CPU_ON's context.
    second.mov(20, 0);
    for _ in 0..256 {
        second.add(20, 20, 1);
    }
    second.emit(B_SELF);
    for program in [&primary, &first, &second] {
        install(&mut vm, program);
    }
    vm.reset(GuestPa(CODE)).unwrap();
    let report = vm.run(200_000, Duration::from_secs(5)).unwrap();
    assert_eq!(report.stop, MachineStop::Budget);
    assert_eq!(vm.register(0, 23).unwrap(), 2);
    assert_eq!(vm.register(1, 22).unwrap(), 2);
    assert_eq!(vm.register(1, 20).unwrap(), 256);
    // Both CPUs remain runnable after the warm restart. Losing CPU1's first
    // run from its counters would make this smaller than the consumed budget.
    assert_eq!(report.execution_steps, 200_000);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn later_cpu_sev_wakes_an_earlier_wfe_before_scheduler_reports_idle() {
    let mut vm = machine(2);
    let mut primary = Program::new(CODE);
    primary.cpu_on(USER, 0);
    primary.mov(20, 0);
    primary.emit(WFE);
    primary.add(20, 20, 1);
    primary.power_off();
    let mut secondary = Program::new(USER);
    secondary.emit(SEV);
    secondary.emit(WFE); // Consume the secondary's own event.
    secondary.emit(WFE); // Both most-recent CPU exits are now WFE.
    secondary.emit(B_SELF);
    install(&mut vm, &primary);
    install(&mut vm, &secondary);
    vm.reset(GuestPa(CODE)).unwrap();
    assert_eq!(vm.run_slice(0, 1000).unwrap(), CpuExit::WaitForEvent);
    assert_eq!(vm.register(0, 20).unwrap(), 0);
    assert_eq!(vm.register(1, 32).unwrap(), USER);
    let report = vm.run(1000, Duration::from_secs(5)).unwrap();
    assert_eq!(
        report.stop,
        MachineStop::PoweredOff,
        "pending SEV must make CPU0 runnable"
    );
    assert_eq!(vm.register(0, 20).unwrap(), 1);
    assert!(report.execution_steps < 1000);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn instruction_budgets_bound_busy_loops_and_loops_that_only_fault() {
    let mut vm = machine(1);
    vm.write_ram(GuestPa(CODE), &B_SELF.to_le_bytes()).unwrap();
    vm.reset(GuestPa(CODE)).unwrap();
    let busy = vm.run(1234, Duration::from_secs(5)).unwrap();
    assert_eq!(busy.stop, MachineStop::Budget);
    assert_eq!(busy.execution_steps, 1234);
    assert_eq!(busy.retired_instructions, 1234);
    assert_eq!(busy.pc, [CODE]);

    // UDF #0 enters the default unmapped vector. Repeated instruction aborts
    // retire no instructions, but must still consume the execution budget.
    vm.write_ram(GuestPa(CODE), &0u32.to_le_bytes()).unwrap();
    vm.reset(GuestPa(CODE)).unwrap();
    let faults = vm.run(5000, Duration::from_secs(5)).unwrap();
    assert_eq!(faults.stop, MachineStop::Budget);
    assert_eq!(faults.execution_steps, 5000);
    assert_eq!(faults.retired_instructions, 0);
    assert_eq!(vm.register(0, 34).unwrap() >> 26, 0x21);
}

fn timer_wakeup(standby: bool) {
    let mut vm = machine(1);
    let mut boot = Program::new(CODE);
    boot.set_sys(VBAR_EL1, VECTORS);
    // GICv3 single-security-state board: enable both distributor groups, wake
    // CPU0's redistributor, and route physical-timer PPI30 into Group 1.
    for (address, value) in [
        (0x0800_0000, 3),           // GICD_CTLR.
        (0x080a_0014, 0),           // GICR_WAKER: ProcessorSleep=0.
        (0x080b_0080, 1 << 30),     // GICR_IGROUPR0.
        (0x080b_0100, 1 << 30),     // GICR_ISENABLER0.
        (0x080b_041c, 0x0080_0000), // IPRIORITYR: PPI30 priority 0x80.
    ] {
        boot.mov(1, address);
        boot.mov(2, value);
        boot.emit(0xb900_0022); // STR W2, [X1].
    }
    boot.set_sys(sys(0, 4, 6, 0), 0xff); // ICC_PMR_EL1.
    boot.set_sys(sys(0, 12, 12, 7), 1); // ICC_IGRPEN1_EL1.
    boot.mrs(22, sys(3, 14, 0, 1)); // CNTPCT_EL0 before the deadline.
    boot.set_sys(sys(3, 14, 2, 0), 1000); // CNTP_TVAL_EL0.
    boot.set_sys(sys(3, 14, 2, 1), 1); // CNTP_CTL_EL0: ENABLE=1, IMASK=0.
    boot.emit(0xd503_42ff); // MSR DAIFClr, #2: unmask IRQ.
    boot.emit(ISB);
    if standby {
        boot.mov(0, 0xc400_0001); // PSCI_CPU_SUSPEND64, standby state 0.
        boot.mov(1, 0);
        boot.mov(2, 0);
        boot.mov(3, 0);
        boot.emit(HVC);
    } else {
        boot.emit(WFI);
    }
    boot.add(19, 0, 0); // CPU_SUSPEND returns SUCCESS after standby.
    boot.add(20, 20, 1);
    boot.power_off();

    let mut irq = Program::new(VECTORS + 0x280); // Current EL, SPx, IRQ vector.
    irq.mrs(21, sys(0, 12, 12, 0)); // ICC_IAR1_EL1: acknowledge once.
    irq.mrs(23, sys(3, 14, 2, 1)); // Capture CNTP_CTL.ISTATUS.
    irq.mrs(25, sys(3, 14, 0, 1)); // Counter after wakeup.
    irq.set_sys(sys(3, 14, 2, 1), 0); // Disable timer before EOI.
    irq.msr(sys(0, 12, 12, 1), 21); // ICC_EOIR1_EL1, combined EOI/deactivate.
    irq.mrs(24, sys(0, 12, 12, 2)); // ICC_HPPIR1_EL1 should now be spurious.
    irq.emit(ERET);
    install(&mut vm, &boot);
    install(&mut vm, &irq);
    vm.reset(GuestPa(CODE)).unwrap();
    let report = vm.run(10_000, Duration::from_secs(5)).unwrap();
    assert_eq!(report.stop, MachineStop::PoweredOff);
    assert_eq!(vm.register(0, 21).unwrap(), 30);
    assert_eq!(vm.register(0, 23).unwrap() & 7, 5);
    assert_eq!(vm.register(0, 24).unwrap(), 1023);
    assert_eq!(vm.register(0, 20).unwrap(), 1);
    if standby {
        assert_eq!(vm.register(0, 19).unwrap(), 0);
    }
    assert!(vm.register(0, 25).unwrap() >= vm.register(0, 22).unwrap() + 1000);
    assert!(
        report.execution_steps < 300,
        "idle time must not become guest busy-wait instructions"
    );
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn physical_timer_wakes_wfi_through_gic_and_exception_return_resumes_execution() {
    timer_wakeup(false);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn psci_standby_resumes_after_timer_interrupt_with_its_context_intact() {
    timer_wakeup(true);
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn wall_deadline_bounds_execution_and_interrupted_state_cannot_resume() {
    let mut vm = machine(1);
    vm.write_ram(GuestPa(CODE), &B_SELF.to_le_bytes()).unwrap();
    vm.reset(GuestPa(CODE)).unwrap();
    let start = Instant::now();
    let report = vm.run(u64::MAX, Duration::from_millis(5)).unwrap();
    assert_eq!(report.stop, MachineStop::Timeout);
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "deadline must bound an individual slice too"
    );
    // Timing may expire between slices, which leaves an architectural state,
    // or interrupt Wasm inside an instruction, which must poison execution.
    if vm.is_usable() {
        assert_eq!(vm.run_slice(0, 4).unwrap(), CpuExit::Budget);
    } else {
        assert!(vm.run_slice(0, 4).is_err());
        assert!(vm.reset(GuestPa(CODE)).is_err());
    }
    let mut instruction = [0; 4];
    vm.read_physical(GuestPa(CODE), &mut instruction).unwrap();
    assert_eq!(instruction, B_SELF.to_le_bytes());
    vm.register(0, 32)
        .expect("register diagnostics remain available");
}

#[test]
#[ignore = "requires UNKERNEL_SYSTEM_RUNTIME built from the system runtime source"]
fn machine_memory_reservation_is_released_after_drop_and_failed_creation() {
    let budget = MachineBudget::new(1024 * 1024 * 1024);
    {
        let _vm = Machine::with_budget(runtime(), &[], config(1), budget.clone()).unwrap();
        assert!(budget.reserved_bytes() >= CONTROL_BYTES + (16 << 20));
    }
    assert_eq!(budget.reserved_bytes(), 0);
    let too_small = MachineBudget::new(1);
    assert!(Machine::with_budget(runtime(), &[], config(1), too_small.clone()).is_err());
    assert_eq!(too_small.reserved_bytes(), 0);
    // A module validation failure occurs after reservation, before any guest runs.
    assert!(Machine::with_budget(b"invalid wasm", &[], config(1), budget.clone()).is_err());
    assert_eq!(budget.reserved_bytes(), 0);
}
