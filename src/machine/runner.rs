use super::budget::Reservation;
use super::config::{MAX_RUNTIME_BYTES, MAX_SLICE, MemoryLayout, PAGE_BYTES};
use super::{GuestPa, MACHINE_ABI_VERSION, MachineBudget, MachineConfig};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use wasmtime::{
    Caller, Config, Engine, Instance, Linker, Memory, MemoryType, Module, Result, Store,
    StoreLimits, StoreLimitsBuilder, Trap, TypedFunc, WasmParams, WasmResults, bail,
};

const HOST_OVERHEAD_RESERVATION: u64 = 128 * 1024 * 1024;
const INITIAL_FUEL: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuExit {
    Budget,
    WaitForInterrupt,
    WaitForEvent,
    PoweredOff,
    SystemOff,
    Reset,
}

impl CpuExit {
    fn decode(value: u32) -> Result<Self> {
        Ok(match value {
            0 => Self::Budget,
            1 => Self::WaitForInterrupt,
            2 => Self::WaitForEvent,
            5 => Self::PoweredOff,
            6 => Self::SystemOff,
            7 => Self::Reset,
            _ => bail!("machine runtime returned invalid exit reason {value}"),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MachineStop {
    Budget,
    Idle,
    PoweredOff,
    Reset,
    Timeout,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunReport {
    pub stop: MachineStop,
    /// Exact when diagnostics_complete is true; otherwise a lower bound from
    /// the last completed observation, excluding interrupted runtime work.
    pub retired_instructions: u64,
    pub execution_steps: u64,
    /// Last completed PC observation for each CPU. A timeout during the first
    /// observation may leave this vector shorter than the configured CPU count.
    pub pc: Vec<u64>,
    pub serial_dropped_bytes: u64,
    /// All counters and PCs were observed after execution stopped. False on
    /// timeout: the host does not enter Wasm again after the wall deadline.
    pub diagnostics_complete: bool,
}

#[derive(Default)]
struct RunProgress {
    before: Option<(u64, u64)>,
    counts: (u64, u64),
    pc: Vec<u64>,
}

#[derive(Debug)]
struct DeadlineExceeded;

impl std::fmt::Display for DeadlineExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("system machine wall deadline exceeded")
    }
}

impl std::error::Error for DeadlineExceeded {}

fn is_timeout(error: &wasmtime::Error) -> bool {
    error.is::<DeadlineExceeded>() || matches!(error.downcast_ref::<Trap>(), Some(Trap::Interrupt))
}

/// Feature bits belong to this versioned machine ABI, not the Linux kwemu ABI.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct MachineCapabilities {
    pub memory64: bool,
    pub el1: bool,
    pub stage1_mmu_4k: bool,
    pub cooperative_smp: bool,
    pub serial_tx: bool,
    pub psci: bool,
    pub jit: bool,
    pub windows_boot: bool,
    pub gicv3: bool,
    pub architected_timers: bool,
}

impl MachineCapabilities {
    fn from_bits(bits: u64) -> Self {
        Self {
            memory64: bits & 1 != 0,
            el1: bits & 2 != 0,
            stage1_mmu_4k: bits & 4 != 0,
            cooperative_smp: bits & 8 != 0,
            serial_tx: bits & 16 != 0,
            psci: bits & 32 != 0,
            jit: bits & 64 != 0,
            windows_boot: bits & 128 != 0,
            gicv3: bits & 256 != 0,
            architected_timers: bits & 512 != 0,
        }
    }
}

struct HostState {
    limits: StoreLimits,
    serial: VecDeque<u8>,
    serial_limit: usize,
    serial_dropped: u64,
}

struct Abi {
    reset: TypedFunc<u64, u32>,
    run: TypedFunc<(u32, u64), u32>,
    reg: TypedFunc<(u32, u32), u64>,
    retired: TypedFunc<u32, u64>,
    steps: TypedFunc<u32, u64>,
    runnable: TypedFunc<(), u32>,
    idle: TypedFunc<(), u32>,
}

/// A bounded, cooperative ARM64 full-system executor.
///
/// The Wasm module has one memory64. Its first 64 MiB contain emulator state;
/// only the runtime's checked bus maps guest addresses into subsequent RAM/ROM.
/// No host filesystem, network, process, or Windows syscall imports are linked.
pub struct Machine {
    config: MachineConfig,
    layout: MemoryLayout,
    engine: Engine,
    store: Store<HostState>,
    memory: Memory,
    abi: Abi,
    capabilities: MachineCapabilities,
    runtime_sha256: String,
    usable: bool,
    wall_deadline: Option<Instant>,
    // Drop the Store and its memory before returning the reservation.
    _reservation: Reservation,
}

impl Machine {
    pub fn new(wasm: &[u8], firmware: &[u8], config: MachineConfig) -> Result<Self> {
        Self::with_budget(wasm, firmware, config, MachineBudget::default())
    }

    pub fn with_budget(
        wasm: &[u8],
        firmware: &[u8],
        config: MachineConfig,
        budget: MachineBudget,
    ) -> Result<Self> {
        if wasm.len() > MAX_RUNTIME_BYTES {
            bail!("system runtime exceeds 16 MiB");
        }
        let layout = config.layout(firmware.len())?;
        let reservation = budget.reserve(
            layout.total_bytes + HOST_OVERHEAD_RESERVATION + config.serial_buffer_bytes as u64,
        )?;
        let mut settings = Config::new();
        settings
            .wasm_memory64(true)
            .wasm_multi_memory(false)
            .wasm_threads(false)
            .consume_fuel(true)
            .epoch_interruption(true);
        let engine = Engine::new(&settings)?;
        // Compile Wasm bytes only: never deserialize native code from an artifact.
        let module = Module::new(&engine, wasm)?;
        for import in module.imports() {
            if !matches!(
                (import.module(), import.name()),
                ("env", "memory") | ("machine", "uart_tx")
            ) {
                bail!(
                    "unsupported system runtime import {}.{}",
                    import.module(),
                    import.name()
                );
            }
        }
        let state = HostState {
            limits: StoreLimitsBuilder::new()
                .memory_size(usize::try_from(layout.total_bytes)?)
                .memories(1)
                .tables(2)
                .table_elements(16_384)
                .instances(1)
                .build(),
            serial: VecDeque::new(),
            serial_limit: config.serial_buffer_bytes,
            serial_dropped: 0,
        };
        let mut store = Store::new(&engine, state);
        store.limiter(|s| &mut s.limits);
        store.set_fuel(INITIAL_FUEL)?;
        store.set_epoch_deadline(1);
        let guard = Deadline::new(&engine, config.call_timeout)?;
        let pages = layout.total_bytes / PAGE_BYTES;
        let memory = Memory::new(&mut store, MemoryType::new64(pages, Some(pages)))?;
        let mut linker = Linker::new(&engine);
        linker.define(&store, "env", "memory", memory)?;
        linker.func_wrap(
            "machine",
            "uart_tx",
            |mut caller: Caller<'_, HostState>, byte: u32| {
                let state = caller.data_mut();
                if state.serial.len() < state.serial_limit {
                    state.serial.push_back(byte as u8);
                } else {
                    state.serial_dropped = state.serial_dropped.saturating_add(1);
                }
            },
        )?;
        let instance: Instance = linker.instantiate(&mut store, &module)?;
        let version = instance
            .get_typed_func::<(), u32>(&mut store, "machine_abi_version")?
            .call(&mut store, ())?;
        if version != MACHINE_ABI_VERSION {
            bail!("system machine ABI mismatch: expected {MACHINE_ABI_VERSION}, got {version}");
        }
        let bits = instance
            .get_typed_func::<(), u64>(&mut store, "machine_capabilities")?
            .call(&mut store, ())?;
        let capabilities = MachineCapabilities::from_bits(bits);
        if !capabilities.memory64 || !capabilities.el1 {
            bail!("runtime lacks required memory64/EL1 capabilities");
        }
        memory.write(&mut store, usize::try_from(layout.rom_offset)?, firmware)?;
        let configure = instance
            .get_typed_func::<(u64, u64, u64, u64, u32), u32>(&mut store, "machine_configure")?;
        let status = configure.call(
            &mut store,
            (
                super::CONTROL_BYTES,
                layout.ram_bytes,
                layout.rom_offset,
                layout.rom_bytes,
                config.cpus,
            ),
        )?;
        if status != 0 {
            bail!("machine runtime rejected configuration ({status})");
        }
        let abi = Abi {
            reset: instance.get_typed_func(&mut store, "machine_reset")?,
            run: instance.get_typed_func(&mut store, "machine_run")?,
            reg: instance.get_typed_func(&mut store, "machine_register")?,
            retired: instance.get_typed_func(&mut store, "machine_retired")?,
            steps: instance.get_typed_func(&mut store, "machine_steps")?,
            runnable: instance.get_typed_func(&mut store, "machine_runnable")?,
            idle: instance.get_typed_func(&mut store, "machine_idle")?,
        };
        drop(guard);
        Ok(Self {
            config,
            layout,
            engine,
            store,
            memory,
            abi,
            capabilities,
            runtime_sha256: format!("{:x}", Sha256::digest(wasm)),
            usable: true,
            wall_deadline: None,
            _reservation: reservation,
        })
    }

    pub fn capabilities(&self) -> MachineCapabilities {
        self.capabilities
    }
    pub fn runtime_sha256(&self) -> &str {
        &self.runtime_sha256
    }

    /// Whether execution and mutation remain safe. Any error from executing
    /// runtime Wasm poisons the instance because it may have interrupted a guest
    /// instruction. Diagnostic register and memory reads remain available.
    pub fn is_usable(&self) -> bool {
        self.usable
    }

    fn check_usable(&self) -> Result<()> {
        if !self.usable {
            bail!(
                "machine runtime was interrupted or failed; create a new Machine before executing or modifying guest state"
            );
        }
        Ok(())
    }

    fn entry_guard(&mut self, fuel: u64) -> Result<Deadline> {
        let now = Instant::now();
        let call_deadline = now + self.config.call_timeout;
        let deadline = self
            .wall_deadline
            .map_or(call_deadline, |wall| wall.min(call_deadline));
        if deadline <= now {
            return Err(DeadlineExceeded.into());
        }
        self.store.set_fuel(fuel)?;
        self.store.set_epoch_deadline(1);
        Deadline::at(&self.engine, deadline)
    }

    fn call_runtime<Params: WasmParams, Results: WasmResults>(
        &mut self,
        function: TypedFunc<Params, Results>,
        params: Params,
        fuel: u64,
    ) -> Result<Results> {
        // A deadline reached before entering Wasm leaves the architectural
        // state intact. Any error once the call starts requires a new instance.
        let guard = self.entry_guard(fuel)?;
        if guard.expired() {
            return Err(DeadlineExceeded.into());
        }
        match function.call(&mut self.store, params) {
            // A short call can finish after the deadline before the watchdog
            // thread gets scheduled. Its state is intact, but its result must
            // not be reported as a timely, complete observation.
            Ok(_) if guard.expired() => Err(DeadlineExceeded.into()),
            Ok(value) => Ok(value),
            Err(error) => {
                self.usable = false;
                Err(error)
            }
        }
    }

    pub fn reset(&mut self, entry: GuestPa) -> Result<()> {
        self.check_usable()?;
        if entry.0 & 3 != 0 {
            bail!("ARM64 reset entry must be four-byte aligned");
        }
        self.layout.backing(entry, 4, false)?;
        let status = self.call_runtime(self.abi.reset.clone(), entry.0, INITIAL_FUEL)?;
        if status != 0 {
            self.usable = false;
            bail!("machine reset failed ({status})");
        }
        self.store.data_mut().serial.clear();
        self.store.data_mut().serial_dropped = 0;
        Ok(())
    }

    pub fn read_physical(&self, address: GuestPa, output: &mut [u8]) -> Result<()> {
        let offset = self.layout.backing(address, output.len(), false)?;
        Ok(self.memory.read(&self.store, offset, output)?)
    }

    pub fn write_ram(&mut self, address: GuestPa, input: &[u8]) -> Result<()> {
        self.check_usable()?;
        let offset = self.layout.backing(address, input.len(), true)?;
        Ok(self.memory.write(&mut self.store, offset, input)?)
    }

    pub fn take_serial(&mut self) -> Vec<u8> {
        self.store.data_mut().serial.drain(..).collect()
    }

    fn check_cpu(&self, cpu: u32) -> Result<()> {
        if cpu >= self.config.cpus {
            bail!("invalid machine CPU {cpu}");
        }
        Ok(())
    }

    /// x0..x30 = 0..30, SP = 31, PC = 32, PSTATE = 33;
    /// ESR/FAR/ELR/VBAR/SCTLR/TTBR0/TTBR1/TCR/MAIR/SPSR = 34..43.
    pub fn register(&mut self, cpu: u32, register: u32) -> Result<u64> {
        self.check_cpu(cpu)?;
        if register > 43 {
            bail!("invalid architectural register {register}");
        }
        self.call_runtime(self.abi.reg.clone(), (cpu, register), INITIAL_FUEL)
    }

    pub fn run_slice(&mut self, cpu: u32, instructions: u64) -> Result<CpuExit> {
        self.check_usable()?;
        self.check_cpu(cpu)?;
        if !(1..=MAX_SLICE).contains(&instructions) {
            bail!("machine slice must be in 1..={MAX_SLICE} instructions");
        }
        // Fuel bounds broken/malicious runtimes too; the architectural budget
        // alone cannot constrain a runtime that fails to return from its loop.
        let value = self.call_runtime(
            self.abi.run.clone(),
            (cpu, instructions),
            instructions.saturating_mul(100_000).max(INITIAL_FUEL),
        )?;
        match CpuExit::decode(value) {
            Ok(reason) => Ok(reason),
            Err(error) => {
                self.usable = false;
                Err(error)
            }
        }
    }

    /// Run all CPUs fairly, stopping on idle, shutdown, reset, budget or deadline.
    /// WFI/WFE never blocks the sole executor while another CPU is runnable.
    /// A timeout returns the last completed diagnostic observations; it never
    /// extends the deadline to collect a final snapshot. Check is_usable before
    /// attempting to resume after a timeout.
    pub fn run(&mut self, instruction_budget: u64, timeout: Duration) -> Result<RunReport> {
        self.check_usable()?;
        if instruction_budget == 0 || timeout.is_zero() {
            bail!("machine run requires a nonzero budget and timeout");
        }
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| wasmtime::format_err!("machine run timeout is too large"))?;
        self.wall_deadline = Some(deadline);
        let mut progress = RunProgress::default();
        let result = self.run_until_stop(instruction_budget, &mut progress);
        self.wall_deadline = None;
        let (stop, diagnostics_complete) = match result {
            Ok(stop) => (stop, true),
            Err(error) if is_timeout(&error) => (MachineStop::Timeout, false),
            Err(error) => return Err(error),
        };
        let (retired_instructions, execution_steps) = progress
            .before
            .map(|before| {
                (
                    progress.counts.0.saturating_sub(before.0),
                    progress.counts.1.saturating_sub(before.1),
                )
            })
            .unwrap_or_default();
        Ok(RunReport {
            stop,
            retired_instructions,
            execution_steps,
            pc: progress.pc,
            serial_dropped_bytes: self.store.data().serial_dropped,
            diagnostics_complete,
        })
    }

    fn run_until_stop(
        &mut self,
        instruction_budget: u64,
        progress: &mut RunProgress,
    ) -> Result<MachineStop> {
        let before = self.counts()?;
        progress.before = Some(before);
        progress.counts = before;
        self.observe_pc(progress)?;
        let mut remaining = instruction_budget;
        let stop = 'scheduler: loop {
            let mut active = false;
            for cpu in 0..self.config.cpus {
                if remaining == 0 {
                    break 'scheduler MachineStop::Budget;
                }
                let quantum = remaining.min(16_384);
                let prior_steps = self.steps(cpu)?;
                let reason = self.run_slice(cpu, quantum)?;
                let current_steps = self.steps(cpu)?;
                let used = match current_steps.checked_sub(prior_steps) {
                    Some(used) if used <= quantum => used,
                    _ => {
                        self.usable = false;
                        bail!(
                            "runtime violated its architectural execution budget or counter contract"
                        );
                    }
                };
                if reason == CpuExit::Budget && used == 0 {
                    self.usable = false;
                    bail!("runtime returned an exhausted execution budget without making progress");
                }
                // Powered-off and already-waiting CPUs may return without an
                // instruction attempt. Only real steps consume the budget;
                // the wall deadline also bounds repeated zero-step wait exits.
                remaining -= used;
                // Preserve useful lower bounds if the next slice or getter is
                // interrupted. Each observation is under the same wall limit.
                self.observe(progress)?;
                match reason {
                    CpuExit::Budget => active = true,
                    CpuExit::WaitForInterrupt | CpuExit::WaitForEvent | CpuExit::PoweredOff => {}
                    CpuExit::SystemOff => break 'scheduler MachineStop::PoweredOff,
                    CpuExit::Reset => break 'scheduler MachineStop::Reset,
                }
            }
            if !active
                && self.call_runtime(self.abi.runnable.clone(), (), INITIAL_FUEL)? == 0
                && self.call_runtime(self.abi.idle.clone(), (), INITIAL_FUEL)? == 0
            {
                break MachineStop::Idle;
            }
        };
        self.observe(progress)?;
        Ok(stop)
    }

    fn observe(&mut self, progress: &mut RunProgress) -> Result<()> {
        progress.counts = self.counts()?;
        self.observe_pc(progress)
    }

    fn observe_pc(&mut self, progress: &mut RunProgress) -> Result<()> {
        for cpu in 0..self.config.cpus {
            let pc = self.register(cpu, 32)?;
            if let Some(previous) = progress.pc.get_mut(cpu as usize) {
                *previous = pc;
            } else {
                progress.pc.push(pc);
            }
        }
        Ok(())
    }

    fn steps(&mut self, cpu: u32) -> Result<u64> {
        self.call_runtime(self.abi.steps.clone(), cpu, INITIAL_FUEL)
    }

    fn counts(&mut self) -> Result<(u64, u64)> {
        let mut retired = 0u64;
        let mut steps = 0u64;
        for cpu in 0..self.config.cpus {
            retired = retired.saturating_add(self.call_runtime(
                self.abi.retired.clone(),
                cpu,
                INITIAL_FUEL,
            )?);
            steps = steps.saturating_add(self.steps(cpu)?);
        }
        Ok((retired, steps))
    }
}

/// Interrupt executing Wasm and wake immediately when a call completes.
/// Each Machine owns its Engine, so its deadline cannot interrupt another VM.
struct Deadline {
    deadline: Instant,
    done: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl Deadline {
    fn new(engine: &Engine, timeout: Duration) -> Result<Self> {
        Self::at(engine, Instant::now() + timeout)
    }

    fn at(engine: &Engine, deadline: Instant) -> Result<Self> {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let signal = done.clone();
        let engine = engine.clone();
        let thread = std::thread::Builder::new()
            .name("machine-deadline".into())
            .spawn(move || {
                let (lock, cv) = &*signal;
                let completed = lock.lock().unwrap_or_else(|e| e.into_inner());
                // Thread startup is part of the deadline, not extra time added
                // before the watchdog starts measuring its relative timeout.
                let remaining = deadline.saturating_duration_since(Instant::now());
                let (completed, timed) = cv
                    .wait_timeout_while(completed, remaining, |done| !*done)
                    .unwrap_or_else(|e| e.into_inner());
                if timed.timed_out() && !*completed {
                    engine.increment_epoch();
                }
            })?;
        Ok(Self {
            deadline,
            done,
            thread: Some(thread),
        })
    }

    fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }
}

impl Drop for Deadline {
    fn drop(&mut self) {
        let (lock, cv) = &*self.done;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_encoder::{
        BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
        Module as EncodedModule, TypeSection, ValType,
    };

    // A deliberately faulty ABI implementation tests the host boundary without
    // depending on a compiled guest runtime or a particular instruction speed.
    fn faulty_runtime(faulty_export: &str, loops: bool) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function([], [ValType::I32]);
        types.ty().function([], [ValType::I64]);
        types.ty().function(
            [
                ValType::I64,
                ValType::I64,
                ValType::I64,
                ValType::I64,
                ValType::I32,
            ],
            [ValType::I32],
        );
        types.ty().function([ValType::I64], [ValType::I32]);
        types
            .ty()
            .function([ValType::I32, ValType::I64], [ValType::I32]);
        types
            .ty()
            .function([ValType::I32, ValType::I32], [ValType::I64]);
        types.ty().function([ValType::I32], [ValType::I64]);
        let mut functions = FunctionSection::new();
        let mut exports = ExportSection::new();
        let mut code = CodeSection::new();
        let signatures = [
            ("machine_abi_version", 0, false, 1),
            ("machine_capabilities", 1, true, 3),
            ("machine_configure", 2, false, 0),
            ("machine_reset", 3, false, 0),
            ("machine_run", 4, false, 0),
            ("machine_register", 5, true, super::super::RAM_BASE as i64),
            ("machine_retired", 6, true, 0),
            ("machine_steps", 6, true, 0),
            ("machine_runnable", 0, false, 1),
            ("machine_idle", 0, false, 0),
        ];
        for (index, (name, signature, wide, value)) in signatures.into_iter().enumerate() {
            functions.function(signature);
            exports.export(name, ExportKind::Func, index as u32);
            let mut function = Function::new([]);
            if name == faulty_export {
                if loops {
                    function.instruction(&Instruction::Loop(BlockType::Empty));
                    function.instruction(&Instruction::Br(0));
                    function.instruction(&Instruction::End);
                }
                function.instruction(&Instruction::Unreachable);
            } else if wide {
                function.instruction(&Instruction::I64Const(value));
            } else {
                function.instruction(&Instruction::I32Const(value as i32));
            }
            function.instruction(&Instruction::End);
            code.function(&function);
        }
        let mut module = EncodedModule::new();
        module.section(&types);
        module.section(&functions);
        module.section(&exports);
        module.section(&code);
        module.finish()
    }

    fn host_test_machine(export: &str, loops: bool) -> Machine {
        Machine::new(
            &faulty_runtime(export, loops),
            &[],
            MachineConfig {
                memory_mib: 16,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn runtime_traps_poison_mutation_but_leave_diagnostics_available() {
        let mut machine = host_test_machine("machine_run", false);
        let ram = GuestPa(super::super::RAM_BASE);
        assert!(machine.run_slice(99, 1).is_err());
        assert!(machine.run_slice(0, 0).is_err());
        assert!(machine.reset(GuestPa(1)).is_err());
        assert!(machine.write_ram(GuestPa(0), &[1]).is_err());
        assert!(machine.is_usable());
        machine.write_ram(ram, &[0x5a]).unwrap();
        assert!(machine.run_slice(0, 1).is_err());
        assert!(!machine.is_usable());
        assert!(machine.run_slice(0, 1).is_err());
        assert!(machine.run(1, Duration::from_secs(1)).is_err());
        assert!(machine.reset(ram).is_err());
        assert!(machine.write_ram(ram, &[0]).is_err());
        let mut byte = [0];
        machine.read_physical(ram, &mut byte).unwrap();
        assert_eq!(byte, [0x5a]);
        assert_eq!(machine.register(0, 32).unwrap(), ram.0);
    }

    #[test]
    fn pre_entry_deadline_is_typed_and_does_not_poison() {
        let mut machine = host_test_machine("machine_run", false);
        machine.wall_deadline = Some(Instant::now());
        let error = machine.run_slice(0, 1).unwrap_err();
        assert!(error.is::<DeadlineExceeded>());
        assert!(machine.is_usable());
        machine.wall_deadline = None;
        assert!(machine.run_slice(0, 1).is_err());
        assert!(!machine.is_usable());
    }

    #[test]
    fn a_zero_step_budget_exit_is_a_runtime_protocol_error() {
        let mut machine = host_test_machine("unused", false);
        let error = machine.run(1, Duration::from_secs(1)).unwrap_err();
        assert!(error.to_string().contains("without making progress"));
        assert!(!machine.is_usable());
    }

    #[test]
    fn run_deadline_also_bounds_getters_and_reports_incomplete_observations() {
        let mut machine = host_test_machine("machine_retired", true);
        let started = Instant::now();
        let report = machine.run(u64::MAX, Duration::from_millis(10)).unwrap();
        assert_eq!(report.stop, MachineStop::Timeout);
        assert!(!report.diagnostics_complete);
        assert_eq!(report.retired_instructions, 0);
        assert_eq!(report.execution_steps, 0);
        assert!(report.pc.is_empty());
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(machine.wall_deadline.is_none());
        machine.register(0, 32).unwrap(); // Fresh diagnostic deadline.
    }
}
