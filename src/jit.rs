//! Cranelift-backed `kw_host_jit_*` implementation for `unkernel`'s `kwemu` aarch64 JIT.
//!
//! Each compiled ARM64 basic block is emitted by the guest kernel as a tiny Wasm module
//! importing `env.memory` and `env.table` and exporting function `f`. We compile each block
//! once per vCPU via `wasmtime::Module::new` and share it across that CPU's per-task
//! `Store`s using a lock-free epoch check on task resume.

use ring::digest::{SHA256, digest as sha256_digest};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use wasmtime::{
    AsContextMut, Engine, Extern, Instance, Module, Ref, Result, SharedMemory, Table, Val,
    format_err,
};

// Matches upstream `JitHost` capability bitmask (`core.mjs`)
const CAP_AVAILABLE: i32 = 1;
const CAP_MEM32: i32 = 2;
const CAP_SHARED: i32 = 8;
const CAP_TABLE: i32 = 16;
const CAP_SIMD: i32 = 32;
const WARM_FLAG: i32 = 1;
pub(crate) const MAX_JIT_MODULE_BYTES: usize = 1 << 20;
const MAX_JIT_CACHE_ENTRIES: usize = 2048;
const MAX_JIT_CACHE_NATIVE_BYTES: usize = 64 << 20;

struct CachedJitModule {
    module: Module,
    native_bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct GlobalJitCache {
    entries: HashMap<[u8; 32], CachedJitModule>,
    total_native_bytes: usize,
    clock: u64,
}

impl GlobalJitCache {
    fn get(&mut self, key: &[u8; 32], engine: &Engine) -> Option<(Module, usize)> {
        let entry = self.entries.get_mut(key)?;
        if !Engine::same(entry.module.engine(), engine) {
            return None;
        }
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some((entry.module.clone(), entry.native_bytes))
    }

    fn insert(&mut self, key: [u8; 32], module: Module, native_bytes: usize) {
        if native_bytes > MAX_JIT_CACHE_NATIVE_BYTES / 4 {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_native_bytes = self.total_native_bytes.saturating_sub(prev.native_bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= MAX_JIT_CACHE_ENTRIES
                || self.total_native_bytes + native_bytes > MAX_JIT_CACHE_NATIVE_BYTES)
        {
            // Evict the oldest 128 entries (or 1/4 of cache) in one pass.
            let target_evict = (self.entries.len() / 4).clamp(1, 128);
            let mut ages: Vec<(u64, [u8; 32])> = self
                .entries
                .iter()
                .map(|(&k, v)| (v.last_used, k))
                .collect();
            ages.select_nth_unstable_by_key(target_evict - 1, |&(ts, _)| ts);
            for &(_, k) in &ages[..target_evict] {
                if let Some(evicted) = self.entries.remove(&k) {
                    self.total_native_bytes =
                        self.total_native_bytes.saturating_sub(evicted.native_bytes);
                }
            }
        }
        self.clock = self.clock.wrapping_add(1);
        let ts = self.clock;
        self.total_native_bytes += native_bytes;
        self.entries.insert(
            key,
            CachedJitModule {
                module,
                native_bytes,
                last_used: ts,
            },
        );
    }
}

fn global_jit_cache() -> &'static Mutex<GlobalJitCache> {
    static CACHE: OnceLock<Mutex<GlobalJitCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(GlobalJitCache::default()))
}

fn module_native_bytes(module: &Module) -> usize {
    let image = module.image_range();
    (image.end as usize).saturating_sub(image.start as usize)
}

/// Runtime statistics for `kwemu` -> Cranelift dynamic guest block compilation.
#[derive(Debug, Clone, Default, Serialize)]
pub struct JitStats {
    pub enabled: bool,
    pub requested: bool,
    pub compiled: u64,
    pub live: u64,
    pub max_live: u64,
    pub freed: u64,
    pub failed: u64,
    pub compile_ms: f64,
    pub max_compile_ms: f64,
    pub bytes: u64,
}

impl std::iter::Sum for JitStats {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |mut all, cpu| {
            all.enabled |= cpu.enabled;
            all.requested |= cpu.requested;
            all.compiled += cpu.compiled;
            all.live += cpu.live;
            all.max_live += cpu.max_live;
            all.freed += cpu.freed;
            all.failed += cpu.failed;
            all.compile_ms += cpu.compile_ms;
            all.max_compile_ms = all.max_compile_ms.max(cpu.max_compile_ms);
            all.bytes += cpu.bytes;
            all
        })
    }
}

struct JitSlotEntry {
    epoch: u64,
    module: Option<Module>, // None = freed, restore original table entry
}

struct JitInner {
    slots: HashMap<u32, JitSlotEntry>,
    /// Append-only `(epoch, slot, module)` log enabling O(log N + Δ) task sync.
    epoch_log: Vec<(u64, u32, Option<Module>)>,
    log_base_epoch: u64,
    live_slots: usize,
    stats: JitStats,
}

impl JitInner {
    fn record_epoch(&mut self, epoch: u64, slot: u32, module: Option<Module>) {
        self.epoch_log.push((epoch, slot, module));
        if self.epoch_log.len() > self.slots.len() * 2 + 128 {
            self.epoch_log.clear();
            self.log_base_epoch = epoch;
        }
    }
}

#[derive(Default)]
pub(crate) struct JitBudget {
    attempts: usize,
    input_bytes: usize,
    native_bytes: usize,
    instances: usize,
}

impl JitBudget {
    fn accepts(&self, len: usize) -> bool {
        len > 0
            && len <= MAX_JIT_MODULE_BYTES
            && self.attempts < 16_384
            && len <= (32 << 20) - self.input_bytes
            && self.instances < 65_536
            && self.native_bytes < 128 << 20
    }
    fn instance(&mut self) -> bool {
        if self.instances >= 65_536 {
            return false;
        }
        self.instances += 1;
        true
    }
    fn take_instances(&mut self, want: usize) -> usize {
        let avail = 65_536usize.saturating_sub(self.instances);
        let grant = want.min(avail);
        self.instances += grant;
        grant
    }
}

/// JIT table synchronized across one vCPU's kernel task `Store`s via `epoch`.
pub struct SharedJitState {
    enabled: bool,
    budget: Arc<Mutex<JitBudget>>,
    epoch: AtomicU64,
    inner: Mutex<JitInner>,
}

/// Per-task (`Store`-local) mirror of `__indirect_function_table` JIT slots.
#[derive(Default)]
pub struct TaskJitState {
    pub table: Option<Table>,
    saved_originals: HashMap<u32, Ref>,
    synced_epoch: u64,
}

impl SharedJitState {
    pub fn new(enabled: bool) -> Self {
        Self::with_budget(enabled, Arc::default())
    }

    pub(crate) fn with_budget(enabled: bool, budget: Arc<Mutex<JitBudget>>) -> Self {
        Self {
            enabled,
            budget,
            epoch: AtomicU64::new(0),
            inner: Mutex::new(JitInner {
                slots: HashMap::new(),
                epoch_log: Vec::new(),
                log_base_epoch: 0,
                live_slots: 0,
                stats: JitStats {
                    enabled,
                    ..Default::default()
                },
            }),
        }
    }

    pub(crate) fn accepts(&self, len: usize) -> bool {
        self.enabled && self.budget.lock().unwrap().accepts(len)
    }

    pub fn stats(&self) -> JitStats {
        self.inner.lock().unwrap().stats.clone()
    }

    /// Return the `kw_host_jit_caps()` bitmask.
    pub fn caps(&self, has_table: bool, memory64: bool) -> i32 {
        let mut inner = self.inner.lock().unwrap();
        inner.stats.requested = true;
        if !self.enabled || !has_table {
            return 0;
        }
        CAP_AVAILABLE | if memory64 { 0 } else { CAP_MEM32 } | CAP_SHARED | CAP_TABLE | CAP_SIMD
    }

    /// Lock-free fast-path check; instantiates any newly compiled/freed JIT slots into `store`.
    pub fn sync_task<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        engine: &Engine,
        memory: &SharedMemory,
        task_jit: &mut TaskJitState,
    ) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let current_epoch = self.epoch.load(Ordering::Acquire);
        if task_jit.synced_epoch == current_epoch {
            return Ok(());
        }
        let Some(table) = task_jit.table else {
            task_jit.synced_epoch = current_epoch;
            return Ok(());
        };

        // Collect updates newer than task_jit.synced_epoch while holding the lock briefly.
        let updates: Vec<(u32, Option<Module>)> = {
            let inner = self.inner.lock().unwrap();
            if task_jit.synced_epoch >= inner.log_base_epoch {
                let start = inner
                    .epoch_log
                    .partition_point(|(ep, _, _)| *ep <= task_jit.synced_epoch);
                let tail = &inner.epoch_log[start..];
                if tail.len() <= 2 {
                    tail.iter().map(|(_, s, m)| (*s, m.clone())).collect()
                } else {
                    // Collapse duplicate slot updates in the delta so we never instantiate an
                    // older module that was already overwritten or freed later in the same delta.
                    let mut dedup: HashMap<u32, Option<Module>> =
                        HashMap::with_capacity(tail.len());
                    for (_, slot, m) in tail {
                        dedup.insert(*slot, m.clone());
                    }
                    dedup.into_iter().collect()
                }
            } else {
                inner
                    .slots
                    .iter()
                    .filter(|(_, e)| e.epoch > task_jit.synced_epoch)
                    .map(|(&slot, e)| (slot, e.module.clone()))
                    .collect()
            }
        };

        let table_size = table.size(&store);
        let needed_instances = updates
            .iter()
            .filter(|(slot, maybe_mod)| (*slot as u64) < table_size && maybe_mod.is_some())
            .count();
        let mut granted_instances = if needed_instances > 0 {
            self.budget.lock().unwrap().take_instances(needed_instances)
        } else {
            0
        };

        for (slot, maybe_mod) in updates {
            let idx = slot as u64;
            if idx >= table_size {
                continue;
            }
            match maybe_mod {
                Some(module) => {
                    // JIT is an optional speedup: if instantiation fails (e.g. Store instance cap),
                    // keep the safe interpreter fallback entry rather than trapping the kernel task.
                    if granted_instances > 0 {
                        granted_instances -= 1;
                        if let Ok(func) =
                            instantiate_jit_module(&mut store, engine, memory, table, &module)
                        {
                            if !task_jit.saved_originals.contains_key(&slot)
                                && let Some(orig) = table.get(&mut store, idx)
                            {
                                task_jit.saved_originals.insert(slot, orig);
                            }
                            let _ = table.set(&mut store, idx, Ref::Func(Some(func)));
                            continue;
                        }
                    }
                    if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                        let _ = table.set(&mut store, idx, orig);
                    }
                }
                None => {
                    if let Some(orig) = task_jit.saved_originals.remove(&slot) {
                        let _ = table.set(&mut store, idx, orig);
                    }
                }
            }
        }
        task_jit.synced_epoch = current_epoch;
        Ok(())
    }

    /// Compile a guest-emitted Wasm module for `slot` and install it into the current task + shared cache.
    #[allow(clippy::too_many_arguments)]
    pub fn compile<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        engine: &Engine,
        memory: &SharedMemory,
        task_jit: &mut TaskJitState,
        wasm_bytes: &[u8],
        slot: u32,
        flags: i32,
    ) -> i32 {
        if !self.enabled {
            return -1;
        }
        {
            let mut budget = self.budget.lock().unwrap();
            if !budget.accepts(wasm_bytes.len()) {
                return -1;
            }
            budget.attempts += 1;
            budget.input_bytes += wasm_bytes.len();
        }
        let t0 = Instant::now();
        let res = (|| -> Result<()> {
            let table = task_jit
                .table
                .ok_or_else(|| format_err!("kernel exports no __indirect_function_table"))?;
            if wasm_bytes.is_empty() || wasm_bytes.len() > MAX_JIT_MODULE_BYTES {
                return Err(format_err!("bad jit module size {}", wasm_bytes.len()));
            }
            let idx = slot as u64;
            if idx >= table.size(&store) {
                return Err(format_err!("bad jit table slot {slot}"));
            }

            // Ensure current task is synced before bumping epoch
            self.sync_task(&mut store, engine, memory, task_jit)?;

            // Content-addressed process-wide JIT Module cache (always charging per-VM JitBudget).
            let digest = sha256_digest(&SHA256, wasm_bytes);
            let cache_key: [u8; 32] = digest.as_ref().try_into().unwrap();
            let (module, bytes) =
                if let Some(hit) = global_jit_cache().lock().unwrap().get(&cache_key, engine) {
                    hit
                } else {
                    let compiled = Module::new(engine, wasm_bytes)?;
                    let native_bytes = module_native_bytes(&compiled);
                    global_jit_cache().lock().unwrap().insert(
                        cache_key,
                        compiled.clone(),
                        native_bytes,
                    );
                    (compiled, native_bytes)
                };
            {
                let mut budget = self.budget.lock().unwrap();
                if bytes > (128 << 20) - budget.native_bytes || !budget.instance() {
                    return Err(format_err!("guest JIT budget exhausted"));
                }
                budget.native_bytes += bytes;
            }
            let func = instantiate_jit_module(&mut store, engine, memory, table, &module)?;

            if (flags & WARM_FLAG) != 0 {
                let ty = func.ty(&store);
                let n_params = ty.params().len();
                let n_results = ty.results().len();
                if n_params <= 8 && n_results <= 4 {
                    let mut args = [Val::I64(0); 8];
                    for (slot, p) in args.iter_mut().zip(ty.params()) {
                        *slot = match p {
                            wasmtime::ValType::I32 => Val::I32(0),
                            wasmtime::ValType::I64 => Val::I64(0),
                            wasmtime::ValType::F32 => Val::F32(0),
                            wasmtime::ValType::F64 => Val::F64(0),
                            _ => Val::I64(0),
                        };
                    }
                    let mut results = [Val::I64(0); 4];
                    let _ = func.call(&mut store, &args[..n_params], &mut results[..n_results]);
                } else {
                    let args: Vec<Val> = ty
                        .params()
                        .map(|p| match p {
                            wasmtime::ValType::I32 => Val::I32(0),
                            wasmtime::ValType::I64 => Val::I64(0),
                            wasmtime::ValType::F32 => Val::F32(0),
                            wasmtime::ValType::F64 => Val::F64(0),
                            _ => Val::I64(0),
                        })
                        .collect();
                    let mut results = vec![Val::I64(0); n_results];
                    let _ = func.call(&mut store, &args, &mut results);
                }
            }

            if !task_jit.saved_originals.contains_key(&slot)
                && let Some(orig) = table.get(&mut store, idx)
            {
                task_jit.saved_originals.insert(slot, orig);
            }
            table.set(&mut store, idx, Ref::Func(Some(func)))?;

            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let new_epoch = {
                let mut inner = self.inner.lock().unwrap();
                let next_ep = self.epoch.load(Ordering::Relaxed) + 1;
                let was_live = inner.slots.get(&slot).is_some_and(|e| e.module.is_some());
                if was_live {
                    inner.stats.freed += 1;
                } else {
                    inner.live_slots += 1;
                }
                inner.slots.insert(
                    slot,
                    JitSlotEntry {
                        epoch: next_ep,
                        module: Some(module.clone()),
                    },
                );
                inner.record_epoch(next_ep, slot, Some(module));
                inner.stats.compiled += 1;
                inner.stats.bytes += wasm_bytes.len() as u64;
                inner.stats.compile_ms += ms;
                if ms > inner.stats.max_compile_ms {
                    inner.stats.max_compile_ms = ms;
                }
                inner.stats.live = inner.live_slots as u64;
                if inner.stats.live > inner.stats.max_live {
                    inner.stats.max_live = inner.stats.live;
                }
                self.epoch.store(next_ep, Ordering::Release);
                next_ep
            };
            task_jit.synced_epoch = new_epoch;
            Ok(())
        })();

        match res {
            Ok(()) => 0,
            Err(_) => {
                let mut inner = self.inner.lock().unwrap();
                inner.stats.failed += 1;
                -1
            }
        }
    }

    /// Free `slot`, restoring the saved fallback entry in this task and marking it freed globally.
    pub fn free<T: 'static>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        task_jit: &mut TaskJitState,
        slot: u32,
    ) {
        if !self.enabled {
            return;
        }
        if let Some(table) = task_jit.table
            && let Some(orig) = task_jit.saved_originals.remove(&slot)
        {
            let _ = table.set(&mut store, slot as u64, orig);
        }
        let mut inner = self.inner.lock().unwrap();
        if let Some(entry) = inner.slots.get_mut(&slot)
            && entry.module.is_some()
        {
            let next_ep = self.epoch.load(Ordering::Relaxed) + 1;
            entry.module = None;
            entry.epoch = next_ep;
            inner.record_epoch(next_ep, slot, None);
            inner.live_slots = inner.live_slots.saturating_sub(1);
            inner.stats.freed += 1;
            inner.stats.live = inner.live_slots as u64;
            self.epoch.store(next_ep, Ordering::Release);
            task_jit.synced_epoch = next_ep;
        }
    }
}

fn instantiate_jit_module<T: 'static>(
    mut store: impl AsContextMut<Data = T>,
    _engine: &Engine,
    memory: &SharedMemory,
    table: Table,
    module: &Module,
) -> Result<wasmtime::Func> {
    let mut stack_imports: [Option<Extern>; 2] = [None, None];
    let mut count = 0usize;
    for imp in module.imports() {
        let ext = match (imp.module(), imp.name()) {
            ("env", "memory") => Extern::SharedMemory(memory.clone()),
            ("env", "table") => Extern::Table(table),
            (m, n) => return Err(format_err!("unexpected jit import {m}.{n}")),
        };
        if count >= 2 {
            return Err(format_err!("unexpected extra jit import"));
        }
        stack_imports[count] = Some(ext);
        count += 1;
    }
    let inst = match count {
        0 => Instance::new(&mut store, module, &[])?,
        1 => Instance::new(&mut store, module, &[stack_imports[0].take().unwrap()])?,
        _ => Instance::new(
            &mut store,
            module,
            &[
                stack_imports[0].take().unwrap(),
                stack_imports[1].take().unwrap(),
            ],
        )?,
    };
    inst.get_func(&mut store, "f")
        .ok_or_else(|| format_err!("jit module exports no function 'f'"))
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    #[test]
    fn vcpus_and_task_stores_share_cumulative_limits() {
        let budget = Arc::new(Mutex::new(JitBudget::default()));
        let first = SharedJitState::with_budget(true, budget.clone());
        let second = SharedJitState::with_budget(true, budget.clone());
        assert!(first.accepts(1));
        budget.lock().unwrap().attempts = 16_384;
        assert!(!second.accepts(1));
        let mut budget = budget.lock().unwrap();
        budget.instances = 65_535;
        assert!(budget.instance());
        assert!(!budget.instance());
    }
}
