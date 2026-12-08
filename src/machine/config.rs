//! Configuration for the experimental, firmware-facing ARM64 machine.

use std::time::Duration;
use wasmtime::{Result, bail};

pub const MACHINE_ABI_VERSION: u32 = 1;
pub const MACHINE_PROFILE: &str = "unkernel-arm64-bringup-v1";
pub const RAM_BASE: u64 = 0x4000_0000;
pub const CONTROL_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_ROM_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_RUNTIME_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_CPUS: u32 = 2;
pub const MAX_SLICE: u64 = 1_000_000;
pub(crate) const PAGE_BYTES: u64 = 65_536;

/// A guest physical address. This is never a Wasm linear-memory offset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuestPa(pub u64);

#[derive(Clone, Debug)]
pub struct MachineConfig {
    /// Guest RAM only; emulator control memory is budgeted separately.
    pub memory_mib: u32,
    /// Cooperatively scheduled guest CPUs, each with its own architectural state.
    pub cpus: u32,
    /// Bounds each entry into untrusted Wasm, including initialization.
    pub call_timeout: Duration,
    /// Maximum pending serial output. Excess bytes are counted and discarded.
    pub serial_buffer_bytes: usize,
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self {
            memory_mib: 256,
            cpus: 1,
            call_timeout: Duration::from_secs(5),
            serial_buffer_bytes: 1024 * 1024,
        }
    }
}

impl MachineConfig {
    pub(crate) fn layout(&self, rom_bytes: usize) -> Result<MemoryLayout> {
        if !(16..=8192).contains(&self.memory_mib) {
            bail!("system machine RAM must be in 16..=8192 MiB");
        }
        if !(1..=MAX_CPUS).contains(&self.cpus) {
            bail!("system machine supports 1..={MAX_CPUS} cooperative CPUs");
        }
        if self.call_timeout.is_zero() || self.call_timeout > Duration::from_secs(300) {
            bail!("machine call timeout must be greater than zero and at most 300 seconds");
        }
        if !(1..=16 * 1024 * 1024).contains(&self.serial_buffer_bytes) {
            bail!("machine serial buffer must be in 1..=16777216 bytes");
        }
        if rom_bytes as u64 > MAX_ROM_BYTES {
            bail!("firmware ROM exceeds 64 MiB");
        }
        let ram_bytes = u64::from(self.memory_mib) * 1024 * 1024;
        let rom_offset = CONTROL_BYTES + ram_bytes;
        let total_bytes = (rom_offset + rom_bytes as u64).div_ceil(PAGE_BYTES) * PAGE_BYTES;
        // A 32-bit host cannot represent the configured linear-memory range.
        usize::try_from(total_bytes)
            .map_err(|_| wasmtime::format_err!("machine memory requires a 64-bit host"))?;
        Ok(MemoryLayout {
            ram_bytes,
            rom_offset,
            rom_bytes: rom_bytes as u64,
            total_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MemoryLayout {
    pub ram_bytes: u64,
    pub rom_offset: u64,
    pub rom_bytes: u64,
    pub total_bytes: u64,
}

impl MemoryLayout {
    /// Translate a *complete* physical range before exposing any host slice.
    pub fn backing(&self, pa: GuestPa, len: usize, write: bool) -> Result<usize> {
        let len = u64::try_from(len)?;
        if let Some(offset) = pa.0.checked_sub(RAM_BASE)
            && offset <= self.ram_bytes
            && len <= self.ram_bytes - offset
        {
            return Ok(usize::try_from(CONTROL_BYTES + offset)?);
        }
        if !write && pa.0 <= self.rom_bytes && len <= self.rom_bytes - pa.0 {
            return Ok(usize::try_from(self.rom_offset + pa.0)?);
        }
        bail!(
            "unmapped or read-only guest physical range {:#x}+{len:#x}",
            pa.0
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_addresses_never_name_control_memory() {
        let map = MachineConfig::default().layout(4096).unwrap();
        assert_eq!(
            map.backing(GuestPa(RAM_BASE), 4, true).unwrap(),
            CONTROL_BYTES as usize
        );
        assert_eq!(
            map.backing(GuestPa(0), 4, false).unwrap(),
            map.rom_offset as usize
        );
        assert!(map.backing(GuestPa(0), 4, true).is_err());
        assert!(map.backing(GuestPa(CONTROL_BYTES), 4, false).is_err());
        assert!(map.backing(GuestPa(u64::MAX - 2), 8, false).is_err());
        assert!(
            map.backing(GuestPa(RAM_BASE + map.ram_bytes - 2), 8, true)
                .is_err()
        );
    }

    #[test]
    fn high_ram_has_no_32_bit_alias() {
        let map = MachineConfig {
            memory_mib: 8192,
            ..Default::default()
        }
        .layout(0)
        .unwrap();
        let low = map.backing(GuestPa(RAM_BASE + 8), 8, true).unwrap();
        let high = map
            .backing(GuestPa(RAM_BASE + (1 << 32) + 8), 8, true)
            .unwrap();
        assert_eq!(high as u64 - low as u64, 1 << 32);
        assert!(map.total_bytes > 1 << 32);
    }
}
