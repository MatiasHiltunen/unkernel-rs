//! Experimental ARM64 system machine, separate from the Linux kernel-host ABI.
//!
//! The standalone runtime runs firmware and owns EL0/EL1 exception delivery.
//! It does not expose Windows syscalls as host imports. This bring-up profile is
//! not yet a Windows-compatible board; consult `system/README.md` for its gates.

mod budget;
mod config;
mod runner;

pub use budget::MachineBudget;
pub use config::{
    CONTROL_BYTES, GuestPa, MACHINE_ABI_VERSION, MACHINE_PROFILE, MachineConfig, RAM_BASE,
};
pub use runner::{CpuExit, Machine, MachineCapabilities, MachineStop, RunReport};
