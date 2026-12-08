//! Reserve configured maxima before allocating memory, rather than counting RSS.

use std::sync::{Arc, Mutex, OnceLock};
use wasmtime::{Result, bail};

#[derive(Clone, Debug)]
pub struct MachineBudget(Arc<BudgetInner>);

#[derive(Debug)]
struct BudgetInner {
    maximum: u64,
    used: Mutex<u64>,
}

impl MachineBudget {
    pub fn new(maximum_bytes: u64) -> Self {
        Self(Arc::new(BudgetInner {
            maximum: maximum_bytes,
            used: Mutex::new(0),
        }))
    }

    pub fn reserved_bytes(&self) -> u64 {
        *self.0.used.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn reserve(&self, bytes: u64) -> Result<Reservation> {
        let mut used = self.0.used.lock().unwrap_or_else(|e| e.into_inner());
        let next = used
            .checked_add(bytes)
            .filter(|n| *n <= self.0.maximum)
            .ok_or_else(|| {
                wasmtime::format_err!(
                    "machine memory budget exceeded: {used} + {bytes} > {}",
                    self.0.maximum
                )
            })?;
        if bytes == 0 {
            bail!("empty machine memory reservation");
        }
        *used = next;
        Ok(Reservation {
            budget: self.clone(),
            bytes,
        })
    }
}

impl Default for MachineBudget {
    fn default() -> Self {
        static DEFAULT: OnceLock<MachineBudget> = OnceLock::new();
        // This is a shared process budget; callers may supply a stricter one.
        DEFAULT
            .get_or_init(|| Self::new(16 * 1024 * 1024 * 1024))
            .clone()
    }
}

pub(crate) struct Reservation {
    budget: MachineBudget,
    bytes: u64,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut used = self.budget.0.used.lock().unwrap_or_else(|e| e.into_inner());
        *used -= self.bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_share_a_limit_and_release_on_failure_or_drop() {
        let budget = MachineBudget::new(128);
        let a = budget.reserve(96).unwrap();
        assert!(budget.clone().reserve(33).is_err());
        assert_eq!(budget.reserved_bytes(), 96);
        let b = budget.reserve(32).unwrap();
        drop(a);
        assert_eq!(budget.reserved_bytes(), 32);
        drop(b);
        assert_eq!(budget.reserved_bytes(), 0);
        assert!(budget.reserve(u64::MAX).is_err());
    }
}
