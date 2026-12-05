//! Host-side `kwinput` evdev driver (keyboard, relative mouse, absolute tablet).
//!
//! Matches `drivers/input/kwinput.c` in upstream `unkernel`:
//! - Device `0`: keyboard (`EV_KEY`, Linux keycodes from `<linux/input-event-codes.h>`)
//! - Device `1`: relative mouse (`REL_X`, `REL_Y`, `REL_WHEEL`, `BTN_LEFT`/`RIGHT`/`MIDDLE`)
//! - Device `2`: absolute tablet (`ABS_X`/`ABS_Y` in `0..=32767`, `BTN_*`, `REL_WHEEL`)
//!
//! Each wire event written by `wasm_driver_input_read(buf, max)` is 12 bytes little-endian:
//! `[u16 dev, u16 ev_type, u16 code, u16 reserved(0), i32 value]`.
//! Raising `IRQ_INPUT_BIT` (`1 << 5`) wakes the guest kernel's `kwinput_irq` handler.

use crate::host::shared_mem_write;
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use wasmtime::SharedMemory;

pub const EV_SYN: u16 = 0;
pub const EV_KEY: u16 = 1;
pub const EV_REL: u16 = 2;
pub const EV_ABS: u16 = 3;

pub const SYN_REPORT: u16 = 0;
pub const REL_X: u16 = 0;
pub const REL_Y: u16 = 1;
pub const REL_WHEEL: u16 = 8;
pub const ABS_X: u16 = 0;
pub const ABS_Y: u16 = 1;
pub const ABS_MAX: i32 = 32767;

pub const BTN_LEFT: u16 = 0x110;
pub const BTN_RIGHT: u16 = 0x111;
pub const BTN_MIDDLE: u16 = 0x112;

pub const INPUT_KEYBOARD: u16 = 0;
pub const INPUT_MOUSE: u16 = 1;
pub const INPUT_TABLET: u16 = 2;

const ENODEV: i64 = 19;
const MAX_QUEUED_EVENTS: usize = 4096;
const WIRE_EVENT_BYTES: usize = 12;

/// Which `kwinput` evdev nodes currently have at least one open reader in guest Linux.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputState {
    pub keyboard: bool,
    pub mouse: bool,
    pub tablet: bool,
}

impl InputState {
    pub fn from_mask(mask: u32) -> Self {
        Self {
            keyboard: (mask & (1 << INPUT_KEYBOARD)) != 0,
            mouse: (mask & (1 << INPUT_MOUSE)) != 0,
            tablet: (mask & (1 << INPUT_TABLET)) != 0,
        }
    }

    pub fn any_open(self) -> bool {
        self.keyboard || self.mouse || self.tablet
    }
}

/// Runtime input counters.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct InputStats {
    pub probed: bool,
    pub delivered: u64,
    pub dropped: u64,
}

#[derive(Debug, Clone, Copy)]
struct QueuedEvent {
    dev: u16,
    ev_type: u16,
    code: u16,
    value: i32,
}

struct InputInner {
    mask: u32,
    queue: VecDeque<QueuedEvent>,
    keys_down: HashSet<u16>,
    mouse_buttons: HashSet<u16>,
    tablet_buttons: HashSet<u16>,
    last_abs: (i32, i32),
    stats: InputStats,
}

/// Host state backing `wasm_driver_input_*`.
pub struct InputHost {
    enabled: bool,
    raise_irq: Arc<dyn Fn() + Send + Sync>,
    inner: Mutex<InputInner>,
}

impl InputHost {
    pub fn new(enabled: bool, raise_irq: Arc<dyn Fn() + Send + Sync>) -> Arc<Self> {
        Arc::new(Self {
            enabled,
            raise_irq,
            inner: Mutex::new(InputInner {
                mask: 0,
                queue: VecDeque::with_capacity(256),
                keys_down: HashSet::new(),
                mouse_buttons: HashSet::new(),
                tablet_buttons: HashSet::new(),
                last_abs: (-1, -1),
                stats: InputStats::default(),
            }),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn state(&self) -> InputState {
        InputState::from_mask(self.inner.lock().unwrap().mask)
    }

    pub fn stats(&self) -> InputStats {
        self.inner.lock().unwrap().stats
    }

    /// `wasm_driver_input_init() -> i64`
    pub fn driver_init(&self) -> i64 {
        let mut inner = self.inner.lock().unwrap();
        inner.stats.probed = true;
        if self.enabled { 0 } else { -ENODEV }
    }

    /// `wasm_driver_input_read(buf_ptr, max_events) -> i64`
    pub fn driver_read(&self, memory: &SharedMemory, buf_ptr: u64, max_events: i64) -> i64 {
        if max_events <= 0 {
            return 0;
        }
        let Ok(addr) = usize::try_from(buf_ptr) else {
            return 0;
        };
        let data = memory.data();
        if addr >= data.len() {
            return 0;
        }
        let max_by_mem = (data.len() - addr) / WIRE_EVENT_BYTES;
        let cap = (max_events as usize).min(max_by_mem).min(256);
        if cap == 0 {
            return 0;
        }

        let mut stack_buf = [0u8; 256 * WIRE_EVENT_BYTES];
        let count = {
            let mut inner = self.inner.lock().unwrap();
            let n = cap.min(inner.queue.len());
            for i in 0..n {
                let ev = inner.queue.pop_front().unwrap();
                let off = i * WIRE_EVENT_BYTES;
                stack_buf[off..off + 2].copy_from_slice(&ev.dev.to_le_bytes());
                stack_buf[off + 2..off + 4].copy_from_slice(&ev.ev_type.to_le_bytes());
                stack_buf[off + 4..off + 6].copy_from_slice(&ev.code.to_le_bytes());
                stack_buf[off + 6..off + 8].copy_from_slice(&0u16.to_le_bytes());
                stack_buf[off + 8..off + 12].copy_from_slice(&ev.value.to_le_bytes());
            }
            inner.stats.delivered += n as u64;
            n
        };

        if count > 0 {
            shared_mem_write(data, addr, &stack_buf[..count * WIRE_EVENT_BYTES]);
        }
        count as i64
    }

    /// `wasm_driver_input_state(open_mask)`
    pub fn driver_state(&self, open_mask: u32) {
        let should_raise = {
            let mut inner = self.inner.lock().unwrap();
            let closed = inner.mask & !open_mask;
            inner.mask = open_mask;
            let mut queued_any = false;
            if (closed & (1 << INPUT_KEYBOARD)) != 0 {
                let down: Vec<u16> = inner.keys_down.drain().collect();
                for code in down {
                    queued_any |=
                        push_frame(&mut inner, INPUT_KEYBOARD, &[(EV_KEY, code, 0)], true);
                }
            }
            if (closed & (1 << INPUT_MOUSE)) != 0 {
                let down: Vec<u16> = inner.mouse_buttons.drain().collect();
                for btn in down {
                    queued_any |= push_frame(&mut inner, INPUT_MOUSE, &[(EV_KEY, btn, 0)], true);
                }
            }
            if (closed & (1 << INPUT_TABLET)) != 0 {
                let down: Vec<u16> = inner.tablet_buttons.drain().collect();
                for btn in down {
                    queued_any |= push_frame(&mut inner, INPUT_TABLET, &[(EV_KEY, btn, 0)], true);
                }
                inner.last_abs = (-1, -1);
            }
            queued_any
        };
        if should_raise {
            (self.raise_irq)();
        }
    }

    /// Send a Linux evdev keyboard press (`down = true`) or release (`down = false`).
    /// Returns `true` if queued for the guest.
    pub fn key(&self, linux_code: u16, down: bool) -> bool {
        if !self.enabled || linux_code == 0 {
            return false;
        }
        let sent = {
            let mut inner = self.inner.lock().unwrap();
            let open = (inner.mask & (1 << INPUT_KEYBOARD)) != 0;
            if down {
                if !open {
                    inner.stats.dropped += 1;
                    return false;
                }
                let val = if inner.keys_down.insert(linux_code) {
                    1
                } else {
                    2 // auto-repeat
                };
                push_frame(
                    &mut inner,
                    INPUT_KEYBOARD,
                    &[(EV_KEY, linux_code, val)],
                    false,
                )
            } else if inner.keys_down.remove(&linux_code) {
                push_frame(&mut inner, INPUT_KEYBOARD, &[(EV_KEY, linux_code, 0)], true)
            } else {
                false
            }
        };
        if sent {
            (self.raise_irq)();
        }
        sent
    }

    /// Send a relative mouse movement delta (`REL_X`, `REL_Y`).
    pub fn move_rel(&self, dx: i32, dy: i32) -> bool {
        if !self.enabled || (dx == 0 && dy == 0) {
            return false;
        }
        let sent = {
            let mut inner = self.inner.lock().unwrap();
            if (inner.mask & (1 << INPUT_MOUSE)) == 0 {
                inner.stats.dropped += 1;
                return false;
            }
            let mut evs = [(0u16, 0u16, 0i32); 2];
            let mut n = 0;
            if dx != 0 {
                evs[n] = (EV_REL, REL_X, dx);
                n += 1;
            }
            if dy != 0 {
                evs[n] = (EV_REL, REL_Y, dy);
                n += 1;
            }
            push_frame(&mut inner, INPUT_MOUSE, &evs[..n], false)
        };
        if sent {
            (self.raise_irq)();
        }
        sent
    }

    /// Send a mouse button press/release on the relative mouse device.
    pub fn mouse_button(&self, btn: u16, down: bool) -> bool {
        if !self.enabled {
            return false;
        }
        let sent = {
            let mut inner = self.inner.lock().unwrap();
            let open = (inner.mask & (1 << INPUT_MOUSE)) != 0;
            if down {
                if !open {
                    inner.stats.dropped += 1;
                    return false;
                }
                inner.mouse_buttons.insert(btn);
                push_frame(&mut inner, INPUT_MOUSE, &[(EV_KEY, btn, 1)], false)
            } else if inner.mouse_buttons.remove(&btn) {
                push_frame(&mut inner, INPUT_MOUSE, &[(EV_KEY, btn, 0)], true)
            } else {
                false
            }
        };
        if sent {
            (self.raise_irq)();
        }
        sent
    }

    /// Send normalized absolute pointer coordinates (`nx`, `ny` in `0.0..=1.0`) to the tablet device.
    pub fn move_abs(&self, nx: f32, ny: f32) -> bool {
        if !self.enabled {
            return false;
        }
        let x = (nx.clamp(0.0, 1.0) * ABS_MAX as f32).round() as i32;
        let y = (ny.clamp(0.0, 1.0) * ABS_MAX as f32).round() as i32;
        let sent = {
            let mut inner = self.inner.lock().unwrap();
            if (inner.mask & (1 << INPUT_TABLET)) == 0 {
                inner.stats.dropped += 1;
                return false;
            }
            if inner.last_abs == (x, y) {
                return true;
            }
            inner.last_abs = (x, y);
            push_frame(
                &mut inner,
                INPUT_TABLET,
                &[(EV_ABS, ABS_X, x), (EV_ABS, ABS_Y, y)],
                false,
            )
        };
        if sent {
            (self.raise_irq)();
        }
        sent
    }

    /// Send a button press/release on the absolute tablet device (used by desktops / Xorg / Wayland).
    pub fn tablet_button(&self, btn: u16, down: bool) -> bool {
        if !self.enabled {
            return false;
        }
        let sent = {
            let mut inner = self.inner.lock().unwrap();
            let open = (inner.mask & (1 << INPUT_TABLET)) != 0;
            if down {
                if !open {
                    inner.stats.dropped += 1;
                    return false;
                }
                inner.tablet_buttons.insert(btn);
                push_frame(&mut inner, INPUT_TABLET, &[(EV_KEY, btn, 1)], false)
            } else if inner.tablet_buttons.remove(&btn) {
                push_frame(&mut inner, INPUT_TABLET, &[(EV_KEY, btn, 0)], true)
            } else {
                false
            }
        };
        if sent {
            (self.raise_irq)();
        }
        sent
    }

    /// Send a vertical scroll wheel delta to tablet (if open) or mouse.
    pub fn wheel(&self, clicks: i32) -> bool {
        if !self.enabled || clicks == 0 {
            return false;
        }
        let sent = {
            let mut inner = self.inner.lock().unwrap();
            let dev = if (inner.mask & (1 << INPUT_TABLET)) != 0 {
                INPUT_TABLET
            } else if (inner.mask & (1 << INPUT_MOUSE)) != 0 {
                INPUT_MOUSE
            } else {
                inner.stats.dropped += 1;
                return false;
            };
            push_frame(&mut inner, dev, &[(EV_REL, REL_WHEEL, clicks)], false)
        };
        if sent {
            (self.raise_irq)();
        }
        sent
    }

    /// Release all currently pressed keys and buttons (call on window focus loss).
    pub fn release_all(&self) {
        let should_raise = {
            let mut inner = self.inner.lock().unwrap();
            let mut queued_any = false;
            let keys: Vec<u16> = inner.keys_down.drain().collect();
            for code in keys {
                queued_any |= push_frame(&mut inner, INPUT_KEYBOARD, &[(EV_KEY, code, 0)], true);
            }
            let mb: Vec<u16> = inner.mouse_buttons.drain().collect();
            for btn in mb {
                queued_any |= push_frame(&mut inner, INPUT_MOUSE, &[(EV_KEY, btn, 0)], true);
            }
            let tb: Vec<u16> = inner.tablet_buttons.drain().collect();
            for btn in tb {
                queued_any |= push_frame(&mut inner, INPUT_TABLET, &[(EV_KEY, btn, 0)], true);
            }
            queued_any
        };
        if should_raise {
            (self.raise_irq)();
        }
    }
}

fn push_frame(
    inner: &mut InputInner,
    dev: u16,
    events: &[(u16, u16, i32)],
    force_release: bool,
) -> bool {
    let needed = events.len() + 1; // + SYN_REPORT
    if !force_release && inner.queue.len() + needed > MAX_QUEUED_EVENTS {
        inner.stats.dropped += events.len() as u64;
        return false;
    }
    while inner.queue.len() + needed > MAX_QUEUED_EVENTS {
        inner.queue.pop_front();
    }
    for &(ev_type, code, value) in events {
        inner.queue.push_back(QueuedEvent {
            dev,
            ev_type,
            code,
            value,
        });
    }
    inner.queue.push_back(QueuedEvent {
        dev,
        ev_type: EV_SYN,
        code: SYN_REPORT,
        value: 0,
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wasmtime::{Config, Engine, MemoryType};

    #[test]
    fn input_host_encodes_wire_events_and_releases_on_close() {
        let mut cfg = Config::new();
        cfg.wasm_threads(true);
        cfg.shared_memory(true);
        let engine = Engine::new(&cfg).unwrap();
        let mem = SharedMemory::new(&engine, MemoryType::shared(1, 1)).unwrap();

        let irqs = Arc::new(AtomicUsize::new(0));
        let irqs_cb = irqs.clone();
        let input = InputHost::new(
            true,
            Arc::new(move || {
                irqs_cb.fetch_add(1, Ordering::SeqCst);
            }),
        );
        assert_eq!(input.driver_init(), 0);
        // Dropped while no device is open.
        assert!(!input.key(30, true));
        assert_eq!(input.stats().dropped, 1);

        // Open keyboard + tablet.
        input.driver_state((1 << INPUT_KEYBOARD) | (1 << INPUT_TABLET));
        assert!(input.key(30, true));
        assert!(input.move_abs(0.5, 0.25));
        assert_eq!(irqs.load(Ordering::SeqCst), 2);

        // Closing keyboard automatically queues release of key 30.
        input.driver_state(1 << INPUT_TABLET);
        assert_eq!(irqs.load(Ordering::SeqCst), 3);

        // Read all 7 events: (KEY 30 down, SYN), (ABS_X, ABS_Y, SYN), (KEY 30 up, SYN).
        let n = input.driver_read(&mem, 64, 16);
        assert_eq!(n, 7);
        let mut raw = [0u8; 7 * WIRE_EVENT_BYTES];
        crate::host::shared_mem_read(mem.data(), 64, &mut raw);
        let decode = |i: usize| {
            let off = i * WIRE_EVENT_BYTES;
            (
                u16::from_le_bytes(raw[off..off + 2].try_into().unwrap()),
                u16::from_le_bytes(raw[off + 2..off + 4].try_into().unwrap()),
                u16::from_le_bytes(raw[off + 4..off + 6].try_into().unwrap()),
                i32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap()),
            )
        };
        assert_eq!(decode(0), (INPUT_KEYBOARD, EV_KEY, 30, 1));
        assert_eq!(decode(1), (INPUT_KEYBOARD, EV_SYN, SYN_REPORT, 0));
        assert_eq!(decode(2), (INPUT_TABLET, EV_ABS, ABS_X, 16384));
        assert_eq!(decode(3), (INPUT_TABLET, EV_ABS, ABS_Y, 8192));
        assert_eq!(decode(4), (INPUT_TABLET, EV_SYN, SYN_REPORT, 0));
        assert_eq!(decode(5), (INPUT_KEYBOARD, EV_KEY, 30, 0));
        assert_eq!(decode(6), (INPUT_KEYBOARD, EV_SYN, SYN_REPORT, 0));
    }
}
