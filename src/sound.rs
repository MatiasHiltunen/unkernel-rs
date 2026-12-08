//! Host-side `kwsnd` ALSA playback & capture driver (`sound/drivers/kwsnd.c`).
//!
//! Matches upstream `unkernel`'s paravirtual sound ABI:
//! - `wasm_driver_sound_init() -> i64`: `< 0` (`-ENODEV`) disables sound; otherwise registers
//!   ALSA card 0 (`hw:0,0`, `/dev/snd/pcmC0D0p`). The low bits report the preferred host rate
//!   (e.g. `48000` Hz), and bit 30 (`INIT_CAPTURE`) enables the capture substream (`/dev/snd/pcmC0D0c`).
//! - `wasm_driver_sound_event(event, rate, channels, format)` and
//!   `wasm_driver_sound_capture_event(...)`: report stream lifecycle transitions
//!   (`0 = close`, `1 = open`, `2 = prepare`, `3 = start`, `4 = stop` / `drain` when `rate == 1`).
//! - `wasm_driver_sound_write(buf, bytes) -> i64`: copies guest PCM frames (`U8` or `S16_LE`,
//!   mono or stereo, `8000..=48000` Hz) from Wasm `SharedMemory` into the configured [`SoundSink`]
//!   and returns the number of frames still queued on the host (reported as ALSA `snd_pcm_delay`).
//! - `wasm_driver_sound_read(buf, bytes) -> i64`: pulls mono `f32` capture frames from the
//!   configured [`SoundSource`], converts them into the active stream's PCM format, and writes
//!   them into Wasm `SharedMemory`.

use crate::host::{shared_mem_read, shared_mem_write};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use wasmtime::SharedMemory;

const ENODEV: i64 = 19;
/// Bit 30 of `wasm_driver_sound_init()` return value (`KWSND_INIT_CAPTURE`).
const INIT_CAPTURE: u64 = 1 << 30;
/// Maximum bytes copied in a single `sound_write` / `sound_read` import call (DoS guard).
const MAX_IO_BYTES: usize = 1 << 20;

/// ALSA `SNDRV_PCM_FORMAT_U8` (unsigned 8-bit PCM).
pub const SOUND_FORMAT_U8: u32 = 1;
/// ALSA `SNDRV_PCM_FORMAT_S16_LE` (signed 16-bit little-endian PCM).
pub const SOUND_FORMAT_S16_LE: u32 = 2;

/// Native output sample rate used by [`NativeAudioSink`].
pub const NATIVE_AUDIO_RATE: u32 = 48_000;

/// Negotiated PCM stream format reported on `SoundEvent::Prepare`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundFormat {
    /// Frames per second (typically `8000..=48000`).
    pub rate: u32,
    /// `1` (mono) or `2` (interleaved stereo: left, right).
    pub channels: u32,
    /// [`SOUND_FORMAT_U8`] or [`SOUND_FORMAT_S16_LE`].
    pub format: u32,
    /// Bytes per frame (`channels * sample_bytes`).
    pub frame_bytes: u32,
}

impl SoundFormat {
    pub fn from_raw(rate: u32, channels: u32, format: u32) -> Option<Self> {
        let sample_bytes = match format {
            SOUND_FORMAT_U8 => 1u32,
            SOUND_FORMAT_S16_LE => 2u32,
            _ => return None,
        };
        if !(1..=2).contains(&channels) || rate == 0 || rate > 192_000 {
            return None;
        }
        Some(Self {
            rate,
            channels,
            format,
            frame_bytes: sample_bytes * channels,
        })
    }

    pub fn format_label(self) -> &'static str {
        match self.format {
            SOUND_FORMAT_U8 => "U8",
            SOUND_FORMAT_S16_LE => "S16",
            _ => "?",
        }
    }
}

/// Lifecycle events emitted by `wasm_driver_sound_event` / `wasm_driver_sound_capture_event`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SoundEvent {
    Close,
    Open,
    Prepare,
    Start,
    Stop,
    Drain,
}

/// Current state of a playback or capture substream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundState {
    pub open: bool,
    pub playing: bool,
    pub format: Option<SoundFormat>,
}

/// Runtime playback counters.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SoundStats {
    pub probed: bool,
    pub opens: u64,
    pub starts: u64,
    pub stops: u64,
    pub chunks: u64,
    pub frames: u64,
    pub bytes: u64,
}

/// Runtime capture counters.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SoundCaptureStats {
    pub opens: u64,
    pub starts: u64,
    pub stops: u64,
    pub frames: u64,
    pub silent_frames: u64,
}

/// Snapshot of active playback and capture substream state preserved across RAM snapshots.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundSnapshot {
    pub playback: SoundState,
    pub capture: SoundState,
}

impl SoundSnapshot {
    pub(crate) fn validate(&self) -> wasmtime::Result<()> {
        for state in [self.playback, self.capture] {
            if let Some(fmt) = state.format {
                let Some(expected) = SoundFormat::from_raw(fmt.rate, fmt.channels, fmt.format)
                else {
                    wasmtime::bail!("snapshot sound format is invalid");
                };
                if expected.frame_bytes != fmt.frame_bytes {
                    wasmtime::bail!("snapshot sound frame_bytes is inconsistent");
                }
            }
        }
        Ok(())
    }
}

/// Consumer receiving guest playback PCM chunks from `kwsnd`.
pub trait SoundSink: Send + Sync + fmt::Debug {
    /// Preferred host playback rate in Hz (`0` = no preference).
    fn preferred_rate(&self) -> u32 {
        NATIVE_AUDIO_RATE
    }
    /// Called on stream lifecycle transitions (`Open`, `Prepare`, `Start`, `Stop`, `Drain`, `Close`).
    fn on_state(&self, _state: SoundState, _event: SoundEvent) {}
    /// Receives interleaved PCM bytes in `format` and returns the number of frames (at `format.rate`)
    /// still queued for host output (reported back to guest ALSA as `snd_pcm_delay`).
    fn on_chunk(&self, format: SoundFormat, pcm: &[u8]) -> u64;
}

/// Producer supplying mono `f32` (`-1.0..=1.0`) microphone/capture samples to `kwsnd`.
pub trait SoundSource: Send + Sync + fmt::Debug {
    /// Called on capture substream lifecycle transitions.
    fn on_state(&self, _state: SoundState, _event: SoundEvent) {}
    /// Writes up to `out.len()` mono samples in `[-1.0, 1.0]` at `rate` Hz and returns the count written.
    fn read_mono_f32(&self, out: &mut [f32], rate: u32) -> usize;
}

struct SoundInner {
    state: SoundState,
    stats: SoundStats,
    capture_state: SoundState,
    capture_stats: SoundCaptureStats,
    sink: Option<Arc<dyn SoundSink>>,
    source: Option<Arc<dyn SoundSource>>,
    /// Reusable scratch buffer for `driver_write` (zero steady-state allocs).
    pcm_scratch: Vec<u8>,
    /// Reusable scratch buffer for `driver_read` (zero steady-state allocs).
    cap_f32_scratch: Vec<f32>,
    cap_pcm_scratch: Vec<u8>,
}

/// Host state backing `wasm_driver_sound_*`.
pub struct SoundHost {
    enabled: bool,
    capture_enabled: bool,
    preferred_rate: u32,
    muted: AtomicBool,
    volume_bits: AtomicU32,
    peak_bits: AtomicU32,
    inner: Mutex<SoundInner>,
}

impl fmt::Debug for SoundHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SoundHost")
            .field("enabled", &self.enabled)
            .field("capture_enabled", &self.capture_enabled)
            .field("preferred_rate", &self.preferred_rate)
            .finish()
    }
}

impl SoundHost {
    pub fn new(
        enabled: bool,
        capture_enabled: bool,
        preferred_rate: u32,
        sink: Option<Arc<dyn SoundSink>>,
        source: Option<Arc<dyn SoundSource>>,
    ) -> Arc<Self> {
        let rate = if preferred_rate > 0 {
            preferred_rate
        } else {
            sink.as_ref()
                .map_or(NATIVE_AUDIO_RATE, |s| s.preferred_rate())
        };
        Arc::new(Self {
            enabled: enabled || capture_enabled || sink.is_some(),
            capture_enabled: capture_enabled || source.is_some(),
            preferred_rate: rate,
            muted: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0f32.to_bits()),
            peak_bits: AtomicU32::new(0.0f32.to_bits()),
            inner: Mutex::new(SoundInner {
                state: SoundState::default(),
                stats: SoundStats::default(),
                capture_state: SoundState::default(),
                capture_stats: SoundCaptureStats::default(),
                sink,
                source,
                pcm_scratch: Vec::with_capacity(4096),
                cap_f32_scratch: Vec::with_capacity(2048),
                cap_pcm_scratch: Vec::with_capacity(8192),
            }),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled || self.capture_enabled
    }

    pub fn capture_enabled(&self) -> bool {
        self.capture_enabled
    }

    pub fn state(&self) -> SoundState {
        self.inner.lock().unwrap().state
    }

    pub fn stats(&self) -> SoundStats {
        self.inner.lock().unwrap().stats
    }

    pub fn capture_state(&self) -> SoundState {
        self.inner.lock().unwrap().capture_state
    }

    pub fn capture_stats(&self) -> SoundCaptureStats {
        self.inner.lock().unwrap().capture_stats
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Relaxed);
        if muted {
            self.peak_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        }
    }

    /// Playback gain multiplier (`0.0..=1.0`).
    pub fn volume(&self) -> f32 {
        f32::from_bits(self.volume_bits.load(Ordering::Relaxed))
    }

    pub fn set_volume(&self, volume: f32) {
        let clamped = volume.clamp(0.0, 1.0);
        self.volume_bits.store(clamped.to_bits(), Ordering::Relaxed);
    }

    /// Peak amplitude (`0.0..=1.0`) of the most recent playback chunk (for live HUD meters).
    pub fn peak_level(&self) -> f32 {
        if !self.state().playing || self.is_muted() {
            return 0.0;
        }
        f32::from_bits(self.peak_bits.load(Ordering::Relaxed))
    }

    /// Attach or replace the playback sink at runtime (replays open/prepare/start if active).
    pub fn set_sink(&self, sink: Option<Arc<dyn SoundSink>>) {
        let (state, sink_clone) = {
            let mut inner = self.inner.lock().unwrap();
            inner.sink = sink.clone();
            (inner.state, sink)
        };
        if let Some(s) = sink_clone {
            replay_state(state, |st, ev| s.on_state(st, ev));
        }
    }

    /// Attach or replace the capture source at runtime (replays open/prepare/start if active).
    pub fn set_source(&self, source: Option<Arc<dyn SoundSource>>) {
        let (state, src_clone) = {
            let mut inner = self.inner.lock().unwrap();
            inner.source = source.clone();
            (inner.capture_state, source)
        };
        if let Some(s) = src_clone {
            replay_state(state, |st, ev| s.on_state(st, ev));
        }
    }

    /// Notify sink/source of shutdown so any open audio handles are released cleanly.
    pub fn close_streams(&self) {
        let (sink, src, pb_open, cap_open) = {
            let mut inner = self.inner.lock().unwrap();
            let pb_open = inner.state.open;
            let cap_open = inner.capture_state.open;
            inner.state = SoundState::default();
            inner.capture_state = SoundState::default();
            (inner.sink.clone(), inner.source.clone(), pb_open, cap_open)
        };
        self.peak_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        if pb_open && let Some(s) = sink {
            s.on_state(SoundState::default(), SoundEvent::Close);
        }
        if cap_open && let Some(s) = src {
            s.on_state(SoundState::default(), SoundEvent::Close);
        }
    }

    pub(crate) fn snapshot(&self) -> Option<SoundSnapshot> {
        self.is_enabled().then(|| {
            let inner = self.inner.lock().unwrap();
            SoundSnapshot {
                playback: inner.state,
                capture: inner.capture_state,
            }
        })
    }

    pub(crate) fn restore(&self, saved: SoundSnapshot) {
        let (sink, src) = {
            let mut inner = self.inner.lock().unwrap();
            inner.stats.probed = true;
            inner.state = saved.playback;
            inner.capture_state = saved.capture;
            (inner.sink.clone(), inner.source.clone())
        };
        if let Some(s) = sink {
            replay_state(saved.playback, |st, ev| s.on_state(st, ev));
        }
        if let Some(s) = src {
            replay_state(saved.capture, |st, ev| s.on_state(st, ev));
        }
    }

    /// `wasm_driver_sound_init() -> i64`
    pub fn driver_init(&self) -> i64 {
        let mut inner = self.inner.lock().unwrap();
        inner.stats.probed = true;
        if !self.is_enabled() {
            return -ENODEV;
        }
        let rate = u64::from(if self.preferred_rate < 1_000_000 {
            self.preferred_rate
        } else {
            0
        });
        let bits = rate
            | if self.capture_enabled {
                INIT_CAPTURE
            } else {
                0
            };
        bits as i64
    }

    /// `wasm_driver_sound_event(event, rate, channels, format)`
    pub fn driver_event(&self, event: i32, rate: i32, channels: i32, format: i32) {
        let Some((ev, fmt)) = parse_event(event, rate, channels, format) else {
            return;
        };
        let (new_state, sink) = {
            let mut inner = self.inner.lock().unwrap();
            match ev {
                SoundEvent::Open => inner.stats.opens += 1,
                SoundEvent::Start => inner.stats.starts += 1,
                SoundEvent::Stop => inner.stats.stops += 1,
                _ => {}
            }
            let prev = inner.state;
            let next = SoundState {
                open: ev != SoundEvent::Close,
                playing: ev == SoundEvent::Start,
                format: match ev {
                    SoundEvent::Prepare => fmt,
                    SoundEvent::Open | SoundEvent::Close => None,
                    _ => prev.format,
                },
            };
            inner.state = next;
            (next, inner.sink.clone())
        };
        if !new_state.playing {
            self.peak_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        }
        if let Some(s) = sink {
            s.on_state(new_state, ev);
        }
    }

    /// `wasm_driver_sound_write(buf_ptr, bytes) -> i64` (returns host queued frames)
    pub fn driver_write(&self, memory: &SharedMemory, buf_ptr: u64, bytes: i64) -> i64 {
        if bytes <= 0 {
            return 0;
        }
        let Ok(addr) = usize::try_from(buf_ptr) else {
            return 0;
        };
        let n = (bytes as usize).min(MAX_IO_BYTES);
        let data = memory.data();
        if addr.checked_add(n).is_none_or(|e| e > data.len()) {
            return 0;
        }

        let muted = self.is_muted();
        let gain = if muted { 0.0 } else { self.volume() };
        let (fmt, sink, pcm) = {
            let mut inner = self.inner.lock().unwrap();
            let Some(fmt) = inner.state.format else {
                return 0;
            };
            let fb = fmt.frame_bytes as usize;
            if fb == 0 {
                return 0;
            }
            let frames = n / fb;
            if frames == 0 {
                return 0;
            }
            let aligned_bytes = frames * fb;
            inner.stats.chunks += 1;
            inner.stats.frames += frames as u64;
            inner.stats.bytes += aligned_bytes as u64;

            let Some(sink) = inner.sink.clone() else {
                return 0;
            };
            let mut scratch = std::mem::take(&mut inner.pcm_scratch);
            scratch.resize(aligned_bytes, 0);
            shared_mem_read(data, addr, &mut scratch);
            (fmt, sink, scratch)
        };

        let mut pcm = pcm;
        let peak = apply_gain_and_measure_peak(&mut pcm, fmt, gain);
        self.peak_bits.store(peak.to_bits(), Ordering::Relaxed);

        let queued = sink.on_chunk(fmt, &pcm);

        // Return scratch buffer for reuse.
        let mut inner = self.inner.lock().unwrap();
        if inner.pcm_scratch.capacity() < pcm.capacity() {
            inner.pcm_scratch = pcm;
        }
        queued.min(i64::MAX as u64) as i64
    }

    /// `wasm_driver_sound_capture_event(event, rate, channels, format)`
    pub fn driver_capture_event(&self, event: i32, rate: i32, channels: i32, format: i32) {
        let Some((ev, fmt)) = parse_event(event, rate, channels, format) else {
            return;
        };
        let (new_state, src) = {
            let mut inner = self.inner.lock().unwrap();
            match ev {
                SoundEvent::Open => inner.capture_stats.opens += 1,
                SoundEvent::Start => inner.capture_stats.starts += 1,
                SoundEvent::Stop => inner.capture_stats.stops += 1,
                _ => {}
            }
            let prev = inner.capture_state;
            let next = SoundState {
                open: ev != SoundEvent::Close,
                playing: ev == SoundEvent::Start,
                format: match ev {
                    SoundEvent::Prepare => fmt,
                    SoundEvent::Open | SoundEvent::Close => None,
                    _ => prev.format,
                },
            };
            inner.capture_state = next;
            (next, inner.source.clone())
        };
        if let Some(s) = src {
            s.on_state(new_state, ev);
        }
    }

    /// `wasm_driver_sound_read(buf_ptr, bytes) -> i64` (returns bytes written)
    pub fn driver_read(&self, memory: &SharedMemory, buf_ptr: u64, bytes: i64) -> i64 {
        if bytes <= 0 {
            return 0;
        }
        let Ok(addr) = usize::try_from(buf_ptr) else {
            return 0;
        };
        let n = (bytes as usize).min(MAX_IO_BYTES);
        let data = memory.data();
        if addr.checked_add(n).is_none_or(|e| e > data.len()) {
            return 0;
        }

        let (fmt, frames, src, mut f32_buf, mut pcm_buf) = {
            let mut inner = self.inner.lock().unwrap();
            if !inner.capture_state.playing {
                return 0;
            }
            let Some(fmt) = inner.capture_state.format else {
                return 0;
            };
            let fb = fmt.frame_bytes as usize;
            if fb == 0 {
                return 0;
            }
            let frames = n / fb;
            if frames == 0 {
                return 0;
            }
            let Some(src) = inner.source.clone() else {
                inner.capture_stats.frames += frames as u64;
                inner.capture_stats.silent_frames += frames as u64;
                return 0;
            };
            let f32_buf = std::mem::take(&mut inner.cap_f32_scratch);
            let pcm_buf = std::mem::take(&mut inner.cap_pcm_scratch);
            (fmt, frames, src, f32_buf, pcm_buf)
        };

        f32_buf.resize(frames, 0.0);
        let got = src
            .read_mono_f32(&mut f32_buf[..frames], fmt.rate)
            .min(frames);
        let written_bytes = got * (fmt.frame_bytes as usize);
        if got > 0 {
            pcm_buf.resize(written_bytes, 0);
            float_to_pcm(&f32_buf[..got], fmt, &mut pcm_buf[..written_bytes]);
            shared_mem_write(data, addr, &pcm_buf[..written_bytes]);
        }

        let mut inner = self.inner.lock().unwrap();
        inner.capture_stats.frames += frames as u64;
        inner.capture_stats.silent_frames += (frames - got) as u64;
        if inner.cap_f32_scratch.capacity() < f32_buf.capacity() {
            inner.cap_f32_scratch = f32_buf;
        }
        if inner.cap_pcm_scratch.capacity() < pcm_buf.capacity() {
            inner.cap_pcm_scratch = pcm_buf;
        }
        written_bytes as i64
    }
}

fn parse_event(
    event: i32,
    rate: i32,
    channels: i32,
    format: i32,
) -> Option<(SoundEvent, Option<SoundFormat>)> {
    let mut ev = match event {
        0 => SoundEvent::Close,
        1 => SoundEvent::Open,
        2 => SoundEvent::Prepare,
        3 => SoundEvent::Start,
        4 => SoundEvent::Stop,
        _ => return None,
    };
    let mut fmt = None;
    if ev == SoundEvent::Prepare {
        let r = u32::try_from(rate).ok()?;
        let c = u32::try_from(channels).ok()?;
        let f = u32::try_from(format).ok()?;
        fmt = Some(SoundFormat::from_raw(r, c, f)?);
    }
    if ev == SoundEvent::Stop && rate == 1 {
        ev = SoundEvent::Drain;
    }
    Some((ev, fmt))
}

fn replay_state(state: SoundState, mut notify: impl FnMut(SoundState, SoundEvent)) {
    if !state.open {
        return;
    }
    notify(
        SoundState {
            open: true,
            playing: false,
            format: None,
        },
        SoundEvent::Open,
    );
    if let Some(fmt) = state.format {
        notify(
            SoundState {
                open: true,
                playing: false,
                format: Some(fmt),
            },
            SoundEvent::Prepare,
        );
        if state.playing {
            notify(
                SoundState {
                    open: true,
                    playing: true,
                    format: Some(fmt),
                },
                SoundEvent::Start,
            );
        }
    }
}

fn apply_gain_and_measure_peak(pcm: &mut [u8], fmt: SoundFormat, gain: f32) -> f32 {
    let mut peak = 0.0f32;
    let unity = (gain - 1.0).abs() < 1e-4;
    let muted = gain <= 0.0;
    match fmt.format {
        SOUND_FORMAT_U8 => {
            if muted {
                pcm.fill(128);
                return 0.0;
            }
            for b in pcm.iter_mut() {
                let s = (*b as f32 - 128.0) / 128.0;
                let scaled = if unity {
                    s
                } else {
                    (s * gain).clamp(-1.0, 1.0)
                };
                if !unity {
                    *b = ((scaled * 128.0).round() + 128.0).clamp(0.0, 255.0) as u8;
                }
                peak = peak.max(scaled.abs());
            }
        }
        SOUND_FORMAT_S16_LE => {
            if muted {
                pcm.fill(0);
                return 0.0;
            }
            for chunk in pcm.chunks_exact_mut(2) {
                let raw = i16::from_le_bytes([chunk[0], chunk[1]]);
                let s = raw as f32 / 32768.0;
                let scaled = if unity {
                    s
                } else {
                    (s * gain).clamp(-1.0, 1.0)
                };
                if !unity {
                    let v = (scaled * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
                peak = peak.max(scaled.abs());
            }
        }
        _ => {}
    }
    peak
}

/// Convert mono `f32` samples in `[-1.0, 1.0]` into `format` PCM (duplicated across channels).
pub fn float_to_pcm(src: &[f32], format: SoundFormat, out: &mut [u8]) {
    let ch = format.channels as usize;
    match format.format {
        SOUND_FORMAT_U8 => {
            for (i, &s) in src.iter().enumerate() {
                let v = (s.clamp(-1.0, 1.0) * 128.0 + 128.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                for c in 0..ch {
                    if let Some(slot) = out.get_mut(i * ch + c) {
                        *slot = v;
                    }
                }
            }
        }
        SOUND_FORMAT_S16_LE => {
            for (i, &s) in src.iter().enumerate() {
                let v = (s.clamp(-1.0, 1.0) * 32767.0)
                    .round()
                    .clamp(-32768.0, 32767.0) as i16;
                let bytes = v.to_le_bytes();
                for c in 0..ch {
                    let off = (i * ch + c) * 2;
                    if off + 2 <= out.len() {
                        out[off..off + 2].copy_from_slice(&bytes);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Convert interleaved PCM bytes (`U8` or `S16_LE`) into normalized `f32` samples in `[-1.0, 1.0]`.
pub fn pcm_to_float(pcm: &[u8], format: SoundFormat) -> Vec<f32> {
    match format.format {
        SOUND_FORMAT_U8 => pcm.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
        SOUND_FORMAT_S16_LE => pcm
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect(),
        _ => Vec::new(),
    }
}

/// Build a canonical 44-byte RIFF/WAVE PCM header for `data_bytes` of samples in `format`.
pub fn wav_header(format: SoundFormat, data_bytes: u32) -> [u8; 44] {
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&data_bytes.saturating_add(36).to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&(format.channels as u16).to_le_bytes());
    h[24..28].copy_from_slice(&format.rate.to_le_bytes());
    h[28..32].copy_from_slice(&format.rate.saturating_mul(format.frame_bytes).to_le_bytes());
    h[32..34].copy_from_slice(&(format.frame_bytes as u16).to_le_bytes());
    let bits_per_sample = (format.frame_bytes / format.channels.max(1)) * 8;
    h[34..36].copy_from_slice(&(bits_per_sample as u16).to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    h
}

/// Recording [`SoundSink`] that captures guest PCM chunks in memory (useful for headless tests & WAV export).
#[derive(Debug, Default)]
pub struct RecordingSoundSink {
    inner: Mutex<RecordingInner>,
}

#[derive(Debug, Default)]
struct RecordingInner {
    format: Option<SoundFormat>,
    pcm: Vec<u8>,
    events: Vec<SoundEvent>,
}

impl RecordingSoundSink {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn snapshot(&self) -> (Option<SoundFormat>, Vec<u8>, Vec<SoundEvent>) {
        let g = self.inner.lock().unwrap();
        (g.format, g.pcm.clone(), g.events.clone())
    }
}

impl SoundSink for RecordingSoundSink {
    fn on_state(&self, state: SoundState, event: SoundEvent) {
        let mut g = self.inner.lock().unwrap();
        if let Some(fmt) = state.format {
            g.format = Some(fmt);
        }
        g.events.push(event);
    }

    fn on_chunk(&self, format: SoundFormat, pcm: &[u8]) -> u64 {
        let mut g = self.inner.lock().unwrap();
        g.format = Some(format);
        // Cap recording memory at 16 MiB.
        const MAX_RECORD: usize = 16 << 20;
        if g.pcm.len() < MAX_RECORD {
            let take = pcm.len().min(MAX_RECORD - g.pcm.len());
            g.pcm.extend_from_slice(&pcm[..take]);
        }
        0
    }
}

// ---------------------------------------------------------------------------
// Native OS Speaker Output (`NativeAudioSink`)
// Zero extra Cargo crates: Win32 `winmm` waveOut on Windows, dynamic `libasound.so.2`
// on Linux, and silent graceful fallback if no host audio device is available.
// ---------------------------------------------------------------------------

/// Maximum buffered stereo frames in the native playback ring (250 ms at 48 kHz).
const MAX_RING_FRAMES: usize = (NATIVE_AUDIO_RATE as usize) / 4;

struct AudioRing {
    /// Interleaved stereo `i16` samples at [`NATIVE_AUDIO_RATE`] Hz (`len() == frames * 2`).
    samples: VecDeque<i16>,
    /// Linear resampler state across consecutive chunks.
    last_rate: u32,
    phase: f64,
    prev_frame: (f32, f32),
    have_prev: bool,
    stopped: bool,
}

impl AudioRing {
    fn new() -> Self {
        Self {
            samples: VecDeque::with_capacity(MAX_RING_FRAMES * 2),
            last_rate: 0,
            phase: 0.0,
            prev_frame: (0.0, 0.0),
            have_prev: false,
            stopped: false,
        }
    }

    fn clear_stream(&mut self) {
        self.samples.clear();
        self.phase = 0.0;
        self.prev_frame = (0.0, 0.0);
        self.have_prev = false;
    }

    fn queued_frames(&self) -> usize {
        self.samples.len() / 2
    }

    /// Resample any guest PCM chunk (`U8` or `S16_LE`, 1 or 2 channels, any rate)
    /// into interleaved 48 kHz stereo `i16` samples in the ring.
    fn push_pcm(&mut self, format: SoundFormat, pcm: &[u8]) {
        let fb = format.frame_bytes as usize;
        if fb == 0 || pcm.len() < fb {
            return;
        }
        let in_frames = pcm.len() / fb;
        if self.last_rate != format.rate {
            self.last_rate = format.rate;
            self.phase = 0.0;
            self.have_prev = false;
        }

        // Fast path: already 48 kHz stereo S16_LE -> direct copy.
        if format.rate == NATIVE_AUDIO_RATE
            && format.channels == 2
            && format.format == SOUND_FORMAT_S16_LE
        {
            for px in pcm[..in_frames * 4].chunks_exact(2) {
                self.samples.push_back(i16::from_le_bytes([px[0], px[1]]));
            }
            if let Some(last) = pcm[..in_frames * 4].chunks_exact(4).last() {
                let l = i16::from_le_bytes([last[0], last[1]]) as f32 / 32768.0;
                let r = i16::from_le_bytes([last[2], last[3]]) as f32 / 32768.0;
                self.prev_frame = (l, r);
                self.have_prev = true;
            }
            self.trim_overflow();
            return;
        }

        let decode_frame = |idx: usize| -> (f32, f32) {
            let off = idx * fb;
            match (format.format, format.channels) {
                (SOUND_FORMAT_U8, 1) => {
                    let s = (pcm[off] as f32 - 128.0) / 128.0;
                    (s, s)
                }
                (SOUND_FORMAT_U8, _) => {
                    let l = (pcm[off] as f32 - 128.0) / 128.0;
                    let r = (pcm[off + 1] as f32 - 128.0) / 128.0;
                    (l, r)
                }
                (SOUND_FORMAT_S16_LE, 1) => {
                    let s = i16::from_le_bytes([pcm[off], pcm[off + 1]]) as f32 / 32768.0;
                    (s, s)
                }
                (SOUND_FORMAT_S16_LE, _) => {
                    let l = i16::from_le_bytes([pcm[off], pcm[off + 1]]) as f32 / 32768.0;
                    let r = i16::from_le_bytes([pcm[off + 2], pcm[off + 3]]) as f32 / 32768.0;
                    (l, r)
                }
                _ => (0.0, 0.0),
            }
        };

        let step = format.rate as f64 / NATIVE_AUDIO_RATE as f64;
        let mut pos = self.phase;
        let first = decode_frame(0);
        let prev = if self.have_prev {
            self.prev_frame
        } else {
            first
        };

        while pos < in_frames as f64 {
            let (s0, s1, frac) = if pos < 0.0 {
                (prev, first, (pos + 1.0) as f32)
            } else {
                let i0 = pos.floor() as usize;
                let i1 = (i0 + 1).min(in_frames - 1);
                let f = (pos - i0 as f64) as f32;
                (decode_frame(i0), decode_frame(i1), f)
            };
            let l = (s0.0 + (s1.0 - s0.0) * frac).clamp(-1.0, 1.0);
            let r = (s0.1 + (s1.1 - s0.1) * frac).clamp(-1.0, 1.0);
            self.samples.push_back((l * 32767.0).round() as i16);
            self.samples.push_back((r * 32767.0).round() as i16);
            pos += step;
        }
        self.phase = pos - in_frames as f64;
        self.prev_frame = decode_frame(in_frames - 1);
        self.have_prev = true;
        self.trim_overflow();
    }

    fn trim_overflow(&mut self) {
        let max_samples = MAX_RING_FRAMES * 2;
        if self.samples.len() > max_samples {
            let excess = self.samples.len() - max_samples;
            self.samples.drain(..excess);
        }
    }

    fn pop_into(&mut self, out: &mut [i16]) -> usize {
        let take = out.len().min(self.samples.len()) & !1;
        for slot in &mut out[..take] {
            *slot = self.samples.pop_front().unwrap_or(0);
        }
        if take < out.len() {
            out[take..].fill(0);
        }
        take / 2
    }
}

/// Real-time host speaker playback sink (`48 kHz` stereo `S16_LE` output on a background thread).
pub struct NativeAudioSink {
    shared: Arc<(Mutex<AudioRing>, Condvar)>,
    backend_name: &'static str,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl fmt::Debug for NativeAudioSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeAudioSink")
            .field("backend", &self.backend_name)
            .finish()
    }
}

impl NativeAudioSink {
    /// Start a native host speaker playback worker. Falls back cleanly to a silent drain if no
    /// host audio device is present.
    pub fn new() -> Arc<Self> {
        let shared = Arc::new((Mutex::new(AudioRing::new()), Condvar::new()));
        let bg = shared.clone();
        let backend_name = platform_audio::BACKEND_NAME;
        let handle = std::thread::Builder::new()
            .name("unkernel-audio-out".into())
            .spawn(move || platform_audio::run_playback_loop(bg))
            .ok();
        Arc::new(Self {
            shared,
            backend_name,
            worker: Mutex::new(handle),
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }
}

impl Drop for NativeAudioSink {
    fn drop(&mut self) {
        {
            let mut ring = self.shared.0.lock().unwrap();
            ring.stopped = true;
            ring.clear_stream();
        }
        self.shared.1.notify_all();
        if let Some(h) = self.worker.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

impl SoundSink for NativeAudioSink {
    fn preferred_rate(&self) -> u32 {
        NATIVE_AUDIO_RATE
    }

    fn on_state(&self, _state: SoundState, event: SoundEvent) {
        let (lock, cv) = &*self.shared;
        let mut ring = lock.lock().unwrap();
        match event {
            SoundEvent::Open | SoundEvent::Prepare => {
                ring.phase = 0.0;
                ring.have_prev = false;
            }
            SoundEvent::Stop | SoundEvent::Close => {
                // Flush immediately on drop/close; leave Drain untouched so tail audio plays out.
                ring.clear_stream();
            }
            SoundEvent::Start | SoundEvent::Drain => {}
        }
        cv.notify_one();
    }

    fn on_chunk(&self, format: SoundFormat, pcm: &[u8]) -> u64 {
        let (lock, cv) = &*self.shared;
        let mut ring = lock.lock().unwrap();
        ring.push_pcm(format, pcm);
        let queued_48k = ring.queued_frames() as u64;
        cv.notify_one();
        // Convert queued frames at 48 kHz back into the guest stream's frame clock.
        (queued_48k.saturating_mul(format.rate as u64)) / (NATIVE_AUDIO_RATE as u64)
    }
}

#[cfg(target_os = "windows")]
mod platform_audio {
    use super::{AudioRing, NATIVE_AUDIO_RATE};
    use std::ptr;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};
    use windows_sys::Win32::Media::Audio::{
        CALLBACK_NULL, HWAVEOUT, WAVE_FORMAT_PCM, WAVE_MAPPER, WAVEFORMATEX, WAVEHDR, WHDR_DONE,
        waveOutClose, waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader,
        waveOutWrite,
    };

    pub const BACKEND_NAME: &str = "WinMM waveOut";

    const NUM_BUFS: usize = 4;
    /// 15 ms per buffer at 48 kHz stereo = 720 frames = 1440 i16 samples = 2880 bytes.
    const BUF_FRAMES: usize = (NATIVE_AUDIO_RATE as usize * 15) / 1000;
    const BUF_SAMPLES: usize = BUF_FRAMES * 2;
    const IDLE_CLOSE_AFTER: Duration = Duration::from_secs(2);

    struct WaveOutDevice {
        handle: HWAVEOUT,
        buffers: Vec<Box<[i16; BUF_SAMPLES]>>,
        headers: Vec<Box<WAVEHDR>>,
    }

    impl WaveOutDevice {
        fn open() -> Option<Self> {
            let wfx = WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_PCM as u16,
                nChannels: 2,
                nSamplesPerSec: NATIVE_AUDIO_RATE,
                nAvgBytesPerSec: NATIVE_AUDIO_RATE * 4,
                nBlockAlign: 4,
                wBitsPerSample: 16,
                cbSize: 0,
            };
            let mut handle: HWAVEOUT = ptr::null_mut();
            let rc = unsafe { waveOutOpen(&mut handle, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL) };
            if rc != 0 || handle.is_null() {
                return None;
            }
            let mut buffers = Vec::with_capacity(NUM_BUFS);
            let mut headers = Vec::with_capacity(NUM_BUFS);
            for _ in 0..NUM_BUFS {
                let mut buf = Box::new([0i16; BUF_SAMPLES]);
                let mut hdr = Box::new(WAVEHDR {
                    lpData: buf.as_mut_ptr().cast::<u8>(),
                    dwBufferLength: (BUF_SAMPLES * 2) as u32,
                    dwBytesRecorded: 0,
                    dwUser: 0,
                    dwFlags: WHDR_DONE,
                    dwLoops: 0,
                    lpNext: ptr::null_mut(),
                    reserved: 0,
                });
                let prep = unsafe {
                    waveOutPrepareHeader(handle, &mut *hdr, std::mem::size_of::<WAVEHDR>() as u32)
                };
                if prep != 0 {
                    unsafe {
                        waveOutReset(handle);
                        waveOutClose(handle);
                    }
                    return None;
                }
                // Mark as immediately available for first fill.
                hdr.dwFlags |= WHDR_DONE;
                buffers.push(buf);
                headers.push(hdr);
            }
            Some(Self {
                handle,
                buffers,
                headers,
            })
        }

        fn submit_ready(&mut self, shared: &(Mutex<AudioRing>, Condvar)) -> (bool, bool) {
            let mut submitted_any = false;
            let mut had_audio = false;
            let mut ring = shared.0.lock().unwrap();
            for i in 0..NUM_BUFS {
                if (self.headers[i].dwFlags & WHDR_DONE) == 0 {
                    continue;
                }
                if ring.samples.is_empty() {
                    continue;
                }
                let got = ring.pop_into(&mut *self.buffers[i]);
                if got > 0 {
                    had_audio = true;
                    self.headers[i].dwBufferLength = (got * 4) as u32;
                    self.headers[i].dwFlags &= !WHDR_DONE;
                    let rc = unsafe {
                        waveOutWrite(
                            self.handle,
                            &mut *self.headers[i],
                            std::mem::size_of::<WAVEHDR>() as u32,
                        )
                    };
                    if rc == 0 {
                        submitted_any = true;
                    } else {
                        self.headers[i].dwFlags |= WHDR_DONE;
                    }
                }
            }
            (submitted_any, had_audio)
        }
    }

    impl Drop for WaveOutDevice {
        fn drop(&mut self) {
            unsafe {
                waveOutReset(self.handle);
                for hdr in &mut self.headers {
                    waveOutUnprepareHeader(
                        self.handle,
                        &mut **hdr,
                        std::mem::size_of::<WAVEHDR>() as u32,
                    );
                }
                waveOutClose(self.handle);
            }
        }
    }

    pub fn run_playback_loop(shared: Arc<(Mutex<AudioRing>, Condvar)>) {
        let mut device: Option<WaveOutDevice> = None;
        let mut last_audio = Instant::now();
        loop {
            let should_open = {
                let mut ring = shared.0.lock().unwrap();
                if ring.stopped {
                    break;
                }
                if device.is_none() {
                    while !ring.stopped && ring.samples.is_empty() {
                        ring = shared.1.wait(ring).unwrap();
                    }
                    if ring.stopped {
                        break;
                    }
                    true
                } else {
                    false
                }
            };

            if should_open {
                device = WaveOutDevice::open();
                last_audio = Instant::now();
                if device.is_none() {
                    // No host audio device: drain silently to keep ring bounded.
                    let mut ring = shared.0.lock().unwrap();
                    ring.samples.clear();
                    drop(ring);
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
            }

            if let Some(dev) = device.as_mut() {
                let (submitted, had_audio) = dev.submit_ready(&shared);
                if had_audio {
                    last_audio = Instant::now();
                } else if last_audio.elapsed() >= IDLE_CLOSE_AFTER {
                    device = None;
                    continue;
                }
                if !submitted {
                    let ring = shared.0.lock().unwrap();
                    if ring.stopped {
                        break;
                    }
                    let _ = shared
                        .1
                        .wait_timeout(ring, Duration::from_millis(5))
                        .unwrap();
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod platform_audio {
    use super::{AudioRing, NATIVE_AUDIO_RATE};
    use std::ffi::{CStr, c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use std::ptr;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    pub const BACKEND_NAME: &str = "ALSA (libasound)";

    const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    const SND_PCM_FORMAT_S16_LE: c_int = 2;
    const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
    const BUF_FRAMES: usize = (NATIVE_AUDIO_RATE as usize * 20) / 1000;
    const IDLE_CLOSE_AFTER: Duration = Duration::from_secs(2);

    type SndPcmOpen = unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int;
    type SndPcmSetParams =
        unsafe extern "C" fn(*mut c_void, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int;
    type SndPcmWritei = unsafe extern "C" fn(*mut c_void, *const c_void, c_ulong) -> c_long;
    type SndPcmRecover = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
    type SndPcmClose = unsafe extern "C" fn(*mut c_void) -> c_int;

    struct AlsaDevice {
        lib: *mut c_void,
        pcm: *mut c_void,
        writei: SndPcmWritei,
        recover: SndPcmRecover,
        close: SndPcmClose,
    }

    impl AlsaDevice {
        fn open() -> Option<Self> {
            unsafe {
                let lib = libc::dlopen(c"libasound.so.2".as_ptr(), libc::RTLD_NOW);
                if lib.is_null() {
                    return None;
                }
                let load = |name: &CStr| -> Option<*mut c_void> {
                    let sym = libc::dlsym(lib, name.as_ptr());
                    (!sym.is_null()).then_some(sym)
                };
                let open_fn: SndPcmOpen = std::mem::transmute(load(c"snd_pcm_open")?);
                let set_params: SndPcmSetParams = std::mem::transmute(load(c"snd_pcm_set_params")?);
                let writei: SndPcmWritei = std::mem::transmute(load(c"snd_pcm_writei")?);
                let recover: SndPcmRecover = std::mem::transmute(load(c"snd_pcm_recover")?);
                let close: SndPcmClose = std::mem::transmute(load(c"snd_pcm_close")?);

                let mut pcm: *mut c_void = ptr::null_mut();
                if open_fn(&mut pcm, c"default".as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) < 0
                    || pcm.is_null()
                {
                    libc::dlclose(lib);
                    return None;
                }
                if set_params(
                    pcm,
                    SND_PCM_FORMAT_S16_LE,
                    SND_PCM_ACCESS_RW_INTERLEAVED,
                    2,
                    NATIVE_AUDIO_RATE,
                    1,
                    60_000, // 60 ms latency
                ) < 0
                {
                    close(pcm);
                    libc::dlclose(lib);
                    return None;
                }
                Some(Self {
                    lib,
                    pcm,
                    writei,
                    recover,
                    close,
                })
            }
        }

        fn write_frames(&mut self, buf: &[i16], frames: usize) {
            let mut written = 0usize;
            while written < frames {
                let ptr = unsafe { buf.as_ptr().add(written * 2) }.cast::<c_void>();
                let n = unsafe { (self.writei)(self.pcm, ptr, (frames - written) as c_ulong) };
                if n < 0 {
                    let rc = unsafe { (self.recover)(self.pcm, n as c_int, 1) };
                    if rc < 0 {
                        break;
                    }
                } else {
                    written += n as usize;
                }
            }
        }
    }

    impl Drop for AlsaDevice {
        fn drop(&mut self) {
            unsafe {
                (self.close)(self.pcm);
                libc::dlclose(self.lib);
            }
        }
    }

    pub fn run_playback_loop(shared: Arc<(Mutex<AudioRing>, Condvar)>) {
        let mut device: Option<AlsaDevice> = None;
        let mut buf = vec![0i16; BUF_FRAMES * 2];
        let mut last_audio = Instant::now();
        loop {
            let frames = {
                let mut ring = shared.0.lock().unwrap();
                if ring.stopped {
                    break;
                }
                if ring.samples.is_empty() {
                    if device.is_some() && last_audio.elapsed() >= IDLE_CLOSE_AFTER {
                        device = None;
                    }
                    let (g, _) = shared
                        .1
                        .wait_timeout(ring, Duration::from_millis(20))
                        .unwrap();
                    if g.stopped {
                        break;
                    }
                    0
                } else {
                    ring.pop_into(&mut buf)
                }
            };
            if frames == 0 {
                continue;
            }
            if device.is_none() {
                device = AlsaDevice::open();
                if device.is_none() {
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
            }
            last_audio = Instant::now();
            if let Some(dev) = device.as_mut() {
                dev.write_frames(&buf, frames);
            }
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod platform_audio {
    use super::AudioRing;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    pub const BACKEND_NAME: &str = "silent";

    pub fn run_playback_loop(shared: Arc<(Mutex<AudioRing>, Condvar)>) {
        loop {
            let mut ring = shared.0.lock().unwrap();
            if ring.stopped {
                break;
            }
            ring.samples.clear();
            let (g, _) = shared
                .1
                .wait_timeout(ring, Duration::from_millis(50))
                .unwrap();
            if g.stopped {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::{Config, Engine, MemoryType};

    #[derive(Debug)]
    struct SineSource {
        phase: Mutex<f32>,
    }

    impl SoundSource for SineSource {
        fn read_mono_f32(&self, out: &mut [f32], rate: u32) -> usize {
            let mut p = self.phase.lock().unwrap();
            let step = 440.0 * std::f32::consts::TAU / rate as f32;
            for slot in out.iter_mut() {
                *slot = p.sin() * 0.5;
                *p += step;
            }
            out.len()
        }
    }

    #[test]
    fn sound_host_handles_lifecycle_playback_capture_and_snapshot_replay() {
        let mut cfg = Config::new();
        cfg.wasm_threads(true).shared_memory(true);
        let mem = SharedMemory::new(&Engine::new(&cfg).unwrap(), MemoryType::shared(1, 1)).unwrap();

        let sink = RecordingSoundSink::new();
        let src = Arc::new(SineSource {
            phase: Mutex::new(0.0),
        });
        let host = SoundHost::new(true, true, 48_000, Some(sink.clone()), Some(src));

        let init = host.driver_init();
        assert!(init > 0);
        assert_eq!((init as u64) & !INIT_CAPTURE, 48_000);
        assert_ne!((init as u64) & INIT_CAPTURE, 0);

        // Playback lifecycle: open -> prepare(44100, 2, S16_LE) -> start -> write -> drain -> close.
        host.driver_event(1, 0, 0, 0);
        host.driver_event(2, 44_100, 2, SOUND_FORMAT_S16_LE as i32);
        host.driver_event(3, 0, 0, 0);
        assert!(host.state().open && host.state().playing);

        let samples: [i16; 8] = [1000, -1000, 2000, -2000, 4000, -4000, 8000, -8000];
        let raw: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        shared_mem_write(mem.data(), 4096, &raw);

        host.set_volume(0.5);
        let delay = host.driver_write(&mem, 4096, raw.len() as i64);
        assert_eq!(delay, 0);
        assert_eq!(host.stats().chunks, 1);
        assert_eq!(host.stats().frames, 4);
        assert!(host.peak_level() > 0.05);

        let (fmt, recorded, events) = sink.snapshot();
        assert_eq!(fmt.unwrap().rate, 44_100);
        assert_eq!(recorded.len(), raw.len());
        let first_scaled = i16::from_le_bytes([recorded[0], recorded[1]]);
        assert!((first_scaled - 500).abs() <= 2, "got {first_scaled}");
        assert_eq!(
            events,
            vec![SoundEvent::Open, SoundEvent::Prepare, SoundEvent::Start]
        );

        // Capture lifecycle: open -> prepare(16000, 2, S16_LE) -> start -> read.
        host.driver_capture_event(1, 0, 0, 0);
        host.driver_capture_event(2, 16_000, 2, SOUND_FORMAT_S16_LE as i32);
        host.driver_capture_event(3, 0, 0, 0);
        let read_bytes = host.driver_read(&mem, 8192, 64);
        assert_eq!(read_bytes, 64);
        assert_eq!(host.capture_stats().frames, 16);
        assert_eq!(host.capture_stats().silent_frames, 0);
        let mut cap_out = [0u8; 64];
        shared_mem_read(mem.data(), 8192, &mut cap_out);
        // Mono capture duplicated identically onto left & right stereo channels.
        for frame in cap_out.chunks_exact(4) {
            assert_eq!(&frame[0..2], &frame[2..4]);
        }

        // Snapshot + restore replays open -> prepare -> start into a new sink.
        let snap = host.snapshot().unwrap();
        snap.validate().unwrap();
        let sink2 = RecordingSoundSink::new();
        let host2 = SoundHost::new(true, true, 48_000, Some(sink2.clone()), None);
        host2.restore(snap);
        assert!(host2.state().playing);
        let (_, _, ev2) = sink2.snapshot();
        assert_eq!(
            ev2,
            vec![SoundEvent::Open, SoundEvent::Prepare, SoundEvent::Start]
        );

        // Drain (stop with rate==1) vs drop stop.
        host.driver_event(4, 1, 0, 0);
        host.driver_event(0, 0, 0, 0);
        let (_, _, ev_final) = sink.snapshot();
        assert_eq!(
            ev_final[ev_final.len() - 2..],
            [SoundEvent::Drain, SoundEvent::Close]
        );
    }

    #[test]
    fn audio_ring_resamples_mono_u8_and_wav_header_is_valid() {
        let mut ring = AudioRing::new();
        let fmt = SoundFormat::from_raw(24_000, 1, SOUND_FORMAT_U8).unwrap();
        let pcm = vec![255u8; 240]; // 10 ms at 24 kHz
        ring.push_pcm(fmt, &pcm);
        // 10 ms at 48 kHz = ~480 stereo frames (960 i16 samples)
        assert!((475..=485).contains(&ring.queued_frames()));
        let mut out = [0i16; 960];
        let popped = ring.pop_into(&mut out);
        assert!(popped >= 475);
        assert!(out[0] > 20_000 && out[1] == out[0]);

        let hdr = wav_header(fmt, 240);
        assert_eq!(&hdr[0..4], b"RIFF");
        assert_eq!(&hdr[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(hdr[40..44].try_into().unwrap()), 240);
    }
}
