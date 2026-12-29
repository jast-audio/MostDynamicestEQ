//! Audio→GUI analyzer capture, audition state and spectrum helpers.
//!
//! Everything shared between the audio thread and the editor is lock-free: analyzer rings use
//! per-sample atomics (f32 bits) plus a published write cursor, and the listening mode is a
//! single atomic word read once per audio block. No allocation happens on the audio thread for
//! the analyzer; the delta dry-delay line allocates only when the audition mode or latency changes.

use core::f64::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use eq_core::linear::fft;
use eq_core::C;

/// Power-of-two analyzer capture ring length (samples per tap).
pub const ANALYZER_RING_LEN: usize = 16384;
const RING_MASK: usize = ANALYZER_RING_LEN - 1;
/// FFT/window size used by the editor's analyzer display.
pub const ANALYZER_FFT_SIZE: usize = 4096;

/// Single-producer (audio thread) / single-consumer (GUI) capture ring storing mono f32 samples.
pub struct CaptureRing {
    buf: Vec<AtomicU32>,
    write: AtomicUsize,
}

impl CaptureRing {
    pub fn new() -> Self {
        Self {
            buf: (0..ANALYZER_RING_LEN).map(|_| AtomicU32::new(0)).collect(),
            write: AtomicUsize::new(0),
        }
    }

    /// Audio thread: append one sample. Never blocks, never allocates.
    #[inline]
    pub fn push(&self, x: f32) {
        let p = self.write.load(Ordering::Relaxed);
        self.buf[p].store(x.to_bits(), Ordering::Relaxed);
        self.write.store((p + 1) & RING_MASK, Ordering::Release);
    }

    /// GUI thread: copy the most recent `out.len()` samples (oldest first) into `out`.
    /// Returns how many samples were written (at most the ring length).
    pub fn latest_into(&self, out: &mut [f32]) -> usize {
        let n = out.len().min(ANALYZER_RING_LEN);
        let w = self.write.load(Ordering::Acquire);
        let start = w.wrapping_sub(n);
        for (i, slot) in out[..n].iter_mut().enumerate() {
            *slot = f32::from_bits(
                self.buf[(start.wrapping_add(i)) & RING_MASK].load(Ordering::Relaxed),
            );
        }
        n
    }

    pub fn clear(&self) {
        for slot in &self.buf {
            slot.store(0, Ordering::Relaxed);
        }
        self.write.store(0, Ordering::Relaxed);
    }
}

impl Default for CaptureRing {
    fn default() -> Self {
        Self::new()
    }
}

/// Stereo pair of capture rings, pushed in lockstep so the UI can compute per-channel
/// spectra and link them by frequency bin.
pub struct StereoCaptureRing {
    pub left: CaptureRing,
    pub right: CaptureRing,
}

impl StereoCaptureRing {
    pub fn new() -> Self {
        Self {
            left: CaptureRing::new(),
            right: CaptureRing::new(),
        }
    }

    #[inline]
    pub fn push(&self, l: f32, r: f32) {
        self.left.push(l);
        self.right.push(r);
    }

    /// Copy the most recent `out_l.len()` samples of each channel (oldest first).
    pub fn latest_into(&self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.left.latest_into(out_l);
        self.right.latest_into(out_r);
    }

    pub fn clear(&self) {
        self.left.clear();
        self.right.clear();
    }
}

impl Default for StereoCaptureRing {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared analyzer tap state: input, output and external-sidechain capture rings plus an enable
/// flag so the audio thread skips the atomics while no analyzer view is showing.
pub struct AnalyzerShared {
    pub enabled: AtomicBool,
    pub input: StereoCaptureRing,
    pub output: StereoCaptureRing,
    pub ext_input: StereoCaptureRing,
}

impl AnalyzerShared {
    pub fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            input: StereoCaptureRing::new(),
            output: StereoCaptureRing::new(),
            ext_input: StereoCaptureRing::new(),
        }
    }
}

impl Default for AnalyzerShared {
    fn default() -> Self {
        Self::new()
    }
}

/// Transient listening mode shared UI → audio (not a host parameter, not persisted).
///
/// One value instead of three independent flags: the combinations the UI allows (and nothing
/// else) are representable, so the audio thread never has to resolve conflicting solo / audition
/// / delta state. The band index is the focused band the mode is locked to; the audio thread
/// still validates it against `NUM_BANDS` and the band's enabled flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListenMode {
    /// Normal processing.
    Off,
    /// Bypass every other band: hear the indexed band alone.
    Solo(u8),
    /// Solo combined with delta: hear only the indexed band's added signal.
    SoloDelta(u8),
    /// Processed output minus the latency-aligned dry input (all bands).
    Delta,
    /// Replace the output with the indexed band's isolated audition contribution.
    Audition(u8),
}

impl ListenMode {
    const TAG_DELTA: u32 = 0x400;
    const TAG_SOLO: u32 = 0x100;
    const TAG_SOLO_DELTA: u32 = 0x200;
    const TAG_AUDITION: u32 = 0x300;
    const BAND_MASK: u32 = 0xFF;

    /// Encode into an atomic word: a tag in the upper bits plus the band index in the low byte.
    pub fn encode(self) -> u32 {
        match self {
            ListenMode::Off => 0,
            ListenMode::Delta => Self::TAG_DELTA,
            ListenMode::Solo(band) => Self::TAG_SOLO | band as u32,
            ListenMode::SoloDelta(band) => Self::TAG_SOLO_DELTA | band as u32,
            ListenMode::Audition(band) => Self::TAG_AUDITION | band as u32,
        }
    }

    /// Decode an atomic word; unknown tags decode as `Off`.
    pub fn decode(bits: u32) -> Self {
        let band = (bits & Self::BAND_MASK) as u8;
        match bits & !Self::BAND_MASK {
            Self::TAG_DELTA => ListenMode::Delta,
            Self::TAG_SOLO => ListenMode::Solo(band),
            Self::TAG_SOLO_DELTA => ListenMode::SoloDelta(band),
            Self::TAG_AUDITION => ListenMode::Audition(band),
            _ => ListenMode::Off,
        }
    }
}

/// The shared listening mode, written by the editor and read once per audio block.
pub struct AuditionState {
    mode: AtomicU32,
}

impl AuditionState {
    pub fn new() -> Self {
        Self {
            mode: AtomicU32::new(ListenMode::Off.encode()),
        }
    }

    pub fn get(&self) -> ListenMode {
        ListenMode::decode(self.mode.load(Ordering::Relaxed))
    }

    pub fn set(&self, mode: ListenMode) {
        self.mode.store(mode.encode(), Ordering::Relaxed);
    }

    /// Return to normal processing (editor open / close).
    pub fn clear(&self) {
        self.set(ListenMode::Off);
    }
}

impl Default for AuditionState {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-channel dry input delay used by the delta listening mode. The length follows the current
/// reported latency and is (re)allocated only when delta is enabled or the latency changes.
#[derive(Default)]
pub struct DelayRing {
    ch: [Vec<f64>; 2],
    pos: [usize; 2],
    len: usize,
}

impl DelayRing {
    /// Resize to `len` samples and clear. Allocates if the length differs.
    pub fn reset(&mut self, len: usize) {
        if self.len != len {
            self.ch = [vec![0.0; len], vec![0.0; len]];
            self.len = len;
        } else {
            self.ch[0].fill(0.0);
            self.ch[1].fill(0.0);
        }
        self.pos = [0; 2];
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Push `x` and return the sample from `len` calls ago (`x` itself when `len == 0`).
    #[inline]
    pub fn process(&mut self, ch: usize, x: f64) -> f64 {
        if self.len == 0 {
            return x;
        }
        let ch = ch & 1;
        let p = self.pos[ch];
        let delayed = self.ch[ch][p];
        self.ch[ch][p] = x;
        let next = p + 1;
        self.pos[ch] = if next == self.len { 0 } else { next };
        delayed
    }
}

/// A [`DelayRing`] paired with the transient listening mode that owns it. Activation resets the
/// ring to the mode's latency when the mode was off or the latency changed; deactivation only
/// marks it off so a host reset can clear the samples without freeing the buffer.
#[derive(Default)]
pub struct ModeDelay {
    ring: DelayRing,
    active: bool,
}

impl ModeDelay {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark the owning mode active with the given delay length and return the ring.
    pub fn activate(&mut self, len: usize) -> &mut DelayRing {
        if !self.active || self.ring.len() != len {
            self.ring.reset(len);
        }
        self.active = true;
        &mut self.ring
    }

    /// Mark the owning mode inactive without touching the ring's contents.
    pub fn deactivate(&mut self) {
        self.active = false;
    }

    /// Clear the ring's samples, keeping its allocation, and mark the mode inactive.
    pub fn reset(&mut self) {
        let len = self.ring.len();
        self.ring.reset(len);
        self.active = false;
    }

    /// Release the ring's buffer and mark the mode inactive (new sample rate / activation).
    pub fn clear(&mut self) {
        self.ring.reset(0);
        self.active = false;
    }

    #[inline]
    pub fn process(&mut self, ch: usize, x: f64) -> f64 {
        self.ring.process(ch, x)
    }
}

/// Internal spectrum floor in dB, well below any display range so tilt/weighting cannot lift
/// silence into view.
pub const SPECTRUM_DB_FLOOR: f32 = -300.0;

/// One-sided amplitude spectrum in dBFS (a full-scale sine reads 0 dBFS) of a power-of-two
/// signal block. Applies a Hann window and writes bins `0..=n/2` into `out_db`.
pub fn spectrum_db(signal: &[f32], scratch: &mut [C], out_db: &mut [f32]) {
    let n = signal.len();
    assert!(
        n.is_power_of_two(),
        "spectrum length must be a power of two"
    );
    let bins = n / 2 + 1;
    assert!(scratch.len() >= n && out_db.len() >= bins);
    let mut wsum = 0.0f64;
    for i in 0..n {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / n as f64).cos());
        wsum += w;
        scratch[i] = C::new(signal[i] as f64 * w, 0.0);
    }
    fft(&mut scratch[..n], false);
    let scale = 2.0 / wsum.max(1e-12);
    for (k, slot) in out_db[..bins].iter_mut().enumerate() {
        let mag = scratch[k].norm() * scale;
        // DC and Nyquist bins are not mirrored; their single-sided amplitude is half.
        let amp = if k == 0 || k == n / 2 { 0.5 * mag } else { mag };
        let min_amp = 10f64.powf(SPECTRUM_DB_FLOOR as f64 / 20.0);
        *slot = (20.0 * amp.max(min_amp).log10()) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_ring_returns_the_latest_window_in_order() {
        let ring = CaptureRing::new();
        for i in 0..(ANALYZER_RING_LEN + 123) {
            ring.push(i as f32);
        }
        let mut out = [0.0f32; 8];
        assert_eq!(ring.latest_into(&mut out), 8);
        let start = (ANALYZER_RING_LEN + 123 - 8) as f32;
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, start + i as f32);
        }
        // A window longer than the ring is clamped.
        let mut big = vec![0.0f32; ANALYZER_RING_LEN + 10];
        assert_eq!(ring.latest_into(&mut big), ANALYZER_RING_LEN);
    }

    #[test]
    fn spectrum_places_a_full_scale_sine_at_zero_dbfs() {
        let n = ANALYZER_FFT_SIZE;
        let fs = 48_000.0;
        // Exactly bin-centred so the Hann window has no scalloping loss.
        let expected_bin = 86usize;
        let freq = expected_bin as f64 * fs / n as f64;
        let amp = 0.5f32;
        let signal: Vec<f32> = (0..n)
            .map(|i| amp * (2.0 * PI * freq * i as f64 / fs).sin() as f32)
            .collect();
        let mut scratch = vec![C::ZERO; n];
        let mut db = vec![0.0f32; n / 2 + 1];
        spectrum_db(&signal, &mut scratch, &mut db);
        let peak_bin = (1..n / 2).max_by(|&a, &b| db[a].total_cmp(&db[b])).unwrap();
        assert_eq!(peak_bin, expected_bin);
        let want_db = 20.0 * (amp as f64).log10();
        assert!(
            (db[peak_bin] as f64 - want_db).abs() < 0.05,
            "peak {} dBFS, want {want_db}",
            db[peak_bin]
        );
        // Far-away bins are deeply below the peak.
        assert!(db[1] < -60.0, "leakage bin {}", db[1]);
    }

    #[test]
    fn spectrum_of_silence_hits_the_floor() {
        let n = 1024;
        let signal = vec![0.0f32; n];
        let mut scratch = vec![C::ZERO; n];
        let mut db = vec![0.0f32; n / 2 + 1];
        spectrum_db(&signal, &mut scratch, &mut db);
        assert!(
            db.iter().all(|&v| v <= -119.0),
            "silence spectrum not at floor: {:?}",
            &db[..4]
        );
    }

    #[test]
    fn listen_mode_encoding_round_trips_and_rejects_unknown_tags() {
        for mode in [
            ListenMode::Off,
            ListenMode::Delta,
            ListenMode::Solo(0),
            ListenMode::Solo(23),
            ListenMode::SoloDelta(7),
            ListenMode::Audition(11),
        ] {
            assert_eq!(ListenMode::decode(mode.encode()), mode);
        }
        // Unknown tags and unused low bits without a tag decode as Off.
        assert_eq!(ListenMode::decode(0x500), ListenMode::Off);
        assert_eq!(ListenMode::decode(0x2), ListenMode::Off);
        assert_eq!(ListenMode::decode(u32::MAX), ListenMode::Off);
    }

    #[test]
    fn delay_ring_delays_by_its_length_and_wraps() {
        let mut d = DelayRing::default();
        d.reset(4);
        let out: Vec<f64> = (0..10).map(|i| d.process(0, i as f64)).collect();
        assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        // Channels are independent.
        assert_eq!(d.process(1, 99.0), 0.0);
        // Zero length passes the input through unchanged.
        d.reset(0);
        assert_eq!(d.process(0, 7.0), 7.0);
    }
}
