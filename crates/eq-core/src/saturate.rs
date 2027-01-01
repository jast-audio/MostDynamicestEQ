//! Per-band saturation algorithms and linear-phase oversampling.
//!
//! Four nonlinearities (smooth clip, asymmetric tube-style with DC blocker, diode/fold, tape
//! hysteresis) with drive, wet/dry mix, output trim and optional 2×/4×/8× linear-phase
//! oversampling. Oversampling is a cascade of Kaiser-windowed half-band stages (the first stage
//! is the sharp anti-image/anti-alias filter, the later stages have much wider transitions and
//! use a short filter). The total latency is constant (`OS_LATENCY = 54` base-rate samples) for
//! every oversampled factor (shorter cascades are padded with a base-rate delay), and dry/wet
//! mixing is delayed by the same amount so the saturator itself stays phase-aligned.

use core::f64::consts::PI;

/// Base-rate latency in samples of an enabled oversampled saturator (2×/4×/8×).
///
/// Natural cascade latencies are 48 (2×), 52 (4×) and 54 (8×) base-rate samples; the shorter
/// cascades are padded to this constant so switching the factor never moves the dry path.
pub const OS_LATENCY: usize = 54;
const MAX_FACTOR: usize = 8;
const MAX_STAGES: usize = 3;
const MAX_PAD: usize = 6;

/// First half-band stage (between base rate and 2×): 97 taps, Kaiser β = 7. At 44.1 kHz this
/// gives about −0.002 dB droop at 20 kHz and better than 70 dB image/alias rejection.
const HB_LONG_LEN: usize = 97;
const HB_LONG_D: usize = (HB_LONG_LEN - 1) / 2;
const HB_LONG_BETA: f64 = 7.0;
/// Later half-band stages (2×→4× and 4×→8×): 17 taps, Kaiser β = 6. Their transition bands are
/// much wider (about 0.25 cycles/sample), so the short filter is enough (−0.004 dB droop, >60 dB).
const HB_SHORT_LEN: usize = 17;
const HB_SHORT_D: usize = (HB_SHORT_LEN - 1) / 2;
const HB_SHORT_BETA: f64 = 6.0;

const UP_RING: usize = HB_LONG_D;
const DOWN_RING: usize = 2 * HB_LONG_D;

/// Half-band delay `D` of each stage (stage 0 = base↔2×, stage 1 = 2×↔4×, stage 2 = 4×↔8×).
/// `D` is even for every stage and divisible by 4 for the last stage, so the total base-rate
/// latency of every cascade is an integer.
const STAGE_D: [usize; MAX_STAGES] = [HB_LONG_D, HB_SHORT_D, HB_SHORT_D];

fn stages_for(factor: usize) -> usize {
    match factor {
        2 => 1,
        4 => 2,
        8 => 3,
        _ => 0,
    }
}

/// Natural base-rate latency of the cascade for `factor` (before padding to `OS_LATENCY`).
fn natural_latency(factor: usize) -> usize {
    STAGE_D
        .iter()
        .take(stages_for(factor))
        .enumerate()
        .map(|(j, &d)| d >> j)
        .sum()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OversampleFactor {
    X1,
    X2,
    X4,
    X8,
}

impl OversampleFactor {
    pub const ALL: [OversampleFactor; 4] = [
        OversampleFactor::X1,
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ];

    pub fn factor(self) -> usize {
        match self {
            OversampleFactor::X1 => 1,
            OversampleFactor::X2 => 2,
            OversampleFactor::X4 => 4,
            OversampleFactor::X8 => 8,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            OversampleFactor::X1 => "Off (1×)",
            OversampleFactor::X2 => "2×",
            OversampleFactor::X4 => "4×",
            OversampleFactor::X8 => "8×",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SaturationKind {
    Off,
    SoftClip,
    Tube { bias: f64 },
    DiodeFold { fold: f64, soften: f64 },
    Tape { hysteresis: f64, memory_ms: f64 },
}

impl SaturationKind {
    pub fn label(self) -> &'static str {
        match self {
            SaturationKind::Off => "Off",
            SaturationKind::SoftClip => "Soft clip",
            SaturationKind::Tube { .. } => "Tube (asymmetric)",
            SaturationKind::DiodeFold { .. } => "Diode / fold",
            SaturationKind::Tape { .. } => "Tape",
        }
    }

    /// Whether two kinds select the same algorithm, ignoring their shape parameters.
    pub fn same_algorithm(self, other: Self) -> bool {
        core::mem::discriminant(&self) == core::mem::discriminant(&other)
    }
}

const TUBE_SCALE: f64 = 1.15;
const TUBE_DC_CUTOFF_HZ: f64 = 7.0;
const DIODE_SCALE: f64 = 0.85;
const DIODE_BIAS: f64 = 0.12;
const TAPE_SCALE: f64 = 1.15;

/// Base curve of the diode/fold algorithm before the outer asymmetric conduction stage.
fn diode_base(v: f64, fold: f64, soften: f64) -> f64 {
    let u = v * DIODE_SCALE;
    let soft = u.tanh();
    let sine = u.sin();
    let folded = sine + soften * (soft - sine);
    soft + fold * (folded - soft)
}

fn diode_curve(v: f64, fold: f64, soften: f64) -> f64 {
    let base = diode_base(v, fold, soften);
    0.5 * (base + (base + DIODE_BIAS).tanh() - DIODE_BIAS.tanh())
}

/// Small-signal gain of each nonlinearity at zero input.
fn small_signal_slope(kind: SaturationKind) -> f64 {
    let sech2 = |x: f64| 1.0 - x.tanh().powi(2);
    match kind {
        SaturationKind::Off | SaturationKind::SoftClip => 1.0,
        SaturationKind::Tube { bias } => TUBE_SCALE * sech2(bias.max(0.0)),
        SaturationKind::DiodeFold { .. } => 0.5 * DIODE_SCALE * (1.0 + sech2(DIODE_BIAS)),
        SaturationKind::Tape { hysteresis, .. } => TAPE_SCALE * (1.0 + hysteresis.clamp(0.0, 1.0)),
    }
}

/// Largest absolute output of the nonlinearity over a full-scale input driven by `drive`.
fn full_scale_output(kind: SaturationKind, drive: f64) -> f64 {
    match kind {
        SaturationKind::Off | SaturationKind::SoftClip => drive.tanh(),
        SaturationKind::Tube { bias } => {
            let bias = bias.max(0.0);
            let curve = |v: f64| (v * TUBE_SCALE + bias).tanh() - bias.tanh();
            curve(drive).abs().max(curve(-drive).abs())
        }
        SaturationKind::DiodeFold { fold, soften } => {
            let fold = fold.clamp(0.0, 1.0);
            let soften = soften.clamp(0.0, 1.0);
            // The fold is periodic and may contain many folds at high drive, so scan the driven
            // range instead of evaluating a single point that could sit on a zero crossing.
            const STEPS: usize = 512;
            let mut peak = 0.0f64;
            for i in 0..=STEPS {
                let v = -drive + 2.0 * drive * i as f64 / STEPS as f64;
                peak = peak.max(diode_curve(v, fold, soften).abs());
            }
            peak
        }
        // Tape's memory makes its small-signal gain frequency-dependent; use the static
        // low-frequency curve where the memory follows the driven signal.
        SaturationKind::Tape { hysteresis, .. } => {
            (drive * TAPE_SCALE * (1.0 + hysteresis.clamp(0.0, 1.0))).tanh()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaturatorParams {
    pub kind: SaturationKind,
    /// Input drive in dB. The wet path has unity small-signal gain at 0 dB drive: negative drive
    /// only reduces saturation, while positive drive boosts quiet signals and keeps full-scale
    /// peaks at the 0 dB-drive full-scale level.
    pub drive_db: f64,
    /// Wet/dry mix, 0 = clean, 1 = fully saturated.
    pub mix: f64,
    /// Output trim in dB (applied after the mix).
    pub output_db: f64,
    pub oversample: OversampleFactor,
}

impl Default for SaturatorParams {
    fn default() -> Self {
        Self {
            kind: SaturationKind::Off,
            drive_db: 0.0,
            mix: 1.0,
            output_db: 0.0,
            oversample: OversampleFactor::X2,
        }
    }
}

impl SaturatorParams {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.kind != SaturationKind::Off && self.mix > 0.0
    }

    /// Latency in base-rate samples introduced by this saturator.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        if self.is_active() && self.oversample.factor() > 1 {
            OS_LATENCY
        } else {
            0
        }
    }
}

/// Modified Bessel function of the first kind, order zero (power series, ample for |x| ≤ 10).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut k = 1;
    loop {
        let r = x / (2.0 * k as f64);
        term *= r * r;
        sum += term;
        if term < 1e-17 * sum || k > 64 {
            break;
        }
        k += 1;
    }
    sum
}

/// Fill a symmetric half-band low-pass FIR of odd length `2D+1` (D even), normalized as an
/// interpolation (zero-stuffing) filter: centre tap 1.0 and the odd-offset taps sum to 1.0
/// (total DC gain 2, compensating the zero-stuffed input), so the high-rate stream has unity
/// gain. Every other tap is zero. Decimation uses 0.5·h (DC gain 1).
fn design_half_band(h: &mut [f64], beta: f64) {
    let len = h.len();
    let d = (len - 1) / 2;
    debug_assert!(len % 4 == 1 && d.is_multiple_of(2));
    h.fill(0.0);
    h[d] = 1.0;
    let i0_beta = bessel_i0(beta);
    let mut odd_sum = 0.0;
    // Non-zero taps sit at odd offsets `±j` from the centre (`j = 1, 3, …, D − 1`).
    for k in 0..d / 2 {
        let j = 2 * k + 1;
        let x = j as f64;
        let ideal = (PI * x / 2.0).sin() / (PI * x);
        let r = x / d as f64;
        let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
        h[d + j] = ideal * w;
        h[d - j] = ideal * w;
        odd_sum += 2.0 * ideal * w;
    }
    let scale = 1.0 / odd_sum;
    for (i, tap) in h.iter_mut().enumerate() {
        if i != d {
            *tap *= scale;
        }
    }
}

#[derive(Clone, Debug)]
struct OsState {
    factor: usize,
    ready: bool,
    taps_long: [f64; HB_LONG_LEN],
    taps_short: [f64; HB_SHORT_LEN],
    /// Per-stage interpolation history (low-rate samples; newest at `up_pos`).
    up_hist: [[f64; UP_RING]; MAX_STAGES],
    up_pos: [usize; MAX_STAGES],
    /// Per-stage decimation history (high-rate samples; newest at `down_pos`).
    down_hist: [[f64; DOWN_RING]; MAX_STAGES],
    down_pos: [usize; MAX_STAGES],
    dry_hist: [f64; OS_LATENCY],
    dry_pos: usize,
    pad_hist: [f64; MAX_PAD],
    pad_len: usize,
    pad_pos: usize,
}

impl OsState {
    fn new() -> Self {
        Self {
            factor: 1,
            ready: false,
            taps_long: [0.0; HB_LONG_LEN],
            taps_short: [0.0; HB_SHORT_LEN],
            up_hist: [[0.0; UP_RING]; MAX_STAGES],
            up_pos: [0; MAX_STAGES],
            down_hist: [[0.0; DOWN_RING]; MAX_STAGES],
            down_pos: [0; MAX_STAGES],
            dry_hist: [0.0; OS_LATENCY],
            dry_pos: 0,
            pad_hist: [0.0; MAX_PAD],
            pad_len: 0,
            pad_pos: 0,
        }
    }

    fn reset(&mut self, factor: usize) {
        self.factor = factor;
        self.ready = factor > 1 && factor.is_power_of_two() && factor <= MAX_FACTOR;
        if self.ready {
            design_half_band(&mut self.taps_long, HB_LONG_BETA);
            design_half_band(&mut self.taps_short, HB_SHORT_BETA);
        }
        self.up_hist = [[0.0; UP_RING]; MAX_STAGES];
        self.up_pos = [0; MAX_STAGES];
        self.down_hist = [[0.0; DOWN_RING]; MAX_STAGES];
        self.down_pos = [0; MAX_STAGES];
        self.dry_hist = [0.0; OS_LATENCY];
        self.dry_pos = 0;
        self.pad_hist = [0.0; MAX_PAD];
        self.pad_len = if self.ready {
            OS_LATENCY - natural_latency(factor)
        } else {
            0
        };
        self.pad_pos = 0;
    }

    #[inline]
    fn taps(&self, stage: usize) -> &[f64] {
        if stage == 0 {
            &self.taps_long
        } else {
            &self.taps_short
        }
    }

    /// Interpolate one low-rate sample by 2 at `stage`: push `x`, return the two new high-rate
    /// samples in chronological order. Linear phase with delay `D` high-rate samples.
    #[inline]
    fn up_sample(&mut self, stage: usize, x: f64) -> (f64, f64) {
        let d = STAGE_D[stage];
        let pos = &mut self.up_pos[stage];
        *pos = (*pos + 1) % d;
        let p = *pos;
        self.up_hist[stage][p] = x;
        // Zero-phase grid: even outputs are the centre tap only (x[n − D/2]); odd outputs are
        // the odd-offset taps over the last D input samples.
        let even = self.up_hist[stage][(p + d - d / 2) % d];
        let taps = self.taps(stage);
        let mut odd = 0.0;
        for k in 0..d {
            odd += taps[2 * k + 1] * self.up_hist[stage][(p + d - k) % d];
        }
        (even, odd)
    }

    /// Feed one high-rate pair `(a, b)` into the decimator of `stage` and return the filtered,
    /// downsampled low-rate sample. Linear phase with delay `D` high-rate samples.
    #[inline]
    fn down_pair(&mut self, stage: usize, a: f64, b: f64) -> f64 {
        let d = STAGE_D[stage];
        let ring = 2 * d;
        // Feed the first sample of the pair, then evaluate the even-indexed output z[2n]:
        // half-band centre tap (0.5·w[2n−D]) plus the odd-offset taps (each 0.5·h[2k+1]).
        let mut p = (self.down_pos[stage] + 1) % ring;
        self.down_pos[stage] = p;
        self.down_hist[stage][p] = a;
        let taps = self.taps(stage);
        let hist = &self.down_hist[stage];
        let mut acc = hist[(p + ring - d) % ring];
        for k in 0..d {
            acc += taps[2 * k + 1] * hist[(p + ring - (2 * k + 1)) % ring];
        }
        let out = 0.5 * acc;
        // Feed the second sample of the pair for the next evaluation.
        p = (p + 1) % ring;
        self.down_pos[stage] = p;
        self.down_hist[stage][p] = b;
        out
    }

    #[inline]
    fn dry_delayed(&mut self, x: f64) -> f64 {
        let y = self.dry_hist[self.dry_pos];
        self.dry_hist[self.dry_pos] = x;
        self.dry_pos += 1;
        if self.dry_pos == OS_LATENCY {
            self.dry_pos = 0;
        }
        y
    }

    /// Pad a wet sample from the natural cascade latency to `OS_LATENCY` base-rate samples.
    #[inline]
    fn pad(&mut self, x: f64) -> f64 {
        if self.pad_len == 0 {
            return x;
        }
        let y = self.pad_hist[self.pad_pos];
        self.pad_hist[self.pad_pos] = x;
        self.pad_pos += 1;
        if self.pad_pos == self.pad_len {
            self.pad_pos = 0;
        }
        y
    }
}

/// Boxed part of a [`Saturator`]: the oversampling state plus the linear gains derived from the
/// last prepared [`SaturatorParams`], kept behind one `Box` so the `Saturator` value itself stays
/// small (see the struct-size note on `Saturator`).
#[derive(Clone, Debug)]
struct SaturatorInner {
    os: OsState,
    /// Parameters `drive`/`out_gain`/`mix` were derived from (`None` before the first prepare).
    prepared: Option<SaturatorParams>,
    drive: f64,
    /// Inverse of the wet path's full-scale output at the current drive.
    wet_gain: f64,
    out_gain: f64,
    mix: f64,
    sample_rate: f64,
    tube_dc_coeff: f64,
    tape_coeff: f64,
}

/// Per-channel saturator state. The linear drive / trim / mix gains are derived from
/// `SaturatorParams` once per parameter change (lazily in [`Saturator::process`], or explicitly
/// via [`Saturator::prepare`]); the per-sample path only runs the nonlinearity and filters.
/// All buffers are preallocated.
#[derive(Clone, Debug)]
pub struct Saturator {
    // Boxed: the half-band filters, delay rings and prepared-gain cache are ~5 KB, and Saturator
    // is embedded by value in linear-phase engine states and per-band slots. Keeping it small
    // avoids huge plugin structs (stack overflow when hosts build the plugin wrapper on a small
    // thread stack); the size test asserts the boxed footprint.
    inner: Box<SaturatorInner>,
    dc_x1: f64,
    dc_y1: f64,
    tape_mem: f64,
}

impl Default for Saturator {
    fn default() -> Self {
        Self::new()
    }
}

impl Saturator {
    pub fn new() -> Self {
        Self {
            inner: Box::new(SaturatorInner {
                os: OsState::new(),
                prepared: None,
                drive: 1.0,
                wet_gain: 1.0,
                out_gain: 1.0,
                mix: 1.0,
                sample_rate: 48_000.0,
                tube_dc_coeff: 0.999,
                tape_coeff: 0.35,
            }),
            dc_x1: 0.0,
            dc_y1: 0.0,
            tape_mem: 0.0,
        }
    }

    /// Precompute the linear gain factors for `p`. Cheap (two `powf`); `process` calls this
    /// automatically when the parameters differ from the last prepared set.
    pub fn prepare(&mut self, p: &SaturatorParams) {
        let inner = &mut *self.inner;
        inner.drive = 10f64.powf(p.drive_db / 20.0);
        let slope = small_signal_slope(p.kind);
        let zero_db_full_scale = full_scale_output(p.kind, 1.0);
        let reference = if inner.drive <= 1.0 {
            inner.drive * slope
        } else {
            slope * full_scale_output(p.kind, inner.drive) / zero_db_full_scale
        };
        inner.wet_gain = if reference.is_finite() && reference > 0.0 {
            1.0 / reference
        } else {
            1.0
        };
        inner.out_gain = 10f64.powf(p.output_db / 20.0);
        inner.mix = p.mix.clamp(0.0, 1.0);
        // Time-based coefficients are computed at the nonlinearity's real processing rate so
        // the same setting has the same time behaviour at every sample rate and oversample
        // factor.
        let fs = inner.sample_rate.max(1.0);
        let factor = p.oversample.factor().clamp(1, MAX_FACTOR) as f64;
        let fs_eff = fs * factor;
        inner.tube_dc_coeff = (-2.0 * PI * TUBE_DC_CUTOFF_HZ / fs_eff).exp();
        let memory_ms = match p.kind {
            SaturationKind::Tape { memory_ms, .. } => memory_ms.max(0.001),
            _ => 1.0,
        };
        inner.tape_coeff = 1.0 - (-1.0 / (fs_eff * memory_ms / 1000.0)).exp();
        inner.prepared = Some(*p);
    }

    /// Set the base-rate sample rate used by time-based saturation parameters.
    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        let sample_rate = sample_rate.max(1.0);
        if sample_rate != self.inner.sample_rate {
            self.inner.sample_rate = sample_rate;
            self.inner.prepared = None;
        }
    }

    pub fn reset(&mut self) {
        let factor = self.inner.os.factor;
        self.inner.os.reset(factor.max(1));
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.tape_mem = 0.0;
    }

    #[inline]
    fn nonlinear(&mut self, kind: SaturationKind, v: f64) -> f64 {
        let tube_dc_coeff = self.inner.tube_dc_coeff;
        let tape_coeff = self.inner.tape_coeff;
        match kind {
            SaturationKind::Off => v,
            SaturationKind::SoftClip => v.tanh(),
            SaturationKind::Tube { bias } => {
                // Asymmetric softness + DC blocker (keeps the asymmetric offset out of the mix).
                let bias = bias.max(0.0);
                let y = (v * TUBE_SCALE + bias).tanh() - bias.tanh();
                let out = y - self.dc_x1 + tube_dc_coeff * self.dc_y1;
                self.dc_x1 = y;
                self.dc_y1 = out;
                out
            }
            SaturationKind::DiodeFold { fold, soften } => {
                diode_curve(v, fold.clamp(0.0, 1.0), soften.clamp(0.0, 1.0))
            }
            SaturationKind::Tape { hysteresis, .. } => {
                // Hysteresis-ish magnetic memory before the soft clip.
                let hysteresis = hysteresis.clamp(0.0, 1.0);
                let driven = v * TAPE_SCALE;
                let y = (self.tape_mem + hysteresis * driven).tanh();
                self.tape_mem += tape_coeff * (driven - self.tape_mem);
                y
            }
        }
    }

    /// Process one base-rate sample. Applies drive, saturation, optional oversampling, wet/dry
    /// mix and output trim. Returns the delayed sample when oversampling is active (latency
    /// [`SaturatorParams::latency_samples`]).
    #[inline]
    pub fn process(&mut self, x: f64, p: &SaturatorParams) -> f64 {
        if !p.is_active() {
            return x;
        }
        if self.inner.prepared != Some(*p) {
            self.prepare(p);
        }
        let (drive, wet_gain, out_gain, mix) = (
            self.inner.drive,
            self.inner.wet_gain,
            self.inner.out_gain,
            self.inner.mix,
        );
        let factor = p.oversample.factor().clamp(1, MAX_FACTOR);

        if factor <= 1 {
            let wet = self.nonlinear(p.kind, x * drive) * wet_gain;
            let y = x * (1.0 - mix) + wet * mix;
            return y * out_gain;
        }

        if self.inner.os.factor != factor || !self.inner.os.ready {
            self.inner.os.reset(factor);
        }
        let stages = stages_for(factor);

        // Interpolation cascade: one base-rate sample becomes `factor` top-rate samples.
        let mut buf = [0.0f64; MAX_FACTOR];
        buf[0] = x;
        let mut len = 1usize;
        for stage in 0..stages {
            let mut next = [0.0f64; MAX_FACTOR];
            for (i, &v) in buf[..len].iter().enumerate() {
                let (a, b) = self.inner.os.up_sample(stage, v);
                next[2 * i] = a;
                next[2 * i + 1] = b;
            }
            buf = next;
            len *= 2;
        }
        debug_assert_eq!(len, factor);

        // Nonlinearity at the oversampled rate.
        for v in buf[..factor].iter_mut() {
            *v = self.nonlinear(p.kind, *v * drive);
        }

        // Decimation cascade back to the base rate.
        let mut len = factor;
        for stage in (0..stages).rev() {
            let mut next = [0.0f64; MAX_FACTOR];
            for (i, pair) in buf[..len].as_chunks::<2>().0.iter().enumerate() {
                next[i] = self.inner.os.down_pair(stage, pair[0], pair[1]);
            }
            buf = next;
            len /= 2;
        }
        let wet_base = self.inner.os.pad(buf[0]) * wet_gain;

        let dry = self.inner.os.dry_delayed(x);
        let y = dry * (1.0 - mix) + wet_base * mix;
        y * out_gain
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// dB magnitude of a symmetric FIR at normalized frequency `f` (cycles/sample).
    fn response_db(h: &[f64], f: f64) -> f64 {
        let d = (h.len() - 1) / 2;
        let mut v = h[d];
        for k in 1..=d {
            v += 2.0 * h[d + k] * (2.0 * PI * f * k as f64).cos();
        }
        // `h` is stored in interpolation form (DC gain 2); the equivalent low-pass is h/2.
        let v = 0.5 * v;
        20.0 * v.abs().max(1e-15).log10()
    }

    #[test]
    fn half_band_filters_meet_passband_and_stopband_targets() {
        let mut h_long = [0.0; HB_LONG_LEN];
        design_half_band(&mut h_long, HB_LONG_BETA);
        let mut h_short = [0.0; HB_SHORT_LEN];
        design_half_band(&mut h_short, HB_SHORT_BETA);
        for h in [&h_long[..], &h_short[..]] {
            // Centre 1.0 plus odd taps summing to 1.0: total DC gain 2.0, which compensates the
            // half-zero zero-stuffed input so the interpolated stream has unity gain.
            let sum: f64 = h.iter().sum();
            assert!(
                (sum - 2.0).abs() < 1e-12,
                "interpolation DC gain must be 2: {sum}"
            );
            // Half-band symmetry: centre 1.0, every even-offset tap zero, odd taps symmetric.
            let d = (h.len() - 1) / 2;
            assert_eq!(h[d], 1.0);
            for k in 1..=d {
                assert!((h[d + k] - h[d - k]).abs() < 1e-15, "asymmetric tap");
                if k % 2 == 0 {
                    assert_eq!(h[d + k], 0.0, "even-offset half-band tap must be zero");
                }
            }
        }

        // Stage 1 at 44.1 kHz: 20 kHz passband edge, images/aliases start at 24.1 kHz.
        let f20 = 20_000.0 / 88_200.0;
        let droop = response_db(&h_long, f20);
        assert!(
            droop > -0.02 && droop < 0.02,
            "stage-1 droop at 20 kHz @ 44.1 kHz: {droop:.4} dB"
        );
        let mut worst = f64::NEG_INFINITY;
        for i in 0..=2000 {
            let f = (0.5 - f20) + f20 * i as f64 / 2000.0;
            worst = worst.max(response_db(&h_long, f));
        }
        assert!(worst < -65.0, "stage-1 stopband only {worst:.1} dB");
    }

    #[test]
    fn later_half_band_stages_cover_their_wider_transition_bands() {
        let mut h_short = [0.0; HB_SHORT_LEN];
        design_half_band(&mut h_short, HB_SHORT_BETA);
        // Stage 2: content up to 22.05 kHz at 176.4 kHz (0.125), images from 66.15 kHz (0.375).
        let droop = response_db(&h_short, 0.125);
        assert!(droop > -0.05, "stage-2 droop at 0.125: {droop:.4} dB");
        let mut worst2 = f64::NEG_INFINITY;
        let mut worst3 = f64::NEG_INFINITY;
        for i in 0..=2000 {
            let t = i as f64 / 2000.0;
            worst2 = worst2.max(response_db(&h_short, 0.375 + 0.125 * t));
            worst3 = worst3.max(response_db(&h_short, 0.4375 + 0.0625 * t));
        }
        assert!(worst2 < -55.0, "stage-2 stopband only {worst2:.1} dB");
        assert!(worst3 < -55.0, "stage-3 stopband only {worst3:.1} dB");
    }

    #[test]
    fn cascade_latencies_pad_to_the_constant_os_latency() {
        assert_eq!(natural_latency(2), 48);
        assert_eq!(natural_latency(4), 52);
        assert_eq!(natural_latency(8), 54);
        for factor in [2, 4, 8] {
            let mut os = OsState::new();
            os.reset(factor);
            assert_eq!(os.pad_len, OS_LATENCY - natural_latency(factor));
        }
    }
}
