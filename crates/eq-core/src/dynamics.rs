//! Per-band dynamics primitives: gain computer, ballistics, detectors, detector weightings and
//! the sidechain matrix.
//!
//! One [`DynamicsUnit`] is one "mode instance" (e.g. downward compression). A band's dynamics
//! section is a list of such units; their signed reductions `R` (dB) are summed before being
//! mapped to the band's control value:
//!
//! * gain-like bands (bell, shelves, tilt): `value_eff = value_static − R`
//! * cut-only bands (LP/HP now, notch later): `depth = 1 − 10^(−R/20)` with `R` clamped to ≥ 0.
//!
//! Sign convention: `R > 0` reduces level (cut), `R < 0` boosts. Upward modes produce negative
//! reductions and are therefore only allowed on gain-like bands.

use core::f64::consts::PI;

use crate::complex::C;
use crate::design::{bilinear_stage, AnalogStage, Stage, StageState};
use crate::params::TILT_MAX_GAIN_DB;

/// Levels are floored at this value so the gain computer never sees −∞.
pub const LEVEL_FLOOR_DB: f64 = -160.0;

/// If every weighted level-path source is at or below this level, the level path is treated as
/// silent (`LEVEL_FLOOR_DB`) instead of summing to 0 dB. Without this, difference-based
/// sidechains such as `full − band` read 0 dB in silence (both sources at the floor) and trigger
/// maximum reduction.
pub const SIDECHAIN_SILENCE_DB: f64 = -120.0;

// ---------------------------------------------------------------------------------------------
// Modes and gain computer
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicsMode {
    /// Above threshold: reduce level.
    DownwardCompression,
    /// Below threshold: boost level (negative reduction).
    UpwardCompression,
    /// Below threshold: reduce level further.
    DownwardExpansion,
    /// Above threshold: boost level further (negative reduction).
    UpwardExpansion,
}

impl DynamicsMode {
    pub const ALL: [DynamicsMode; 4] = [
        DynamicsMode::DownwardCompression,
        DynamicsMode::UpwardCompression,
        DynamicsMode::DownwardExpansion,
        DynamicsMode::UpwardExpansion,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DynamicsMode::DownwardCompression => "Downward compression",
            DynamicsMode::UpwardCompression => "Upward compression",
            DynamicsMode::DownwardExpansion => "Downward expansion",
            DynamicsMode::UpwardExpansion => "Upward expansion",
        }
    }

    /// True for modes that only ever reduce level (R ≥ 0). Only these can drive cut-only bands
    /// (LP/HP, later notch), whose depth is clamped to [0, 1).
    pub fn is_cut_only(self) -> bool {
        matches!(self, DynamicsMode::DownwardCompression | DynamicsMode::DownwardExpansion)
    }

    /// True for modes that boost (produce negative reductions).
    pub fn is_upward(self) -> bool {
        matches!(self, DynamicsMode::UpwardCompression | DynamicsMode::UpwardExpansion)
    }
}

/// Soft-knee positive part of `x`.
#[inline]
fn soft_knee(x: f64, knee: f64) -> f64 {
    if knee <= 1e-9 {
        x.max(0.0)
    } else if x >= 0.5 * knee {
        x
    } else if x <= -0.5 * knee {
        0.0
    } else {
        (x + 0.5 * knee).powi(2) / (2.0 * knee)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainComputer {
    pub mode: DynamicsMode,
    /// Threshold in dB (level as returned by the detectors).
    pub threshold_db: f64,
    /// Ratio, ≥ 1. Compression uses `1 − 1/ratio`, expansion uses `ratio − 1`.
    pub ratio: f64,
    /// Soft-knee width in dB (0 = hard knee).
    pub knee_db: f64,
}

impl GainComputer {
    /// Signed reduction in dB for a detector level in dB: positive reduces, negative boosts.
    pub fn compute(&self, level_db: f64) -> f64 {
        let ratio = self.ratio.max(1.0);
        let x = level_db - self.threshold_db;
        match self.mode {
            DynamicsMode::DownwardCompression => (1.0 - 1.0 / ratio) * soft_knee(x, self.knee_db),
            DynamicsMode::UpwardExpansion => -(ratio - 1.0) * soft_knee(x, self.knee_db),
            DynamicsMode::UpwardCompression => -(1.0 - 1.0 / ratio) * soft_knee(-x, self.knee_db),
            DynamicsMode::DownwardExpansion => (ratio - 1.0) * soft_knee(-x, self.knee_db),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Ballistics
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BallisticsShape {
    /// Classic single-pole exponential attack/release.
    Exponential,
    /// Slow-start, two-stage envelope (opto-style): no overshoot, softer onset.
    Opto,
    /// Under-damped second-order tracker (VCA/FET-style): quick onset with a slight overshoot.
    Vca,
}

impl BallisticsShape {
    pub const ALL: [BallisticsShape; 3] = [BallisticsShape::Exponential, BallisticsShape::Opto, BallisticsShape::Vca];

    pub fn label(self) -> &'static str {
        match self {
            BallisticsShape::Exponential => "Exponential",
            BallisticsShape::Opto => "Opto",
            BallisticsShape::Vca => "VCA/FET",
        }
    }
}

const LN9: f64 = 2.197_224_577_361_893;

/// Damping ratio of the VCA/FET second-order tracker.
const VCA_ZETA: f64 = 0.55;

/// Precomputed smoothing coefficients for one time constant (attack or release). `t` is the
/// 10 %–90 % step time in seconds; coefficients depend on the sample rate, so they are computed
/// when parameters change and never per sample.
#[derive(Clone, Copy, Debug)]
struct BallisticsCoeffs {
    /// Exponential single pole: `1 − exp(−LN9/(t·fs))`.
    exp: f64,
    /// Opto cascade: first stage `1 − exp(−LN9/(0.4·t·fs))`.
    opto_a: f64,
    /// Opto cascade: second stage `1 − exp(−LN9/(0.6·t·fs))`.
    opto_b: f64,
    /// VCA/FET tracker natural frequency `1.9 / t` (rad/s).
    w: f64,
    /// VCA/FET exact step transition matrix for `[error, velocity]` over one sample. The
    /// continuous second-order system is integrated exactly so the tracker stays stable at every
    /// sample rate and time constant (explicit integration became unstable once `w·dt` grew).
    vca: [[f64; 2]; 2],
}

impl BallisticsCoeffs {
    fn new(t: f64, fs: f64) -> Self {
        let c = |frac: f64| 1.0 - (-LN9 / (frac * t * fs)).exp();
        // VCA/FET tracker natural frequency `1.9 / t`, critically-ish damped (ζ = VCA_ZETA).
        let w = 1.9 / t;
        let dt = 1.0 / fs;
        let wd = w * (1.0 - VCA_ZETA * VCA_ZETA).sqrt();
        let decay = (-VCA_ZETA * w * dt).exp();
        let cos = (wd * dt).cos();
        let sin = (wd * dt).sin();
        // e(t) = exp(-ζωt) (e0 cos(ωd t) + (v0 + ζω e0) sin(ωd t) / ωd)
        // v(t) = exp(-ζωt) (v0 cos(ωd t) - (ω² e0 + ζω v0) sin(ωd t) / ωd)
        let a = decay * cos;
        let b = decay * sin / wd;
        let zw = VCA_ZETA * w;
        let vca = [
            [a + b * zw, b],
            [-b * w * w, a - b * zw],
        ];
        Self {
            exp: c(1.0),
            opto_a: c(0.4),
            opto_b: c(0.6),
            w,
            vca,
        }
    }
}

/// Gain-reduction smoothing. Attack applies while the target reduction is rising (more cut, or
/// less boost); release applies while it falls (recovering from a cut, or boosting more).
///
/// Times are 10 %–90 % step-response times in milliseconds. `Exponential` uses one pole;
/// `Opto` cascades two poles with 0.4/0.6 of the time each; `Vca` is an under-damped second-order
/// tracker (ζ = 0.55) with its natural frequency chosen for a similar 10–90 % time.
///
/// The per-sample `process` only integrates the precomputed [`BallisticsCoeffs`].
#[derive(Clone, Debug)]
pub struct Ballistics {
    sample_rate: f64,
    shape: BallisticsShape,
    attack: BallisticsCoeffs,
    release: BallisticsCoeffs,
    /// Output (dB).
    y: f64,
    /// Second stage of the Opto cascade.
    aux: f64,
    /// Velocity of the Vca tracker (dB/s).
    vel: f64,
    /// Vca mode memory: +1 attack, −1 release, 0 unset.
    dir: i8,
}

impl Ballistics {
    pub fn new(attack_ms: f64, release_ms: f64, shape: BallisticsShape, sample_rate: f64) -> Self {
        let fs = sample_rate.max(1.0);
        let mut b = Self {
            sample_rate: fs,
            shape,
            attack: BallisticsCoeffs::new(attack_ms.max(0.01) * 1e-3, fs),
            release: BallisticsCoeffs::new(release_ms.max(0.01) * 1e-3, fs),
            y: 0.0,
            aux: 0.0,
            vel: 0.0,
            dir: 0,
        };
        b.reset();
        b
    }

    pub fn reset(&mut self) {
        self.y = 0.0;
        self.aux = 0.0;
        self.vel = 0.0;
        self.dir = 0;
    }

    /// Update the times and shape; precomputes the smoothing coefficients for the next samples.
    pub fn set(&mut self, attack_ms: f64, release_ms: f64, shape: BallisticsShape) {
        let fs = self.sample_rate;
        self.attack = BallisticsCoeffs::new(attack_ms.max(0.01) * 1e-3, fs);
        self.release = BallisticsCoeffs::new(release_ms.max(0.01) * 1e-3, fs);
        self.shape = shape;
    }

    /// Current smoothed reduction in dB.
    pub fn value(&self) -> f64 {
        self.y
    }

    /// Advance by one sample towards `target` and return the smoothed reduction.
    #[inline]
    pub fn process(&mut self, target: f64) -> f64 {
        // "Attack" is the side that moves towards more processing: a larger cut (R > 0) or a
        // larger boost (R < 0), i.e. increasing |R|. Release moves back towards 0 dB.
        //
        // The under-damped VCA tracker keeps its attack setting through the overshoot (while it is
        // still moving away from zero in the direction of the overshoot) and switches to release
        // only once it turns back. Without this hysteresis the velocity accumulated during a fast
        // attack would carry into a slow release and the envelope would run away.
        let prev_dir = self.dir;
        let attacking = match self.shape {
            BallisticsShape::Vca => {
                let want_attack = target.abs() > self.y.abs();
                let keep_attacking = self.dir > 0 && self.vel * self.y.signum() > 0.0;
                let now = want_attack || keep_attacking;
                self.dir = if now { 1 } else { -1 };
                now
            }
            _ => target.abs() > self.y.abs(),
        };
        let c = if attacking { &self.attack } else { &self.release };
        if self.shape == BallisticsShape::Vca && prev_dir != 0 && (prev_dir > 0) != attacking {
            // Switching between the fast attack and slow release oscillators changes the natural
            // frequency (and thus the scale of the velocity coordinate). Rescale the velocity so
            // it stays consistent with the new oscillator; otherwise fast-attack velocity carries
            // into a slow release and can pump the under-damped tracker (e.g. a peak detector on a
            // high-frequency signal, escalating to a clamped ±36 dB adjustment).
            let prev_w = if prev_dir > 0 { self.attack.w } else { self.release.w };
            self.vel *= c.w / prev_w;
        }
        match self.shape {
            BallisticsShape::Exponential => {
                self.y += (target - self.y) * c.exp;
            }
            BallisticsShape::Opto => {
                self.aux += (target - self.aux) * c.opto_a;
                self.y += (self.aux - self.y) * c.opto_b;
            }
            BallisticsShape::Vca => {
                // Exact one-sample step of y'' + 2ζω y' + ω²(y − target) = 0 around the held
                // target. Error `e = y − target` and velocity form the state; the precomputed
                // matrix includes the decay and oscillation over one sample.
                let e = self.y - target;
                let v = self.vel;
                let m = &c.vca;
                self.y = target + m[0][0] * e + m[0][1] * v;
                self.vel = m[1][0] * e + m[1][1] * v;
            }
        }
        self.y
    }
}

// ---------------------------------------------------------------------------------------------
// Detectors
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DetectorMode {
    /// Instantaneous peak (|x| in dB).
    Peak,
    /// Exponential RMS with the given time constant in milliseconds.
    Rms { window_ms: f64 },
}

impl Default for DetectorMode {
    fn default() -> Self {
        DetectorMode::Rms { window_ms: 10.0 }
    }
}

/// RMS one-pole coefficient `exp(−1/(τ·fs))` for a detector mode (0 for Peak).
fn rms_coeff(mode: DetectorMode, fs: f64) -> f64 {
    match mode {
        DetectorMode::Peak => 0.0,
        DetectorMode::Rms { window_ms } => {
            let tau = window_ms.max(0.05) * 1e-3;
            (-1.0 / (tau * fs)).exp()
        }
    }
}

#[derive(Clone, Debug)]
pub struct Detector {
    pub mode: DetectorMode,
    sample_rate: f64,
    /// Mean-square state for RMS mode.
    state: f64,
    /// RMS smoothing coefficient derived from `mode` (precomputed, never per sample).
    coeff: f64,
}

impl Detector {
    pub fn new(mode: DetectorMode, sample_rate: f64) -> Self {
        let fs = sample_rate.max(1.0);
        Self {
            mode,
            sample_rate: fs,
            state: 0.0,
            coeff: rms_coeff(mode, fs),
        }
    }

    /// Change the detector mode; the RMS coefficient is recomputed from the stored sample rate,
    /// the RMS state is kept.
    pub fn set_mode(&mut self, mode: DetectorMode) {
        self.mode = mode;
        self.coeff = rms_coeff(mode, self.sample_rate);
    }

    pub fn reset(&mut self) {
        self.state = 0.0;
    }

    /// Detected level in dB (0 dB = full-scale sine RMS / peak 1.0), floored at
    /// [`LEVEL_FLOOR_DB`].
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let level = match self.mode {
            DetectorMode::Peak => x.abs(),
            DetectorMode::Rms { .. } => {
                let c = self.coeff;
                self.state = c * self.state + (1.0 - c) * x * x;
                self.state.max(0.0).sqrt()
            }
        };
        (20.0 * level.max(1e-30).log10()).max(LEVEL_FLOOR_DB)
    }
}

// ---------------------------------------------------------------------------------------------
// Detector weightings
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weighting {
    None,
    /// ITU-R BS.1770 K-weighting (high shelf + RLB high-pass).
    K,
    /// IEC 61672 A-weighting.
    A,
    /// IEC 61672 C-weighting.
    C,
}

/// Filter implementing a [`Weighting`], normalized to 0 dB at 1 kHz.
#[derive(Clone, Debug)]
pub struct WeightingFilter {
    stages: Vec<Stage>,
    gain: f64,
    state: Vec<StageState>,
}

fn cascade_response_db(stages: &[Stage], freq: f64, fs: f64) -> f64 {
    let w = 2.0 * PI * freq / fs;
    let z1 = C::new(w.cos(), -w.sin());
    let z2 = z1 * z1;
    let mut h = C::ONE;
    for st in stages {
        h = h * st.response(z1, z2);
    }
    h.db()
}

impl WeightingFilter {
    pub fn new(weighting: Weighting, sample_rate: f64) -> Self {
        let fs = sample_rate.max(1.0);
        let stages: Vec<Stage> = match weighting {
            Weighting::None => Vec::new(),
            Weighting::K => k_weighting_stages(fs),
            Weighting::A => a_weighting_stages(fs),
            Weighting::C => c_weighting_stages(fs),
        };
        // Normalize to 0 dB at 1 kHz so thresholds mean the same thing for every weighting.
        let gain = if stages.is_empty() { 1.0 } else { 10f64.powf(-cascade_response_db(&stages, 1000.0, fs) / 20.0) };
        let state = vec![StageState::default(); stages.len()];
        Self { stages, gain, state }
    }

    pub fn reset(&mut self) {
        self.state.fill(StageState::default());
    }

    /// The weighting's magnitude in dB at `freq` (including the 1 kHz normalization).
    pub fn response_db(&self, freq: f64, sample_rate: f64) -> f64 {
        20.0 * self.gain.log10() + cascade_response_db(&self.stages, freq, sample_rate.max(1.0))
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        // Weighting::None has no stages and unity gain: the common unweighted detector path is a
        // single branch pass-through.
        if self.stages.is_empty() {
            return x;
        }
        let mut v = x;
        for (st, s) in self.stages.iter().zip(self.state.iter_mut()) {
            v = st.process(s, v);
        }
        v * self.gain
    }
}

/// ITU-R BS.1770 K-weighting: high shelf (+4 dB) and RLB high-pass, standard coefficients.
fn k_weighting_stages(fs: f64) -> Vec<Stage> {
    // Stage 1: high shelf.
    let f0 = 1_681.974_450_955_533;
    let g = 3.999_843_853_973_347;
    let q = 0.707_175_236_955_419_6;
    let k = (PI * f0 / fs).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Stage {
        b0: (vh + vb * k / q + k * k) / a0,
        b1: 2.0 * (k * k - vh) / a0,
        b2: (vh - vb * k / q + k * k) / a0,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / q + k * k) / a0,
    };
    // Stage 2: RLB high-pass.
    let f0 = 38.135_470_876_024_44;
    let q = 0.500_327_037_323_877_3;
    let k = (PI * f0 / fs).tan();
    let a0 = 1.0 + k / q + k * k;
    let hp = Stage {
        b0: 1.0 / a0,
        b1: -2.0 / a0,
        b2: 1.0 / a0,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / q + k * k) / a0,
    };
    vec![shelf, hp]
}

fn biquad_from_proto(num: [f64; 3], den: [f64; 3], fs: f64) -> Stage {
    bilinear_stage(AnalogStage::new(num, den), 1.0 / (2.0 * fs))
}

/// IEC 61672 A-weighting: 4 zeros at DC, double poles at 20.6 Hz and 12.2 kHz, single poles at
/// 107.7 and 737.9 Hz:
/// `s⁴ / [(s+p1)² (s+p2)(s+p3) (s+p4)²]`.
fn a_weighting_stages(fs: f64) -> Vec<Stage> {
    let p = |f: f64| 2.0 * PI * f;
    let (p1, p2, p3, p4) = (p(20.598_997), p(107.652_65), p(737.862_23), p(12194.217));
    vec![
        biquad_from_proto([0.0, 0.0, 1.0], [p1 * p1, 2.0 * p1, 1.0], fs),
        biquad_from_proto([0.0, 0.0, 1.0], [p2 * p3, p2 + p3, 1.0], fs),
        biquad_from_proto([1.0, 0.0, 0.0], [p4 * p4, 2.0 * p4, 1.0], fs),
    ]
}

/// IEC 61672 C-weighting: 2 zeros at DC, double poles at 20.6 Hz and 12.2 kHz.
fn c_weighting_stages(fs: f64) -> Vec<Stage> {
    let p = |f: f64| 2.0 * PI * f;
    let (p1, p4) = (p(20.598_997), p(12194.217));
    vec![
        biquad_from_proto([0.0, 0.0, 1.0], [p1 * p1, 2.0 * p1, 1.0], fs),
        biquad_from_proto([1.0, 0.0, 0.0], [p4 * p4, 2.0 * p4, 1.0], fs),
    ]
}

// ---------------------------------------------------------------------------------------------
// Sidechain matrix and dynamics unit
// ---------------------------------------------------------------------------------------------

/// Routing of one sidechain source: its gain on the audio mix path, its weight on the dB level
/// path, and the detector used for it on the level path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidechainSource {
    /// Gain in the audio waveform mix (`Σ audio_gain[i] · weighted_i`); 0 = not in the mix.
    pub audio_gain: f64,
    /// Weight on the dB level path (`Σ level_weight[i] · level_i(dB)`); 0 = not in the sum.
    pub level_weight: f64,
    /// Detector mode of this source on the level path.
    pub level_detector: DetectorMode,
}

impl Default for SidechainSource {
    fn default() -> Self {
        Self {
            audio_gain: 0.0,
            level_weight: 0.0,
            level_detector: DetectorMode::default(),
        }
    }
}

/// Sidechain mixing matrix over `N` sources (own band, other bands, fullband, external, …), one
/// [`SidechainSource`] per source so the audio gain, level weight and detector of a source can
/// never go out of sync.
///
/// * **Level path (primary):** every source is weighted, detected and combined in dB:
///   `Σ level_weight[i] · level_i(dB) + level_offset_db`. Signed weights allow differences such
///   as wideband RMS minus band peak.
/// * **Audio path (secondary):** weighted source signals are summed as audio
///   (`Σ audio_gain[i] · weighted_i`), then weighted and detected as one signal. Signed gains
///   allow waveform cancellation (e.g. external minus band).
///
/// If both paths are configured, the detected level is the sum of the level-path dB value and
/// the audio-path detected level. Every source has its own detector mode (e.g. wideband RMS
/// minus band peak), so level-relative sidechains with mixed detectors work out of the box.
#[derive(Clone, Debug, PartialEq)]
pub struct SidechainMatrix {
    sources: Vec<SidechainSource>,
    audio_detector: DetectorMode,
    level_offset_db: f64,
}

impl SidechainMatrix {
    /// `n` sources with both paths silent.
    pub fn empty(n: usize) -> Self {
        Self {
            sources: vec![SidechainSource::default(); n],
            audio_detector: DetectorMode::default(),
            level_offset_db: 0.0,
        }
    }

    /// Only source 0 at 0 dB on the level path (the usual "detect the band itself").
    pub fn own(n: usize) -> Self {
        let mut m = Self::empty(n);
        if let Some(source) = m.sources.first_mut() {
            source.level_weight = 1.0;
        }
        m
    }

    /// Per-source routing, in source order.
    pub fn sources(&self) -> &[SidechainSource] {
        &self.sources
    }

    /// Detector applied to the summed audio path.
    pub fn audio_detector(&self) -> DetectorMode {
        self.audio_detector
    }

    /// Offset added to the dB-level sidechain sum.
    pub fn level_offset_db(&self) -> f64 {
        self.level_offset_db
    }

    pub fn num_sources(&self) -> usize {
        self.sources.len()
    }

    /// Configure source `index` on the level path (ignored when out of range).
    pub fn set_level_source(&mut self, index: usize, weight: f64, detector: DetectorMode) {
        if let Some(source) = self.sources.get_mut(index) {
            source.level_weight = weight;
            source.level_detector = detector;
        }
    }

    /// Configure source `index` on the audio waveform-mix path (ignored when out of range).
    pub fn set_audio_gain(&mut self, index: usize, gain: f64) {
        if let Some(source) = self.sources.get_mut(index) {
            source.audio_gain = gain;
        }
    }

    pub fn set_audio_detector(&mut self, detector: DetectorMode) {
        self.audio_detector = detector;
    }

    pub fn set_level_offset_db(&mut self, offset_db: f64) {
        self.level_offset_db = offset_db;
    }

    pub fn has_level_path(&self) -> bool {
        self.sources.iter().any(|s| s.level_weight != 0.0)
    }

    pub fn has_audio_path(&self) -> bool {
        self.sources.iter().any(|s| s.audio_gain != 0.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicsParams {
    pub mode: DynamicsMode,
    pub weighting: Weighting,
    pub threshold_db: f64,
    /// Ratio ≥ 1.
    pub ratio: f64,
    pub knee_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub shape: BallisticsShape,
    /// Maximum magnitude of the reduction in dB.
    pub max_range_db: f64,
}

impl Default for DynamicsParams {
    fn default() -> Self {
        Self {
            mode: DynamicsMode::DownwardCompression,
            weighting: Weighting::None,
            threshold_db: -24.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            shape: BallisticsShape::Exponential,
            max_range_db: 12.0,
        }
    }
}

/// One configured dynamics mode instance.
///
/// Sources of the sidechain matrix that neither weight the level path nor contribute to the audio
/// mix (e.g. the fullband input with the default "Band" sidechain preset) are skipped entirely:
/// their weighting filter, detector and dB conversion never run.
#[derive(Clone, Debug)]
pub struct DynamicsUnit {
    params: DynamicsParams,
    sample_rate: f64,
    level_weights: Vec<f64>,
    audio_gains: Vec<f64>,
    /// Indices of matrix sources with a non-zero level weight or audio gain, in source order.
    /// Fixed at construction with the matrix.
    active_sources: Vec<usize>,
    level_offset_db: f64,
    level_filters: Vec<WeightingFilter>,
    level_detectors: Vec<Detector>,
    audio_detector: Detector,
    ballistics: Ballistics,
    has_level: bool,
    has_audio: bool,
}

impl DynamicsUnit {
    pub fn new(params: DynamicsParams, matrix: &SidechainMatrix, sample_rate: f64) -> Self {
        let fs = sample_rate.max(1.0);
        let sources = matrix.sources();
        let n = sources.len();
        let level_weights: Vec<f64> = sources.iter().map(|s| s.level_weight).collect();
        let audio_gains: Vec<f64> = sources.iter().map(|s| s.audio_gain).collect();
        let has_level = level_weights.iter().any(|&w| w != 0.0);
        let has_audio = audio_gains.iter().any(|&g| g != 0.0);
        let active_sources: Vec<usize> = sources
            .iter()
            .enumerate()
            .filter(|(_, s)| s.level_weight != 0.0 || s.audio_gain != 0.0)
            .map(|(i, _)| i)
            .collect();
        let level_detectors: Vec<Detector> = sources.iter().map(|s| Detector::new(s.level_detector, fs)).collect();
        Self {
            params,
            sample_rate: fs,
            level_weights,
            audio_gains,
            active_sources,
            level_offset_db: matrix.level_offset_db(),
            level_filters: (0..n).map(|_| WeightingFilter::new(params.weighting, fs)).collect(),
            level_detectors,
            audio_detector: Detector::new(matrix.audio_detector(), fs),
            ballistics: Ballistics::new(params.attack_ms, params.release_ms, params.shape, fs),
            has_level,
            has_audio,
        }
    }

    pub fn num_sources(&self) -> usize {
        self.level_weights.len()
    }

    pub fn params(&self) -> &DynamicsParams {
        &self.params
    }

    pub fn reset(&mut self) {
        for f in &mut self.level_filters {
            f.reset();
        }
        for d in &mut self.level_detectors {
            d.reset();
        }
        self.audio_detector.reset();
        self.ballistics.reset();
    }

    /// Update the parameters. Changing the weighting rebuilds the filter bank; everything else is
    /// applied in place. (The matrix, including per-source detector modes, is fixed at
    /// construction: build a new unit when the sidechain topology changes.)
    pub fn set_params(&mut self, params: DynamicsParams) {
        let structure_changed = self.params.weighting != params.weighting;
        self.params = params;
        if structure_changed {
            let fs = self.sample_rate;
            for f in &mut self.level_filters {
                *f = WeightingFilter::new(params.weighting, fs);
            }
        }
        self.ballistics.set(params.attack_ms, params.release_ms, params.shape);
    }

    /// Current smoothed reduction `R` in dB (positive = cut, negative = boost). Used for the
    /// live dynamics readout in the editor.
    pub fn reduction_db(&self) -> f64 {
        self.ballistics.value()
    }

    /// Gain computer in use (for tests / UI readouts).
    pub fn gain_computer(&self) -> GainComputer {
        GainComputer {
            mode: self.params.mode,
            threshold_db: self.params.threshold_db,
            ratio: self.params.ratio,
            knee_db: self.params.knee_db,
        }
    }

    /// Feed one sample per sidechain source and get the signed reduction `R` in dB
    /// (positive = reduce, negative = boost), clamped to ±`max_range_db`. Only sources with a
    /// non-zero level weight or audio gain are evaluated (see [`Self::active_sources`]).
    #[inline]
    pub fn process(&mut self, sources: &[f64]) -> f64 {
        let n = self.level_weights.len();
        debug_assert!(sources.len() >= n);
        let mut sc_db = 0.0;
        let mut audio_sum = 0.0;
        let mut max_level = LEVEL_FLOOR_DB;
        for &i in &self.active_sources {
            let x = sources.get(i).copied().unwrap_or(0.0);
            let w = self.level_filters[i].process(x);
            if self.has_audio {
                audio_sum += self.audio_gains[i] * w;
            }
            let weight = self.level_weights[i];
            if weight != 0.0 {
                let level = self.level_detectors[i].process(w);
                max_level = max_level.max(level);
                sc_db += weight * level;
            }
        }
        if self.has_level {
            // Difference-based sidechains (e.g. full − band) would read 0 dB in silence because
            // both sources sit at the floor; gate the level path to silence instead.
            if max_level <= SIDECHAIN_SILENCE_DB {
                sc_db = LEVEL_FLOOR_DB;
            } else {
                sc_db += self.level_offset_db;
            }
        }
        if self.has_audio {
            sc_db += self.audio_detector.process(audio_sum);
        }
        let target = self.gain_computer().compute(sc_db);
        let range = self.params.max_range_db.abs();
        let target = target.clamp(-range, range);
        self.ballistics.process(target)
    }
}

// ---------------------------------------------------------------------------------------------
// Mapping reductions to band controls
// ---------------------------------------------------------------------------------------------

/// Signed reduction after applying the max range: `R ∈ [−range, +range]`.
#[inline]
pub fn clamp_reduction(r_db: f64, max_range_db: f64) -> f64 {
    let range = max_range_db.abs();
    r_db.clamp(-range, range)
}

/// Effective control value for gain-like bands (bell, shelves, tilt): `value = static − R`,
/// clamped to ±`limit`.
#[inline]
pub fn effective_value_db(static_db: f64, r_db: f64, limit_db: f64) -> f64 {
    (static_db - r_db).clamp(-limit_db.abs(), limit_db.abs())
}

/// Depth factor for cut-only bands (LP/HP, later notch): `d = 1 − 10^(−R/20)` with `R` clamped
/// to `[0, max_range]`. Never negative, so the response never rises above flat.
#[inline]
pub fn depth_from_reduction(r_db: f64, max_range_db: f64) -> f64 {
    let r = r_db.clamp(0.0, max_range_db.abs());
    1.0 - 10f64.powf(-r / 20.0)
}

/// Effective tilt gain (dB, the maximum tilt amount) after dynamics: `value = static − R`,
/// clamped to ±[`TILT_MAX_GAIN_DB`].
#[inline]
pub fn effective_tilt_db_oct(static_db_oct: f64, r_db: f64) -> f64 {
    effective_value_db(static_db_oct, r_db, TILT_MAX_GAIN_DB)
}
