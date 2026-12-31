//! Per-band dynamics primitives: gain computer, ballistics, detectors, detector weightings and
//! the sidechain matrix.
//!
//! One [`DynamicsUnit`] is one "mode instance" (e.g. downward compression). A band's dynamics
//! section is a list of such units; their signed reductions `R` (dB) are summed before being
//! mapped to the band's control value:
//!
//! * gain-like bands (bell, shelves, tilt): `value_eff = value_static − R`
//!
//! Only gain-like bands have dynamics (LP/HP are static; the former LP/HP depth dynamics were
//! removed).
//!
//! Sign convention: `R > 0` reduces level (cut), `R < 0` boosts. Upward modes produce negative
//! reductions.
//!
//! Sidechain detection is dB-level only. Contributors are split into an additive and a relative
//! section, each normalized independently to sum 1:
//! `SC_dB = L_add − amount·L_sub + amount·offset` (when relative contributors are present),
//! with the final sidechain level clamped to `[LEVEL_FLOOR_DB, SC_MAX_DB]`.

use core::f64::consts::PI;

use crate::complex::C;
use crate::design::{bilinear_stage, AnalogStage, Stage, StageState};
use crate::params::{BandKind, BandParams, SLOPE_STEP_DB_OCT, TILT_MAX_GAIN_DB};
use crate::process::BandProcessor;
use crate::proto::design_band;

/// Levels are floored at this value so the gain computer never sees −∞.
pub const LEVEL_FLOOR_DB: f64 = -160.0;

/// Upper bound of the effective sidechain level after Amount and Offset. Beyond this point no
/// valid threshold/ratio/knee/max-range combination can distinguish a larger value; the clamp
/// only contains floor artefacts such as a silent relative source.
pub const SC_MAX_DB: f64 = 64.0;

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

    /// True for modes that boost (produce negative reductions).
    pub fn is_upward(self) -> bool {
        matches!(
            self,
            DynamicsMode::UpwardCompression | DynamicsMode::UpwardExpansion
        )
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
    pub const ALL: [BallisticsShape; 3] = [
        BallisticsShape::Exponential,
        BallisticsShape::Opto,
        BallisticsShape::Vca,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BallisticsShape::Exponential => "Exponential",
            BallisticsShape::Opto => "Opto",
            BallisticsShape::Vca => "VCA/FET",
        }
    }
}

const LN9: f64 = 2.197_224_577_361_893;

/// Neutral damping ratio of the VCA/FET second-order tracker.
const VCA_ZETA: f64 = 0.55;

/// Precomputed smoothing coefficients for one time constant (attack or release). `t` is the
/// 10 %–90 % step time in seconds; coefficients depend on the sample rate, so they are computed
/// when parameters change and never per sample.
#[derive(Clone, Copy, Debug)]
struct BallisticsCoeffs {
    /// Exponential single pole: `1 − exp(−LN9/(t·fs))`.
    exp: f64,
    /// Opto cascade: first stage coefficient.
    opto_a: f64,
    /// Opto cascade: second stage coefficient.
    opto_b: f64,
    /// VCA/FET tracker natural frequency `1.9 / t` (rad/s).
    w: f64,
    /// VCA/FET exact step transition matrix for `[error, velocity]` over one sample. The
    /// continuous second-order system is integrated exactly so the tracker stays stable at every
    /// sample rate and time constant (explicit integration became unstable once `w·dt` grew).
    vca: [[f64; 2]; 2],
}

impl BallisticsCoeffs {
    fn new(t: f64, fs: f64, shape: BallisticsShape, skew: f64) -> Self {
        let c = |frac: f64| 1.0 - (-LN9 / (frac * t * fs)).exp();
        let skew = skew.clamp(-1.0, 1.0);
        // Opto: skew spreads the two cascaded poles. Negative values make both stages similar
        // (rounder onset), positive values front-load the onset and lengthen the tail.
        let spread = if skew <= 0.0 {
            0.2 * (1.0 + skew)
        } else {
            0.2 + 0.4 * skew
        };
        let opto_a = c(0.5 * (1.0 - spread));
        let opto_b = c(0.5 * (1.0 + spread));
        // VCA/FET: skew maps damping from springier (under-damped) to smoother (closer to
        // critically damped), with the neutral value keeping VCA_ZETA.
        let zeta = if shape == BallisticsShape::Vca {
            (VCA_ZETA + 0.15 * skew).clamp(0.1, 0.95)
        } else {
            VCA_ZETA
        };
        // VCA/FET tracker natural frequency `1.9 / t`; damping ratio varies with skew.
        let w = 1.9 / t;
        let dt = 1.0 / fs;
        let wd = w * (1.0 - zeta * zeta).sqrt();
        let decay = (-zeta * w * dt).exp();
        let cos = (wd * dt).cos();
        let sin = (wd * dt).sin();
        // e(t) = exp(-ζωt) (e0 cos(ωd t) + (v0 + ζω e0) sin(ωd t) / ωd)
        // v(t) = exp(-ζωt) (v0 cos(ωd t) - (ω² e0 + ζω v0) sin(ωd t) / ωd)
        let a = decay * cos;
        let b = decay * sin / wd;
        let zw = zeta * w;
        let vca = [[a + b * zw, b], [-b * w * w, a - b * zw]];
        Self {
            exp: c(1.0),
            opto_a,
            opto_b,
            w,
            vca,
        }
    }
}

/// Gain-reduction smoothing. Attack applies while the target reduction is rising (more cut, or
/// less boost); release applies while it falls (recovering from a cut, or boosting more).
///
/// Times are 10 %-90 % step-response times in milliseconds. `Exponential` uses one pole;
/// `Opto` cascades two poles whose split is controlled by `skew`; `Vca` is a second-order
/// tracker whose damping is controlled by `skew` (neutral 0 keeps the base tuning). For
/// `Exponential` the skew value is ignored.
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
    pub fn new(
        attack_ms: f64,
        release_ms: f64,
        shape: BallisticsShape,
        skew: f64,
        sample_rate: f64,
    ) -> Self {
        let fs = sample_rate.max(1.0);
        let mut b = Self {
            sample_rate: fs,
            shape,
            attack: BallisticsCoeffs::new(attack_ms.max(0.01) * 1e-3, fs, shape, skew),
            release: BallisticsCoeffs::new(release_ms.max(0.01) * 1e-3, fs, shape, skew),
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

    /// Update the times, shape and curve skew; precomputes the smoothing coefficients for the
    /// next samples.
    pub fn set(&mut self, attack_ms: f64, release_ms: f64, shape: BallisticsShape, skew: f64) {
        let fs = self.sample_rate;
        self.attack = BallisticsCoeffs::new(attack_ms.max(0.01) * 1e-3, fs, shape, skew);
        self.release = BallisticsCoeffs::new(release_ms.max(0.01) * 1e-3, fs, shape, skew);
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
        let c = if attacking {
            &self.attack
        } else {
            &self.release
        };
        if self.shape == BallisticsShape::Vca && prev_dir != 0 && (prev_dir > 0) != attacking {
            // Switching between the fast attack and slow release oscillators changes the natural
            // frequency (and thus the scale of the velocity coordinate). Rescale the velocity so
            // it stays consistent with the new oscillator; otherwise fast-attack velocity carries
            // into a slow release and can pump the under-damped tracker (e.g. a peak detector on a
            // high-frequency signal, escalating to a clamped ±36 dB adjustment).
            let prev_w = if prev_dir > 0 {
                self.attack.w
            } else {
                self.release.w
            };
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

/// Coefficients (ascending) of a degree-4 polynomial approximation to
/// `10·log10(1 + u)` for `u ∈ [0, 1]`, max error ~3.5e-4 dB.
const LOG10_MANTISSA_POLY: [f64; 5] = [
    0.000_344_920_049_770_27,
    4.325_424_437_797_681,
    -2.019_558_099_548_548_5,
    0.940_024_794_058_266_1,
    -0.236_129_964_191_097_83,
];

/// `10·log10(2)` (dB per binary exponent).
const DB_PER_OCTAVE: f64 = 3.010_299_956_639_812;

/// Convert a nonnegative power `x²` to dB (`10·log10(power)`), floored at [`LEVEL_FLOOR_DB`].
///
/// Extracts the binary exponent and evaluates a small polynomial for the mantissa instead of
/// calling `f64::log10`; max error is ~3.5e-4 dB.
#[inline]
fn power_to_db(power: f64) -> f64 {
    const FLOOR_POWER: f64 = 1e-16;
    if power.is_nan() || power <= FLOOR_POWER {
        return LEVEL_FLOOR_DB;
    }
    if power.is_infinite() {
        return f64::INFINITY;
    }
    let bits = power.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    let u = mantissa - 1.0;
    let c = &LOG10_MANTISSA_POLY;
    let mantissa_db = (((c[4] * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0];
    exponent as f64 * DB_PER_OCTAVE + mantissa_db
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
        let power = match self.mode {
            // Peak amplitude squared; 10·log10(x²) = 20·log10(|x|).
            DetectorMode::Peak => x * x,
            // The RMS state is already mean-square power: convert directly to dB without sqrt.
            DetectorMode::Rms { .. } => {
                let c = self.coeff;
                self.state = c * self.state + (1.0 - c) * x * x;
                self.state.max(0.0)
            }
        };
        power_to_db(power)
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
        let gain = if stages.is_empty() {
            1.0
        } else {
            10f64.powf(-cascade_response_db(&stages, 1000.0, fs) / 20.0)
        };
        let state = vec![StageState::default(); stages.len()];
        Self {
            stages,
            gain,
            state,
        }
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

/// Role of a contributor in the band's dB-level sidechain matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidechainRole {
    /// Additive section: contributes its detected level to `L_add`.
    Additive,
    /// Relative section: contributes its detected level to `L_sub`.
    Relative,
}

/// Maximum number of bands in one contributor's sidechain EQ chain.
pub const SC_EQ_MAX_BANDS: usize = 8;

/// One minimum-phase band of a contributor's sidechain EQ chain. Uses the same filter types,
/// frequency/Q/gain/order ranges as a main EQ band, stored compactly for snapshots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidechainEqBand {
    pub kind: BandKind,
    /// Pole order 1..=16 (tilt 1..=8); slope is `order × 6` dB/oct.
    pub order: u8,
    pub freq: f32,
    pub gain_db: f32,
    pub q: f32,
}

impl SidechainEqBand {
    pub fn new(kind: BandKind, freq: f32) -> Self {
        Self {
            kind,
            order: (kind.default_slope_db_oct() / SLOPE_STEP_DB_OCT) as u8,
            freq,
            gain_db: 0.0,
            q: crate::params::NEUTRAL_Q as f32,
        }
    }

    pub fn to_band_params(self) -> BandParams {
        BandParams {
            kind: self.kind,
            freq: self.freq as f64,
            gain_db: self.gain_db as f64,
            q: self.q as f64,
            slope_db_oct: self.order as f64 * SLOPE_STEP_DB_OCT,
        }
        .clamped()
    }

    pub fn clamped(self) -> Self {
        let p = self.to_band_params();
        Self {
            kind: p.kind,
            order: p.order() as u8,
            freq: p.freq as f32,
            gain_db: p.gain_db as f32,
            q: p.q as f32,
        }
    }
}

impl Default for SidechainEqBand {
    fn default() -> Self {
        Self::new(BandKind::Bell, 1000.0)
    }
}

/// A contributor's sidechain EQ filter chain. Empty or bypassed chains pass the source through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidechainEqChain {
    pub enabled: bool,
    /// Number of active bands at the start of `bands`; always `<= SC_EQ_MAX_BANDS`.
    pub len: u8,
    pub bands: [SidechainEqBand; SC_EQ_MAX_BANDS],
}

impl Default for SidechainEqChain {
    fn default() -> Self {
        Self {
            enabled: true,
            len: 0,
            bands: [SidechainEqBand::default(); SC_EQ_MAX_BANDS],
        }
    }
}

impl SidechainEqChain {
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bands(&self) -> &[SidechainEqBand] {
        &self.bands[..(self.len as usize).min(SC_EQ_MAX_BANDS)]
    }

    pub fn bands_mut(&mut self) -> &mut [SidechainEqBand] {
        let len = (self.len as usize).min(SC_EQ_MAX_BANDS);
        &mut self.bands[..len]
    }
}

/// One sidechain contributor: a source input plus its own chain EQ, detector and weighting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidechainContributor {
    /// Index into the per-sample source array.
    pub source: usize,
    pub role: SidechainRole,
    /// Nonnegative raw weight; normalized per section inside `DynamicsUnit`.
    pub weight: f64,
    pub detector: DetectorMode,
    pub weighting: Weighting,
    /// Optional minimum-phase filter chain applied to the source before the weighting filter.
    pub eq: SidechainEqChain,
}

impl SidechainContributor {
    pub fn new(
        source: usize,
        role: SidechainRole,
        weight: f64,
        detector: DetectorMode,
        weighting: Weighting,
    ) -> Self {
        Self {
            source,
            role,
            weight,
            detector,
            weighting,
            eq: SidechainEqChain::default(),
        }
    }

    pub fn with_eq(mut self, eq: SidechainEqChain) -> Self {
        self.eq = eq;
        self
    }
}

/// Sidechain configuration: additive / relative contributors, relative Amount (0..=1) and
/// Offset (dB, applied only while relative contributors are present).
#[derive(Clone, Debug, PartialEq)]
pub struct SidechainMatrix {
    contributors: Vec<SidechainContributor>,
    amount: f64,
    offset_db: f64,
}

impl SidechainMatrix {
    pub fn empty() -> Self {
        Self {
            contributors: Vec::new(),
            amount: 1.0,
            offset_db: 0.0,
        }
    }

    pub fn new(contributors: Vec<SidechainContributor>, amount: f64, offset_db: f64) -> Self {
        Self {
            contributors,
            amount,
            offset_db,
        }
    }

    /// Convenience constructor for a single additive source 0.
    pub fn single(source: usize, detector: DetectorMode, weighting: Weighting) -> Self {
        Self::new(
            vec![SidechainContributor::new(
                source,
                SidechainRole::Additive,
                1.0,
                detector,
                weighting,
            )],
            1.0,
            0.0,
        )
    }

    pub fn contributors(&self) -> &[SidechainContributor] {
        &self.contributors
    }

    pub fn amount(&self) -> f64 {
        self.amount
    }

    pub fn offset_db(&self) -> f64 {
        self.offset_db
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicsParams {
    pub mode: DynamicsMode,
    pub threshold_db: f64,
    /// Ratio ≥ 1.
    pub ratio: f64,
    pub knee_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub shape: BallisticsShape,
    /// Ballistics curve skew in -1..=1 (shape-dependent; ignored for `Exponential`).
    pub skew: f64,
    /// Maximum magnitude of the reduction in dB.
    pub max_range_db: f64,
}

impl Default for DynamicsParams {
    fn default() -> Self {
        Self {
            mode: DynamicsMode::DownwardCompression,
            threshold_db: -24.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            shape: BallisticsShape::Exponential,
            skew: 0.0,
            max_range_db: 12.0,
        }
    }
}

fn build_chain_filters(chain: &SidechainEqChain, fs: f64) -> Vec<BandProcessor> {
    if !chain.enabled {
        return Vec::new();
    }
    chain
        .bands()
        .iter()
        .map(|band| BandProcessor::new(design_band(&band.to_band_params(), fs)))
        .collect()
}

#[derive(Clone, Debug)]
struct ChannelContributor {
    /// One processor per sidechain EQ band for this channel.
    eq_filters: Vec<BandProcessor>,
    filter: WeightingFilter,
    detector: Detector,
}

impl ChannelContributor {
    fn new(detector: DetectorMode, weighting: Weighting, eq: &SidechainEqChain, fs: f64) -> Self {
        Self {
            eq_filters: build_chain_filters(eq, fs),
            filter: WeightingFilter::new(weighting, fs),
            detector: Detector::new(detector, fs),
        }
    }

    fn reset(&mut self) {
        for f in &mut self.eq_filters {
            f.reset();
        }
        self.filter.reset();
        self.detector.reset();
    }

    #[inline]
    fn detect(&mut self, x: f64) -> f64 {
        let mut x = x;
        for filter in &mut self.eq_filters {
            x = filter.process(0, x);
        }
        let w = self.filter.process(x);
        self.detector.process(w)
    }
}

#[derive(Clone, Debug)]
struct ContributorState {
    source: usize,
    role: SidechainRole,
    raw_weight: f64,
    weighting: Weighting,
    detector_mode: DetectorMode,
    eq: SidechainEqChain,
    channels: [ChannelContributor; 2],
    add_weight: f64,
    rel_weight: f64,
}

impl ContributorState {
    fn new(cfg: SidechainContributor, fs: f64) -> Self {
        Self {
            source: cfg.source,
            role: cfg.role,
            raw_weight: cfg.weight,
            weighting: cfg.weighting,
            detector_mode: cfg.detector,
            eq: cfg.eq,
            channels: [
                ChannelContributor::new(cfg.detector, cfg.weighting, &cfg.eq, fs),
                ChannelContributor::new(cfg.detector, cfg.weighting, &cfg.eq, fs),
            ],
            add_weight: 0.0,
            rel_weight: 0.0,
        }
    }

    /// Detected level in dB, linked as the maximum over the active working channels.
    #[inline]
    fn detect_linked(&mut self, levels: [f64; 2], active: [bool; 2]) -> f64 {
        let mut out = LEVEL_FLOOR_DB;
        for ch in 0..2 {
            if active[ch] {
                out = out.max(self.channels[ch].detect(levels[ch]));
            }
        }
        out
    }
}

/// One configured dynamics mode instance with per-contributor dB-level sidechain detection.
#[derive(Clone, Debug)]
pub struct DynamicsUnit {
    params: DynamicsParams,
    sample_rate: f64,
    contributors: Vec<ContributorState>,
    amount: f64,
    offset_db: f64,
    has_add: bool,
    has_rel: bool,
    ballistics: Ballistics,
    detector_db: f64,
}

impl DynamicsUnit {
    pub fn new(params: DynamicsParams, matrix: &SidechainMatrix, sample_rate: f64) -> Self {
        let fs = sample_rate.max(1.0);
        let mut unit = Self {
            params,
            sample_rate: fs,
            contributors: Vec::new(),
            amount: 1.0,
            offset_db: 0.0,
            has_add: false,
            has_rel: false,
            detector_db: LEVEL_FLOOR_DB,
            ballistics: Ballistics::new(
                params.attack_ms,
                params.release_ms,
                params.shape,
                params.skew,
                fs,
            ),
        };
        unit.set_sidechain(matrix);
        unit
    }

    pub fn params(&self) -> &DynamicsParams {
        &self.params
    }

    pub fn reset(&mut self) {
        for c in &mut self.contributors {
            for channel in &mut c.channels {
                channel.reset();
            }
        }
        self.ballistics.reset();
        self.detector_db = LEVEL_FLOOR_DB;
    }

    /// Update continuous dynamics parameters in place (also precomputes ballistics coeffs).
    pub fn set_params(&mut self, params: DynamicsParams) {
        self.params = params;
        self.ballistics.set(
            params.attack_ms,
            params.release_ms,
            params.shape,
            params.skew,
        );
    }

    /// Update the sidechain matrix. Same-topology changes (weights, Amount, Offset, per-contributor
    /// detector/weighting settings) update in place; topology changes rebuild contributor state.
    pub fn set_sidechain(&mut self, matrix: &SidechainMatrix) {
        let desired: Vec<SidechainContributor> = matrix
            .contributors()
            .iter()
            .copied()
            .filter(|c| c.weight.is_finite() && c.weight > 0.0)
            .collect();
        let same_topology = self.contributors.len() == desired.len()
            && self
                .contributors
                .iter()
                .zip(desired.iter())
                .all(|(state, cfg)| state.source == cfg.source && state.role == cfg.role);
        if !same_topology {
            self.contributors = desired
                .iter()
                .copied()
                .map(|cfg| ContributorState::new(cfg, self.sample_rate))
                .collect();
        } else {
            for (state, cfg) in self.contributors.iter_mut().zip(desired.iter()) {
                state.raw_weight = cfg.weight;
                if state.detector_mode != cfg.detector {
                    for channel in &mut state.channels {
                        channel.detector.set_mode(cfg.detector);
                    }
                    state.detector_mode = cfg.detector;
                }
                if state.weighting != cfg.weighting {
                    for channel in &mut state.channels {
                        channel.filter = WeightingFilter::new(cfg.weighting, self.sample_rate);
                    }
                    state.weighting = cfg.weighting;
                }
                if state.eq != cfg.eq {
                    for channel in &mut state.channels {
                        channel.eq_filters = build_chain_filters(&cfg.eq, self.sample_rate);
                    }
                    state.eq = cfg.eq;
                }
            }
        }
        self.amount = matrix.amount().clamp(0.0, 1.0);
        self.offset_db = matrix.offset_db();
        self.normalize_weights();
    }

    fn normalize_weights(&mut self) {
        let raw = |c: &ContributorState| {
            if c.raw_weight.is_finite() && c.raw_weight > 0.0 {
                c.raw_weight
            } else {
                0.0
            }
        };
        let add_sum: f64 = self
            .contributors
            .iter()
            .filter(|c| c.role == SidechainRole::Additive)
            .map(raw)
            .sum();
        let rel_sum: f64 = self
            .contributors
            .iter()
            .filter(|c| c.role == SidechainRole::Relative)
            .map(raw)
            .sum();
        self.has_add = add_sum > 0.0;
        self.has_rel = rel_sum > 0.0;
        for c in &mut self.contributors {
            let w = raw(c);
            let (add_weight, rel_weight) = match c.role {
                SidechainRole::Additive => (if add_sum > 0.0 { w / add_sum } else { 0.0 }, 0.0),
                SidechainRole::Relative => (0.0, if rel_sum > 0.0 { w / rel_sum } else { 0.0 }),
            };
            c.add_weight = add_weight;
            c.rel_weight = rel_weight;
        }
    }

    /// Current smoothed reduction `R` in dB (positive = cut, negative = boost). Used for the
    /// live dynamics readout in the editor.
    pub fn reduction_db(&self) -> f64 {
        self.ballistics.value()
    }

    /// Effective detector level in dB from the last processed frame: the sidechain level after
    /// the matrix and relative offset that the gain computer compares against the threshold.
    pub fn detector_db(&self) -> f64 {
        self.detector_db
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

    /// Feed one stereo frame per sidechain source and get the signed reduction `R` in dB
    /// (positive = reduce, negative = boost), clamped to ±`max_range_db`. Each contributor is
    /// detected per active working channel and linked with `max`, then one shared gain computer
    /// and ballistics produce the reduction applied to both channels.
    #[inline]
    pub fn process_frame(&mut self, sources: [&[f64]; 2], active: [bool; 2]) -> f64 {
        let mut add_db = 0.0;
        let mut rel_db = 0.0;
        for c in &mut self.contributors {
            if c.add_weight == 0.0 && c.rel_weight == 0.0 {
                continue;
            }
            let levels = [
                sources[0].get(c.source).copied().unwrap_or(0.0),
                sources[1].get(c.source).copied().unwrap_or(0.0),
            ];
            let level = c.detect_linked(levels, active);
            add_db += c.add_weight * level;
            rel_db += c.rel_weight * level;
        }
        let sc_db = if !self.has_add {
            LEVEL_FLOOR_DB
        } else if self.has_rel {
            add_db + self.amount * (self.offset_db - rel_db)
        } else {
            add_db
        };
        let sc_db = sc_db.clamp(LEVEL_FLOOR_DB, SC_MAX_DB);
        self.detector_db = sc_db;
        let target = self.gain_computer().compute(sc_db);
        let target = clamp_reduction(target, self.params.max_range_db);
        self.ballistics.process(target)
    }

    /// Single-channel convenience wrapper (working channel 0 only).
    #[inline]
    pub fn process(&mut self, sources: &[f64]) -> f64 {
        self.process_frame([sources, &[]], [true, false])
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

/// Effective tilt gain (dB, the maximum tilt amount) after dynamics: `value = static − R`,
/// clamped to ±[`TILT_MAX_GAIN_DB`].
#[inline]
pub fn effective_tilt_db_oct(static_db_oct: f64, r_db: f64) -> f64 {
    effective_value_db(static_db_oct, r_db, TILT_MAX_GAIN_DB)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_to_db_matches_log10_within_accuracy_target() {
        let mut worst = 0.0f64;
        for i in -1590..=640 {
            let db = i as f64 / 10.0;
            let power = 10f64.powf(db / 10.0);
            let expected = 10.0 * power.log10();
            let got = power_to_db(power);
            worst = worst.max((got - expected).abs());
        }
        assert!(
            worst < 0.001,
            "power_to_db max error {worst} dB exceeds target"
        );
        assert_eq!(power_to_db(0.0), LEVEL_FLOOR_DB);
        assert_eq!(power_to_db(-1.0), LEVEL_FLOOR_DB);
        assert_eq!(power_to_db(f64::NAN), LEVEL_FLOOR_DB);
        assert_eq!(power_to_db(f64::INFINITY), f64::INFINITY);
    }
}
