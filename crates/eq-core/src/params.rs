//! Band parameters and their ranges.

use core::f64::consts::FRAC_1_SQRT_2;

/// Lower limit of the graph and of every filter (Hz).
pub const F_MIN: f64 = 20.0;
/// Upper limit of the graph and of every filter (Hz).
pub const F_MAX: f64 = 20_000.0;

/// Slopes are the fixed 6 dB/oct steps of the Butterworth ladder: 6, 12, …, 96 dB/oct.
pub const SLOPE_STEP_DB_OCT: f64 = 6.0;
pub const ORDER_MIN: usize = 1;
/// 16th order = 96 dB/oct.
pub const ORDER_MAX: usize = 16;
pub const SLOPE_MIN_DB_OCT: f64 = 6.0;
pub const SLOPE_MAX_DB_OCT: f64 = 96.0;
/// Tilt is built from two shelves (low −gain, high +gain); each shelf order is capped at 8
/// (48 dB/oct) so both cascades together stay inside the 16-section budget.
pub const TILT_ORDER_MAX: usize = 8;
pub const TILT_SLOPE_MAX_DB_OCT: f64 = 48.0;

pub const Q_MIN: f64 = 0.1;
pub const Q_MAX: f64 = 30.0;
pub const GAIN_MAX_DB: f64 = 36.0;
/// Maximum tilt gain in dB: the tilt asymptotes are ±this value around the pivot. Also the
/// clamp for `BandParams::gain_db` when the band kind is tilt.
pub const TILT_MAX_GAIN_DB: f64 = 12.0;

/// Q = 1/√2 is the resonance-neutral value for LP/HP and shelves: the composite response is
/// −3 dB at the cutoff for every order, and the filter is a classical Butterworth filter.
pub const NEUTRAL_Q: f64 = FRAC_1_SQRT_2;

/// Filter phase mode of a band. Linear-phase bands are processed by the shared/individual
/// zero-phase FIR engine; minimum-phase bands use the IIR ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhaseMode {
    Minimum,
    Linear,
}

impl PhaseMode {
    pub fn label(self) -> &'static str {
        match self {
            PhaseMode::Minimum => "Minimum phase",
            PhaseMode::Linear => "Linear phase",
        }
    }
}

/// Latency/accuracy presets for linear-phase FIR kernels. `half_length` is the number of samples
/// on either side of the symmetric kernel centre; the kernel has `2·half_length + 1` taps. The
/// convolution engine adds its partition hop on top (see `eq_core::linear::HOP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelPreset {
    Short,
    Balanced,
    Long,
    Higher,
    Highest,
}

impl KernelPreset {
    pub const ALL: [KernelPreset; 5] = [
        KernelPreset::Short,
        KernelPreset::Balanced,
        KernelPreset::Long,
        KernelPreset::Higher,
        KernelPreset::Highest,
    ];

    pub fn label(self) -> &'static str {
        match self {
            KernelPreset::Short => "Fast",
            KernelPreset::Balanced => "Balanced",
            KernelPreset::Long => "High",
            KernelPreset::Higher => "Higher",
            KernelPreset::Highest => "Highest",
        }
    }

    pub fn half_length(self) -> usize {
        match self {
            KernelPreset::Short => 512,
            KernelPreset::Balanced => 1024,
            KernelPreset::Long => 2048,
            KernelPreset::Higher => 4096,
            KernelPreset::Highest => 8192,
        }
    }

    pub fn tap_length(self) -> usize {
        2 * self.half_length() + 1
    }

    /// Kernel half-length in samples at `sample_rate`. The presets are defined at 48 kHz and
    /// scaled linearly with the sample rate, so the time span (and therefore the frequency
    /// resolution and pre-ring duration) stays roughly constant across 44.1–192 kHz instead of
    /// getting coarser at high sample rates.
    pub fn half_length_for(self, sample_rate: f64) -> usize {
        let scaled = self.half_length() as f64 * sample_rate.max(8_000.0) / 48_000.0;
        (scaled.round() as usize).max(64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BandKind {
    LowPass,
    HighPass,
    LowShelf,
    HighShelf,
    /// Peaking / bell (every order: 6, 12, …, 96 dB/oct).
    Bell,
    /// Passes through 0 dB at a pivot frequency and tilts towards ±gain dB at the extremes.
    Tilt,
}

impl BandKind {
    pub const ALL: [BandKind; 6] = [
        BandKind::LowPass,
        BandKind::HighPass,
        BandKind::LowShelf,
        BandKind::HighShelf,
        BandKind::Bell,
        BandKind::Tilt,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BandKind::LowPass => "Low-pass",
            BandKind::HighPass => "High-pass",
            BandKind::LowShelf => "Low shelf",
            BandKind::HighShelf => "High shelf",
            BandKind::Bell => "Bell",
            BandKind::Tilt => "Tilt",
        }
    }

    /// Selectable slopes for this band type. LP/HP, shelves and bell use the full 6–96 dB/oct
    /// ladder; tilt (a low-shelf + high-shelf pair) stops at 48 dB/oct.
    pub fn slope_options(self) -> Vec<f64> {
        let max = if matches!(self, BandKind::Tilt) {
            TILT_ORDER_MAX
        } else {
            ORDER_MAX
        };
        (ORDER_MIN..=max).map(order_to_slope).collect()
    }

    /// Default slope of a freshly created band (also used by the graph's hover ghost).
    pub fn default_slope_db_oct(self) -> f64 {
        match self {
            BandKind::LowShelf | BandKind::HighShelf => 12.0,
            BandKind::LowPass | BandKind::HighPass | BandKind::Bell | BandKind::Tilt => 6.0,
        }
    }

    /// Whether `gain_db` is a meaningful control for this band type.
    pub fn uses_gain(self) -> bool {
        matches!(
            self,
            BandKind::LowShelf | BandKind::HighShelf | BandKind::Bell
        )
    }

    /// Whether `gain_db` holds a maximum tilt gain in dB instead of a band gain (dB).
    pub fn uses_tilt(self) -> bool {
        matches!(self, BandKind::Tilt)
    }

    /// Whether dynamics can modulate this band's gain. Only gain-like bands (bell, shelves,
    /// tilt) qualify; LP/HP are static (the former LP/HP depth dynamics were removed).
    pub fn supports_dynamics(self) -> bool {
        !matches!(self, BandKind::LowPass | BandKind::HighPass)
    }

    /// Q is meaningful for every band type (tilt's width/transition resonance; ignored on
    /// single-section order-1 filters, where the UI hides it).
    pub fn uses_q(self) -> bool {
        true
    }

    /// Every band type exposes the slope ladder (tilt up to 48 dB/oct).
    pub fn uses_slope(self) -> bool {
        true
    }

    /// Maximum pole order supported by this kind's slope ladder.
    pub fn max_order(self) -> usize {
        if matches!(self, BandKind::Tilt) {
            TILT_ORDER_MAX
        } else {
            ORDER_MAX
        }
    }
}

/// All steps of the fixed slope ladder in dB/oct: 6, 12, …, 96.
pub fn slope_ladder() -> Vec<f64> {
    (ORDER_MIN..=ORDER_MAX).map(order_to_slope).collect()
}

/// Slope in dB/oct for a pole order on the ladder.
pub fn order_to_slope(order: usize) -> f64 {
    order.clamp(ORDER_MIN, ORDER_MAX) as f64 * SLOPE_STEP_DB_OCT
}

/// Nearest valid pole order (1..=16) for a slope in dB/oct: rounded to the 6 dB/oct ladder and
/// clamped. Every band type uses the same ladder.
pub fn slope_to_order(slope_db_oct: f64) -> usize {
    let order = (slope_db_oct / SLOPE_STEP_DB_OCT).round();
    order.clamp(ORDER_MIN as f64, ORDER_MAX as f64) as usize
}

/// Complete description of one band. For [`BandKind::Tilt`], `gain_db` holds the maximum tilt
/// gain in dB (± at the frequency extremes) and `freq` is the pivot frequency through which the
/// tilt passes at 0 dB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandParams {
    pub kind: BandKind,
    /// Centre / cutoff / pivot frequency in Hz.
    pub freq: f64,
    /// Gain in dB for shelves and bell; maximum tilt gain in dB for tilt; unused for LP/HP.
    pub gain_db: f64,
    /// Resonance / bandwidth control. 0.707 is neutral for LP/HP and shelves.
    pub q: f64,
    /// Transition steepness in dB/oct; snapped to the band type's fixed ladder.
    pub slope_db_oct: f64,
}

impl BandParams {
    /// A new band of `kind` at `freq` with the default slope and neutral Q.
    pub fn new(kind: BandKind, freq: f64) -> Self {
        Self {
            kind,
            freq,
            gain_db: 0.0,
            q: NEUTRAL_Q,
            slope_db_oct: kind.default_slope_db_oct(),
        }
        .clamped()
    }

    /// Pole order selected by the current slope (`1..=16`, or `1..=8` for tilt).
    pub fn order(&self) -> usize {
        let max = self.kind.max_order();
        let order = (self.slope_db_oct / SLOPE_STEP_DB_OCT).round();
        order.clamp(ORDER_MIN as f64, max as f64) as usize
    }

    /// Clamp every field into its supported range and snap the slope to the ladder.
    pub fn clamped(mut self) -> Self {
        self.freq = self.freq.clamp(F_MIN, F_MAX);
        let max = self.kind.max_order();
        let order = (self.slope_db_oct / SLOPE_STEP_DB_OCT).round();
        let order = order.clamp(ORDER_MIN as f64, max as f64) as usize;
        self.slope_db_oct = order as f64 * SLOPE_STEP_DB_OCT;
        self.q = self.q.clamp(Q_MIN, Q_MAX);
        self.gain_db = if self.kind.uses_tilt() {
            self.gain_db.clamp(-TILT_MAX_GAIN_DB, TILT_MAX_GAIN_DB)
        } else {
            self.gain_db.clamp(-GAIN_MAX_DB, GAIN_MAX_DB)
        };
        self
    }
}
