//! `eq-core` — dependency-free DSP core for MostDynamicestEQ.
//!
//! * [`params`] — band types, parameters, ranges and the fixed slope ladder (6–96 dB/oct).
//! * [`design`] — digital stages, branches, prewarped bilinear mapping and analytic response.
//! * [`proto`] — decramped band designs (Ivantsov closed-form), audition targets and dynamic
//!   gain filters.
//! * `ivantsov` — decramped IIR design formulas adapted from Yuriy Ivantsov's `ivantsov-filters`
//!   (MIT licence/attribution in the module).
//! * [`process`] — real-time sample processing for a designed band.
//! * [`dynamics`] — gain computer, ballistics, detectors, weightings and sidechain matrix.
//! * [`linear`] — FFT, zero-phase FIR design, partitioned convolution and linear-phase mixers.
//! * [`saturate`] — per-band saturation algorithms and local oversampling.
//! * [`complex`] — minimal complex number type used by the response and FFT code.

pub mod complex;
pub mod design;
pub mod dynamics;
mod ivantsov;
pub mod linear;
pub mod params;
pub mod process;
pub mod proto;
pub mod saturate;

pub use complex::C;
pub use design::{bilinear_stage, AnalogStage, BandDesign, Branch, Stage, StageState};
pub use dynamics::{
    effective_tilt_db_oct, effective_value_db, BallisticsShape, DetectorMode, DynamicsMode,
    DynamicsParams, DynamicsUnit, SidechainContributor, SidechainEqBand, SidechainEqChain,
    SidechainMatrix, SidechainRole, Weighting, LEVEL_FLOOR_DB, SC_EQ_MAX_BANDS, SC_MAX_DB,
};
pub use linear::{
    design_magnitude_fir, design_zero_phase_fir, fft, gain_control_unit, gain_delta_mix,
    zero_phase_response, zero_phase_response_db, DelayLine, FirConvolver, StereoConvolver, HOP,
};
pub use params::{BandKind, BandParams, KernelPreset, PhaseMode, F_MAX, F_MIN, NEUTRAL_Q};
pub use process::{dry_effect_sum, BandProcessor};
pub use proto::{audition_design, design_band, preview_db, GainBandFilter, AUDITION_MIN_GAIN_DB};
pub use saturate::{
    OversampleFactor, SatSlot, SaturationKind, Saturator, SaturatorParams, OS_LATENCY,
};
