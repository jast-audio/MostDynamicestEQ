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
pub use design::{AnalogStage, BandDesign, Branch, Stage, StageState, bilinear_stage};
pub use dynamics::{
    BallisticsShape, DetectorMode, DynamicsMode, DynamicsParams, DynamicsUnit, LEVEL_FLOOR_DB,
    SC_EQ_MAX_BANDS, SC_MAX_DB, SidechainContributor, SidechainEqBand, SidechainEqChain,
    SidechainMatrix, SidechainRole, Weighting, effective_tilt_db_oct, effective_value_db,
};
pub use linear::{
    DelayLine, FirConvolver, HOP, StereoConvolver, design_magnitude_fir, design_zero_phase_fir,
    fft, gain_control_unit, gain_delta_mix, zero_phase_response, zero_phase_response_db,
};
pub use params::{BandKind, BandParams, F_MAX, F_MIN, KernelPreset, NEUTRAL_Q, PhaseMode};
pub use process::{BandProcessor, dry_effect_sum};
pub use proto::{AUDITION_MIN_GAIN_DB, GainBandFilter, audition_design, design_band, preview_db};
pub use saturate::{OS_LATENCY, OversampleFactor, SaturationKind, Saturator, SaturatorParams};
