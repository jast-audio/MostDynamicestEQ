//! Band designs: decramped IIR filters (Ivantsov closed-form design), audition targets and the
//! gain-variable filter used by dynamics.
//!
//! Filter design follows Yuriy Ivantsov's decramped biquadratic method (see `ivantsov.rs` for
//! attribution and licence). Each band's physical filter is a cascade of at most 16 sections
//! expressed as ordinary [`Stage`] transposed-direct-form-II biquads, so processing, response
//! evaluation, dynamics gain updates and linear-phase FIR target derivation all share the same
//! structure.
//!
//! Type mapping:
//! * LP/HP: Ivantsov low/high-pass, physical order = slope order (`Omega` correction for LP,
//!   `Sigma` for HP).
//! * Low/high shelf: Ivantsov shelves, physical order = slope order (`Omega` correction).
//! * Bell: Ivantsov BandShelf with physical order `2·N` for our bell order `N` (`Omega`).
//! * Tilt: product of a low shelf and a high shelf at the same pivot with opposite ±gain
//!   (`Omega`), sharing order and Q; tilt is limited to 6–48 dB/oct (order 1–8 per shelf) so the
//!   two cascades together stay within the 16-section budget.

use core::f64::consts::PI;

use crate::design::{BandDesign, Branch, Stage};
use crate::ivantsov::{self, Correction, FilterKind};
use crate::params::{BandKind, BandParams, ORDER_MAX};

/// Maximum sections in one designed band / gain-variable cascade. Bell order 16 maps to an
/// Ivantsov BandShelf of physical order 32 (16 biquads); everything else needs at most 16 as well
/// (tilt: two orders ≤ 8 → at most 8 sections total).
const MAX_STAGES: usize = ORDER_MAX;

// ---------------------------------------------------------------------------------------------
// Legacy analytic helpers (still used by diagnostics/tests)
// ---------------------------------------------------------------------------------------------

/// Digital prewarping helper retained for diagnostics: `tan(π f / fs)`.
#[inline]
pub fn warp(freq: f64, sample_rate: f64) -> f64 {
    (PI * freq / sample_rate).tan()
}

/// Butterworth section Qs for an all-pole order (`order / 2` values, low Q first).
pub fn butterworth_qs(order: usize) -> Vec<f64> {
    let n = order.max(1) as f64;
    (0..order / 2)
        .map(|k| 1.0 / (2.0 * (((2 * k + 1) as f64) * PI / (2.0 * n)).sin()))
        .collect()
}

/// Ideal analog low-pass Butterworth magnitude in dB at normalized frequency `omega`.
pub fn butterworth_db(order: usize, omega: f64) -> f64 {
    -10.0 * (1.0 + omega.powi(2 * order as i32)).log10()
}

/// Half-gain edge factor for a classic second-order bell of quality `q`: edges at `fc/k`, `fc·k`.
#[inline]
pub fn bell_edge_factor(q: f64) -> f64 {
    1.0 / (2.0 * q) + (1.0 + 1.0 / (4.0 * q * q)).sqrt()
}

// ---------------------------------------------------------------------------------------------
// Band design
// ---------------------------------------------------------------------------------------------

fn design_single(
    kind: FilterKind,
    order: usize,
    sample_rate: f64,
    freq: f64,
    q: f64,
    gain_db: f64,
    correction: Correction,
) -> Vec<Stage> {
    let mut stages = [Stage::IDENTITY; MAX_STAGES];
    let n = ivantsov::stages_into(
        kind,
        order,
        sample_rate,
        freq,
        q,
        gain_db,
        correction,
        &mut stages,
    );
    stages[..n].to_vec()
}

fn design_tilt(order: usize, sample_rate: f64, freq: f64, q: f64, gain_db: f64) -> Vec<Stage> {
    // Tilt(g) = LowShelf(-g) × HighShelf(+g) at the same pivot/order/Q. Each shelf crosses the
    // pivot at half its gain, so the product passes through exactly 0 dB at the pivot.
    let mut lo = [Stage::IDENTITY; MAX_STAGES];
    let mut hi = [Stage::IDENTITY; MAX_STAGES];
    let n_lo = ivantsov::stages_into(
        FilterKind::LowShelf,
        order,
        sample_rate,
        freq,
        q,
        -gain_db,
        Correction::Omega,
        &mut lo,
    );
    let n_hi = ivantsov::stages_into(
        FilterKind::HighShelf,
        order,
        sample_rate,
        freq,
        q,
        gain_db,
        Correction::Omega,
        &mut hi,
    );
    let mut stages = Vec::with_capacity(n_lo + n_hi);
    stages.extend_from_slice(&lo[..n_lo]);
    stages.extend_from_slice(&hi[..n_hi]);
    stages
}

/// Design a complete band for the given sample rate. Parameters are clamped and the slope is
/// snapped to the band type's ladder internally.
pub fn design_band(params: &BandParams, sample_rate: f64) -> BandDesign {
    let p = params.clamped();
    let fs = sample_rate.max(1.0);
    let freq = p.freq.min(0.49 * fs);
    let order = p.order();
    let stages = match p.kind {
        BandKind::LowPass => design_single(
            FilterKind::LowPass,
            order,
            fs,
            freq,
            p.q,
            0.0,
            Correction::Omega,
        ),
        BandKind::HighPass => design_single(
            FilterKind::HighPass,
            order,
            fs,
            freq,
            p.q,
            0.0,
            Correction::Sigma,
        ),
        BandKind::LowShelf => design_single(
            FilterKind::LowShelf,
            order,
            fs,
            freq,
            p.q,
            p.gain_db,
            Correction::Omega,
        ),
        BandKind::HighShelf => design_single(
            FilterKind::HighShelf,
            order,
            fs,
            freq,
            p.q,
            p.gain_db,
            Correction::Omega,
        ),
        BandKind::Bell => {
            // Our bell order N is N biquads = physical degree 2N; Ivantsov's BandShelf counts
            // physical degree.
            design_single(
                FilterKind::BandShelf,
                2 * order,
                fs,
                freq,
                p.q,
                p.gain_db,
                Correction::Omega,
            )
        }
        BandKind::Tilt => design_tilt(order, fs, freq, p.q, p.gain_db),
    };
    BandDesign {
        branches: vec![Branch::new(1.0, stages)],
    }
}

/// Minimum gain magnitude used for auditioning a bell/shelf near 0 dB: the correction filter
/// vanishes at exactly 0 dB, so audition uses a tiny-gain band as the normalized shape instead.
pub const AUDITION_MIN_GAIN_DB: f64 = 0.1;

/// Design a band's **audition** filter (isolated contribution of one band). The magnitude of its
/// response is also the target for a linear-phase zero-phase audition kernel. Returns `None` for
/// tilt, which has no isolated band and simply behaves like solo.
pub fn audition_design(params: &BandParams, sample_rate: f64) -> Option<BandDesign> {
    let p = params.clamped();
    match p.kind {
        BandKind::Tilt => None,
        BandKind::LowPass | BandKind::HighPass => {
            let swapped = BandParams {
                kind: match p.kind {
                    BandKind::LowPass => BandKind::HighPass,
                    _ => BandKind::LowPass,
                },
                ..p
            }
            .clamped();
            Some(design_band(&swapped, sample_rate))
        }
        BandKind::Bell | BandKind::LowShelf | BandKind::HighShelf => {
            let mut gain_db = p.gain_db;
            if gain_db.abs() < AUDITION_MIN_GAIN_DB {
                gain_db = if gain_db < 0.0 {
                    -AUDITION_MIN_GAIN_DB
                } else {
                    AUDITION_MIN_GAIN_DB
                };
            }
            let core = BandParams { gain_db, ..p }.clamped();
            let h = design_band(&core, sample_rate);
            let gain = 10f64.powf(gain_db / 20.0);
            let k = gain / (gain - 1.0);
            let mut branches: Vec<Branch> = h
                .branches
                .into_iter()
                .map(|mut b| {
                    b.gain *= k;
                    b
                })
                .collect();
            // Parallel dry branch: K·H(x) − K·x = K·(H − 1)·x.
            branches.push(Branch::direct(-k));
            Some(BandDesign { branches })
        }
    }
}

/// Magnitude response in dB for the graph's hover ghost curves.
pub fn preview_db(params: &BandParams, freq: f64, sample_rate: f64) -> f64 {
    design_band(params, sample_rate).response_db(freq, sample_rate)
}

// ---------------------------------------------------------------------------------------------
// Gain-variable gain-like bands (dynamics on bell / shelves / tilt)
// ---------------------------------------------------------------------------------------------

/// Control-value deadband (dB) for redesigning [`GainBandFilter`]'s cascade.
const GAIN_DEADBAND_DB: f64 = 0.01;

/// Real-time filter for the gain-like band types (bell, low/high shelf, tilt) whose gain control
/// may change every sample (dynamics). The cascade is redesigned in closed form for a control
/// value and cached until the value moves at least [`GAIN_DEADBAND_DB`] away from it. No
/// allocation; fixed state arrays.
///
/// With a constant control value the output is identical to the corresponding static band from
/// [`design_band`]. `value` is the gain in dB for bell/shelves and the maximum tilt gain in dB
/// for tilt (clamped to ±12). Only bell/shelf/tilt kinds are valid; for other kinds the filter
/// passes the signal through.
#[derive(Clone, Debug)]
pub struct GainBandFilter {
    kind: BandKind,
    /// Our slope order (bell: biquad count; shelves: physical order; tilt: order per shelf).
    order: usize,
    freq: f64,
    sample_rate: f64,
    q: f64,
    last_value: Option<f64>,
    stages: [Stage; MAX_STAGES],
    count: usize,
    states: [crate::design::StageState; MAX_STAGES],
}

impl GainBandFilter {
    pub fn new(params: &BandParams, sample_rate: f64) -> Self {
        let p = params.clamped();
        let fs = sample_rate.max(1.0);
        Self {
            kind: p.kind,
            order: p.order(),
            freq: p.freq.min(0.49 * fs),
            sample_rate: fs,
            q: p.q,
            last_value: None,
            stages: [Stage::IDENTITY; MAX_STAGES],
            count: 0,
            states: [crate::design::StageState::default(); MAX_STAGES],
        }
    }

    /// Replace the design while keeping filter state when the topology (kind/order layout) is
    /// unchanged. Used while dragging parameter controls with dynamics active so it stays
    /// click-free.
    pub fn set_design_preserving_state(&mut self, params: &BandParams, sample_rate: f64) {
        let new = Self::new(params, sample_rate);
        let same_layout = self.kind == new.kind && self.order == new.order;
        if same_layout {
            let states = self.states;
            *self = new;
            self.states = states;
        } else {
            *self = new;
        }
    }

    pub fn reset(&mut self) {
        self.states = [crate::design::StageState::default(); MAX_STAGES];
    }

    #[inline]
    fn design_value(&mut self, value: f64) {
        if self
            .last_value
            .is_some_and(|v| (value - v).abs() < GAIN_DEADBAND_DB)
        {
            return;
        }
        self.last_value = Some(value);
        let order = self.order;
        let fs = self.sample_rate;
        let freq = self.freq;
        let q = self.q;
        match self.kind {
            BandKind::Bell => {
                self.count = ivantsov::stages_into(
                    FilterKind::BandShelf,
                    2 * order,
                    fs,
                    freq,
                    q,
                    value,
                    Correction::Omega,
                    &mut self.stages,
                );
            }
            BandKind::LowShelf | BandKind::HighShelf => {
                let kind = if self.kind == BandKind::HighShelf {
                    FilterKind::HighShelf
                } else {
                    FilterKind::LowShelf
                };
                self.count = ivantsov::stages_into(
                    kind,
                    order,
                    fs,
                    freq,
                    q,
                    value,
                    Correction::Omega,
                    &mut self.stages,
                );
            }
            BandKind::Tilt => {
                let mut lo = [Stage::IDENTITY; MAX_STAGES];
                let mut hi = [Stage::IDENTITY; MAX_STAGES];
                let n_lo = ivantsov::stages_into(
                    FilterKind::LowShelf,
                    order,
                    fs,
                    freq,
                    q,
                    -value,
                    Correction::Omega,
                    &mut lo,
                );
                let n_hi = ivantsov::stages_into(
                    FilterKind::HighShelf,
                    order,
                    fs,
                    freq,
                    q,
                    value,
                    Correction::Omega,
                    &mut hi,
                );
                let total = n_lo + n_hi;
                self.stages[..n_lo].copy_from_slice(&lo[..n_lo]);
                if total <= MAX_STAGES {
                    self.stages[n_lo..total].copy_from_slice(&hi[..n_hi]);
                    self.count = total;
                } else {
                    self.count = 0;
                }
            }
            _ => {
                self.count = 0;
            }
        }
    }

    /// Process one sample with the current control value (gain in dB, or maximum tilt gain in dB).
    #[inline]
    pub fn process(&mut self, x: f64, value: f64) -> f64 {
        self.design_value(value);
        let mut v = x;
        for k in 0..self.count {
            v = self.stages[k].process(&mut self.states[k], v);
        }
        v
    }
}
