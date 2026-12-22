//! Analog prototype builders and band design (fixed Butterworth ladder, orders 1..=16).
//!
//! All bands are designed in an `fc`-normalized analog prototype variable and mapped with a
//! prewarped bilinear transform (`gamma = tan(π fc / fs)`), so cutoffs and corners land exactly
//! on the requested digital frequencies up to 20 kHz at 44.1/48 kHz.
//!
//! # Prototypes
//!
//! `P_N(s; q)` is the Nth-order Butterworth prototype with resonance `q`: biquad sections
//! `s² + s/Q_k + 1` with `Q_k = Q_k^BW · (q√2)^(1/m)` (`m = floor(N/2)`), plus a real pole at
//! `−1` for odd `N`. At `s = j` the composite gain of `1/P_N` is exactly `q`; `q = 0.707` gives
//! the classical Butterworth filter and −3 dB at the cutoff.
//!
//! | Type | Transfer function (`s` normalized to `fc`) | Notes |
//! |---|---|---|
//! | Low-pass | `1 / P_N(s; Q)` | −3 dB at cutoff at neutral Q, gain = Q at cutoff |
//! | High-pass | `P_N(1/s; Q) / ...` = `s^N / D_N(s)` | same pole set, zeros at DC |
//! | Low shelf | `G · P_N(s/r) / P_N(s·r)`, `r = G^(1/(2N))` | DC = G, HF = 1, corner = √G |
//! | High shelf | `P_N(s·r) / P_N(s/r)` | DC = 1, HF = G, corner = √G |
//! | Bell (any N = 1..16) | `Q_Bz(s) / Q_Bp(s)` with `Q_B(s) = (B·s)^N P_N((s²+1)/(B·s))`, `B = 1/Q`, `Bz = B·G^(1/(2N))`, `Bp = B·G^(−1/(2N))` | centre = G, DC/Nyquist = 1, half-gain edges `fc/k`, `fc·k` from Q only, transition steepens with N; N = 1 is the plain RBJ biquad, N sections = N biquads |
//! | Tilt | `[(1 + a·s)/(a + s)]^n` | 0 dB at pivot, asymptotes ±gain dB |
//!
//! Every stage is a proper biquad or first-order section with real coefficients.

use core::f64::consts::{PI, SQRT_2};

use crate::complex::C;
use crate::design::{bilinear_cascade, bilinear_stage, AnalogStage, BandDesign, Branch, Stage, StageState};
use crate::params::{slope_to_order, BandKind, BandParams, ORDER_MAX};

/// Digital prewarping: the prototype frequency `|p| = 1` maps to `freq` at `sample_rate`.
#[inline]
pub fn warp(freq: f64, sample_rate: f64) -> f64 {
    (PI * freq / sample_rate).tan()
}

/// Butterworth biquad section Qs for `order` poles (`order / 2` values, low Q first).
///
/// `Q_k = 1 / (2·sin((2k+1)π / (2N)))`, `k = 0..N/2`. For odd `order` the remaining pole is real
/// at `−1`. With these values `Π Q_k · (1/√2 if odd) = 1/√2`, i.e. −3 dB at the cutoff.
pub fn butterworth_qs(order: usize) -> Vec<f64> {
    let n = order.max(1) as f64;
    (0..order / 2)
        .map(|k| 1.0 / (2.0 * (((2 * k + 1) as f64) * PI / (2.0 * n)).sin()))
        .collect()
}

/// Factor by which every biquad Q of a Butterworth prototype is scaled so that the composite
/// gain at the cutoff equals `q_user` (1.0 at neutral Q).
fn section_q_scale(q_user: f64, biquad_count: usize) -> f64 {
    if biquad_count == 0 {
        1.0
    } else {
        (q_user * SQRT_2).powf(1.0 / biquad_count as f64)
    }
}

// ---------------------------------------------------------------------------------------------
// LP / HP
// ---------------------------------------------------------------------------------------------

/// Low-pass / high-pass analog prototype sections (`highpass = false`: `1/P_N(s; Q)`,
/// `true`: `s^N/P_N(s; Q)`): `order` poles with the resonance scaled so the composite gain at
/// the cutoff equals `q_user` (1.0 at neutral Q).
fn lp_hp_prototype(order: usize, q_user: f64, highpass: bool) -> Vec<AnalogStage> {
    let bw = butterworth_qs(order);
    let f = section_q_scale(q_user, bw.len());
    let mut proto = Vec::with_capacity(bw.len() + 1);
    for qb in &bw {
        let q = qb * f;
        proto.push(if highpass {
            AnalogStage::new([0.0, 0.0, 1.0], [1.0, 1.0 / q, 1.0])
        } else {
            AnalogStage::new([1.0, 0.0, 0.0], [1.0, 1.0 / q, 1.0])
        });
    }
    if order % 2 == 1 {
        // Real pole at −1 (not affected by the resonance scaling).
        proto.push(if highpass {
            AnalogStage::new([0.0, 1.0, 0.0], [1.0, 1.0, 0.0])
        } else {
            AnalogStage::new([1.0, 0.0, 0.0], [1.0, 1.0, 0.0])
        });
    }
    proto
}

/// `LP_N` (`highpass = false`) or `HP_N` (`highpass = true`) at digital prewarping `gamma`.
fn lp_hp_stages(order: usize, q_user: f64, gamma: f64, highpass: bool) -> Vec<Stage> {
    bilinear_cascade(&lp_hp_prototype(order, q_user, highpass), gamma)
}

// ---------------------------------------------------------------------------------------------
// Shelves
// ---------------------------------------------------------------------------------------------

/// One second-order section of the generalized shelf prototype at bandwidth ratio `r = G^(1/(2N))`
/// and section quality `q`. Low shelf: `[1 + s/(r·q) + s²/r²] / [1 + r·s/q + r²·s²]`; high
/// shelf: the reciprocal. The only place this coefficient pair is written.
#[inline]
fn shelf_section(q: f64, r: f64, high: bool) -> AnalogStage {
    let low = AnalogStage::new(
        [1.0, 1.0 / (r * q), 1.0 / (r * r)],
        [1.0, r / q, r * r],
    );
    if high {
        AnalogStage::new(low.den, low.num)
    } else {
        low
    }
}

/// Odd-order real-pole section of the generalized shelf prototype (`[1 + s/r] / [1 + r·s]` for
/// the low shelf, reciprocal for the high shelf).
#[inline]
fn shelf_first_order(r: f64, high: bool) -> AnalogStage {
    let low = AnalogStage::new([1.0, 1.0 / r, 0.0], [1.0, r, 0.0]);
    if high {
        AnalogStage::new(low.den, low.num)
    } else {
        low
    }
}

/// Generalized shelf analog prototype sections (`high = false` low shelf, `high = true` high
/// shelf) in the `fc`-normalized prototype variable: `G · P_N(s/r)/P_N(s·r)` for the low shelf,
/// `P_N(s·r)/P_N(s/r)` for the high shelf, `r = G^(1/(2N))`.
fn shelf_prototype(order: usize, q_user: f64, g_lin: f64, high: bool) -> Vec<AnalogStage> {
    let r = g_lin.powf(1.0 / (2.0 * order as f64));
    let bw = butterworth_qs(order);
    let f = section_q_scale(q_user, bw.len());
    let mut proto = Vec::with_capacity(bw.len() + 1);
    for qb in &bw {
        proto.push(shelf_section(qb * f, r, high));
    }
    if order % 2 == 1 {
        proto.push(shelf_first_order(r, high));
    }
    proto
}

/// Generalized shelf (`high = false` low shelf, `high = true` high shelf) in the `fc`-normalized
/// prototype variable at prewarping `gamma`. Returns `(stages, gain)`.
///
/// Low shelf: `G · P_N(s/r)/P_N(s·r)`; high shelf: `P_N(s·r)/P_N(s/r)`; `r = G^(1/(2N))`.
fn shelf_stages(order: usize, q_user: f64, g_lin: f64, gamma: f64, high: bool) -> (Vec<Stage>, f64) {
    let stages = bilinear_cascade(&shelf_prototype(order, q_user, g_lin, high), gamma);
    let gain = if high { 1.0 } else { g_lin };
    (stages, gain)
}

// ---------------------------------------------------------------------------------------------
// Bell
// ---------------------------------------------------------------------------------------------

/// Maximum number of biquad sections a bell can emit (one per order step, order 1..=16).
pub const MAX_BELL_ORDER: usize = ORDER_MAX;

/// Principal complex square root.
#[inline]
fn c_sqrt(z: C) -> C {
    let r = z.norm();
    if r == 0.0 {
        return C::ZERO;
    }
    let re = ((r + z.re) * 0.5).max(0.0).sqrt();
    let im_mag = ((r - z.re) * 0.5).max(0.0).sqrt();
    C::new(re, if z.im < 0.0 { -im_mag } else { im_mag })
}

/// Roots of the order-`order` Butterworth denominator prototype (monic, poles on the unit
/// circle in the left half-plane): `p_k = exp(jπ(2k + N + 1)/(2N))`.
#[inline]
fn butterworth_pole(k: usize, order: usize) -> C {
    let theta = PI * (2 * k + order + 1) as f64 / (2 * order) as f64;
    C::new(theta.cos(), theta.sin())
}

/// Real monic quadratics `s² + c1·s + c0` of the band-pass transformed order-`order`
/// Butterworth denominator `Q_B(s) = (B·s)^N · P_N((s² + ω0²)/(B·s))` at bandwidth `B`.
///
/// `Q_B(s)` factors exactly as `Π_k (s² − B·p_k·s + ω0²)` over the prototype poles `p_k`. Each
/// factor's two roots are collected, conjugate pairs become real quadratics, and leftover real
/// roots (odd order with small Q) are paired into real quadratics as well. `out` receives
/// `order` pairs `(c1, c0)`, sorted by natural frequency `sqrt(c0)`.
fn bell_real_quadratics(order: usize, b: f64, out: &mut [(f64, f64); MAX_BELL_ORDER]) {
    let mut roots = [C::ZERO; 2 * MAX_BELL_ORDER];
    let mut count = 0usize;
    for k in 0..order {
        let p = butterworth_pole(k, order);
        // s² − B·p·s + 1 = 0: roots = (B·p ± sqrt((B·p)² − 4)) / 2.
        let bp = C::new(b * p.re, b * p.im);
        let disc = c_sqrt(bp * bp - C::new(4.0, 0.0));
        roots[count] = (bp + disc).scale(0.5);
        roots[count + 1] = (bp - disc).scale(0.5);
        count += 2;
    }
    let mut used = [false; 2 * MAX_BELL_ORDER];
    let mut n = 0usize;
    let imag_eps = 1e-9;
    for i in 0..count {
        if used[i] {
            continue;
        }
        let r = roots[i];
        used[i] = true;
        if r.im.abs() > imag_eps {
            // Pair with the nearest unused conjugate.
            let target = C::new(r.re, -r.im);
            let mut best = usize::MAX;
            let mut best_d = f64::INFINITY;
            for j in (i + 1)..count {
                if !used[j] {
                    let d = (roots[j] - target).norm();
                    if d < best_d {
                        best_d = d;
                        best = j;
                    }
                }
            }
            if best != usize::MAX {
                used[best] = true;
            }
            out[n] = (-2.0 * r.re, r.norm_sqr());
            n += 1;
        } else {
            // Pair with the nearest unused real root.
            let mut best = usize::MAX;
            let mut best_d = f64::INFINITY;
            for j in (i + 1)..count {
                if !used[j] && roots[j].im.abs() <= imag_eps {
                    let d = (roots[j].re - r.re).abs();
                    if d < best_d {
                        best_d = d;
                        best = j;
                    }
                }
            }
            let partner = if best == usize::MAX {
                r
            } else {
                used[best] = true;
                roots[best]
            };
            out[n] = (-(r.re + partner.re), r.re * partner.re);
            n += 1;
        }
    }
    debug_assert_eq!(n, order);
    out[..n].sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
}

/// Bell of order `N` (`N = order` sections, 1..=16) at prewarping `gamma`: true low-pass to
/// band-pass transform of the order-`N` Butterworth prototype, with different bandwidths for
/// numerator and denominator:
///
/// `Q_B(s) = (B·s)^N · P_N((s² + 1)/(B·s))`, `B = 1/Q`,
/// `Bz = B·G^(1/(2N))` (zeros), `Bp = B·G^(−1/(2N))` (poles),
/// `H(s) = Q_Bz(s) / Q_Bp(s)`.
///
/// `Q_B` factors into real monic quadratics in closed form (see [`bell_real_quadratics`]);
/// numerator and denominator factors are paired by natural frequency and each pair becomes one
/// bilinear-transformed biquad stage. Consequences for every order:
/// * centre gain is exactly `G = 10^(gainDb/20)` and DC/Nyquist are 0 dB;
/// * half-gain points are at `fc/k`, `fc·k` with `k = 1/(2Q) + sqrt(1 + 1/(4Q²))` — set by Q
///   alone, independent of order and gain;
/// * the transition steepness increases with the order (order 1 is the classic RBJ peaking
///   biquad; order N uses N biquads).
fn bell_stages_into(order: usize, q_user: f64, g_lin: f64, gamma: f64, out: &mut [Stage; MAX_BELL_ORDER]) -> usize {
    let n = order.clamp(1, MAX_BELL_ORDER);
    let b = 1.0 / q_user.max(1e-6);
    let root = g_lin.max(1e-12).powf(1.0 / (2.0 * n as f64));
    let bz = b * root;
    let bp = b / root;
    let mut num = [(0.0, 0.0); MAX_BELL_ORDER];
    let mut den = [(0.0, 0.0); MAX_BELL_ORDER];
    bell_real_quadratics(n, bz, &mut num);
    bell_real_quadratics(n, bp, &mut den);
    for i in 0..n {
        let (n1, n0) = num[i];
        let (d1, d0) = den[i];
        out[i] = bilinear_stage(AnalogStage::new([n0, n1, 1.0], [d0, d1, 1.0]), gamma);
    }
    n
}

fn bell_stages(order: usize, q_user: f64, g_lin: f64, gamma: f64) -> Vec<Stage> {
    let mut stages = [Stage::IDENTITY; MAX_BELL_ORDER];
    let n = bell_stages_into(order, q_user, g_lin, gamma, &mut stages);
    stages[..n].to_vec()
}

// ---------------------------------------------------------------------------------------------
// Tilt
// ---------------------------------------------------------------------------------------------

/// Tilt sections and per-section gain factor. `gain_db` is the tilt amount in dB: the high-
/// frequency asymptote is `+gain_db` and the low-frequency asymptote is `-gain_db` (0 dB at the
/// pivot). Up to two first-order tilt sections sharpen the transition around the pivot, with the
/// per-section gain chosen so the cascaded asymptote always equals the configured amount.
fn tilt_sections(gain_db: f64) -> (usize, f64) {
    let s = gain_db.clamp(-crate::params::TILT_MAX_GAIN_DB, crate::params::TILT_MAX_GAIN_DB);
    let n = ((s.abs() / 6.0).ceil() as usize).clamp(1, 2);
    let a = 10f64.powf((s / n as f64) / 20.0);
    (n, a)
}

/// First-order tilt analog prototype `T(p) = (1 + a·p) / (a + p)` with the section count and
/// per-section gain `a` from [`tilt_sections`]. The only place the tilt coefficient pair is
/// written (linear-phase/dynamic paths share it through [`GainBandFilter`]).
fn tilt_prototype(tilt_gain_db: f64) -> (usize, AnalogStage) {
    let (n, a) = tilt_sections(tilt_gain_db);
    (n, AnalogStage::new([1.0, a, 0.0], [a, 1.0, 0.0]))
}

/// Tilt: first-order tilt sections `T(p) = (1 + a·p) / (a + p)` at the pivot.
///
/// `T` passes through exactly 0 dB at the pivot, has low-frequency gain `1/a` and high-frequency
/// gain `a`. `n = ceil(|gain_db| / 6)` identical sections are cascaded with `a = 10^(gain_db/(20n))`,
/// so the cascaded asymptotes are exactly `±gain_db` dB.
fn design_tilt(pivot: f64, tilt_gain_db: f64, sample_rate: f64) -> BandDesign {
    let (n, proto) = tilt_prototype(tilt_gain_db);
    let stage = bilinear_stage(proto, warp(pivot, sample_rate));
    BandDesign {
        branches: vec![Branch::new(1.0, vec![stage; n])],
    }
}

// ---------------------------------------------------------------------------------------------
// Band design
// ---------------------------------------------------------------------------------------------

/// Design a complete band for the given sample rate. Parameters are clamped and the slope is
/// snapped to the band type's ladder internally.
pub fn design_band(params: &BandParams, sample_rate: f64) -> BandDesign {
    let p = params.clamped();
    let top = 0.49 * sample_rate;
    let freq = p.freq.min(top);
    let gamma = warp(freq, sample_rate);
    let order = slope_to_order(p.slope_db_oct);
    let g_lin = 10f64.powf(p.gain_db / 20.0);

    let (stages, gain) = match p.kind {
        BandKind::LowPass => (lp_hp_stages(order, p.q, gamma, false), 1.0),
        BandKind::HighPass => (lp_hp_stages(order, p.q, gamma, true), 1.0),
        BandKind::LowShelf => shelf_stages(order, p.q, g_lin, gamma, false),
        BandKind::HighShelf => shelf_stages(order, p.q, g_lin, gamma, true),
        BandKind::Bell => (bell_stages(order, p.q, g_lin, gamma), 1.0),
        BandKind::Tilt => return design_tilt(freq, p.gain_db, sample_rate),
    };

    BandDesign {
        branches: vec![Branch::new(gain, stages)],
    }
}

/// Minimum gain magnitude used for auditioning a bell/shelf near 0 dB: the correction filter
/// vanishes at exactly 0 dB, so audition uses a tiny-gain band as the normalized shape instead.
pub const AUDITION_MIN_GAIN_DB: f64 = 0.1;

/// Design a band's **audition** filter (isolated contribution of one band). The magnitude of its
/// response is also the target for a linear-phase zero-phase audition kernel. Returns `None` for
/// tilt, which has no isolated band and simply behaves like solo.
///
/// * Bell / shelves: `A(f) = K·(H(f) − 1)` with `K = G_a/(G_a − 1)`, where `H` is the band at an
///   audition gain `g_a` and `G_a = 10^(g_a/20)`. In-band gain is `G_a` (≈ the band's own gain)
///   for boosts and cuts alike (the sign of `K` cancels the correction's polarity for cuts).
///   `|g_a|` is clamped to at least [`AUDITION_MIN_GAIN_DB`], so a ~0 dB band auditions as the
///   normalized band shape instead of silence.
/// * LP/HP: the complementary filter (an LP band is auditioned as HP with the same frequency,
///   Q and order, i.e. what the band cuts away).
///
/// Dynamics and saturation are deliberately not part of the audition design.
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
                gain_db = if gain_db < 0.0 { -AUDITION_MIN_GAIN_DB } else { AUDITION_MIN_GAIN_DB };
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

/// Magnitude response in dB of a band that has not been created yet — used for the graph's
/// hover ghost curves. Drawn with the same defaults as a real band creation.
pub fn preview_db(params: &BandParams, freq: f64, sample_rate: f64) -> f64 {
    design_band(params, sample_rate).response_db(freq, sample_rate)
}

/// Band-edge factor `k` for a bell of quality `q`: `fc / k` and `fc * k` are the half-gain
/// points (in dB) of a 2nd-order (RBJ) bell. Used by tests and UI helpers.
#[inline]
pub fn bell_edge_factor(q: f64) -> f64 {
    1.0 / (2.0 * q) + (1.0 + 1.0 / (4.0 * q * q)).sqrt()
}

/// Neutral Butterworth magnitude in dB: `|1/P_N(jω)| = (1 + ω^(2N))^(-1/2)`. Also used by tests
/// to compare the digital response against the analog prototype in the prewarped variable.
pub fn butterworth_db(order: usize, omega: f64) -> f64 {
    -10.0 * (1.0 + omega.powi(2 * order as i32)).log10()
}

// ---------------------------------------------------------------------------------------------
// Gain-variable gain-like bands (dynamics on bell / shelves / tilt)
// ---------------------------------------------------------------------------------------------

const MAX_BIQUADS: usize = MAX_BELL_ORDER;

/// Control-value deadband (dB) for redesigning [`GainBandFilter`]'s cascade.
///
/// A fixed control rate would blunt very fast dynamics attacks (a sub-millisecond attack moves
/// several dB per sample, so holding or interpolating coefficients across a block softens the
/// leading edge of the transient). Instead the cascade is reused only while the smoothed control
/// value stays within this band of the value it was designed for, and redesigned at audio rate
/// whenever the value has moved at least this far. Fast attacks therefore still redesign every
/// sample, slow releases and steady-state detector jitter mostly reuse the cached cascade, and
/// the applied gain is always within 0.01 dB (≈0.1 % amplitude) of the exact envelope value.
const GAIN_DEADBAND_DB: f64 = 0.01;

/// Real-time filter for the gain-like band types (bell, low/high shelf, tilt) whose gain control
/// may change every sample (dynamics). The coefficient cascade is designed for a control value
/// and cached until the value moves at least [`GAIN_DEADBAND_DB`] away from it, so a constant or
/// slowly moving control value (e.g. dynamics enabled but below threshold, a slow release or
/// detector jitter at rest) costs only the biquad recurrences while fast envelope movement is
/// still tracked at audio rate. No allocation; fixed state arrays.
///
/// With a constant control value the output is identical to the corresponding static band from
/// [`design_band`]. `value` is the gain in dB for bell/shelves and the maximum tilt gain in dB
/// for tilt (clamped to ±12). Only bell/shelf/tilt kinds are valid; for other kinds the filter
/// passes the signal through.
#[derive(Clone, Debug)]
pub struct GainBandFilter {
    kind: BandKind,
    gamma: f64,
    q_user: f64,
    /// Section count for bell (one biquad per order step) and shelf (biquads + optional
    /// first-order).
    sections: usize,
    odd: bool,
    /// Scaled Butterworth section Qs for shelves.
    qs: [f64; MAX_BIQUADS],
    /// Cascade designed for `last_value`, its stage states, and the branch gain (linear gain
    /// `G` for the low shelf; 1 otherwise).
    last_value: Option<f64>,
    stages: [Stage; MAX_BIQUADS],
    count: usize,
    gain: f64,
    states: [StageState; MAX_BIQUADS],
}

impl GainBandFilter {
    pub fn new(params: &BandParams, sample_rate: f64) -> Self {
        let p = params.clamped();
        let order = slope_to_order(p.slope_db_oct);
        let bw = butterworth_qs(order);
        let f = section_q_scale(p.q, bw.len());
        let mut qs = [0.0; MAX_BIQUADS];
        for (i, q) in bw.iter().enumerate().take(MAX_BIQUADS) {
            qs[i] = q * f;
        }
        let sections = match p.kind {
            BandKind::Bell => order,
            BandKind::LowShelf | BandKind::HighShelf => bw.len(),
            _ => 0,
        };
        Self {
            kind: p.kind,
            gamma: warp(p.freq.min(0.49 * sample_rate), sample_rate),
            q_user: p.q,
            sections: sections.min(MAX_BIQUADS),
            odd: order % 2 == 1 && matches!(p.kind, BandKind::LowShelf | BandKind::HighShelf),
            qs,
            last_value: None,
            stages: [Stage::IDENTITY; MAX_BIQUADS],
            count: 0,
            gain: 1.0,
            states: [StageState::default(); MAX_BIQUADS],
        }
    }

    /// Replace the design while keeping filter state when the topology (kind/order layout) is
    /// unchanged. Used while dragging parameter controls with dynamics active so it stays
    /// click-free.
    pub fn set_design_preserving_state(&mut self, params: &BandParams, sample_rate: f64) {
        let new = Self::new(params, sample_rate);
        let same_layout = self.kind == new.kind && self.sections == new.sections && self.odd == new.odd;
        if same_layout {
            let states = self.states;
            *self = new;
            self.states = states;
        } else {
            *self = new;
        }
    }

    pub fn reset(&mut self) {
        self.states = [StageState::default(); MAX_BIQUADS];
    }

    /// Design the stage cascade for `value` unless the cached cascade is still within
    /// [`GAIN_DEADBAND_DB`] of it (the cached cascade is then kept, so the applied gain stays
    /// within that band of the requested value).
    #[inline]
    fn design_value(&mut self, value: f64) {
        if self.last_value.is_some_and(|v| (value - v).abs() < GAIN_DEADBAND_DB) {
            return;
        }
        self.last_value = Some(value);
        self.gain = 1.0;
        let gamma = self.gamma;
        match self.kind {
            BandKind::Bell => {
                let g = 10f64.powf(value / 20.0);
                self.count = bell_stages_into(self.sections.max(1), self.q_user, g, gamma, &mut self.stages);
            }
            BandKind::LowShelf | BandKind::HighShelf => {
                let high = self.kind == BandKind::HighShelf;
                let order = (self.sections * 2 + usize::from(self.odd)).max(1) as f64;
                let g = 10f64.powf(value / 20.0);
                let r = g.powf(1.0 / (2.0 * order));
                for k in 0..self.sections {
                    self.stages[k] = bilinear_stage(shelf_section(self.qs[k], r, high), gamma);
                }
                if self.odd {
                    self.stages[self.sections] = bilinear_stage(shelf_first_order(r, high), gamma);
                }
                self.count = self.sections + usize::from(self.odd);
                if !high {
                    self.gain = g;
                }
            }
            BandKind::Tilt => {
                let (n, proto) = tilt_prototype(value);
                let stage = bilinear_stage(proto, gamma);
                let n = n.min(MAX_BIQUADS);
                for slot in &mut self.stages[..n] {
                    *slot = stage;
                }
                self.count = n;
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
        v * self.gain
    }
}
