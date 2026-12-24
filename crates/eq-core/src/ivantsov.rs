//! Decramped IIR filter design, ported/adapted from Yuriy Ivantsov's `ivantsov-filters`.
//!
//! Source: <https://github.com/yIvantsov/ivantsov-filters> (`filters.h`), MIT License.
//! Papers: Yuriy Ivantsov, "On the ideal bilinear and biquadratic digital filter" and
//! "On the state space of a linear digital filter".
//!
//! Original code copyright (c) 2025-2026 Yuriy Ivantsov:
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy of this software
//! and associated documentation files (the "Software"), to deal in the Software without
//! restriction, including without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
//! Software is furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all copies or
//! substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
//! BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
//! NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
//! DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
//! FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//!
//! This port keeps the closed-form coefficient design and converts each section to the common
//! transposed direct form II [`Stage`] used by the rest of `eq-core`. The allowed correction modes
//! and per-type choices live in [`crate::proto`].

use core::f64::consts::PI;

use crate::design::Stage;

const SQRT2: f64 = core::f64::consts::SQRT_2;

/// Filter kinds needed by the plugin. Ivantsov's library also has all-pass/band-pass/band-stop,
/// which are not exposed here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FilterKind {
    LowPass,
    HighPass,
    LowShelf,
    HighShelf,
    /// Ivantsov's band-shelf (bell/peaking). Requires an even physical `Order`.
    BandShelf,
}

impl FilterKind {
    fn is_shelf(self) -> bool {
        matches!(
            self,
            FilterKind::LowShelf | FilterKind::HighShelf | FilterKind::BandShelf
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Correction {
    /// Adjust `w` (cutoff mapping) with the free `sigma` fixed at its default.
    Omega,
    /// Pin the cutoff by adjusting `sigma` with `w` untouched.
    Sigma,
}

/// `section<N>(x)` for non-band and band-shelf types (port of `filters.h`).
fn section(kind: FilterKind, order: usize, w: f64, n: usize, x: f64) -> (f64, f64) {
    let band = kind == FilterKind::BandShelf;
    if order == 2 || (band && 2 * n + 1 == order / 2) {
        return (w, x);
    }
    if band {
        let s = x * (PI * (2 * n + 1) as f64 / order as f64).sin();
        let d = 1.0 + x * x;
        let inner = (d * d - 4.0 * s * s).max(0.0);
        let u = ((d + inner.sqrt()) * 0.5).sqrt();
        let radius = u + (u * u - 1.0).max(0.0).sqrt();
        let wn = if n < order / 4 {
            w / radius
        } else {
            w * radius
        };
        return (wn, s / u);
    }
    // Non-band odd-aware Butterworth section (order 2 is handled above).
    let zeta_n = (PI * (2 * n + 1 - order % 2) as f64 / (2 * order) as f64).cos();
    let scale = if n + 1 == order.div_ceil(2) {
        x * SQRT2
    } else {
        1.0
    };
    (w, zeta_n * scale)
}

/// `vk(t, u)` helper from the reference implementation.
#[inline]
fn vk(t: f64, u: f64, sigma: f64) -> (f64, f64) {
    let sigma_sq = sigma * sigma;
    let k = t * (u + u) - t;
    ((t * t + sigma_sq * (k + k + sigma_sq)).sqrt(), k + sigma_sq)
}

/// Convert an Ivantsov second-order section's internal `b[0..4]` to a DF2T [`Stage`].
fn biquad_stage(kind: FilterKind, b0: f64, b1: f64, b2: f64, b3: f64, gain: f64) -> Stage {
    let a11 = 1.0 - b0;
    let a12 = -b0 * b1;
    let a21 = b1 * b0;
    let a22 = -1.0 + b1 * b1 * b0;
    let bv0 = b0;
    let bv1 = -b1 * b0;
    let no_z0 = matches!(kind, FilterKind::HighPass);
    let (mut c0, mut c1) = if no_z0 {
        (-b3 * b0, b2 - b3 * b0 * b1)
    } else {
        (1.0 - b3 * b0, b2 - b3 * b0 * b1)
    };
    let mut d = b3 * b0;
    if kind == FilterKind::LowShelf {
        let g2 = gain * gain;
        c0 *= g2;
        c1 *= g2;
        d *= g2;
    }
    let tr = a11 + a22;
    let det = a11 * a22 - a12 * a21;
    let n2 = d;
    let n1 = -d * tr + c0 * bv0 + c1 * bv1;
    let n0 = d * det - c0 * bv0 * a22 - c1 * bv1 * a11 + c0 * bv1 * a12 + c1 * bv0 * a21;
    Stage {
        b0: n2,
        b1: n1,
        b2: n0,
        a1: -tr,
        a2: det,
    }
}

/// Convert an Ivantsov first-order section's internal `b0,b1` to a DF2T [`Stage`].
fn first_order_stage(kind: FilterKind, b0: f64, b1: f64, gain: f64) -> Stage {
    let a = 1.0 - b0;
    let bv = b0;
    let mut c = if kind == FilterKind::HighPass {
        0.0
    } else {
        1.0
    } - b1 * b0;
    let mut d = b1 * b0;
    if kind == FilterKind::LowShelf {
        c *= gain;
        d *= gain;
    }
    Stage {
        b0: d,
        b1: c * bv - d * a,
        b2: 0.0,
        a1: -a,
        a2: 0.0,
    }
}

/// Design `order`-th-degree decramped filter of `kind` and write its stages into `out`.
///
/// `order` is the **physical/degree order** as in Ivantsov's `Order` template parameter:
/// - LP/HP/shelves: 1..=16 (`order` biquads/first-order sections count = `(order+1)/2`)
/// - BandShelf: even physical order; our bell order `N` maps to `Order = 2*N`.
///
/// Returns the number of stages written. `out` must have capacity for `(order+1)/2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stages_into(
    kind: FilterKind,
    order: usize,
    sample_rate: f64,
    freq: f64,
    q: f64,
    gain_db: f64,
    correction: Correction,
    out: &mut [Stage],
) -> usize {
    if order == 0 || out.is_empty() {
        return 0;
    }
    if kind == FilterKind::BandShelf && !order.is_multiple_of(2) {
        return 0;
    }
    let fs = sample_rate.max(1.0);
    let fc = freq.clamp(1.0e-6, 0.49 * fs);
    let mut w = fs / (PI * fc);
    let zeta = 1.0 / (2.0 * q.max(1.0e-9));
    let mut sigma = 2.0 / PI;
    let ctg = 1.0 / (1.0 / w).tan();
    match correction {
        Correction::Omega => w = (sigma * sigma + ctg * ctg).sqrt(),
        Correction::Sigma => sigma = (w * w - ctg * ctg).max(0.0).sqrt(),
    }
    let gain = if kind.is_shelf() {
        (10f64.powf(gain_db / 20.0)).powf(1.0 / order as f64)
    } else {
        1.0
    };
    let mut count = 0usize;

    // First-order section for odd non-band orders (band-shelf is always even).
    if order % 2 == 1 {
        let v6 = |t: f64| (t + sigma * sigma).sqrt();
        let (b0, b1) = match kind {
            FilterKind::HighShelf => (
                2.0 / (1.0 + v6(w * w / gain)),
                (1.0 + v6(w * w * gain)) * 0.5,
            ),
            FilterKind::LowShelf => (
                2.0 / (1.0 + v6(w * w * gain)),
                (1.0 + v6(w * w / gain)) * 0.5,
            ),
            FilterKind::LowPass => (2.0 / (1.0 + v6(w * w)), (1.0 + sigma) * 0.5),
            FilterKind::HighPass => (2.0 / (1.0 + v6(w * w)), w * 0.5),
            FilterKind::BandShelf => unreachable!("band-shelf has even order"),
        };
        out[count] = first_order_stage(kind, b0, b1, gain);
        count += 1;
    }

    let first_section = order % 2;
    let n_sections = order.div_ceil(2);
    for n in first_section..n_sections {
        let x_param = if kind == FilterKind::BandShelf {
            zeta / gain
        } else {
            zeta
        };
        let (wn, zn) = section(kind, order, w, n, x_param);
        let w_sq = wn * wn;
        let sigma_sq = sigma * sigma;
        let zeta_sq = zn * zn;
        let (v, k) = match kind {
            FilterKind::LowShelf => vk(w_sq * gain, zeta_sq, sigma),
            FilterKind::HighShelf => vk(w_sq / gain, zeta_sq, sigma),
            _ => vk(w_sq, zeta_sq, sigma),
        };
        let b0 = 2.0 / (1.0 + (2.0 * (k + v)).sqrt() + v);
        let b1 = v.sqrt();
        let (v_a, k_a) = match kind {
            FilterKind::BandShelf => {
                let (wa, za) = section(kind, order, w, n, zeta * gain);
                vk(wa * wa, za * za, sigma)
            }
            FilterKind::LowShelf => vk(w_sq / gain, zeta_sq, sigma),
            FilterKind::HighShelf => vk(w_sq * gain, zeta_sq, sigma),
            _ => (v, k),
        };
        let b2 = match kind {
            FilterKind::HighPass => w_sq / b1,
            FilterKind::LowPass => sigma_sq / b1,
            FilterKind::LowShelf | FilterKind::HighShelf | FilterKind::BandShelf => v_a / b1,
        };
        let b3 = match kind {
            FilterKind::HighPass => w_sq * 0.5,
            FilterKind::LowPass => (1.0 + sigma) * (1.0 + sigma) * 0.5,
            FilterKind::LowShelf | FilterKind::HighShelf | FilterKind::BandShelf => {
                (1.0 + (2.0 * (k_a + v_a)).sqrt() + v_a) * 0.5
            }
        };
        out[count] = biquad_stage(kind, b0, b1, b2, b3, gain);
        count += 1;
    }
    count
}
