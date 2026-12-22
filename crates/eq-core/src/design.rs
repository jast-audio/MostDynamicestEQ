//! Second-order / first-order digital stages, branches and analytic response evaluation.
//!
//! A band is a sum of parallel branches. Each branch is a cascade of stages with a scalar gain:
//!
//! ```text
//! H_band(z) = Σ_b gain_b · Π_s (b0 + b1 z⁻¹ + b2 z⁻²) / (1 + a1 z⁻¹ + a2 z⁻²)
//! ```
//!
//! Audio processing (`process.rs`) and the curve preview use exactly the same structure.

use core::f64::consts::PI;

use crate::complex::C;

/// Transposed direct form II state of one [`Stage`] (two delay elements, or only `s1` for a
/// first-order section whose `b2`/`a2` are zero).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageState {
    s1: f64,
    s2: f64,
}

/// One biquad (or first-order section when the `b2`/`a2` terms are zero).
///
/// Transposed direct form II:
/// `y = b0 x + s1; s1 = b1 x − a1 y + s2; s2 = b2 x − a2 y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Stage {
    pub const IDENTITY: Stage = Stage {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    #[inline]
    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    /// Run one sample through this section. The single implementation of the transposed direct
    /// form II recurrence used by every filter in the core (band processors, gain-variable
    /// dynamics filters and weighting filters).
    #[inline(always)]
    pub fn process(&self, state: &mut StageState, x: f64) -> f64 {
        let y = self.b0 * x + state.s1;
        state.s1 = self.b1 * x - self.a1 * y + state.s2;
        state.s2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Complex response of the stage at `z⁻¹ = z1`.
    #[inline]
    pub fn response(&self, z1: C, z2: C) -> C {
        let num = C::new(self.b0, 0.0) + z1.scale(self.b1) + z2.scale(self.b2);
        let den = C::ONE + z1.scale(self.a1) + z2.scale(self.a2);
        num / den
    }

    /// Poles of the stage as complex numbers; empty when the section has no finite poles
    /// (a pure FIR stage would give `a1 = a2 = 0`, which we fold into the b-coefficients).
    pub fn poles(&self) -> [Option<C>; 2] {
        // z² + a1 z + a2 = 0
        if self.a1 == 0.0 && self.a2 == 0.0 {
            return [None, None];
        }
        let disc = self.a1 * self.a1 - 4.0 * self.a2;
        if disc >= 0.0 {
            let s = disc.sqrt();
            [
                Some(C::new((-self.a1 + s) * 0.5, 0.0)),
                Some(C::new((-self.a1 - s) * 0.5, 0.0)),
            ]
        } else {
            let s = (-disc).sqrt();
            [
                Some(C::new(-self.a1 * 0.5, s * 0.5)),
                Some(C::new(-self.a1 * 0.5, -s * 0.5)),
            ]
        }
    }

    /// True when every pole is strictly inside the unit circle.
    pub fn is_stable(&self) -> bool {
        self.poles()
            .iter()
            .flatten()
            .all(|p| p.norm() < 1.0 - 1e-12)
    }

    /// Direct-form stability test for a monic second-order polynomial (Jury criterion).
    pub fn is_strictly_stable(&self) -> bool {
        (self.a2.abs() < 1.0 - 1e-12) && (self.a1.abs() < 1.0 + self.a2 - 1e-12)
    }
}

/// A cascade of stages with an overall gain.
#[derive(Clone, Debug, PartialEq)]
pub struct Branch {
    pub gain: f64,
    pub stages: Vec<Stage>,
}

impl Branch {
    pub fn new(gain: f64, stages: Vec<Stage>) -> Self {
        Self { gain, stages }
    }

    pub fn direct(gain: f64) -> Self {
        Self {
            gain,
            stages: Vec::new(),
        }
    }

    /// Complex response of the branch at `z⁻¹ = z1`.
    pub fn response(&self, z1: C) -> C {
        let z2 = z1 * z1;
        let mut h = C::new(self.gain, 0.0);
        for st in &self.stages {
            h = h * st.response(z1, z2);
        }
        h
    }

    /// True when every stage satisfies the direct-form stability criterion (Jury test).
    pub fn is_stable(&self) -> bool {
        self.stages.iter().all(|s| s.is_strictly_stable())
    }
}

/// A complete band: parallel sum of branches.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct BandDesign {
    pub branches: Vec<Branch>,
}

impl BandDesign {
    /// Complex response of one branch at `z⁻¹ = z1`.
    pub fn response_z(&self, z1: C) -> C {
        let mut h = C::ZERO;
        for b in &self.branches {
            h = h + b.response(z1);
        }
        h
    }

    /// Complex response at a frequency in Hz.
    pub fn response(&self, freq: f64, sample_rate: f64) -> C {
        let w = 2.0 * PI * freq / sample_rate;
        self.response_z(C::new(w.cos(), -w.sin()))
    }

    /// Magnitude response in dB.
    pub fn response_db(&self, freq: f64, sample_rate: f64) -> f64 {
        self.response(freq, sample_rate).db()
    }

    pub fn is_stable(&self) -> bool {
        self.branches.iter().all(|b| b.is_stable())
    }

    pub fn stage_count(&self) -> usize {
        self.branches.iter().map(|b| b.stages.len()).sum()
    }
}

// ---------------------------------------------------------------------------------------------
// Analog prototype → digital stage
// ---------------------------------------------------------------------------------------------

/// Analog prototype section in ascending powers of the prototype variable `p`:
/// `(n0 + n1 p + n2 p²) / (d0 + d1 p + d2 p²)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalogStage {
    pub num: [f64; 3],
    pub den: [f64; 3],
}

impl AnalogStage {
    pub const fn new(num: [f64; 3], den: [f64; 3]) -> Self {
        Self { num, den }
    }

    /// `H(1/p)`: reverse numerator and denominator coefficients, then cancel any common power
    /// of `p`. First-order sections create a common factor `p` under reversal; leaving it in
    /// would add a pole-zero pair at `z = 1` that is numerically fragile.
    pub fn highpass(self) -> Self {
        let [n0, n1, n2] = self.num;
        let [d0, d1, d2] = self.den;
        let mut num = [n2, n1, n0];
        let mut den = [d2, d1, d0];
        while num[0] == 0.0 && den[0] == 0.0 && (num[1] != 0.0 || den[1] != 0.0) {
            num = [num[1], num[2], 0.0];
            den = [den[1], den[2], 0.0];
        }
        Self { num, den }
    }

    /// `H(p·c)` scaling of the prototype frequency axis: multiplies coefficient of `p^k` by `c^k`.
    pub fn scaled(self, c: f64) -> Self {
        let [n0, n1, n2] = self.num;
        let [d0, d1, d2] = self.den;
        Self {
            num: [n0, n1 * c, n2 * c * c],
            den: [d0, d1 * c, d2 * c * c],
        }
    }
}

/// Bilinear transform of an analog prototype section with prewarping.
///
/// Substitutes `p = (1/γ)·(1 − z⁻¹)/(1 + z⁻¹)`, so the prototype point `|p| = 1` (a normalized
/// corner) lands on the digital frequency `f` with `γ = tan(π f / fs)`. This is the single place
/// where decramping happens; a stronger mapping can replace the body later without touching the
/// prototype builders or the processing code.
pub fn bilinear_stage(a: AnalogStage, gamma: f64) -> Stage {
    let ig = 1.0 / gamma;
    let ig2 = ig * ig;

    let [n0, n1, n2] = a.num;
    let [d0, d1, d2] = a.den;

    // (1 − z⁻¹)², (1 − z⁻¹)(1 + z⁻¹), (1 + z⁻¹)² expanded in powers of z⁻¹.
    let bn0 = n2 * ig2 + n1 * ig + n0;
    let bn1 = -2.0 * n2 * ig2 + 2.0 * n0;
    let bn2 = n2 * ig2 - n1 * ig + n0;

    let ad0 = d2 * ig2 + d1 * ig + d0;
    let ad1 = -2.0 * d2 * ig2 + 2.0 * d0;
    let ad2 = d2 * ig2 - d1 * ig + d0;

    let inv = 1.0 / ad0;

    // First-order prototypes (n2 = d2 = 0) produce an exact common factor (1 + z⁻¹) in numerator
    // and denominator. Cancel it analytically: otherwise the pole at z = −1 shows up as a
    // borderline-stable mode and the direct form loses precision near Nyquist.
    if n2 == 0.0 && d2 == 0.0 {
        return Stage {
            b0: bn0 * inv,
            b1: bn2 * inv,
            b2: 0.0,
            a1: ad2 * inv,
            a2: 0.0,
        };
    }

    Stage {
        b0: bn0 * inv,
        b1: bn1 * inv,
        b2: bn2 * inv,
        a1: ad1 * inv,
        a2: ad2 * inv,
    }
}

/// Convert a list of analog stages into digital stages for the same prewarped mapping.
pub fn bilinear_cascade(stages: &[AnalogStage], gamma: f64) -> Vec<Stage> {
    stages.iter().map(|&a| bilinear_stage(a, gamma)).collect()
}
