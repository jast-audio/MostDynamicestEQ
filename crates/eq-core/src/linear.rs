//! Linear-phase engine primitives: a small self-contained radix-2 FFT, zero-phase FIR design
//! (weighted least squares via conjugate gradients), partitioned overlap-save convolution and the
//! per-sample delta mixers used by linear-phase dynamics.
//!
//! Everything here is dependency-free. Kernels are symmetric (odd length `2·L + 1`) so the causal
//! convolution has a linear phase delay of exactly `L` samples; [`FirConvolver`] additionally
//! buffers one partition hop (`HOP` samples), so its reported latency is `L + HOP`.

use core::f64::consts::PI;

use crate::complex::C;
use crate::params::{BandKind, TILT_MAX_GAIN_DB};

/// Partition hop of the FFT convolution engine. The engine delays every signal by one hop (on
/// top of the kernel's centre delay) while collecting a full partition.
pub const HOP: usize = 64;

/// Scalar "unit gain" of a gain-type band for the affine delta form `H = 1 + (u − 1)·B`.
///
/// For bell/shelves `u = 10^(value/20)` (1 = flat, static gain gives `u0`). For tilt the slope
/// is normalized so `u = 1 + S / 12` (flat at 0 dB/oct, ±12 dB/oct → 0..2).
#[inline]
pub fn gain_control_unit(kind: BandKind, value: f64) -> f64 {
    if kind == BandKind::Tilt {
        // Tilt's scalar is normalized so −12..+12 dB/oct maps to 0..2 with 1 = flat.
        1.0 + value / TILT_MAX_GAIN_DB
    } else {
        10f64.powf(value / 20.0)
    }
}

/// Scale applied to a dynamic linear-phase band's own-band detector tap.
///
/// The affine unit kernel `B = (H − 1) / (u − 1)` reproduces the static response, but for tilt
/// `u − 1` is linear in dB while the magnitude response is exponential, so the kernel's asymptote
/// grows with the static tilt. Scale the detector tap back to the fixed +6 dB reference peak used
/// by minimum-phase dynamics; bell and shelf kernels are already normalized to unity at the peak.
#[inline]
pub fn own_tap_scale(kind: BandKind, value: f64) -> f64 {
    if kind != BandKind::Tilt {
        return 1.0;
    }
    let s = value.abs();
    let ref_peak = 10f64.powf(6.0 / 20.0) - 1.0;
    if s < 1e-6 {
        ref_peak * 20.0 / (12.0 * 10f64.ln())
    } else {
        ref_peak * (s / 12.0) / (10f64.powf(s / 20.0) - 1.0)
    }
}

/// In-place radix-2 complex FFT. `buf.len()` must be a power of two. Forward uses
/// `exp(−i·2π·k·n/N)`; inverse uses the conjugate sign and scales by `1/N`.
pub fn fft(buf: &mut [C], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two(), "FFT length must be a power of two");
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let angle = (if inverse { 2.0 } else { -2.0 }) * PI / len as f64;
        let wlen = C::new(angle.cos(), angle.sin());
        let half = len / 2;
        let mut start = 0usize;
        while start < n {
            let mut w = C::ONE;
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w = w * wlen;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let scale = 1.0 / n as f64;
        for c in buf {
            *c = c.scale(scale);
        }
    }
}

/// Next power of two greater than or equal to `n`.
#[inline]
pub fn next_power_of_two(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// Relative-error floor for the weighted least-squares zero-phase FIR design. Frequencies where
/// the target magnitude is near zero are weighted by `1 / (target² + ε²)`, so deep cuts and
/// stopbands are approximated accurately in relative (dB) terms while passbands stay tight.
const LS_REL_EPS: f64 = 0.01;
/// Maximum conjugate-gradient iterations for the weighted normal equations. Smooth targets
/// converge in a handful of iterations; steep transitions take longer and are capped here.
const LS_MAX_ITERS: usize = 24;

/// Apply the weighted normal operator `Aᵀ W A` of the symmetric zero-phase FIR least-squares
/// problem to the half-kernel `h[0..=half]` (`h[j]` is the tap at centre offset `±j`), writing
/// the gradient-sized result into `out`.
fn zero_phase_normal_apply(h: &[f64], w: &[f64], buf: &mut [C], out: &mut [f64]) {
    let n_fft = buf.len();
    assert!(
        n_fft > 2 * (h.len() - 1),
        "FFT grid must not alias the kernel support"
    );
    buf.fill(C::ZERO);
    buf[0] = C::new(h[0], 0.0);
    for (j, &tap) in h.iter().enumerate().skip(1) {
        buf[j] = C::new(tap, 0.0);
        buf[n_fft - j] = C::new(tap, 0.0);
    }
    fft(buf, false);
    for (b, &wk) in buf.iter_mut().zip(w.iter()) {
        *b = C::new(wk * b.re, 0.0);
    }
    fft(buf, true);
    let n = n_fft as f64;
    out[0] = n * buf[0].re;
    for (j, o) in out.iter_mut().enumerate().skip(1) {
        *o = 2.0 * n * buf[j].re;
    }
}

/// Design a symmetric zero-phase FIR of `2·half + 1` taps from a real (possibly signed)
/// amplitude response `target(freq_hz)`.
///
/// The kernel is the weighted least-squares solution over the symmetric taps: it minimizes
/// `Σ w(f)·(A(f) − target(f))²` on a dense FFT grid with `w = 1 / (target² + ε²)`, using
/// conjugate gradients initialized from the plain rectangular-truncated ideal kernel. This keeps
/// low-frequency and gently sloping targets accurate (the old Blackman–Harris window smeared
/// them heavily in frequency) while still controlling ripple at steep transitions and in deep
/// stopbands. A flat target of 1 yields a unit impulse at the centre tap.
pub fn design_zero_phase_fir(
    half: usize,
    sample_rate: f64,
    target: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let m = 2 * half + 1;
    // N > 2·half keeps the cosine basis over ±half unaliased on the FFT grid.
    let n_fft = next_power_of_two((2 * half + 2).max(1024));
    let fs = sample_rate.max(1.0);

    let mut t = vec![0.0; n_fft];
    let mut w = vec![0.0; n_fft];
    for k in 0..=n_fft / 2 {
        let freq = k as f64 * fs / n_fft as f64;
        let tv = target(freq);
        let wv = 1.0 / (tv * tv + LS_REL_EPS * LS_REL_EPS);
        t[k] = tv;
        w[k] = wv;
        if k > 0 && k < n_fft - k {
            t[n_fft - k] = tv;
            w[n_fft - k] = wv;
        }
    }

    let mut buf = vec![C::ZERO; n_fft];
    let dim = half + 1;

    // Right-hand side b = Aᵀ W T.
    for k in 0..n_fft {
        buf[k] = C::new(w[k] * t[k], 0.0);
    }
    fft(&mut buf, true);
    let n = n_fft as f64;
    let mut b = vec![0.0; dim];
    b[0] = n * buf[0].re;
    for (j, bj) in b.iter_mut().enumerate().skip(1) {
        *bj = 2.0 * n * buf[j].re;
    }

    // Initial guess: the unweighted least-squares solution (rectangular truncation of the ideal
    // impulse response), which is already near-optimal for smooth targets.
    for k in 0..n_fft {
        buf[k] = C::new(t[k], 0.0);
    }
    fft(&mut buf, true);
    let mut h = vec![0.0; dim];
    h[0] = buf[0].re;
    for (j, hj) in h.iter_mut().enumerate().skip(1) {
        *hj = buf[j].re;
    }

    let mut ax = vec![0.0; dim];
    zero_phase_normal_apply(&h, &w, &mut buf, &mut ax);
    let mut r = vec![0.0; dim];
    for j in 0..dim {
        r[j] = b[j] - ax[j];
    }
    let mut p = r.clone();
    let mut ap = vec![0.0; dim];
    let mut rs = dot(&r, &r);
    let rs0 = rs;
    if rs > 1e-30 {
        for _ in 0..LS_MAX_ITERS {
            zero_phase_normal_apply(&p, &w, &mut buf, &mut ap);
            let pap = dot(&p, &ap);
            if pap <= 0.0 {
                break;
            }
            let alpha = rs / pap;
            for j in 0..dim {
                h[j] += alpha * p[j];
                r[j] -= alpha * ap[j];
            }
            let rs_new = dot(&r, &r);
            if rs_new <= rs0 * 1e-8 {
                break;
            }
            let beta = rs_new / rs;
            for j in 0..dim {
                p[j] = r[j] + beta * p[j];
            }
            rs = rs_new;
        }
    }

    let mut kernel = vec![0.0; m];
    kernel[half] = h[0];
    for (j, &tap) in h.iter().enumerate().skip(1) {
        kernel[half + j] = tap;
        kernel[half - j] = tap;
    }
    kernel
}

/// Design a zero-phase FIR from a magnitude target `magnitude(freq_hz)` sampled over the audio
/// band (frequencies are clamped just below Nyquist).
pub fn design_magnitude_fir(
    half: usize,
    sample_rate: f64,
    magnitude: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let fs = sample_rate.max(1.0);
    design_zero_phase_fir(half, fs, |f| magnitude(f.clamp(1.0, 0.4999 * fs)))
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Zero-phase amplitude response of a symmetric zero-phase kernel `kernel` (centre assumed at
/// `(len − 1) / 2`) at `freq_hz`. The phase factor is removed, so the result is real and may be
/// signed.
pub fn zero_phase_response(kernel: &[f64], freq_hz: f64, sample_rate: f64) -> f64 {
    let half = (kernel.len().saturating_sub(1)) / 2;
    let w = 2.0 * PI * freq_hz / sample_rate.max(1.0);
    let mut acc = 0.0;
    for (m, &h) in kernel.iter().enumerate() {
        acc += h * (w * (m as f64 - half as f64)).cos();
    }
    acc
}

/// Zero-phase magnitude in dB of `kernel` at `freq_hz`.
pub fn zero_phase_response_db(kernel: &[f64], freq_hz: f64, sample_rate: f64) -> f64 {
    20.0 * zero_phase_response(kernel, freq_hz, sample_rate)
        .abs()
        .max(1e-300)
        .log10()
}

/// Delay line used to align dry/fullband references with the convolver output.
#[derive(Clone, Debug)]
pub struct DelayLine {
    buf: Vec<f64>,
    pos: usize,
}

impl DelayLine {
    pub fn new(len: usize) -> Self {
        let len = len.max(1);
        Self {
            buf: vec![0.0; len],
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Push `x` and return the sample from `len` calls ago.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.buf[self.pos];
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == self.buf.len() {
            self.pos = 0;
        }
        y
    }
}

/// Single-channel blocked FFT convolution with a fixed causal kernel (usually a symmetric
/// zero-phase kernel centred at `L`).
///
/// Uniform partitioned overlap-save: input/output are grouped into hops of `hop` samples, each
/// block is transformed with FFT size `2·hop`, multiplied against the kernel partitions and
/// accumulated across the partition history. The engine buffers one full hop before emitting a
/// processed block. Combined latency:
/// `(kernel.len() − 1) / 2 + hop` samples. All buffers are allocated in [`FirConvolver::new`];
/// processing does not allocate.
#[derive(Clone, Debug)]
pub struct FirConvolver {
    hop: usize,
    n_fft: usize,
    kernel_specs: Vec<Vec<C>>,
    history: Vec<Vec<C>>,
    hist_pos: usize,
    prev_in: Vec<f64>,
    in_buf: Vec<f64>,
    in_len: usize,
    cur_out: Vec<f64>,
    cur_pos: usize,
    pending: Vec<f64>,
    pending_valid: bool,
    acc: Vec<C>,
}

impl FirConvolver {
    /// Build a convolver for `kernel` with partition hop `hop` (power of two). `kernel[0]` is
    /// the first causal tap.
    pub fn new(kernel: &[f64], hop: usize) -> Self {
        assert!(hop.is_power_of_two(), "hop must be a power of two");
        let n_fft = 2 * hop;
        let partitions = kernel.len().div_ceil(hop).max(1);
        let kernel_specs = Self::kernel_specs(kernel, hop, partitions);

        Self {
            hop,
            n_fft,
            kernel_specs,
            history: vec![vec![C::ZERO; n_fft]; partitions],
            hist_pos: 0,
            prev_in: vec![0.0; hop],
            in_buf: vec![0.0; hop],
            in_len: 0,
            cur_out: vec![0.0; hop],
            cur_pos: 0,
            pending: vec![0.0; hop],
            pending_valid: false,
            acc: vec![C::ZERO; n_fft],
        }
    }

    fn kernel_specs(kernel: &[f64], hop: usize, partitions: usize) -> Vec<Vec<C>> {
        let n_fft = 2 * hop;
        let mut kernel_specs = Vec::with_capacity(partitions);
        for k in 0..partitions {
            let mut td = vec![C::ZERO; n_fft];
            for (i, slot) in td.iter_mut().take(hop).enumerate() {
                let idx = k * hop + i;
                if idx < kernel.len() {
                    *slot = C::new(kernel[idx], 0.0);
                }
            }
            fft(&mut td, false);
            kernel_specs.push(td);
        }
        kernel_specs
    }

    /// Replace the kernel while keeping the convolution history/state. Only valid when the new
    /// kernel has the same length as the old one (same partition count).
    pub fn replace_kernel(&mut self, kernel: &[f64]) {
        let partitions = self.kernel_specs.len();
        assert_eq!(
            kernel.len().div_ceil(self.hop).max(1),
            partitions,
            "replace_kernel requires the same kernel length"
        );
        self.kernel_specs = Self::kernel_specs(kernel, self.hop, partitions);
    }

    /// Number of future `process` calls until a kernel replaced via [`Self::replace_kernel`]
    /// first affects the returned output.
    pub fn calls_until_kernel_change(&self) -> usize {
        self.hop - self.in_len
    }

    pub fn reset(&mut self) {
        for h in &mut self.history {
            h.fill(C::ZERO);
        }
        self.hist_pos = 0;
        self.prev_in.fill(0.0);
        self.in_buf.fill(0.0);
        self.in_len = 0;
        self.cur_out.fill(0.0);
        self.cur_pos = 0;
        self.pending.fill(0.0);
        self.pending_valid = false;
        self.acc.fill(C::ZERO);
    }

    #[inline]
    fn compute_block(&mut self) {
        // X_j = FFT([previous block, current block]) (overlap-save window).
        {
            let spec = &mut self.history[self.hist_pos];
            for i in 0..self.hop {
                spec[i] = C::new(self.prev_in[i], 0.0);
                spec[self.hop + i] = C::new(self.in_buf[i], 0.0);
            }
            fft(spec, false);
        }

        // Accumulate Σ_k X_{j−k} · H_k.
        self.acc.fill(C::ZERO);
        let parts = self.kernel_specs.len();
        let n = self.n_fft;
        for k in 0..parts {
            let idx = (self.hist_pos + parts - (k % parts)) % parts;
            let x = &self.history[idx];
            let h = &self.kernel_specs[k];
            for b in 0..n {
                self.acc[b] = self.acc[b] + x[b] * h[b];
            }
        }
        fft(&mut self.acc, true);
        for i in 0..self.hop {
            self.pending[i] = self.acc[self.hop + i].re;
        }
        self.pending_valid = true;
        self.prev_in.copy_from_slice(&self.in_buf);
        self.hist_pos = (self.hist_pos + 1) % parts;
        self.in_len = 0;
    }

    /// Process one sample. Output corresponds to the input delayed by the kernel centre plus one
    /// hop. Does not allocate.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.in_buf[self.in_len] = x;
        self.in_len += 1;
        if self.in_len == self.hop {
            self.compute_block();
        }

        // Emit the previous completed block; this is the one-hop output buffering.
        let out = self.cur_out[self.cur_pos];
        self.cur_pos += 1;
        if self.cur_pos == self.hop {
            self.cur_pos = 0;
            if self.pending_valid {
                std::mem::swap(&mut self.cur_out, &mut self.pending);
                self.pending_valid = false;
            } else {
                self.cur_out.fill(0.0);
            }
        }
        out
    }
}

/// Stereo pair of [`FirConvolver`]s with identical kernels plus a short linear crossfade when the
/// kernel is replaced (same kernel length only; a length change resets the state).
#[derive(Clone, Debug)]
pub struct StereoConvolver {
    hop: usize,
    half: usize,
    current: [FirConvolver; 2],
    previous: Option<[FirConvolver; 2]>,
    fade_pos: [usize; 2],
    /// Samples to let the new kernel propagate through the shared convolution pipeline before
    /// starting the crossfade (during this wait old and new outputs are identical).
    fade_wait: [usize; 2],
    fade_len: usize,
}

fn stereo_convolvers(kernel: &[f64], hop: usize) -> [FirConvolver; 2] {
    let c0 = FirConvolver::new(kernel, hop);
    let c1 = c0.clone();
    [c0, c1]
}

impl StereoConvolver {
    pub fn new(kernel: &[f64], hop: usize) -> Self {
        let half = kernel.len().saturating_sub(1) / 2;
        Self {
            hop,
            half,
            current: stereo_convolvers(kernel, hop),
            previous: None,
            fade_pos: [0; 2],
            fade_wait: [0; 2],
            fade_len: (2 * hop).max(64),
        }
    }

    pub fn latency_samples(&self) -> usize {
        self.half + self.hop
    }

    pub fn half(&self) -> usize {
        self.half
    }

    pub fn reset(&mut self) {
        for c in &mut self.current {
            c.reset();
        }
        if let Some(prev) = &mut self.previous {
            for c in prev {
                c.reset();
            }
        }
        self.fade_pos = [0; 2];
        self.fade_wait = [0; 2];
    }

    /// Replace the kernel. Same length/kernel-centre: both the old and the new kernel share the
    /// same convolution history and crossfade over two hops. Different length: reset both
    /// channels (latency changes anyway).
    pub fn set_kernel(&mut self, kernel: &[f64]) {
        let half = kernel.len().saturating_sub(1) / 2;
        if half == self.half {
            let old = self.current.clone();
            for c in &mut self.current {
                c.replace_kernel(kernel);
            }
            self.previous = Some(old);
            self.fade_pos = [0; 2];
            let wait0 = self.current[0].calls_until_kernel_change();
            let wait1 = self.current[1].calls_until_kernel_change();
            self.fade_wait = [wait0, wait1];
        } else {
            self.half = half;
            self.current = stereo_convolvers(kernel, self.hop);
            self.previous = None;
            self.fade_pos = [0; 2];
            self.fade_wait = [0; 2];
        }
    }

    #[inline]
    pub fn process(&mut self, ch: usize, x: f64) -> f64 {
        let ch = ch & 1;
        let new_out = self.current[ch].process(x);
        let Some(prev) = &mut self.previous else {
            return new_out;
        };
        if self.fade_wait[ch] > 0 {
            let _ = prev[ch].process(x);
            self.fade_wait[ch] -= 1;
            return new_out;
        }
        let pos = self.fade_pos[ch];
        if pos >= self.fade_len {
            return new_out;
        }
        let old_out = prev[ch].process(x);
        let t = (pos + 1) as f64 / (self.fade_len + 1) as f64;
        self.fade_pos[ch] = pos + 1;
        old_out + (new_out - old_out) * t
    }
}

// ---------------------------------------------------------------------------------------------
// Delta mixers (linear-phase dynamics, section 2.3)
// ---------------------------------------------------------------------------------------------

/// Gain-type linear-phase band output from the delayed dry signal and the filtered unit kernel:
/// `y = x_del + (u − 1)·(B∗x)`.
#[inline]
pub fn gain_delta_mix(x_delayed: f64, bx: f64, unit_gain: f64) -> f64 {
    x_delayed + (unit_gain - 1.0) * bx
}
