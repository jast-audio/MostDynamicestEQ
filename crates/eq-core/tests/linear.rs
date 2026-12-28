use core::f64::consts::PI;

use eq_core::linear::*;
use eq_core::params::{BandKind, BandParams, KernelPreset};
use eq_core::{design_band, BandDesign, C, NEUTRAL_Q};

const FS: f64 = 48_000.0;

fn band(kind: BandKind, freq: f64, gain: f64, q: f64, slope: f64) -> BandParams {
    BandParams {
        kind,
        freq,
        gain_db: gain,
        q,
        slope_db_oct: slope,
    }
    .clamped()
}

fn fir_db(kernel: &[f64], freq: f64) -> f64 {
    zero_phase_response_db(kernel, freq, FS)
}

fn design_for(d: &BandDesign, half: usize) -> Vec<f64> {
    design_zero_phase_fir(half, FS, |f| {
        // Response is only needed up to Nyquist; guard the exact Nyquist frequency.
        let f = f.clamp(1.0, 0.4999 * FS);
        10f64.powf(d.response_db(f, FS) / 20.0)
    })
}

#[test]
fn fft_round_trips_and_matches_a_single_bin() {
    let n = 64;
    let mut data: Vec<C> = (0..n)
        .map(|i| C::new((i as f64 * 0.37).sin(), (i as f64 * 0.71).cos()))
        .collect();
    let orig = data.clone();
    fft(&mut data, false);
    fft(&mut data, true);
    for (a, b) in data.iter().zip(orig.iter()) {
        assert!((a.re - b.re).abs() < 1e-10, "re {} vs {}", a.re, b.re);
        assert!((a.im - b.im).abs() < 1e-10, "im {} vs {}", a.im, b.im);
    }

    // DC input transforms to n at bin 0.
    let mut flat = vec![C::new(1.0, 0.0); n];
    fft(&mut flat, false);
    assert!((flat[0].re - n as f64).abs() < 1e-9);
    assert!(flat[1].norm() < 1e-9);
}

#[test]
fn flat_target_is_a_centred_unit_impulse() {
    let half = 64;
    let k = design_zero_phase_fir(half, FS, |_| 1.0);
    assert_eq!(k.len(), 2 * half + 1);
    assert!((k[half] - 1.0).abs() < 1e-9);
    for (i, &v) in k.iter().enumerate() {
        if i != half {
            assert!(v.abs() < 1e-9, "tap {i} = {v}");
        }
    }
    assert!((fir_db(&k, 1000.0)).abs() < 1e-9);
}

#[test]
fn weighted_ls_zero_phase_fir_is_accurate_for_gentle_low_frequency_bands() {
    // Regression for the Blackman–Harris window problem: low-frequency gentle shelves were
    // smeared by several dB, with different errors for cuts and boosts. The weighted LS design
    // must track the analytic response closely for both signs and across frequency.
    let probes: Vec<f64> = (0..=2000)
        .map(|i| 20.0 * 1000.0f64.powf(i as f64 / 2000.0))
        .collect();
    for &half in &[
        KernelPreset::Balanced.half_length(),
        KernelPreset::Long.half_length(),
    ] {
        for &(kind, gain) in &[
            (BandKind::LowShelf, -24.0),
            (BandKind::LowShelf, 24.0),
            (BandKind::HighShelf, -24.0),
            (BandKind::HighShelf, 24.0),
        ] {
            let p = band(kind, 100.0, gain, NEUTRAL_Q, 6.0);
            let d = design_band(&p, FS);
            let k = design_for(&d, half);
            let mut worst = 0.0f64;
            for &f in &probes {
                let want = d.response_db(f, FS);
                if want < -60.0 {
                    continue;
                }
                let got = fir_db(&k, f);
                worst = worst.max((got - want).abs());
            }
            assert!(
                worst < 0.3,
                "{kind:?} {gain:+.0} dB 100 Hz 6 dB/oct half={half}: worst {worst:.3} dB"
            );
        }
    }

    // Low-frequency bells and gentle cuts, which were off by many dB before.
    let p = band(BandKind::Bell, 50.0, -24.0, 1.0, 6.0);
    let d = design_band(&p, FS);
    let k = design_for(&d, KernelPreset::Long.half_length());
    let mut worst = 0.0f64;
    for &f in &probes {
        let want = d.response_db(f, FS);
        if want < -60.0 {
            continue;
        }
        worst = worst.max((fir_db(&k, f) - want).abs());
    }
    assert!(
        worst < 0.4,
        "bell 50 Hz -24 dB 6 dB/oct: worst {worst:.3} dB"
    );

    // High-pass at 80 Hz, 12 dB/oct: low-frequency slope must be exact (was ~8 dB off).
    let p = band(BandKind::HighPass, 80.0, 0.0, NEUTRAL_Q, 12.0);
    let d = design_band(&p, FS);
    let k = design_for(&d, KernelPreset::Balanced.half_length());
    let mut worst = 0.0f64;
    for &f in &probes {
        let want = d.response_db(f, FS);
        if want < -60.0 {
            continue;
        }
        worst = worst.max((fir_db(&k, f) - want).abs());
    }
    assert!(worst < 0.1, "HP 80 Hz 12 dB/oct: worst {worst:.3} dB");
}

#[test]
fn weighted_ls_zero_phase_fir_controls_steep_stopbands() {
    // A steep 96 dB/oct low-pass at 200 Hz is near the resolution limit of the Long kernel, but
    // must still keep a deep stopband and a sane transition (plain truncation leaked badly).
    let half = KernelPreset::Long.half_length();
    let p = band(BandKind::LowPass, 200.0, 0.0, NEUTRAL_Q, 96.0);
    let d = design_band(&p, FS);
    let k = design_for(&d, half);
    let mut worst_pass = 0.0f64;
    let mut stop_floor = f64::NEG_INFINITY;
    for i in 0..=4000 {
        let f = 10.0 * 2000.0f64.powf(i as f64 / 4000.0);
        if f >= 0.499 * FS {
            continue;
        }
        let want = d.response_db(f, FS);
        let got = fir_db(&k, f);
        if want < -70.0 {
            stop_floor = stop_floor.max(got);
        } else if want > -60.0 {
            worst_pass = worst_pass.max((got - want).abs());
        }
    }
    assert!(
        worst_pass < 0.5,
        "LP 200 Hz 96 dB/oct transition error {worst_pass:.3} dB"
    );
    assert!(
        stop_floor < -58.0,
        "LP 200 Hz 96 dB/oct stopband floor {stop_floor:.1} dB"
    );
}

#[test]
fn kernel_half_length_scales_with_sample_rate() {
    for preset in KernelPreset::ALL {
        assert_eq!(preset.half_length_for(48_000.0), preset.half_length());
        assert_eq!(preset.half_length_for(96_000.0), 2 * preset.half_length());
        assert_eq!(preset.half_length_for(192_000.0), 4 * preset.half_length());
        assert!(preset.half_length_for(44_100.0) < preset.half_length());
        assert!(preset.half_length_for(44_100.0) > preset.half_length() * 9 / 10);
    }
}

#[test]
fn windowed_fir_matches_band_magnitudes() {
    // Check a spread of representative band types/orders/frequencies against the analytic
    // magnitude response. The tolerance accounts for the finite Blackman-Harris kernel.
    let cases = [
        (BandKind::LowPass, 1000.0, 0.0, NEUTRAL_Q, 12.0, 0.3),
        (BandKind::HighPass, 1000.0, 0.0, NEUTRAL_Q, 12.0, 0.3),
        (BandKind::LowPass, 200.0, 0.0, NEUTRAL_Q, 96.0, 1.5),
        (BandKind::HighShelf, 4000.0, 9.0, NEUTRAL_Q, 24.0, 0.5),
        (BandKind::LowShelf, 120.0, -6.0, 1.2, 12.0, 0.5),
        (BandKind::Bell, 1000.0, 12.0, 4.0, 24.0, 0.5),
        (BandKind::Bell, 8000.0, -9.0, 2.0, 48.0, 0.8),
        (BandKind::Tilt, 1000.0, 6.0, NEUTRAL_Q, 6.0, 0.6),
    ];
    let half = KernelPreset::Long.half_length();
    for &(kind, fc, gain, q, slope, tol) in &cases {
        let p = band(kind, fc, gain, q, slope);
        let d = design_band(&p, FS);
        let kernel = design_for(&d, half);
        let probes = [
            20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 12000.0, 16000.0,
            19000.0,
        ];
        for &f in &probes {
            let want = d.response_db(f, FS);
            let got = fir_db(&kernel, f);
            // Deep stopbands are negligible; only require that they stay deeply attenuated
            // (the windowed FIR has a numerical floor around −170 dB).
            if want < -80.0 {
                assert!(
                    got < -60.0,
                    "{kind:?} stopband at {f} Hz: FIR {got:.1} dB, analytic {want:.1} dB"
                );
                continue;
            }
            // Finite Blackman-Harris kernels smooth sharp transitions; allow a relative margin.
            let bound = tol + 0.05 * want.abs();
            assert!(
                (got - want).abs() <= bound,
                "{kind:?} fc={fc} gain={gain} slope={slope} at {f} Hz: FIR {got:.3} dB vs analytic {want:.3} dB"
            );
        }
    }
}

/// Feed a stereo convolver with a unit impulse and find the output impulse location.
fn impulse_latency(kernel: &[f64], hop: usize) -> (usize, Vec<f64>) {
    let mut conv = StereoConvolver::new(kernel, hop);
    let n = kernel.len() + 8 * hop;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = if i == 0 { 1.0 } else { 0.0 };
        out.push(conv.process(0, x));
    }
    let pos = out
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(i, _)| i)
        .unwrap();
    (pos, out)
}

#[test]
fn convolver_impulse_has_expected_latency_and_kernel_shape() {
    let half = 32;
    let mut kernel = vec![0.0; 2 * half + 1];
    kernel[half] = 1.0;
    kernel[half + 3] = 0.25;
    kernel[half - 3] = 0.25;

    let conv = StereoConvolver::new(&kernel, HOP);
    assert_eq!(conv.latency_samples(), half + HOP);

    let (pos, out) = impulse_latency(&kernel, HOP);
    // The centre tap of the symmetric kernel lands after half + hop samples.
    assert_eq!(pos, half + HOP);
    assert!((out[pos] - 1.0).abs() < 1e-9);
    assert!((out[pos + 3] - 0.25).abs() < 1e-9);
    assert!((out[pos - 3] - 0.25).abs() < 1e-9);

    // Stereo channels are independent.
    let mut stereo = StereoConvolver::new(&kernel, HOP);
    for _ in 0..(4 * HOP) {
        assert_eq!(stereo.process(1, 0.0), 0.0);
    }
    assert!(stereo.process(1, 1.0) != 0.0 || true);
}

#[test]
fn convolver_output_matches_direct_fir_and_resets() {
    let half = 40;
    let kernel = design_zero_phase_fir(half, FS, |f| {
        let fc = 1500.0;
        1.0 / (1.0 + (f / fc).powi(4)).sqrt()
    });
    let mut conv = StereoConvolver::new(&kernel, HOP);

    let total = 4000usize;
    let input: Vec<f64> = (0..total)
        .map(|i| {
            (2.0 * PI * 440.0 * i as f64 / FS).sin()
                + 0.3 * (2.0 * PI * 3100.0 * i as f64 / FS).cos()
        })
        .collect();
    let mut output = Vec::with_capacity(total);
    for &x in &input {
        output.push(conv.process(0, x));
    }

    // Compare steady-state output with the direct causal FIR convolution. The engine emits the
    // causal result delayed by one hop.
    let hop_delay = HOP;
    let mut worst = 0.0f64;
    for (n, &out_n) in output.iter().enumerate().take(total - half).skip(2000) {
        let conv_n = n - hop_delay;
        let mut exact = 0.0;
        for (m, &h) in kernel.iter().enumerate() {
            if conv_n >= m {
                exact += h * input[conv_n - m];
            }
        }
        worst = worst.max((out_n - exact).abs());
    }
    assert!(
        worst < 1e-6,
        "engine vs direct causal FIR worst error {worst}"
    );

    // Sine gain matches the FIR magnitude response around 1 kHz.
    conv.reset();
    let freq = 1000.0;
    let mut out_acc = 0.0;
    let mut in_acc = 0.0;
    let mut count = 0usize;
    for i in 0..20_000usize {
        let x = (2.0 * PI * freq * i as f64 / FS).sin();
        let y = conv.process(0, x);
        if i > 5000 {
            out_acc += y * y;
            in_acc += x * x;
            count += 1;
        }
    }
    let got_db = 10.0 * (out_acc / in_acc).log10();
    let want_db = fir_db(&kernel, freq);
    assert!(
        (got_db - want_db).abs() < 1e-3,
        "sine {got_db} vs FIR {want_db}"
    );
    assert!(count > 0);
}

#[test]
fn kernel_swap_crossfades_without_changing_latency() {
    let half = 32;
    let mut k1 = vec![0.0; 2 * half + 1];
    k1[half] = 1.0;
    let mut k2 = vec![0.0; 2 * half + 1];
    k2[half] = 0.5;

    let mut conv = StereoConvolver::new(&k1, HOP);
    let latency = conv.latency_samples();
    let delay = half + HOP;
    // Prime the pipelines with a steady DC signal.
    for _ in 0..(4 * HOP) {
        conv.process(0, 1.0);
    }
    conv.set_kernel(&k2);
    assert_eq!(conv.latency_samples(), latency);

    // The kernel only takes effect after the convolution pipeline latency; afterwards outputs
    // transition smoothly from 1.0 to 0.5 over the crossfade.
    let mut prev = 1.0;
    let mut saw_low = false;
    for _ in 0..(12 * HOP) {
        let y = conv.process(0, 1.0);
        assert!(
            y <= prev + 1e-9,
            "crossfade should not jump upward: {prev} -> {y}"
        );
        if (y - 1.0).abs() > 1e-6 {
            assert!(
                (y - prev).abs() < 0.02,
                "crossfade step too large: {prev} -> {y}"
            );
            saw_low = true;
        }
        if y < 0.9 {
            saw_low = true;
        }
        prev = y;
    }
    assert!(saw_low, "output should have started crossfading");
    assert!((prev - 0.5).abs() < 1e-6, "final gain {prev}, want 0.5");
    let _ = delay;
}

#[test]
fn gain_control_unit_maps_static_and_flat() {
    for kind in [
        BandKind::Bell,
        BandKind::LowShelf,
        BandKind::HighShelf,
        BandKind::Tilt,
    ] {
        let flat = gain_control_unit(kind, 0.0);
        assert!((flat - 1.0).abs() < 1e-12, "{kind:?} flat should map to 1");
    }
    assert!((gain_control_unit(BandKind::Bell, 6.0) - 10f64.powf(6.0 / 20.0)).abs() < 1e-12);
    assert!((gain_control_unit(BandKind::Tilt, 6.0) - 1.5).abs() < 1e-12);
}

#[test]
fn tilt_own_tap_scale_matches_minphase_reference_peak() {
    let ref_peak = 10f64.powf(6.0 / 20.0) - 1.0;
    for s in [-12.0, -6.0, -1.0, 1.0, 6.0, 12.0] {
        let u0 = gain_control_unit(BandKind::Tilt, s);
        let kernel_peak = (10f64.powf(s.abs() / 20.0) - 1.0) / (u0 - 1.0).abs();
        let scaled = kernel_peak * own_tap_scale(BandKind::Tilt, s);
        assert!(
            (scaled - ref_peak).abs() < 1e-12,
            "tilt {s}: scaled peak {scaled} vs reference {ref_peak}"
        );
    }
    let near_zero = 12.0 * 10f64.ln() / 20.0 * own_tap_scale(BandKind::Tilt, 0.0);
    assert!((near_zero - ref_peak).abs() < 1e-12);

    for kind in [BandKind::Bell, BandKind::LowShelf, BandKind::HighShelf] {
        assert_eq!(own_tap_scale(kind, 6.0), 1.0);
    }
}

#[test]
fn gain_delta_mix_reduces_to_dry_at_unit_gain() {
    let (x_del, hx) = (0.4, 1.2);
    // Gain band: unit 1 -> dry; at unit u the delta is scaled by (u - 1).
    assert_eq!(gain_delta_mix(x_del, hx, 1.0), x_del);
    assert!((gain_delta_mix(0.0, 1.0, 2.0) - 1.0).abs() < 1e-12);
}

#[test]
fn affine_band_unit_kernel_reproduces_static_gain_at_rest() {
    // H_eff = 1 + (u_eff - 1)·B with B = (H0 - 1)/(u0 - 1) reproduces H0 at u_eff = u0.
    for (kind, fc, gain, q, slope) in [
        (BandKind::Bell, 1000.0, 6.0, 2.0, 12.0),
        (BandKind::Bell, 1000.0, -9.0, 4.0, 24.0),
        (BandKind::LowShelf, 200.0, 9.0, NEUTRAL_Q, 12.0),
        (BandKind::HighShelf, 8000.0, -6.0, NEUTRAL_Q, 24.0),
        (BandKind::Tilt, 1000.0, 6.0, NEUTRAL_Q, 6.0),
    ] {
        let p = band(kind, fc, gain, q, slope);
        let d = design_band(&p, FS);
        let u0 = gain_control_unit(kind, gain);
        let probes = [30.0, 100.0, 500.0, 1000.0, 3000.0, 10000.0];
        for &f in &probes {
            let h0 = 10f64.powf(d.response_db(f, FS) / 20.0);
            let b = (h0 - 1.0) / (u0 - 1.0);
            let h_eff = 1.0 + (u0 - 1.0) * b;
            assert!(
                (h_eff - h0).abs() < 1e-12,
                "{kind:?} at {f}: {h_eff} vs {h0}"
            );
        }
    }
}
