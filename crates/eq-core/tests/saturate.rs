use core::f64::consts::PI;

use eq_core::saturate::*;

const TUBE: SaturationKind = SaturationKind::Tube { bias: 0.28 };
const DIODE: SaturationKind = SaturationKind::DiodeFold {
    fold: 0.6,
    soften: 0.2,
};
const TAPE: SaturationKind = SaturationKind::Tape {
    hysteresis: 0.45,
    memory_ms: 0.1,
};

fn params(
    kind: SaturationKind,
    drive_db: f64,
    mix: f64,
    output_db: f64,
    oversample: OversampleFactor,
) -> SaturatorParams {
    SaturatorParams {
        kind,
        drive_db,
        mix,
        output_db,
        oversample,
    }
}

#[test]
fn off_and_zero_mix_behave_as_expected() {
    let fs = 48_000.0;
    let mut sat = Saturator::new();
    let off = params(SaturationKind::Off, 12.0, 1.0, 0.0, OversampleFactor::X8);
    for i in 0..100 {
        let x = (2.0 * PI * 440.0 * i as f64 / fs).sin();
        assert_eq!(sat.process(x, &off), x);
    }

    // Zero mix is a clean bypass with zero latency.
    let dry = params(
        SaturationKind::SoftClip,
        24.0,
        0.0,
        0.0,
        OversampleFactor::X4,
    );
    assert_eq!(dry.latency_samples(), 0);
    sat.reset();
    for i in 0..100 {
        let x = (2.0 * PI * 440.0 * i as f64 / fs).sin();
        assert_eq!(sat.process(x, &dry), x);
    }
}

#[test]
fn oversampling_has_constant_linear_phase_latency_and_unity_low_frequency_gain() {
    for factor in [
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ] {
        // Tiny signal at 0 dB drive keeps the soft clip linear for the latency / gain check.
        let p = params(SaturationKind::SoftClip, 0.0, 1.0, 0.0, factor);
        assert_eq!(p.latency_samples(), OS_LATENCY);
        let mut sat = Saturator::new();

        // Impulse response: energy is symmetric around OS_LATENCY (linear phase).
        let mut imp = Vec::new();
        for i in 0..(OS_LATENCY * 4) {
            imp.push(sat.process(if i == 0 { 1.0 } else { 0.0 }, &p));
        }
        let peak = imp
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap();
        assert!(
            peak.abs_diff(OS_LATENCY) <= 1,
            "factor {factor:?}: impulse peak at {peak}, expected near {OS_LATENCY}"
        );
        for d in 1..8usize {
            if OS_LATENCY + d < imp.len() {
                assert!(
                    (imp[OS_LATENCY + d] - imp[OS_LATENCY - d]).abs() < 1e-9,
                    "factor {factor:?}: impulse not symmetric at lag {d}"
                );
            }
        }

        // Low-frequency sine gain is ~0.5 dB (physical drive/nonlinearity level) and stable.
        sat.reset();
        let fs = 48_000.0;
        let mut acc = 0.0;
        let mut in_acc = 0.0;
        let mut count = 0usize;
        for i in 0..20_000 {
            let x = 0.001 * (2.0 * PI * 100.0 * i as f64 / fs).sin();
            let y = sat.process(x, &p);
            if i >= 2000 {
                acc += y * y;
                in_acc += x * x;
                count += 1;
            }
        }
        let _ = count;
        let gain_db = 10.0 * (acc / in_acc).log10();
        assert!(
            gain_db.abs() < 0.02,
            "factor {factor:?}: low-freq gain {gain_db} dB"
        );
    }
}

#[test]
fn oversampled_passband_stays_flat_at_20_khz() {
    // The half-band cascade must not droop in the audible band: a small 20 kHz sine at 44.1 kHz
    // (the hardest case) and 48 kHz keeps its level within 0.05 dB for every OS factor.
    for &fs in &[44_100.0, 48_000.0] {
        for factor in [
            OversampleFactor::X2,
            OversampleFactor::X4,
            OversampleFactor::X8,
        ] {
            let p = params(SaturationKind::SoftClip, 0.0, 1.0, 0.0, factor);
            let mut sat = Saturator::new();
            let f = 20_000.0;
            let mut acc_out = 0.0;
            let mut acc_in = 0.0;
            let n = 12_000usize;
            for i in 0..n {
                // Tiny amplitude keeps tanh in its linear region while exercising the filters.
                let x = 1e-4 * (2.0 * PI * f * i as f64 / fs).sin();
                let y = sat.process(x, &p);
                if i >= 2000 {
                    acc_out += y * y;
                    acc_in += x * x;
                }
            }
            let gain_db = 10.0 * (acc_out / acc_in).log10();
            assert!(
                gain_db.abs() < 0.05,
                "fs={fs} factor={factor:?}: 20 kHz passband gain {gain_db:+.4} dB"
            );
        }
    }
}

#[test]
fn low_frequency_gain_is_unchanged_by_oversampling() {
    for factor in [
        OversampleFactor::X2,
        OversampleFactor::X4,
        OversampleFactor::X8,
    ] {
        let p = params(SaturationKind::SoftClip, 0.0, 1.0, 0.0, factor);
        let mut sat = Saturator::new();
        let fs = 44_100.0;
        let mut acc_out = 0.0;
        let mut acc_in = 0.0;
        for i in 0..6000 {
            let x = 1e-4 * (2.0 * PI * 100.0 * i as f64 / fs).sin();
            let y = sat.process(x, &p);
            if i >= 2000 {
                acc_out += y * y;
                acc_in += x * x;
            }
        }
        let gain_db = 10.0 * (acc_out / acc_in).log10();
        assert!(
            gain_db.abs() < 0.02,
            "factor={factor:?}: 100 Hz gain {gain_db:+.4} dB"
        );
    }
}

#[test]
fn all_saturation_algorithms_are_stable_and_distinct() {
    let fs = 48_000.0;
    let mut outputs = Vec::new();
    for kind in [SaturationKind::SoftClip, TUBE, DIODE, TAPE] {
        let mut sat = Saturator::new();
        let p = params(kind, 18.0, 1.0, 0.0, OversampleFactor::X2);
        let mut peak = 0.0f64;
        let mut last = Vec::new();
        for i in 0..8000 {
            let x = 0.6 * (2.0 * PI * 220.0 * i as f64 / fs).sin()
                + 0.2 * (2.0 * PI * 3300.0 * i as f64 / fs).sin();
            let y = sat.process(x, &p);
            assert!(y.is_finite(), "{kind:?} produced non-finite output");
            peak = peak.max(y.abs());
            if i >= 6000 {
                last.push(y);
            }
        }
        assert!(peak > 0.01 && peak < 4.0, "{kind:?} peak {peak}");
        outputs.push(last);
    }
    for a in 0..outputs.len() {
        for b in (a + 1)..outputs.len() {
            let diff: f64 = outputs[a]
                .iter()
                .zip(outputs[b].iter())
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>()
                / outputs[a].len() as f64;
            assert!(
                diff > 1e-3,
                "algorithms {a} and {b} are suspiciously identical ({diff})"
            );
        }
    }
}

#[test]
fn tube_dc_blocker_removes_offset() {
    let mut sat = Saturator::new();
    let p = params(TUBE, 24.0, 1.0, 0.0, OversampleFactor::X1);
    let mut last = 0.0;
    for _ in 0..20_000 {
        last = sat.process(0.0, &p);
    }
    assert!(last.abs() < 1e-3, "tube DC offset remains: {last}");
}

#[test]
fn low_drive_normalization_keeps_small_signal_gain_near_unity() {
    let fs = 48_000.0;
    for kind in [SaturationKind::SoftClip, TUBE, DIODE, TAPE] {
        let p = params(kind, -24.0, 1.0, 0.0, OversampleFactor::X1);
        let mut sat = Saturator::new();
        let mut acc_out = 0.0;
        let mut acc_in = 0.0;
        for i in 0..12_000 {
            let x = 1e-4 * (2.0 * PI * 100.0 * i as f64 / fs).sin();
            let y = sat.process(x, &p);
            if i >= 2000 {
                acc_out += y * y;
                acc_in += x * x;
            }
        }
        let gain_db = 10.0 * (acc_out / acc_in).log10();
        assert!(
            gain_db.abs() < 0.05,
            "{kind:?} at -24 dB drive: small-signal gain {gain_db:+.4} dB"
        );
    }
}

#[test]
fn full_scale_normalization_boosts_quiet_signals_and_bounds_full_scale_peaks() {
    let fs = 48_000.0;
    for kind in [SaturationKind::SoftClip, TUBE, DIODE, TAPE] {
        let p = params(kind, 18.0, 1.0, 0.0, OversampleFactor::X1);
        let mut quiet = Saturator::new();
        let mut acc_out = 0.0;
        let mut acc_in = 0.0;
        for i in 0..12_000 {
            let x = 0.01 * (2.0 * PI * 100.0 * i as f64 / fs).sin();
            let y = quiet.process(x, &p);
            if i >= 2000 {
                acc_out += y * y;
                acc_in += x * x;
            }
        }
        let quiet_gain_db = 10.0 * (acc_out / acc_in).log10();
        assert!(
            quiet_gain_db > 6.0,
            "{kind:?}: quiet signal gain {quiet_gain_db:+.1} dB is too subtle"
        );

        let mut loud = Saturator::new();
        let mut peak = 0.0f64;
        for i in 0..12_000 {
            let x = (2.0 * PI * 100.0 * i as f64 / fs).sin();
            let y = loud.process(x, &p);
            if i >= 2000 {
                peak = peak.max(y.abs());
            }
        }
        assert!(
            peak > 0.3 && peak < 1.5,
            "{kind:?}: full-scale peak {peak:.3} is not bounded near full scale"
        );
    }
}

#[test]
fn tape_memory_time_is_independent_of_oversampling() {
    let fs = 48_000.0;
    let mut base = Saturator::new();
    base.set_sample_rate(fs);
    let p1 = params(
        SaturationKind::Tape {
            hysteresis: 0.45,
            memory_ms: 0.5,
        },
        12.0,
        1.0,
        0.0,
        OversampleFactor::X1,
    );
    let mut os = Saturator::new();
    os.set_sample_rate(fs);
    let p8 = SaturatorParams {
        oversample: OversampleFactor::X8,
        ..p1
    };
    // Low-frequency signal where the memory lag matters but the oversampling filters are transparent.
    let n = 4000;
    let mut a = Vec::new();
    let mut b = Vec::new();
    for i in 0..n {
        let x = 0.3 * (2.0 * PI * 80.0 * i as f64 / fs).sin();
        a.push(base.process(x, &p1));
        b.push(os.process(x, &p8));
    }
    let mut worst = 0.0f64;
    for i in 500..(n - OS_LATENCY) {
        worst = worst.max((a[i] - b[i + OS_LATENCY]).abs());
    }
    assert!(
        worst < 0.01,
        "tape output drifted with oversampling factor: max diff {worst}"
    );
}

#[test]
fn tube_bias_adds_even_harmonics() {
    fn second_harmonic_ratio(p: &SaturatorParams) -> f64 {
        let fs = 48_000.0;
        let mut sat = Saturator::new();
        sat.set_sample_rate(fs);
        let n = 4096;
        let mut sin_acc = 0.0;
        let mut cos_acc = 0.0;
        for i in 0..(2 * n) {
            let x = 0.3 * (2.0 * PI * 220.0 * i as f64 / fs).sin();
            let y = sat.process(x, p);
            if i >= n {
                let phase = 2.0 * 2.0 * PI * 220.0 * i as f64 / fs;
                sin_acc += y * phase.sin();
                cos_acc += y * phase.cos();
            }
        }
        (sin_acc * sin_acc + cos_acc * cos_acc).sqrt() / n as f64
    }
    let symmetric = params(
        SaturationKind::Tube { bias: 0.0 },
        6.0,
        1.0,
        0.0,
        OversampleFactor::X4,
    );
    let biased = SaturatorParams {
        kind: SaturationKind::Tube { bias: 0.65 },
        ..symmetric
    };
    let h2_sym = second_harmonic_ratio(&symmetric);
    let h2_biased = second_harmonic_ratio(&biased);
    assert!(
        h2_biased > 0.02 && h2_biased > h2_sym * 10.0,
        "bias should add strong even harmonics: symmetric {h2_sym}, biased {h2_biased}"
    );
}

#[test]
fn output_trim_scales_the_mixed_output() {
    let p0 = params(
        SaturationKind::SoftClip,
        6.0,
        1.0,
        0.0,
        OversampleFactor::X1,
    );
    let p6 = SaturatorParams {
        output_db: 6.0,
        ..p0
    };
    let mut a = Saturator::new();
    let mut b = Saturator::new();
    for i in 0..500 {
        let x = 0.4 * (2.0 * PI * 1000.0 * i as f64 / 48_000.0).sin();
        let ya = a.process(x, &p0);
        let yb = b.process(x, &p6);
        if i > 100 {
            assert!((yb / ya - 10f64.powf(6.0 / 20.0)).abs() < 1e-6);
        }
    }
}
