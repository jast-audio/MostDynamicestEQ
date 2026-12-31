use core::f64::consts::PI;

use eq_core::dynamics::*;
use eq_core::BandKind;

const FS: f64 = 48_000.0;

fn gc(mode: DynamicsMode, threshold_db: f64, ratio: f64, knee_db: f64) -> GainComputer {
    GainComputer {
        mode,
        threshold_db,
        ratio,
        knee_db,
    }
}

fn approx(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: got {a:.4}, want {b:.4} ± {tol}"
    );
}

// ---------------------------------------------------------------------------------------------
// Gain computer
// ---------------------------------------------------------------------------------------------

#[test]
fn hard_knee_static_curves_for_all_modes() {
    // Downward compression: above threshold reduces by (L − T)(1 − 1/r).
    let c = gc(DynamicsMode::DownwardCompression, -20.0, 4.0, 0.0);
    approx(c.compute(-40.0), 0.0, 1e-12, "DC below");
    approx(c.compute(-20.0), 0.0, 1e-12, "DC at threshold");
    approx(c.compute(-10.0), 7.5, 1e-12, "DC 10 dB over");
    approx(c.compute(10.0), 22.5, 1e-12, "DC 30 dB over");

    // Upward compression: below threshold boosts by (T − L)(1 − 1/r) → negative reduction.
    let c = gc(DynamicsMode::UpwardCompression, -20.0, 4.0, 0.0);
    approx(c.compute(-40.0), -15.0, 1e-12, "UC 20 dB under");
    approx(c.compute(-30.0), -7.5, 1e-12, "UC 10 dB under");
    approx(c.compute(-10.0), 0.0, 1e-12, "UC above");

    // Downward expansion: below threshold cuts further by (T − L)(r − 1).
    let c = gc(DynamicsMode::DownwardExpansion, -20.0, 2.0, 0.0);
    approx(c.compute(-30.0), 10.0, 1e-12, "DE 10 dB under");
    approx(c.compute(-10.0), 0.0, 1e-12, "DE above");

    // Upward expansion: above threshold boosts by (L − T)(r − 1) → negative reduction.
    let c = gc(DynamicsMode::UpwardExpansion, -20.0, 2.0, 0.0);
    approx(c.compute(-10.0), -10.0, 1e-12, "UE 10 dB over");
    approx(c.compute(-30.0), 0.0, 1e-12, "UE below");
}

#[test]
fn mode_directions_and_upward_flags() {
    for mode in DynamicsMode::ALL {
        // Ratio 1 is always transparent.
        let c = gc(mode, -12.0, 1.0, 6.0);
        for level in [-80.0, -30.0, -12.0, 0.0, 20.0] {
            approx(c.compute(level), 0.0, 1e-12, "ratio 1");
        }
        // Downward modes never boost; upward modes boost somewhere and never cut.
        let c = gc(mode, -20.0, 4.0, 0.0);
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for i in 0..=300 {
            let level = -80.0 + i as f64 * 0.4;
            let r = c.compute(level);
            min = min.min(r);
            max = max.max(r);
        }
        if mode.is_upward() {
            assert!(min < -1.0, "{mode:?} should boost somewhere: min {min}");
            assert!(max <= 1e-12, "{mode:?} should never cut: max {max}");
        } else {
            assert!(min >= -1e-12, "{mode:?} should never boost: min {min}");
            assert!(max > 1.0, "{mode:?} should reduce somewhere");
        }
    }
    assert!(!DynamicsMode::DownwardCompression.label().is_empty());
}

#[test]
fn soft_knee_is_continuous_and_monotonic() {
    for mode in DynamicsMode::ALL {
        for ratio in [2.0, 4.0, 10.0] {
            let knee = 8.0;
            for knee_db in [0.0, knee] {
                let c = gc(mode, -20.0, ratio, knee_db);
                let mut prev = c.compute(-40.0);
                for i in 1..=4000 {
                    let level = -40.0 + i as f64 * 0.02;
                    let v = c.compute(level);
                    let rising = (mode == DynamicsMode::DownwardCompression && v >= prev - 1e-12)
                        || (mode == DynamicsMode::UpwardExpansion && v <= prev + 1e-12)
                        || (mode == DynamicsMode::UpwardCompression && v >= prev - 1e-12)
                        || (mode == DynamicsMode::DownwardExpansion && v <= prev + 1e-12);
                    assert!(
                        rising,
                        "{mode:?} knee={knee_db} not monotonic at {level}: {v} after {prev}"
                    );
                    assert!(
                        (v - prev).abs() < 2.0,
                        "{mode:?} jump at {level}: {v} after {prev}"
                    );
                    prev = v;
                }
                if knee_db > 0.0 {
                    // At the threshold the soft knee gives (T... ) slope · knee / 8.
                    let dc = gc(DynamicsMode::DownwardCompression, -20.0, ratio, knee_db);
                    let slope = 1.0 - 1.0 / ratio;
                    approx(
                        dc.compute(-20.0),
                        slope * knee_db / 8.0,
                        1e-12,
                        "dc knee midpoint",
                    );
                    // At the knee edges the soft curve meets the hard-knee lines.
                    approx(
                        dc.compute(-20.0 + knee_db / 2.0),
                        slope * knee_db / 2.0,
                        1e-12,
                        "dc upper knee edge",
                    );
                    approx(
                        dc.compute(-20.0 - knee_db / 2.0),
                        0.0,
                        1e-12,
                        "dc lower knee edge",
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Ballistics
// ---------------------------------------------------------------------------------------------

/// Simulate a step from 0 towards `target` and return (t10 in ms, t90 in ms, max overshoot in %).
fn step_metrics(shape: BallisticsShape, time_ms: f64, target: f64) -> (f64, f64, f64) {
    let mut b = Ballistics::new(time_ms, time_ms, shape, 0.0, FS);
    let (mut t10, mut t90) = (None, None);
    let mut max_over = 0.0f64;
    let n = (FS * 0.5) as usize;
    for i in 1..=n {
        let y = b.process(target);
        let frac = y / target;
        if t10.is_none() && frac >= 0.1 {
            t10 = Some(i as f64 / FS * 1000.0);
        }
        if t90.is_none() && frac >= 0.9 {
            t90 = Some(i as f64 / FS * 1000.0);
        }
        max_over = max_over.max((y - target) / target.abs());
    }
    assert!(t90.is_some(), "{shape:?} never reached 90% of the target");
    (t10.unwrap(), t90.unwrap(), 100.0 * max_over)
}

#[test]
fn ballistics_step_response_times() {
    for shape in BallisticsShape::ALL {
        for time_ms in [5.0, 20.0, 100.0] {
            let (t10, t90, over) = step_metrics(shape, time_ms, 12.0);
            let t = t90 - t10;
            // All shapes are tuned for a 10–90 % time of roughly the requested time.
            assert!(
                (t - time_ms).abs() < 0.35 * time_ms + 1.0,
                "{shape:?} {time_ms} ms: 10–90 % took {t:.2} ms"
            );
            match shape {
                BallisticsShape::Exponential => {
                    assert!(over.abs() < 0.01, "exponential overshoot {over}%")
                }
                BallisticsShape::Opto => assert!(over < 0.01, "opto should not overshoot: {over}%"),
                BallisticsShape::Vca => assert!(
                    over > 1.0 && over < 25.0,
                    "VCA should overshoot slightly: {over}%"
                ),
            }
        }
    }
    // Opto is a slow-start curve: at 25 % of the time it has moved less than the exponential.
    let mut e = Ballistics::new(20.0, 20.0, BallisticsShape::Exponential, 0.0, FS);
    let mut o = Ballistics::new(20.0, 20.0, BallisticsShape::Opto, 0.0, FS);
    for _ in 0..(FS * 0.005) as usize {
        e.process(12.0);
        o.process(12.0);
    }
    assert!(
        o.value() < e.value() - 0.2,
        "opto should lag at the start: {} vs {}",
        o.value(),
        e.value()
    );
    let _ = PI;
}

#[test]
fn ballistics_skew_shapes_opto_and_vca_only() {
    // Exponential ignores skew.
    let mut e0 = Ballistics::new(20.0, 20.0, BallisticsShape::Exponential, 0.0, FS);
    let mut e1 = Ballistics::new(20.0, 20.0, BallisticsShape::Exponential, 1.0, FS);
    for _ in 0..1000 {
        e0.process(12.0);
        e1.process(12.0);
    }
    assert!((e0.value() - e1.value()).abs() < 1e-12);

    // Opto: positive skew front-loads the onset, so it moves faster after 5 ms of a 20 ms attack.
    let mut opto_neg = Ballistics::new(20.0, 20.0, BallisticsShape::Opto, -1.0, FS);
    let mut opto_pos = Ballistics::new(20.0, 20.0, BallisticsShape::Opto, 1.0, FS);
    for _ in 0..(FS * 0.005) as usize {
        opto_neg.process(12.0);
        opto_pos.process(12.0);
    }
    assert!(
        opto_pos.value() > opto_neg.value() + 0.02,
        "opto skew should change the onset: {} vs {}",
        opto_pos.value(),
        opto_neg.value()
    );

    // VCA: negative skew is springier (more overshoot) than positive skew.
    let overshoot = |skew: f64| {
        let mut b = Ballistics::new(20.0, 20.0, BallisticsShape::Vca, skew, FS);
        let mut max = 0.0f64;
        for _ in 0..(FS * 0.05) as usize {
            max = max.max(b.process(12.0));
        }
        max / 12.0 - 1.0
    };
    let over_neg = overshoot(-1.0);
    let over_pos = overshoot(1.0);
    assert!(
        over_neg > over_pos + 0.05,
        "VCA skew should change overshoot: {over_neg} vs {over_pos}"
    );
}

#[test]
fn vca_ballistics_is_stable_at_every_sample_rate_and_fast_time() {
    for fs in [44_100.0, 96_000.0, 192_000.0, 768_000.0] {
        for time_ms in [0.05, 0.1, 5.0] {
            let mut b = Ballistics::new(time_ms, time_ms, BallisticsShape::Vca, 0.0, fs);
            for _ in 0..(fs * 0.05) as usize {
                let y = b.process(12.0);
                assert!(
                    y.is_finite() && y.abs() <= 20.0,
                    "VCA ballistics unstable at fs={fs}, t={time_ms} ms: {y}"
                );
            }
            approx(
                b.value(),
                12.0,
                0.1,
                &format!("VCA settled at fs={fs}, t={time_ms} ms"),
            );
        }
    }
}

#[test]
fn vca_compressor_with_peak_detector_does_not_pump_or_boost() {
    // Regression: at minimum attack and a slow release a peak detector on a high-frequency
    // signal used to pump the under-damped VCA tracker until the reduction ran away negative and
    // the band gain was clamped at +36 dB.
    let fs = 44_100.0;
    let mut p = fast_params(DynamicsMode::DownwardCompression);
    p.threshold_db = -3.0;
    p.ratio = 8.0;
    p.attack_ms = 0.05;
    p.release_ms = 100.0;
    p.shape = BallisticsShape::Vca;
    p.max_range_db = 12.0;
    let matrix = SidechainMatrix::single(0, DetectorMode::Peak, Weighting::None);
    let mut unit = DynamicsUnit::new(p, &matrix, fs);
    let freq = 8000.0;
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    for i in 0..(fs as usize) {
        let x = 0.8 * (2.0 * PI * freq * i as f64 / fs).sin();
        let r = unit.process(&[x]);
        assert!(r.is_finite(), "non-finite reduction at sample {i}");
        min_r = min_r.min(r);
        max_r = max_r.max(r);
    }
    // Downward compression may only cut; a small undershoot is allowed but it must not approach
    // the +36 dB clamp or even the 12 dB max range.
    assert!(
        min_r > -1.0,
        "downward compression boosted by {} dB",
        -min_r
    );
    assert!(max_r < 12.0 + 1e-9, "reduction exceeded max range: {max_r}");
    // The signal is well above the -3 dB threshold, so compression must actually be engaged.
    assert!(max_r > 0.3, "compressor disengaged: max reduction {max_r}");
}

#[test]
fn ballistics_attack_release_direction_and_reset() {
    // Attack while the target rises, release while it falls.
    let mut b = Ballistics::new(5.0, 200.0, BallisticsShape::Exponential, 0.0, FS);
    for _ in 0..(FS * 0.05) as usize {
        b.process(10.0);
    }
    approx(b.value(), 10.0, 0.05, "attack settled");
    // The time is the 10–90 % time: after one such time a one-pole decay is at exp(−ln 9) = 1/9
    // of its starting value.
    for _ in 0..(FS * 0.2) as usize {
        b.process(0.0);
    }
    approx(
        b.value(),
        10.0 / 9.0,
        0.06,
        "release after one 10–90 % time",
    );

    // Negative targets (boosts) behave symmetrically: moving more negative is the "attack" side.
    let mut b = Ballistics::new(5.0, 200.0, BallisticsShape::Exponential, 0.0, FS);
    for _ in 0..(FS * 0.05) as usize {
        b.process(-10.0);
    }
    approx(b.value(), -10.0, 0.05, "negative attack settled");
    b.reset();
    assert_eq!(b.value(), 0.0);
    let y = b.process(0.0);
    assert_eq!(y, 0.0);
}

// ---------------------------------------------------------------------------------------------
// Detectors and weightings
// ---------------------------------------------------------------------------------------------

#[test]
fn peak_and_rms_detectors() {
    let mut peak = Detector::new(DetectorMode::Peak, FS);
    approx(peak.process(0.5), 20.0 * 0.5f64.log10(), 1e-3, "peak 0.5");
    approx(peak.process(-1.0), 0.0, 1e-3, "peak full scale");
    approx(
        peak.process(0.0),
        LEVEL_FLOOR_DB,
        1e-9,
        "peak silence floor",
    );

    // RMS of a unit sine is 1/√2 → −3.01 dB.
    let mut rms = Detector::new(DetectorMode::Rms { window_ms: 10.0 }, FS);
    let mut last = 0.0;
    for i in 0..(FS as usize) {
        last = rms.process((2.0 * PI * 1000.0 * i as f64 / FS).sin());
    }
    approx(last, -3.0103, 0.02, "RMS of unit sine");
    rms.reset();
    approx(
        rms.process(0.0),
        LEVEL_FLOOR_DB,
        1e-9,
        "RMS silence floor after reset",
    );

    // A longer RMS window reacts more slowly to a step in level.
    let mut fast = Detector::new(DetectorMode::Rms { window_ms: 5.0 }, FS);
    let mut slow = Detector::new(DetectorMode::Rms { window_ms: 50.0 }, FS);
    for _ in 0..(FS * 0.01) as usize {
        fast.process(1.0);
        slow.process(1.0);
    }
    assert!(
        fast.process(1.0) > slow.process(1.0) + 3.0,
        "shorter window must react faster"
    );
}

#[test]
fn weighting_curves_match_the_standards() {
    // A- and C-weighting against the IEC 61672 closed-form curves. Checked at 384 kHz so
    // bilinear warping is negligible up to 10 kHz. Known reference points: A(100 Hz) = −19.1 dB,
    // A(1 kHz) = 0 dB, A(10 kHz) = −2.5 dB.
    let fs_hi = 384_000.0;
    let a = WeightingFilter::new(Weighting::A, fs_hi);
    approx(a.response_db(1000.0, fs_hi), 0.0, 1e-9, "A @ 1 kHz");
    approx(a.response_db(100.0, fs_hi), -19.1, 0.2, "A @ 100 Hz");
    approx(a.response_db(10_000.0, fs_hi), -2.5, 0.2, "A @ 10 kHz");
    for f in [20.0, 50.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0, 10_000.0] {
        approx(
            a.response_db(f, fs_hi),
            a_weight_db(f),
            0.05,
            &format!("A @ {f} Hz vs closed form"),
        );
    }
    for f in [20.0, 100.0, 1000.0, 10_000.0] {
        approx(
            a.response_db(f, fs_hi),
            a_weight_db(f),
            0.15,
            &format!("A @ {f} Hz"),
        );
    }
    // At 48 kHz the digital A-weighting still has the right shape at low/mid frequencies.
    let a48 = WeightingFilter::new(Weighting::A, FS);
    approx(a48.response_db(100.0, FS), -19.1, 0.3, "A @ 100 Hz, 48 kHz");

    // C-weighting: 0 dB at 1 kHz, −0.3 dB at 100 Hz, and matching the closed form everywhere.
    let c = WeightingFilter::new(Weighting::C, fs_hi);
    approx(c.response_db(1000.0, fs_hi), 0.0, 1e-9, "C @ 1 kHz");
    approx(c.response_db(100.0, fs_hi), -0.3, 0.05, "C @ 100 Hz");
    for f in [20.0, 50.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0, 10_000.0] {
        approx(
            c.response_db(f, fs_hi),
            c_weight_db(f),
            0.05,
            &format!("C @ {f} Hz vs closed form"),
        );
    }

    // K-weighting: normalized at 1 kHz, boosts the high end relative to 1 kHz, tapers the lows.
    let k = WeightingFilter::new(Weighting::K, FS);
    approx(k.response_db(1000.0, FS), 0.0, 1e-9, "K @ 1 kHz");
    assert!(
        k.response_db(10_000.0, FS) > 2.0,
        "K @ 10 kHz: {}",
        k.response_db(10_000.0, FS)
    );
    assert!(
        k.response_db(100.0, FS) < -0.3,
        "K @ 100 Hz: {}",
        k.response_db(100.0, FS)
    );

    // None is flat.
    let n = WeightingFilter::new(Weighting::None, FS);
    for f in [20.0, 100.0, 1000.0, 10_000.0, 20_000.0] {
        approx(n.response_db(f, FS), 0.0, 1e-12, "None");
    }

    // Rendering a sine through each weighting filter matches its analytic response.
    for w in [Weighting::K, Weighting::A, Weighting::C] {
        let probe = 2_500.0;
        let mut filter = WeightingFilter::new(w, FS);
        let n_settle = (FS * 0.5) as usize;
        let total = (FS * 1.5) as usize;
        let mut acc = 0.0;
        let mut count = 0usize;
        for i in 0..total {
            let x = (2.0 * PI * probe * i as f64 / FS).sin();
            let y = filter.process(x);
            if i >= n_settle {
                acc += y * y;
                count += 1;
            }
        }
        let measured =
            20.0 * ((acc / count as f64).sqrt() / core::f64::consts::FRAC_1_SQRT_2).log10();
        let analytic = WeightingFilter::new(w, FS).response_db(probe, FS);
        approx(
            measured,
            analytic,
            0.05,
            &format!("{w:?} rendered vs analytic @ {probe} Hz"),
        );
    }
}

// ---------------------------------------------------------------------------------------------
// DynamicsUnit and sidechain matrix
// ---------------------------------------------------------------------------------------------

fn own_matrix() -> SidechainMatrix {
    SidechainMatrix::single(0, DetectorMode::Rms { window_ms: 10.0 }, Weighting::None)
}

fn fast_params(mode: DynamicsMode) -> DynamicsParams {
    DynamicsParams {
        mode,
        threshold_db: -20.0,
        ratio: 4.0,
        knee_db: 0.0,
        attack_ms: 2.0,
        release_ms: 20.0,
        shape: BallisticsShape::Exponential,
        skew: 0.0,
        max_range_db: 48.0,
    }
}

fn run_constant(unit: &mut DynamicsUnit, sources: &[f64], samples: usize) -> f64 {
    let mut r = 0.0;
    for _ in 0..samples {
        r = unit.process(sources);
    }
    r
}

/// Peak penalty for peak-detector tests on sines: a peak detector followed by ballistics ripples
/// between half-cycles, so the tests use very fast attack/release times and read the largest
/// reduction over the last cycle. `freq` is rounded to a whole number of samples per cycle.
fn sine_peak<F: FnMut(f64) -> Vec<f64>>(
    unit: &mut DynamicsUnit,
    freq: f64,
    fs: f64,
    settle_cycles: usize,
    mut make: F,
) -> f64 {
    let period = (fs / freq).round().max(8.0) as usize;
    let total = period * (settle_cycles + 1);
    let mut best = f64::NEG_INFINITY;
    for i in 0..total {
        let x = (2.0 * PI * (i % period) as f64 / period as f64).sin();
        let r = unit.process(&make(x));
        if i >= period * settle_cycles {
            best = best.max(r);
        }
    }
    best
}

/// Frequency actually produced by [`sine_peak`] for a requested `freq`.
fn snapped_freq(freq: f64, fs: f64) -> f64 {
    fs / (fs / freq).round()
}

#[test]
fn own_band_compression_cuts_and_recovers() {
    let matrix = own_matrix();
    let mut unit = DynamicsUnit::new(fast_params(DynamicsMode::DownwardCompression), &matrix, FS);
    // Peak level −10 dB → target reduction (−10 − (−20))·(1 − 1/4) = 7.5 dB.
    let r = run_constant(&mut unit, &[0.316_227_766], (FS * 0.2) as usize);
    approx(r, 7.5, 0.05, "downward compression settled");
    // Quiet signal (−40 dB) is below the threshold → back to 0 dB.
    let r = run_constant(&mut unit, &[0.01], (FS * 0.5) as usize);
    approx(r, 0.0, 0.05, "below threshold");
}

#[test]
fn max_range_clamps_the_reduction() {
    let matrix = own_matrix();
    let mut p = fast_params(DynamicsMode::DownwardCompression);
    p.threshold_db = -60.0;
    p.ratio = 20.0;
    p.max_range_db = 6.0;
    let mut unit = DynamicsUnit::new(p, &matrix, FS);
    let r = run_constant(&mut unit, &[1.0], (FS * 0.5) as usize);
    approx(r, 6.0, 0.02, "reduction clamped to max range");
    // Upward mode with the same range clamps to −6 dB.
    p.mode = DynamicsMode::UpwardCompression;
    p.max_range_db = 6.0;
    let mut unit = DynamicsUnit::new(p, &matrix, FS);
    let r = run_constant(&mut unit, &[0.000_1], (FS * 0.5) as usize);
    approx(r, -6.0, 0.02, "boost clamped to −max range");
}

#[test]
fn upward_modes_boost_and_map_to_gain_like_bands_only() {
    let matrix = own_matrix();
    let mut p = fast_params(DynamicsMode::UpwardCompression);
    p.ratio = 4.0;
    p.max_range_db = 24.0;
    let mut unit = DynamicsUnit::new(p, &matrix, FS);
    // Level −40 dB, threshold −20, hard knee: boost = (20)(1 − 1/4) = 15 dB → R = −15.
    let r = run_constant(&mut unit, &[0.01], (FS * 0.5) as usize);
    approx(r, -15.0, 0.05, "upward compression boost");

    // Gain-like band: effective gain rises by 15 dB (static 0 dB bell → +15 dB), clamped to ±36.
    approx(
        effective_value_db(0.0, r, 36.0),
        15.0,
        1e-3,
        "bell boost from upward compression",
    );
    approx(
        effective_value_db(-6.0, 9.0, 36.0),
        -15.0,
        1e-9,
        "downward compression deepens a cut",
    );
    approx(
        effective_value_db(6.0, 9.0, 36.0),
        -3.0,
        1e-9,
        "downward compression tames a boost",
    );
    approx(
        effective_value_db(34.0, -10.0, 36.0),
        36.0,
        1e-9,
        "clamped at the gain limit",
    );

    // Tilt: S_eff = S_static − R, clamped to ±12 dB/oct. Compression rotates negative.
    approx(
        effective_tilt_db_oct(6.0, 9.0),
        -3.0,
        1e-9,
        "tilt tamed through flat",
    );
    approx(
        effective_tilt_db_oct(-4.0, 3.0),
        -7.0,
        1e-9,
        "negative tilt steepens",
    );
    approx(
        effective_tilt_db_oct(6.0, 30.0),
        -12.0,
        1e-9,
        "tilt clamped",
    );
}

#[test]
fn normalized_additive_and_relative_sections() {
    // Additive: two sources averaged in dB (−6.02 and −12.04 → −9.03 dB).
    let add = vec![
        SidechainContributor::new(
            0,
            SidechainRole::Additive,
            3.0,
            DetectorMode::Rms { window_ms: 10.0 },
            Weighting::None,
        ),
        SidechainContributor::new(
            1,
            SidechainRole::Additive,
            1.0,
            DetectorMode::Rms { window_ms: 10.0 },
            Weighting::None,
        ),
    ];
    let m = SidechainMatrix::new(add, 1.0, 0.0);
    let mut p = fast_params(DynamicsMode::DownwardCompression);
    p.threshold_db = -20.0;
    p.ratio = 2.0;
    p.attack_ms = 1.0;
    p.release_ms = 10.0;
    let mut unit = DynamicsUnit::new(p, &m, FS);
    // Source 0: constant 0.5 (−6.02 dB); source 1: constant 0.25 (−12.04 dB).
    // Weights 3:1 → L_add = 0.75·(−6.02) + 0.25·(−12.04) = −7.52 dB; excess over −20 =
    // 12.48 dB; ratio 2 → R = 6.24 dB.
    let r = run_constant(&mut unit, &[0.5, 0.25], (FS * 0.5) as usize);
    approx(r, 6.24, 0.08, "normalized additive average");
    approx(
        unit.detector_db(),
        -7.52,
        0.1,
        "detector level is the additive average",
    );

    // Relative: additive source 0 (constant 0.5, −6.02 dB), relative source 1 (0.1, −20 dB).
    // amount = 1, offset = 0 → SC = L_add − L_rel = 13.98 dB.
    let m = SidechainMatrix::new(
        vec![
            SidechainContributor::new(
                0,
                SidechainRole::Additive,
                1.0,
                DetectorMode::Rms { window_ms: 10.0 },
                Weighting::None,
            ),
            SidechainContributor::new(
                1,
                SidechainRole::Relative,
                1.0,
                DetectorMode::Rms { window_ms: 10.0 },
                Weighting::None,
            ),
        ],
        1.0,
        0.0,
    );
    p.threshold_db = 0.0;
    p.ratio = 2.0;
    let mut unit = DynamicsUnit::new(p, &m, FS);
    let r = run_constant(&mut unit, &[0.5, 0.1], (FS * 0.5) as usize);
    approx(r, 13.98 * 0.5, 0.12, "relative difference");
    approx(
        unit.detector_db(),
        13.98,
        0.1,
        "detector level includes the relative subtraction",
    );

    // Amount = 0 returns to pure additive detection; offset is ignored without relative sources.
    let m0 = SidechainMatrix::new(m.contributors().to_vec(), 0.0, -24.0);
    let mut p0 = fast_params(DynamicsMode::DownwardCompression);
    p0.threshold_db = -20.0;
    p0.ratio = 2.0;
    let mut unit = DynamicsUnit::new(p0, &m0, FS);
    let r = run_constant(&mut unit, &[0.5, 0.1], (FS * 0.5) as usize);
    approx(r, 13.98 * 0.5, 0.12, "amount 0 is additive only");
    approx(
        unit.detector_db(),
        -6.02,
        0.1,
        "amount 0 leaves the additive level",
    );

    // Offset shifts the relative centre (default −24 dB maps equal levels to the default
    // threshold). Equal −6.02 dB levels on both sides with offset 0 → SC = 0.
    let m_eq = SidechainMatrix::new(
        vec![
            SidechainContributor::new(
                0,
                SidechainRole::Additive,
                1.0,
                DetectorMode::Rms { window_ms: 10.0 },
                Weighting::None,
            ),
            SidechainContributor::new(
                1,
                SidechainRole::Relative,
                1.0,
                DetectorMode::Rms { window_ms: 10.0 },
                Weighting::None,
            ),
        ],
        1.0,
        0.0,
    );
    let mut p2 = fast_params(DynamicsMode::DownwardCompression);
    p2.threshold_db = -24.0;
    p2.ratio = 2.0;
    p2.knee_db = 0.0;
    let mut unit = DynamicsUnit::new(p2, &m_eq, FS);
    let r = run_constant(&mut unit, &[0.5, 0.5], (FS * 0.5) as usize);
    approx(
        r,
        24.0 * 0.5,
        0.12,
        "equal levels at offset 0 sit 24 dB over threshold",
    );
}

#[test]
fn final_sidechain_clamp_and_no_silence_gate() {
    let mk = |offset: f64| {
        SidechainMatrix::new(
            vec![
                SidechainContributor::new(
                    0,
                    SidechainRole::Additive,
                    1.0,
                    DetectorMode::Peak,
                    Weighting::None,
                ),
                SidechainContributor::new(
                    1,
                    SidechainRole::Relative,
                    1.0,
                    DetectorMode::Peak,
                    Weighting::None,
                ),
            ],
            1.0,
            offset,
        )
    };
    let mut p = fast_params(DynamicsMode::DownwardCompression);
    p.threshold_db = -24.0;
    p.ratio = 8.0;
    p.max_range_db = 12.0;
    p.attack_ms = 1.0;
    p.release_ms = 10.0;

    // Both branches silent: the floors cancel to the offset (default −24 = threshold). With a
    // hard knee that is exactly at threshold, so no reduction (no global silence gate needed).
    let mut unit = DynamicsUnit::new(p, &mk(-24.0), FS);
    let r = run_constant(&mut unit, &[0.0, 0.0], (FS * 0.2) as usize);
    approx(r, 0.0, 1e-9, "silence maps to the offset");

    // Additive active, relative silent: huge positive difference is clamped and still reaches
    // max range (competitor-style explosion, but bounded and finite).
    let mut unit = DynamicsUnit::new(p, &mk(-24.0), FS);
    let r = run_constant(&mut unit, &[0.5, 0.0], (FS * 0.2) as usize);
    approx(r, 12.0, 0.05, "silent relative source reaches max range");

    // Additive silent, relative active: below threshold → no reduction.
    let mut unit = DynamicsUnit::new(p, &mk(-24.0), FS);
    let r = run_constant(&mut unit, &[0.0, 0.5], (FS * 0.2) as usize);
    approx(r, 0.0, 1e-9, "silent additive source gives no reduction");

    // Genuine differences survive the final clamp: add −2 dB, relative −30 dB, offset −24 →
    // SC = −2 − (−30) − 24 = 4 dB, not clamped to the difference before offset.
    let add_sig = 10f64.powf(-2.0 / 20.0);
    let rel_sig = 10f64.powf(-30.0 / 20.0);
    let mut p2 = p;
    p2.threshold_db = 0.0;
    p2.ratio = 2.0;
    p2.max_range_db = 36.0;
    let mut unit = DynamicsUnit::new(p2, &mk(-24.0), FS);
    let r = run_constant(&mut unit, &[add_sig, rel_sig], (FS * 0.5) as usize);
    approx(r, 2.0, 0.1, "genuine 28 dB difference with offset headroom");

    // The final SC clamp itself: absurdly loud additive level saturates at SC_MAX_DB (64 dB);
    // with a 0 dB threshold and ratio 20 the reduction stops at max range.
    let mut p3 = p2;
    p3.ratio = 20.0;
    let mut unit = DynamicsUnit::new(
        p3,
        &SidechainMatrix::single(0, DetectorMode::Peak, Weighting::None),
        FS,
    );
    let r = run_constant(&mut unit, &[1e6], (FS * 0.2) as usize);
    approx(
        r,
        36.0,
        0.05,
        "extreme additive level saturates at max range",
    );
}
/// IEC 61672 A-weighting magnitude in dB from the standard closed-form expression, normalized
/// to 0 dB at 1 kHz.
fn a_weight_db(f: f64) -> f64 {
    let (f1, f2, f3, f4) = (20.598_997, 107.652_65, 737.862_23, 12194.217);
    let r = |f: f64| {
        let q = f * f;
        f4 * f4 * q * q / ((q + f1 * f1) * ((q + f2 * f2) * (q + f3 * f3)).sqrt() * (q + f4 * f4))
    };
    20.0 * (r(f) / r(1000.0)).log10()
}

/// IEC 61672 C-weighting magnitude in dB from the standard closed-form expression, normalized
/// to 0 dB at 1 kHz.
fn c_weight_db(f: f64) -> f64 {
    let (f1, f4) = (20.598_997, 12194.217);
    let r = |f: f64| {
        let q = f * f;
        f4 * f4 * q / ((q + f1 * f1) * (q + f4 * f4))
    };
    20.0 * (r(f) / r(1000.0)).log10()
}

#[test]
fn weighting_scales_the_detected_level() {
    // A 10 kHz sine at −20 dB peak through K-weighting (about +2.5 dB at 10 kHz) is above the
    // threshold, while the same level at 100 Hz (about −1.6 dB) is reduced less.
    let matrix = SidechainMatrix::single(0, DetectorMode::Peak, Weighting::K);
    let mut p = fast_params(DynamicsMode::DownwardCompression);
    p.threshold_db = -20.0;
    p.ratio = 2.0;
    p.attack_ms = 0.02;
    p.release_ms = 0.02;
    let hi_freq = snapped_freq(10_000.0, FS);
    let lo_freq = snapped_freq(100.0, FS);
    let run = |freq: f64, p: DynamicsParams| -> f64 {
        let mut unit = DynamicsUnit::new(p, &matrix, FS);
        sine_peak(&mut unit, freq, FS, 6, |x| vec![0.1 * x])
    };
    let hi = run(hi_freq, p);
    let lo = run(lo_freq, p);
    let k = WeightingFilter::new(Weighting::K, FS);
    // 0.1 peak is −20 dB, exactly the threshold; the K-weighting adds its response at that
    // frequency to the detected level, so R = K_dB(f) · 0.5.
    // (The peak detector on a 9.6 kHz sine at 48 kHz sees only 5 samples per cycle, so the
    // sampled crest can sit up to ~0.3 dB below the true crest — hence the tolerance.)
    let expect_hi = k.response_db(hi_freq, FS) * 0.5;
    approx(hi, expect_hi, 0.35, "K-weighted 10 kHz reduction");
    // At 100 Hz the K-weighted level is below the −20 dB threshold → no reduction.
    approx(lo, 0.0, 1e-6, "K-weighted 100 Hz is below threshold");
    assert!(
        hi > lo + 1.0,
        "K-weighting should favour the highs: {hi} vs {lo}"
    );

    // Changing the weighting at runtime updates the contributor in place and still works.
    let mut unweighted = fast_params(DynamicsMode::DownwardCompression);
    unweighted.threshold_db = -20.0;
    unweighted.ratio = 2.0;
    unweighted.attack_ms = 0.02;
    unweighted.release_ms = 0.02;
    let unweighted_matrix = SidechainMatrix::single(0, DetectorMode::Peak, Weighting::None);
    let mut unit = DynamicsUnit::new(unweighted, &unweighted_matrix, FS);
    let before = sine_peak(&mut unit, hi_freq, FS, 6, |x| vec![0.1 * x]);
    approx(
        before,
        0.0,
        0.3,
        "unweighted −20 dB peak sits at (or just under) the −20 dB threshold",
    );
    unit.set_sidechain(&matrix);
    let after = sine_peak(&mut unit, hi_freq, FS, 6, |x| vec![0.1 * x]);
    approx(after, expect_hi, 0.35, "after switching to K-weighting");
    assert!(
        after > before + 1.0,
        "switching to K-weighting raises the reduction at 9.6 kHz"
    );
}

#[test]
fn sidechain_eq_chain_filters_the_source_before_detection() {
    let params = DynamicsParams {
        threshold_db: -24.0,
        ratio: 4.0,
        knee_db: 0.0,
        attack_ms: 0.02,
        release_ms: 1.0,
        max_range_db: 36.0,
        ..DynamicsParams::default()
    };
    let detector = DetectorMode::Rms { window_ms: 5.0 };
    let raw = SidechainContributor::new(0, SidechainRole::Additive, 1.0, detector, Weighting::None);
    let matrix_raw = SidechainMatrix::new(vec![raw], 1.0, 0.0);
    let mut chain = SidechainEqChain::default();
    chain.bands[0] = SidechainEqBand {
        kind: BandKind::HighPass,
        order: 4,
        freq: 2000.0,
        gain_db: 0.0,
        q: 0.707,
    };
    chain.len = 1;
    let filtered = raw.with_eq(chain);
    let matrix_filtered = SidechainMatrix::new(vec![filtered], 1.0, 0.0);

    // A constant 0.5 level is strongly attenuated by a 2 kHz high-pass before detection, so the
    // filtered sidechain no longer crosses the compression threshold.
    let mut raw_unit = DynamicsUnit::new(params, &matrix_raw, FS);
    let mut filtered_unit = DynamicsUnit::new(params, &matrix_filtered, FS);
    let mut raw_r = 0.0;
    let mut filtered_r = 0.0;
    for _ in 0..4800 {
        raw_r = raw_unit.process(&[0.5]);
        filtered_r = filtered_unit.process(&[0.5]);
    }
    assert!(
        raw_r > 10.0,
        "unfiltered constant source should compress: {raw_r}"
    );
    assert!(
        filtered_r < 1.0,
        "high-passed constant source should fall below threshold: {filtered_r}"
    );
    // Bypassing the chain behaves like the raw source.
    chain.enabled = false;
    assert_eq!(matrix_filtered.contributors()[0].with_eq(chain).eq, chain);
    let bypassed = SidechainMatrix::new(vec![raw.with_eq(SidechainEqChain::default())], 1.0, 0.0);
    let mut bypassed_unit = DynamicsUnit::new(params, &bypassed, FS);
    let mut bypassed_r = 0.0;
    for _ in 0..4800 {
        bypassed_r = bypassed_unit.process(&[0.5]);
    }
    approx(bypassed_r, raw_r, 1e-9, "empty chain is pass-through");
}

#[test]
fn silence_and_reset_are_safe() {
    for mode in DynamicsMode::ALL {
        for weighting in [Weighting::None, Weighting::K, Weighting::A, Weighting::C] {
            let p = fast_params(mode);
            let matrix =
                SidechainMatrix::single(0, DetectorMode::Rms { window_ms: 10.0 }, weighting);
            let mut unit = DynamicsUnit::new(p, &matrix, FS);
            let mut last = 0.0;
            for _ in 0..2000 {
                last = unit.process(&[0.0]);
            }
            assert!(last.is_finite(), "{mode:?} {weighting:?} produced {last}");
            let range = p.max_range_db;
            assert!(
                last.abs() <= range + 1e-9,
                "{mode:?} {weighting:?} out of range: {last}"
            );
            // Silence: compression leaves it alone, expansion gates it (cut), upward modes boost.
            match mode {
                // Above-threshold modes ignore silence.
                DynamicsMode::DownwardCompression | DynamicsMode::UpwardExpansion => {
                    approx(last, 0.0, 1e-9, "above-threshold mode on silence")
                }
                DynamicsMode::DownwardExpansion => assert!(
                    last > 0.5 * range,
                    "downward expansion should gate silence: {last}"
                ),
                DynamicsMode::UpwardCompression => assert!(
                    last < -0.5 * range,
                    "upward compression should boost silence: {last}"
                ),
            }
            unit.reset();
            let y = unit.process(&[0.0]);
            assert!(
                y.is_finite() && y.abs() <= range + 1e-9,
                "{mode:?} {weighting:?} after reset: {y}"
            );
            if matches!(
                mode,
                DynamicsMode::DownwardCompression | DynamicsMode::UpwardExpansion
            ) {
                assert_eq!(y, 0.0);
            }
        }
    }
}

#[test]
fn shape_and_times_apply_to_the_smoothed_reduction() {
    // Fast attack, slow release: a short loud burst cuts quickly and recovers slowly.
    let matrix = SidechainMatrix::single(0, DetectorMode::Peak, Weighting::None);
    for shape in BallisticsShape::ALL {
        let mut p = fast_params(DynamicsMode::DownwardCompression);
        p.attack_ms = 1.0;
        p.release_ms = 200.0;
        p.shape = shape;
        p.threshold_db = -20.0;
        p.ratio = 4.0;
        let mut unit = DynamicsUnit::new(p, &matrix, FS);
        // 30 ms burst at 0 dB peak → target 15 dB reduction.
        let after_burst = run_constant(&mut unit, &[1.0], (FS * 0.03) as usize);
        // 10 ms of silence: still releasing, reduction is lower but clearly positive.
        let after_10ms = run_constant(&mut unit, &[0.0], (FS * 0.01) as usize);
        assert!(
            after_burst > 10.0,
            "{shape:?}: attack too slow ({after_burst} dB after 30 ms)"
        );
        assert!(
            after_10ms > 2.0 && after_10ms < after_burst,
            "{shape:?}: release too fast/slow ({after_10ms} dB, after burst {after_burst} dB)"
        );
    }
}
