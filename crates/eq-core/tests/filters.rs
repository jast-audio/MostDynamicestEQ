use core::f64::consts::PI;

use eq_core::params::{slope_to_order, Q_MAX, Q_MIN};
use eq_core::proto::*;
use eq_core::*;

fn band(kind: BandKind, freq: f64, gain_db: f64, q: f64, slope: f64, fs: f64) -> BandDesign {
    design_band(
        &BandParams {
            kind,
            freq,
            gain_db,
            q,
            slope_db_oct: slope,
        },
        fs,
    )
}

fn rms_gain_db(design: &BandDesign, freq: f64, fs: f64) -> f64 {
    let mut proc_ = BandProcessor::new(design.clone());
    let total = (fs * 3.0) as usize;
    let start = (fs * 2.0) as usize;
    let w = 2.0 * PI * freq / fs;
    let mut acc = 0.0;
    let mut n = 0usize;
    for i in 0..total {
        let x = w * i as f64;
        let y = proc_.process(0, x.sin());
        if i >= start {
            acc += y * y;
            n += 1;
        }
    }
    let rms_out = (acc / n as f64).sqrt();
    let rms_in = core::f64::consts::FRAC_1_SQRT_2;
    20.0 * (rms_out / rms_in).log10()
}

const ORDERS_ALL: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

// ---------------------------------------------------------------------------------------------
// Butterworth ladder, LP/HP
// ---------------------------------------------------------------------------------------------

#[test]
fn slope_ladder_is_fixed_six_db_steps_up_to_96() {
    assert_eq!(BandKind::LowPass.slope_options().len(), 16);
    assert_eq!(*BandKind::LowPass.slope_options().last().unwrap(), 96.0);
    // Bells use the full ladder too, starting at 6 dB/oct (order 1 = one RBJ biquad).
    let bell = BandKind::Bell.slope_options();
    assert_eq!(bell.len(), 16);
    assert_eq!(bell[0], 6.0);
    assert_eq!(*bell.last().unwrap(), 96.0);
    assert_eq!(BandKind::LowShelf.slope_options().len(), 16);

    // Slopes snap to the nearest valid step and clamp to the ladder.
    assert_eq!(slope_to_order(1.0), 1);
    assert_eq!(slope_to_order(47.0), 8);
    assert_eq!(slope_to_order(500.0), 16);
    assert_eq!(slope_to_order(6.0), 1);
    assert_eq!(slope_to_order(17.0), 3); // 18 dB/oct is the nearer bell step
    assert_eq!(slope_to_order(19.0), 3);
    assert_eq!(slope_to_order(26.0), 4);
    assert_eq!(slope_to_order(95.0), 16);
    assert_eq!(slope_to_order(96.0), 16);
    assert_eq!(slope_to_order(100.0), 16);

    let p = BandParams {
        kind: BandKind::LowPass,
        freq: 1000.0,
        gain_db: 0.0,
        q: NEUTRAL_Q,
        slope_db_oct: 100.0,
    }
    .clamped();
    assert_eq!(p.slope_db_oct, 96.0);
    assert_eq!(p.order(), 16);
    let pb = BandParams { kind: BandKind::Bell, slope_db_oct: 13.0, ..p }.clamped();
    assert_eq!(pb.slope_db_oct, 12.0);
}

#[test]
fn lp_hp_neutral_is_exact_butterworth_at_cutoff() {
    let mut worst: f64 = 0.0;
    for &fs in &[44100.0, 48000.0, 96000.0] {
        for order in ORDERS_ALL {
            let slope = order as f64 * 6.0;
            for kind in [BandKind::LowPass, BandKind::HighPass] {
                for &freq in &[20.0, 63.0, 250.0, 1000.0, 4000.0, 10000.0, 16000.0, 20000.0] {
                    let d = band(kind, freq, 0.0, NEUTRAL_Q, slope, fs);
                    let db = d.response_db(freq, fs);
                    assert!(db.is_finite());
                    let err = (db + 3.0103).abs();
                    if err > worst {
                        worst = err;
                    }
                    assert!(err < 1e-6, "{kind:?} order={order} fc={freq} fs={fs}: {db} dB");
                }
            }
        }
    }
    println!("worst neutral cutoff error: {worst:.3e} dB");
}

#[test]
fn lp_hp_magnitude_matches_analog_butterworth() {
    // In the prewarped prototype variable u = tan(πf/fs)/tan(πfc/fs) the digital response equals
    // the analog prototype |1/P_N(ju)| = (1 + u^(2N))^(-1/2).
    let fs = 48000.0;
    let fc = 1000.0;
    let gamma = warp(fc, fs);
    for order in ORDERS_ALL {
        for kind in [BandKind::LowPass, BandKind::HighPass] {
            let d = band(kind, fc, 0.0, NEUTRAL_Q, order as f64 * 6.0, fs);
            for &f in &[20.0, 50.0, 200.0, 500.0, 1000.0, 1500.0, 3000.0, 8000.0, 16000.0, 20000.0] {
                let u = warp(f, fs) / gamma;
                let uu = if kind == BandKind::LowPass { u } else { 1.0 / u };
                let expect = butterworth_db(order, uu);
                let got = d.response_db(f, fs);
                if expect < -250.0 || got < -250.0 {
                    continue; // below f64 measurement floor of the graph's frequency range
                }
                assert!(
                    (got - expect).abs() < 1e-5,
                    "{kind:?} order={order} f={f}: got {got:.6}, analog {expect:.6}"
                );
            }
        }
    }
}

#[test]
fn q_sets_cutoff_gain_for_all_orders() {
    let fs = 48000.0;
    for order in ORDERS_ALL {
        for kind in [BandKind::LowPass, BandKind::HighPass] {
            for &q in &[Q_MIN, 0.3, NEUTRAL_Q, 1.0, 2.0, 6.0, Q_MAX] {
                for &freq in &[50.0, 1000.0, 8000.0, 18000.0] {
                    let d = band(kind, freq, 0.0, q, order as f64 * 6.0, fs);
                    let db = d.response_db(freq, fs);
                    // A single real pole (order 1) has no resonance control: always −3 dB.
                    let expect = if order == 1 { -3.0103 } else { 20.0 * q.log10() };
                    assert!(
                        (db - expect).abs() < 1e-6,
                        "{kind:?} order={order} q={q} fc={freq}: {db:.6} vs {expect:.6}"
                    );
                }
            }
        }
    }
    // Identity check: with Q = 0.707 the composite gain at cutoff equals 0.707, so with Q ≠ 0.707
    // the sections scale as Q^(2/N) overall.
    let d = band(BandKind::LowPass, 1000.0, 0.0, 2.0, 24.0, fs);
    assert!((d.response_db(1000.0, fs) - 20.0 * 2f64.log10()).abs() < 1e-9);
}

#[test]
fn lp_hp_asymptotic_slope_matches_order() {
    // High sample rate and probes well away from Nyquist so the measurement shows the filter's
    // own asymptote, not the digital frequency-axis compression. A Butterworth filter falls at
    // 20·N dB/decade = 6.0206·N dB/octave (the "6 dB/oct per pole" is the rounded name).
    let fs = 768_000.0;
    let fc = 20.0;
    let (lo, hi): (f64, f64) = (2560.0, 10240.0); // two octaves, u = 128..512 above the cutoff
    let oct: f64 = (hi / lo).log2();
    let (hlo, hhi): (f64, f64) = (fc / 64.0, fc / 16.0); // two octaves, u = 1/64..1/16
    for order in ORDERS_ALL {
        let asymptote = 6.020599913279624 * order as f64;
        let lp = band(BandKind::LowPass, fc, 0.0, NEUTRAL_Q, order as f64 * 6.0, fs);
        let got = (lp.response_db(hi, fs) - lp.response_db(lo, fs)) / oct;
        assert!(
            (got + asymptote).abs() < 0.1,
            "LP order={order}: measured {got:.4} dB/oct, expected −{asymptote:.4}"
        );
        let hp = band(BandKind::HighPass, fc, 0.0, NEUTRAL_Q, order as f64 * 6.0, fs);
        let got = (hp.response_db(hhi, fs) - hp.response_db(hlo, fs)) / oct;
        assert!(
            (got - asymptote).abs() < 0.1,
            "HP order={order}: measured {got:.4} dB/oct, expected +{asymptote:.4}"
        );
    }
}

#[test]
fn butterworth_qs_are_consistent() {
    for order in ORDERS_ALL {
        let qs = butterworth_qs(order);
        assert_eq!(qs.len(), order / 2);
        for &q in &qs {
            assert!(q > 0.5, "order={order}: Butterworth section Q {q} ≤ 0.5");
        }
        // Product of biquad Qs (times 1/√2 for the odd-order real pole) is 1/√2.
        let prod: f64 = qs.iter().product();
        let total = if order % 2 == 1 { prod / 2f64.sqrt() } else { prod };
        assert!((total - NEUTRAL_Q).abs() < 1e-12, "order={order}: product {total}");
    }
    // Known values.
    let q4 = butterworth_qs(4);
    assert!((q4[0] - 1.3065629648763766).abs() < 1e-12);
    assert!((q4[1] - 0.541196100146197).abs() < 1e-12);
    assert!((butterworth_qs(2)[0] - NEUTRAL_Q).abs() < 1e-12);
    assert!((butterworth_qs(3)[0] - 1.0).abs() < 1e-12);
}

#[test]
fn stability_over_parameter_sweep() {
    for &fs in &[44100.0, 96000.0] {
        for kind in BandKind::ALL {
            let orders: &[usize] = &ORDERS_ALL;
            for &order in orders {
                let slope = order as f64 * 6.0;
                for &freq in &[20.0, 25.0, 100.0, 1000.0, 10000.0, 20000.0] {
                    for &q in &[Q_MIN, 0.5, NEUTRAL_Q, 1.0, 4.0, 12.0, Q_MAX] {
                        for &gain in &[-36.0, -9.0, 0.0, 6.0, 36.0] {
                            let d = band(kind, freq, gain, q, slope, fs);
                            if !d.is_stable() {
                                panic!("unstable: {kind:?} order={order} f={freq} q={q} g={gain} fs={fs}");
                            }
                            for b in &d.branches {
                                assert!(b.gain.is_finite());
                                for s in &b.stages {
                                    assert!(
                                        s.b0.is_finite() && s.b1.is_finite() && s.b2.is_finite(),
                                        "non-finite numerator: {kind:?} order={order} f={freq} q={q}"
                                    );
                                    assert!(s.a1.is_finite() && s.a2.is_finite());
                                }
                            }
                            for &probe in &[20.0f64, 1000.0, 20000.0] {
                                let p: f64 = probe.min(0.45 * fs);
                                let v = d.response_db(p, fs);
                                assert!(v.is_finite(), "non-finite response: {kind:?} order={order} f={freq} q={q} g={gain}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rendered_audio_matches_analytic_response() {
    let fs = 48000.0;
    // (kind, fc, gain, q, slope)
    let cases = [
        (BandKind::Bell, 1000.0, 9.0, 2.5, 24.0),
        (BandKind::Bell, 1000.0, 9.0, 2.5, 48.0),
        (BandKind::Bell, 700.0, -10.0, 3.0, 96.0),
        (BandKind::LowShelf, 500.0, 6.0, NEUTRAL_Q, 96.0),
        (BandKind::LowPass, 1500.0, 0.0, NEUTRAL_Q, 96.0),
        (BandKind::Bell, 9000.0, -12.0, 1.2, 12.0),
        (BandKind::LowShelf, 4000.0, 8.0, NEUTRAL_Q, 12.0),
        (BandKind::LowShelf, 1500.0, 8.0, NEUTRAL_Q, 30.0),
        (BandKind::HighShelf, 150.0, -7.0, 1.4, 18.0),
        (BandKind::LowPass, 700.0, 0.0, 1.2, 18.0),
        (BandKind::LowPass, 1200.0, 0.0, NEUTRAL_Q, 48.0),
        (BandKind::HighPass, 5000.0, 0.0, NEUTRAL_Q, 24.0),
        (BandKind::HighPass, 400.0, 0.0, NEUTRAL_Q, 6.0),
        (BandKind::Tilt, 1000.0, 6.0, NEUTRAL_Q, 12.0),
    ];
    for (kind, freq, gain, q, slope) in cases {
        let d = band(kind, freq, gain, q, slope, fs);
        for probe in [30.0, 100.0, 400.0, 1000.0, 2500.0, 8000.0, 16000.0] {
            let analytic = d.response_db(probe, fs);
            if analytic < -80.0 || analytic > 36.0 {
                continue; // outside the meaningful measurement range
            }
            let rendered = rms_gain_db(&d, probe, fs);
            assert!(
                (analytic - rendered).abs() < 0.03,
                "{kind:?} order={slope} @ {probe}: analytic {analytic:.4} dB, rendered {rendered:.4} dB"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Shelves
// ---------------------------------------------------------------------------------------------

#[test]
fn shelf_asymptotes_and_corner() {
    // Far asymptotes are checked at a high sample rate so 1 Hz and 150 kHz are valid probes.
    let fs_far = 384_000.0;
    for &gain in &[-18.0, -6.0, 4.5, 12.0] {
        for &order in &ORDERS_ALL {
            for &q in &[NEUTRAL_Q, 1.5] {
                let slope = order as f64 * 6.0;
                let ls = band(BandKind::LowShelf, 800.0, gain, q, slope, fs_far);
                let lo_a = ls.response_db(1.0, fs_far);
                let hi_a = ls.response_db(150_000.0, fs_far);
                let mid = ls.response_db(800.0, fs_far);
                assert!((lo_a - gain).abs() < 0.01, "LS low asymptote order={order} gain={gain} q={q}: {lo_a}");
                assert!(hi_a.abs() < 0.01, "LS high asymptote order={order} gain={gain} q={q}: {hi_a}");
                assert!((mid - gain / 2.0).abs() < 0.01, "LS corner order={order} gain={gain} q={q}: {mid}");

                let hs = band(BandKind::HighShelf, 4000.0, gain, q, slope, fs_far);
                let lo_a = hs.response_db(1.0, fs_far);
                let hi_a = hs.response_db(150_000.0, fs_far);
                let mid = hs.response_db(4000.0, fs_far);
                assert!((hi_a - gain).abs() < 0.01, "HS high asymptote order={order} gain={gain} q={q}: {hi_a}");
                assert!(lo_a.abs() < 0.01, "HS low asymptote order={order} gain={gain} q={q}: {lo_a}");
                assert!((mid - gain / 2.0).abs() < 0.01, "HS corner order={order} gain={gain} q={q}: {mid}");
            }
        }
    }

    let fs = 96000.0;
    // Within 20 Hz – 20 kHz the far end is already at the asymptote for shelves up to 12 dB/oct;
    // steeper shelves get there even faster.
    for &gain in &[-12.0, 9.0] {
        for &order in &[2usize, 3, 4, 6, 10, 16] {
            let slope = order as f64 * 6.0;
            let ls = band(BandKind::LowShelf, 800.0, gain, NEUTRAL_Q, slope, fs);
            assert!((ls.response_db(20.0, fs) - gain).abs() < 0.6, "LS @20Hz order={order} gain={gain}: {}", ls.response_db(20.0, fs));
            assert!(ls.response_db(20000.0, fs).abs() < 0.3, "LS @20kHz order={order} gain={gain}: {}", ls.response_db(20000.0, fs));
            let hs = band(BandKind::HighShelf, 4000.0, gain, NEUTRAL_Q, slope, fs);
            assert!((hs.response_db(20000.0, fs) - gain).abs() < 0.6, "HS @20kHz order={order} gain={gain}: {}", hs.response_db(20000.0, fs));
            assert!(hs.response_db(20.0, fs).abs() < 0.3, "HS @20Hz order={order} gain={gain}: {}", hs.response_db(20.0, fs));
        }
    }

    // A neutral-Q boost shelf falls monotonically with frequency and never leaves its bounds.
    for &order in &[1usize, 2, 3, 4, 8, 16] {
        let ls = band(BandKind::LowShelf, 1000.0, 12.0, NEUTRAL_Q, order as f64 * 6.0, fs);
        let mut prev = f64::INFINITY;
        for i in 0..=200 {
            let f = 20.0 * 1000f64.powf(i as f64 / 200.0);
            let v = ls.response_db(f, fs);
            assert!(v <= prev + 0.02, "LS boost not monotonic at {f:.0} Hz (order {order}): {v} > {prev}");
            // Butterworth-like high orders overshoot the plateau slightly in the transition.
            let over = 0.01 + 0.02 * order as f64 / 16.0;
            assert!(v <= 12.0 + over && v >= -over, "LS boost out of range at {f:.0} Hz (order {order}): {v}");
            prev = v;
        }
    }

    // A 0 dB shelf is exactly flat for any Q and order; for a non-zero gain, Q > neutral bulges
    // the transition above the neutral shelf (corner itself stays at √G).
    for &order in &[2usize, 3, 4, 8, 16] {
        for &q in &[NEUTRAL_Q, 4.0, 20.0] {
            let flat = band(BandKind::LowShelf, 1000.0, 0.0, q, order as f64 * 6.0, fs).response_db(1000.0, fs);
            assert!(flat.abs() < 1e-9, "0 dB shelf order={order} q={q} must be flat: {flat}");
        }
    }
    let peak_near_corner = |q: f64, order: usize| -> f64 {
        let d = band(BandKind::LowShelf, 1000.0, 12.0, q, order as f64 * 6.0, fs);
        (0..=120)
            .map(|i| d.response_db(1000.0 * 2f64.powf((i as f64 - 60.0) / 10.0), fs))
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let neutral = peak_near_corner(NEUTRAL_Q, 4);
    let res = peak_near_corner(4.0, 4);
    assert!(res > neutral + 0.5, "resonant shelf should bulge above the neutral transition: {res} vs {neutral}");
}

#[test]
fn shelf_gets_steeper_with_order() {
    let fs = 96000.0;
    // Low shelf at 1 kHz, +12 dB: half an octave either side of the corner the transition gets
    // narrower for higher orders — closer to 0 dB above the corner and closer to +12 dB below.
    let mut prev_hi = f64::INFINITY;
    let mut prev_lo = f64::NEG_INFINITY;
    let half: f64 = 2f64.sqrt();
    for order in ORDERS_ALL {
        let d = band(BandKind::LowShelf, 1000.0, 12.0, NEUTRAL_Q, order as f64 * 6.0, fs);
        let above = d.response_db(1000.0 * half, fs);
        let below = d.response_db(1000.0 / half, fs);
        assert!(above < prev_hi - 0.0001, "order {order}: gain at fc·√2 = {above:.5} (prev {prev_hi:.5})");
        assert!(below > prev_lo + 0.0001, "order {order}: gain at fc/√2 = {below:.5} (prev {prev_lo:.5})");
        prev_hi = above;
        prev_lo = below;
    }
    // 16th order (96 dB/oct): the corner is a near-step; half an octave away we are at the
    // asymptotes (0 dB above, +12 dB below).
    let d = band(BandKind::LowShelf, 1000.0, 12.0, NEUTRAL_Q, 96.0, fs);
    assert!(d.response_db(1000.0 * half, fs).abs() < 0.05, "{}", d.response_db(1000.0 * half, fs));
    assert!((d.response_db(1000.0 / half, fs) - 12.0).abs() < 0.05, "{}", d.response_db(1000.0 / half, fs));
}

// ---------------------------------------------------------------------------------------------
// Bell
// ---------------------------------------------------------------------------------------------

#[test]
fn bell_peak_half_gain_edges_and_steepness() {
    let fs = 96000.0;
    let fc = 2500.0;
    let gamma = warp(fc, fs);
    for &order in &ORDERS_ALL {
        let slope = order as f64 * 6.0;
        for &q in &[0.5, NEUTRAL_Q, 1.5, 4.0, 12.0] {
            for &gain in &[-18.0, -4.5, 0.0, 6.0, 12.0] {
                let d = band(BandKind::Bell, fc, gain, q, slope, fs);

                // Centre gain is exactly the requested gain and the response there is real
                // positive for every order.
                let hc = d.response(fc, fs);
                assert!((hc.db() - gain).abs() < 1e-9, "bell peak order={order} q={q} gain={gain}: {}", hc.db());
                assert!(hc.im.abs() < 1e-9 && hc.re > 0.0, "bell at fc should be real positive: {hc:?}");

                if gain == 0.0 {
                    for &f in &[20.0, 100.0, 1000.0, 5000.0, 20000.0] {
                        assert!(d.response_db(f, fs).abs() < 1e-9, "0 dB bell order={order} not flat at {f}");
                    }
                    continue;
                }

                // Half-gain points: analog prototype edges at u = k and u = 1/k (k from Q only),
                // mapped to digital frequency through the prewarping tan(π f / fs) = u·γ.
                let k = bell_edge_factor(q);
                let f_hi = (k * gamma).atan() * fs / PI;
                let f_lo = ((1.0 / k) * gamma).atan() * fs / PI;
                for &(f_edge, u) in &[(f_lo, 1.0 / k), (f_hi, k)] {
                    let got = d.response_db(f_edge, fs);
                    assert!(
                        (got - gain / 2.0).abs() < 1e-6,
                        "bell half-gain point order={order} q={q} gain={gain} at u={u}: got {got:.6}, want {:.6}",
                        gain / 2.0
                    );
                }
                // For a low-cutoff bell the digital edges coincide with fc/k and fc·k.
                if fc == 1000.0 {
                    assert!((f_hi - fc * k).abs() / (fc * k) < 0.02);
                    assert!((f_lo - fc / k).abs() / (fc / k) < 0.02);
                }

                // Low-Q bells are broad by nature; their skirts return to unity near the band
                // edges for moderate Q. Check far-field unity where it is meaningful.
                if q >= NEUTRAL_Q {
                    // Order 1 is the broad RBJ biquad; higher orders settle closer to unity.
                    let far_tol = if order == 1 { 1.0 } else { 0.5 };
                    let (lf, hf) = (d.response_db(20.0, fs), d.response_db(20000.0, fs));
                    assert!(lf.abs() < far_tol, "bell LF unity order={order} q={q} gain={gain}: {lf}");
                    assert!(hf.abs() < far_tol, "bell HF unity order={order} q={q} gain={gain}: {hf}");
                }
            }
        }
    }

    // Foot of the ladder: 6 dB/oct (order 1) is a single RBJ peaking biquad, symmetric around
    // fc in the prototype variable.
    let fc_lo = 1000.0;
    let g_lo = warp(fc_lo, fs);
    let r = 2f64.sqrt();
    for &q in &[NEUTRAL_Q, 1.0, 4.0] {
        for &gain in &[-12.0, 6.0] {
            let d = band(BandKind::Bell, fc_lo, gain, q, 6.0, fs);
            assert_eq!(d.stage_count(), 1, "order-1 bell must be one biquad");
            let f_up = (r * g_lo).atan() * fs / PI;
            let f_dn = ((1.0 / r) * g_lo).atan() * fs / PI;
            let a = d.response_db(f_dn, fs);
            let b = d.response_db(f_up, fs);
            assert!((a - b).abs() < 1e-6, "order-1 bell skirt symmetry q={q} gain={gain}: {a} vs {b}");
        }
    }

    // Higher order => steeper shoulders: for a fixed Q and gain, the response at 1.1·fc (outside
    // the half-gain edge for Q = 6) moves closer to 0 dB with every order step, and the section
    // count equals the order.
    let mut prev = f64::INFINITY;
    for &order in &ORDERS_ALL {
        let d = band(BandKind::Bell, 1000.0, 18.0, 6.0, order as f64 * 6.0, fs);
        assert_eq!(d.stage_count(), order, "a bell of order {order} should use {order} biquads");
        let out = d.response_db(1100.0, fs);
        assert!(
            out < prev - 0.001,
            "order {order}: gain at 1.1·fc = {out:.4} (prev {prev:.4})"
        );
        prev = out;
    }
    let top = prev;
    assert!(top > 0.0 && top < 0.6, "96 dB/oct bell shoulder should be close to 0 dB: {top}");

    // Higher Q => narrower bell.
    let wide = band(BandKind::Bell, 1000.0, 12.0, 2.0, 24.0, fs).response_db(1500.0, fs);
    let narrow = band(BandKind::Bell, 1000.0, 12.0, 8.0, 24.0, fs).response_db(1500.0, fs);
    assert!(narrow < wide, "Q should narrow the bell: {narrow} vs {wide}");
}

// ---------------------------------------------------------------------------------------------
// Tilt
// ---------------------------------------------------------------------------------------------

#[test]
fn tilt_passes_through_pivot_and_max_gain_matches_setting() {
    let fs = 48000.0;
    for &pivot in &[200.0, 1000.0, 5000.0] {
        for &g in &[-12.0, -6.0, -1.5, 1.5, 6.0, 12.0] {
            let d = band(BandKind::Tilt, pivot, g, NEUTRAL_Q, 12.0, fs);
            assert!(d.is_stable());
            let at_pivot = d.response_db(pivot, fs);
            assert!(at_pivot.abs() < 1e-9, "tilt at pivot {at_pivot:.3e} dB (gain={g}, pivot={pivot})");

            let low = d.response_db(20.0, fs);
            let high = d.response_db(20000.0, fs);
            if g > 0.0 {
                assert!(low < 0.0 && high > 0.0, "tilt sign gain={g}");
            } else {
                assert!(low > 0.0 && high < 0.0, "tilt sign gain={g}");
            }
            // The configured tilt amount is the ceiling: the curve never significantly
            // exceeds ±gain anywhere.
            for f in [20.0, 50.0, 100.0, 400.0, 1000.0, 2500.0, 8000.0, 16000.0, 20000.0] {
                let db = d.response_db(f, fs);
                assert!(
                    db.abs() <= g.abs() + 0.05,
                    "tilt gain={g} at {f} Hz exceeds the configured max: {db:.3} dB"
                );
            }
        }
    }

    // A +5 dB tilt (pivot 1 kHz) reaches +5 dB at the top and -5 dB at the bottom.
    let d = band(BandKind::Tilt, 1000.0, 5.0, NEUTRAL_Q, 12.0, fs);
    let low = d.response_db(20.0, fs);
    let high = d.response_db(20000.0, fs);
    assert!((high - 5.0).abs() < 0.3, "tilt +5 high ceiling: {high:.3} dB");
    assert!((low + 5.0).abs() < 0.3, "tilt +5 low floor: {low:.3} dB");

    // Zero tilt is exactly flat.
    let d = band(BandKind::Tilt, 1000.0, 0.0, NEUTRAL_Q, 12.0, fs);
    for &f in &[20.0, 100.0, 1000.0, 8000.0, 20000.0] {
        assert!(d.response_db(f, fs).abs() < 1e-9);
    }
}

// ---------------------------------------------------------------------------------------------
// Misc
// ---------------------------------------------------------------------------------------------

#[test]
fn neutral_flat_params_are_no_ops() {
    let fs = 48000.0;
    for kind in [BandKind::LowShelf, BandKind::HighShelf, BandKind::Bell] {
        let orders: &[usize] = &ORDERS_ALL;
        for &order in orders {
            let d = band(kind, 1000.0, 0.0, 0.8, order as f64 * 6.0, fs);
            for &f in &[20.0, 100.0, 1000.0, 5000.0, 20000.0] {
                assert!(d.response_db(f, fs).abs() < 1e-9, "{kind:?} order={order} 0 dB not flat at {f}");
            }
        }
    }
}

#[test]
fn preview_band_defaults_match_hover_hints() {
    // 6 dB/oct for LP/HP, bell and tilt; 12 dB/oct for shelves; Q = 0.707.
    for kind in BandKind::ALL {
        let p = BandParams::new(kind, 1000.0);
        assert!((p.q - NEUTRAL_Q).abs() < 1e-12);
        match kind {
            BandKind::LowPass | BandKind::HighPass | BandKind::Bell | BandKind::Tilt => assert_eq!(p.slope_db_oct, 6.0),
            BandKind::LowShelf | BandKind::HighShelf => assert_eq!(p.slope_db_oct, 12.0),
        }
        let _ = preview_db(&p, 440.0, 48000.0);
    }
}

#[test]
fn edge_factor_matches_classic_bell_half_power_edges() {
    // For the classic analog biquad bell, the −3 dB edges are fc*(sqrt(1+1/(4Q²)) ± 1/(2Q)).
    for &q in &[0.3, NEUTRAL_Q, 1.0, 3.0, 10.0] {
        let k = bell_edge_factor(q);
        let hi = (1.0 + 1.0 / (4.0 * q * q)).sqrt() + 1.0 / (2.0 * q);
        assert!((k - hi).abs() < 1e-12);
        assert!((k - 1.0 / k - 1.0 / q).abs() < 1e-12);
    }
}

#[test]
fn process_is_deterministic_and_reset_clears_state() {
    let d = band(BandKind::Bell, 800.0, 6.0, 2.0, 24.0, 48000.0);
    let mut a = BandProcessor::new(d.clone());
    let mut b = BandProcessor::new(d.clone());
    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    for i in 0..2000 {
        let x = ((i as f64) * 0.05).sin();
        out_a.push(a.process(0, x));
        out_b.push(b.process_stereo(x, x).0);
    }
    assert_eq!(out_a, out_b);
    a.reset();
    let mut c = BandProcessor::new(d);
    for i in 0..2000 {
        let x = ((i as f64) * 0.05).sin();
        assert_eq!(a.process(0, x), c.process(0, x));
    }
}

#[test]
fn design_update_preserves_state_for_same_layout_and_resets_otherwise() {
    let fs = 48000.0;
    let d = band(BandKind::Bell, 800.0, 6.0, 2.0, 24.0, fs);
    let mut p = BandProcessor::new(d.clone());
    for i in 0..400 {
        p.process(0, (i as f64 * 0.07).sin());
    }
    let x = 0.3;

    // Same topology, new frequency: the state is kept, so the next output differs from a
    // freshly reset processor with the new design.
    let d2 = band(BandKind::Bell, 1200.0, 6.0, 2.0, 24.0, fs);
    let mut reset = BandProcessor::new(d2.clone());
    p.set_design_preserving_state(d2.clone());
    assert!((p.process(0, x) - reset.process(0, x)).abs() > 1e-6, "state was not preserved");

        // Order change (topology differs): the state is cleared; output equals a fresh processor.
    let d3 = band(BandKind::Bell, 1200.0, 6.0, 2.0, 48.0, fs);
    let mut fresh = BandProcessor::new(d3.clone());
    p.set_design_preserving_state(d3);
    let (a, b) = (p.process(0, x), fresh.process(0, x));
    assert_eq!(a, b);

    // set_design must resize the state arrays when the stage count changes (e.g. first enabling
    // a band slot whose placeholder had a different layout).
    let mut one = BandProcessor::new(band(BandKind::Bell, 1000.0, 6.0, 2.0, 6.0, fs));
    let two = band(BandKind::Bell, 1000.0, 6.0, 2.0, 12.0, fs);
    assert_eq!(two.stage_count(), 2);
    one.set_design(two.clone());
    let mut fresh_two = BandProcessor::new(two);
    for i in 0..200 {
        let v = (i as f64 * 0.05).sin();
        assert_eq!(one.process(0, v), fresh_two.process(0, v), "set_design left stale state layout at sample {i}");
    }

    // Updating with an identical design does not disturb the output stream.
    let mut a = BandProcessor::new(d2.clone());
    let mut b = BandProcessor::new(d2.clone());
    for i in 0..300 {
        let v = (i as f64 * 0.03).sin();
        a.process(0, v);
        b.process(0, v);
    }
    a.set_design_preserving_state(d2);
    for i in 0..100 {
        let v = (i as f64 * 0.11).cos();
        assert_eq!(a.process(0, v), b.process(0, v));
    }
}

#[test]
fn gain_band_filter_matches_the_static_design() {
    // GainBandFilter recomputes coefficients from a per-sample control value; with a constant
    // value it must reproduce the static band from design_band exactly.
    let fs = 48000.0;
    let cases = [
        (BandKind::Bell, 900.0, 6.0, 2.0, 24.0),
        (BandKind::Bell, 2500.0, -12.0, NEUTRAL_Q, 48.0),
        (BandKind::Bell, 100.0, 9.0, 0.5, 12.0),
        // Odd-order bells exercise the real-root pairing path of the band-pass transform.
        (BandKind::Bell, 1000.0, 6.0, 2.0, 6.0),
        (BandKind::Bell, 900.0, -9.0, 2.0, 18.0),
        (BandKind::Bell, 2500.0, 12.0, 0.4, 90.0),
        (BandKind::Bell, 700.0, -18.0, NEUTRAL_Q, 42.0),
        (BandKind::LowShelf, 900.0, 8.0, NEUTRAL_Q, 18.0),
        (BandKind::LowShelf, 150.0, -18.0, 1.8, 48.0),
        (BandKind::HighShelf, 4000.0, -7.0, 1.4, 30.0),
        (BandKind::HighShelf, 600.0, 12.0, NEUTRAL_Q, 96.0),
        (BandKind::HighShelf, 6000.0, 0.0, 4.0, 6.0),
        (BandKind::Tilt, 1000.0, 6.0, NEUTRAL_Q, 12.0),
        (BandKind::Tilt, 700.0, -12.0, NEUTRAL_Q, 12.0),
        (BandKind::Tilt, 700.0, 0.0, NEUTRAL_Q, 12.0),
    ];
    for (kind, freq, value, q, slope) in cases {
        let core = BandParams { kind, freq, gain_db: value, q, slope_db_oct: slope }.clamped();
        let d = design_band(&core, fs);
        let mut static_proc = BandProcessor::new(d);
        let mut gain_proc = GainBandFilter::new(&core, fs);
        for i in 0..700 {
            let x = (i as f64 * 0.09).sin() * 0.7 + (i as f64 * 0.31).cos() * 0.2;
            let y_static = static_proc.process(0, x);
            let y_gain = gain_proc.process(x, core.gain_db);
            assert!((y_static - y_gain).abs() < 1e-9, "{kind:?} gain={value} order={slope}: static {y_static} vs gain-variable {y_gain}");
        }
    }
}

#[test]
fn gain_band_filter_handles_per_sample_gain_changes() {
    // A bell whose gain is modulated every sample between −12 dB and +6 dB stays bounded and
    // settles to the right static response once the value is held.
    let fs = 48000.0;
    let core = BandParams { kind: BandKind::Bell, freq: 700.0, gain_db: 0.0, q: 3.0, slope_db_oct: 24.0 }.clamped();
    let mut f = GainBandFilter::new(&core, fs);
    let mut peak = 0.0f64;
    for i in 0..4800 {
        let x = 0.4 * (2.0 * core::f64::consts::PI * 700.0 * i as f64 / fs).sin() + 0.2 * (i as f64 * 0.11).sin();
        let value = -3.0 + 9.0 * (i as f64 * 0.02).sin();
        let y = f.process(x, value);
        assert!(y.is_finite());
        peak = peak.max(y.abs());
    }
    assert!(peak < 20.0, "modulated bell output blew up: {peak}");
    // Held at +6 dB the filter matches the static design again.
    let static_core = BandParams { gain_db: 6.0, ..core }.clamped();
    let d = design_band(&static_core, fs);
    let mut r = GainBandFilter::new(&core, fs);
    let mut s = BandProcessor::new(d);
    for i in 0..1000 {
        let x = (i as f64 * 0.07).sin();
        let a = r.process(x, 6.0);
        let b = s.process(0, x);
        assert!((a - b).abs() < 1e-9, "held value mismatch at {i}: {a} vs {b}");
    }
}

#[test]
fn gain_band_filter_reuses_coefficients_within_the_deadband() {
    // The cascade is redesigned only when the smoothed control value moves at least 0.01 dB away
    // from the value it was designed for. That keeps fast attacks at audio-rate updates (they
    // move several dB per sample) while skipping redesigns for jitter and slow tails.
    let fs = 48000.0;
    let core = BandParams {
        kind: BandKind::Bell,
        freq: 1000.0,
        gain_db: 6.0,
        q: NEUTRAL_Q,
        slope_db_oct: 6.0,
    }
    .clamped();
    let input: Vec<f64> = (0..400)
        .map(|i| 0.5 * (i as f64 * 0.21).sin() + 0.2 * (i as f64 * 0.77).cos())
        .collect();
    let run = |values: &[f64]| -> Vec<f64> {
        let mut f = GainBandFilter::new(&core, fs);
        input.iter().zip(values).map(|(&x, &v)| f.process(x, v)).collect()
    };

    // Baseline: designed once at 6 dB and held.
    let held = run(&vec![6.0; input.len()]);

    // A sub-deadband excursion (6.000 → 6.005) keeps the same cascade: bit-identical output.
    let mut drifting = vec![6.0; input.len()];
    for v in drifting.iter_mut().skip(100) {
        *v = 6.005;
    }
    assert_eq!(run(&drifting), held, "values within 0.01 dB must reuse the cascade");

    // Moving at least 0.01 dB away triggers a redesign, so the output changes.
    let mut moved = vec![6.0; input.len()];
    for v in moved.iter_mut().skip(100) {
        *v = 6.011;
    }
    let redesigned = run(&moved);
    assert!(
        redesigned
            .iter()
            .zip(&held)
            .skip(100)
            .any(|(a, b)| (a - b).abs() > 1e-4),
        "moving 0.011 dB away from the designed value must redesign the cascade"
    );

    // A per-sample ramp (like a fast attack moving 0.25 dB per sample) redesigns every sample
    // instead of lagging behind the envelope.
    let ramp: Vec<f64> = (0..input.len())
        .map(|i| if i < 48 { 6.0 + 0.25 * i as f64 } else { 18.0 })
        .collect();
    let ramped = run(&ramp);
    assert!(ramped.iter().all(|v| v.is_finite()));
    // Held at the final value, the filter matches the static design (as in the constant test).
    let final_value = *ramp.last().unwrap();
    let static_core = BandParams {
        gain_db: final_value,
        ..core
    }
    .clamped();
    let d = design_band(&static_core, fs);
    let mut r = GainBandFilter::new(&static_core, fs);
    let mut s = BandProcessor::new(d);
    for i in 0..400 {
        let x = (i as f64 * 0.07).sin();
        let a = r.process(x, final_value);
        let b = s.process(0, x);
        assert!((a - b).abs() < 1e-9, "held value mismatch at {i}: {a} vs {b}");
    }
}

#[test]
fn process_tap_returns_the_unity_gain_branch_output() {
    // LP/HP bands are single-branch filters with gain 1: the tap equals the filtered output.
    let d = band(BandKind::LowPass, 800.0, 0.0, NEUTRAL_Q, 24.0, 48000.0);
    let mut a = BandProcessor::new(d.clone());
    let mut b = BandProcessor::new(d);
    for i in 0..300 {
        let x = (i as f64 * 0.05).sin();
        let (y, tap) = a.process_tap(0, x);
        let y_plain = b.process(0, x);
        assert_eq!(y, y_plain);
        assert!((tap - y).abs() < 1e-12);
    }
}

#[test]
fn stereo_channels_are_independent() {
    let d = band(BandKind::LowPass, 500.0, 0.0, NEUTRAL_Q, 24.0, 48000.0);
    let mut st = BandProcessor::new(d.clone());
    let mut ml = BandProcessor::new(d.clone());
    let mut mr = BandProcessor::new(d);
    for i in 0..1000 {
        let l = ((i as f64) * 0.031).sin();
        let r = ((i as f64) * 0.077).cos() * 0.5;
        let (yl, yr) = st.process_stereo(l, r);
        assert_eq!(yl, ml.process(0, l));
        assert_eq!(yr, mr.process(0, r));
    }
}
