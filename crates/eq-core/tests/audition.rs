//! Band-audition filter design: isolated, gain-matched band shapes.

use eq_core::params::NEUTRAL_Q;
use eq_core::*;

const FS: f64 = 48_000.0;

fn params(kind: BandKind, freq: f64, gain_db: f64, q: f64, slope: f64) -> BandParams {
    BandParams {
        kind,
        freq,
        gain_db,
        q,
        slope_db_oct: slope,
    }
    .clamped()
}

fn mag_db(design: &BandDesign, freq: f64) -> f64 {
    20.0 * design.response(freq, FS).norm().log10()
}

#[test]
fn bell_audition_matches_the_band_gain_in_the_band_and_is_silent_outside() {
    for gain_db in [9.0, -9.0, 26.0, -26.0] {
        let p = params(BandKind::Bell, 1000.0, gain_db, 2.0, 12.0);
        let design = audition_design(&p, FS).expect("bell has an audition design");
        let at_centre = mag_db(&design, 1000.0);
        assert!(
            (at_centre - gain_db).abs() < 0.15,
            "bell {gain_db:+} dB: audition centre gain {at_centre:.2} dB"
        );
        // The audition is band-limited: far outside the bell it is strongly attenuated.
        let far_low = mag_db(&design, 50.0);
        let far_high = mag_db(&design, 15_000.0);
        assert!(
            far_low < -15.0,
            "bell {gain_db:+} dB: low skirt {far_low:.1} dB"
        );
        assert!(
            far_high < -15.0,
            "bell {gain_db:+} dB: high skirt {far_high:.1} dB"
        );
        assert!(design.is_stable());
    }
}

#[test]
fn high_order_bell_audition_stays_stable_and_keeps_the_centre_gain() {
    for slope in [6.0, 24.0, 48.0, 96.0] {
        for gain_db in [12.0, -12.0] {
            let p = params(BandKind::Bell, 800.0, gain_db, 1.2, slope);
            let design = audition_design(&p, FS).unwrap();
            let at_centre = mag_db(&design, 800.0);
            assert!(
                (at_centre - gain_db).abs() < 0.25,
                "bell {gain_db:+} dB @ {slope} dB/oct: centre {at_centre:.2} dB"
            );
            assert!(
                design.is_stable(),
                "bell audition unstable at {slope} dB/oct"
            );
            assert!(mag_db(&design, 40.0) < -20.0);
        }
    }
}

#[test]
fn near_zero_db_bell_auditions_as_a_normalized_band_shape() {
    let reference = params(BandKind::Bell, 1000.0, 0.0, 2.0, 12.0);
    let reference = audition_design(&reference, FS).unwrap();
    let reference_mag = reference.response(1000.0, FS).norm();
    // A 0 dB bell auditions at the minimum positive gain: about +0.1 dB in-band, never silent.
    assert!((20.0 * reference_mag.log10() - AUDITION_MIN_GAIN_DB).abs() < 0.02);
    for gain_db in [-0.05, -0.001, 0.0, 0.03] {
        let p = params(BandKind::Bell, 1000.0, gain_db, 2.0, 12.0);
        let design = audition_design(&p, FS).unwrap();
        let centre = design.response(1000.0, FS).norm();
        // The clamped audition gain keeps the sign of the band gain.
        let expected_db = if gain_db < 0.0 {
            -AUDITION_MIN_GAIN_DB
        } else {
            AUDITION_MIN_GAIN_DB
        };
        assert!(
            (20.0 * centre.log10() - expected_db).abs() < 0.02,
            "gain {gain_db}: centre {centre} should be {expected_db:+.2} dB"
        );
        // Roughly the same normalized shape as the reference (0 dB) bell at every frequency
        // (the bell shape varies very slightly with the gain sign).
        for f in [100.0, 500.0, 2000.0, 6000.0] {
            let r_db = 20.0 * (design.response(f, FS).norm() / centre).log10();
            let rr_db = 20.0 * (reference.response(f, FS).norm() / reference_mag).log10();
            assert!(
                (r_db - rr_db).abs() < 0.2,
                "gain {gain_db} normalized shape differs at {f} Hz: {r_db:.2} vs {rr_db:.2} dB"
            );
        }
        // Still band-limited despite the tiny gain.
        assert!(mag_db(&design, 60.0) < -20.0);
        assert!(design.is_stable());
    }
}

#[test]
fn shelf_audition_matches_the_gain_in_the_shelf_region_and_cuts_the_rest() {
    for gain_db in [6.0, -6.0, 12.0] {
        let low = params(BandKind::LowShelf, 400.0, gain_db, NEUTRAL_Q, 12.0);
        let design = audition_design(&low, FS).unwrap();
        let low_db = mag_db(&design, 40.0);
        assert!(
            (low_db - gain_db).abs() < 0.25,
            "low shelf {gain_db:+}: low-region gain {low_db:.2} dB"
        );
        let high_db = mag_db(&design, 12_000.0);
        assert!(
            high_db < -25.0,
            "low shelf {gain_db:+}: highs should be removed, got {high_db:.1} dB"
        );

        let high = params(BandKind::HighShelf, 3000.0, gain_db, NEUTRAL_Q, 12.0);
        let design = audition_design(&high, FS).unwrap();
        let high_db = mag_db(&design, 12_000.0);
        assert!(
            (high_db - gain_db).abs() < 0.25,
            "high shelf {gain_db:+}: high-region gain {high_db:.2} dB"
        );
        let low_db = mag_db(&design, 50.0);
        assert!(
            low_db < -25.0,
            "high shelf {gain_db:+}: lows should be removed, got {low_db:.1} dB"
        );
    }
}

#[test]
fn lp_hp_audition_is_the_complementary_filter() {
    let lp = params(BandKind::LowPass, 1000.0, 0.0, NEUTRAL_Q, 24.0);
    let hp = params(BandKind::HighPass, 1000.0, 0.0, NEUTRAL_Q, 24.0);
    let lp_audition = audition_design(&lp, FS).unwrap();
    let hp_design = design_band(&hp, FS);
    for f in [100.0, 500.0, 1000.0, 2000.0, 8000.0] {
        let a = mag_db(&lp_audition, f);
        let b = hp_design.response_db(f, FS);
        assert!(
            (a - b).abs() < 1e-9,
            "LP audition at {f} Hz ({a:.2}) must equal HP ({b:.2})"
        );
    }
    // The auditioned side is the loud one for the cut band.
    assert!(mag_db(&lp_audition, 8000.0) > -0.5);
    assert!(mag_db(&lp_audition, 100.0) < -30.0);

    let hp_audition = audition_design(&hp, FS).unwrap();
    let lp_design = design_band(&lp, FS);
    for f in [100.0, 1000.0, 8000.0] {
        assert!((mag_db(&hp_audition, f) - lp_design.response_db(f, FS)).abs() < 1e-9);
    }
}

#[test]
fn tilt_has_no_audition_design() {
    let tilt = params(BandKind::Tilt, 1000.0, 6.0, NEUTRAL_Q, 6.0);
    assert!(audition_design(&tilt, FS).is_none());
}
