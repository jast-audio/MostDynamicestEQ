//! Parameter-model tests for the plugin wrapper (no audio processing here; that is `eq-core`).

use std::collections::HashSet;

use eq_core::dynamics::{DetectorMode, DynamicsMode, Weighting};
use eq_core::params::{TILT_MAX_GAIN_DB, GAIN_MAX_DB};
use eq_core::{BandKind, NEUTRAL_Q};
use eq_plugin::{
    BandKindParam, BandParamSet, DetectorParam, DynamicsModeParam, EqParams, KernelPresetParam, PhaseModeParam, WeightingParam,
    NUM_BANDS,
};
use nice_plug::prelude::*;

const FILTER_IDS: [&str; 6] = [
    "band_on",
    "band_type",
    "band_freq",
    "band_gain",
    "band_q",
    "band_order",
];
const DYNAMICS_IDS: [&str; 15] = [
    "dyn_on",
    "dyn_mode",
    "dyn_detector",
    "dyn_rms_ms",
    "dyn_weighting",
    "dyn_threshold",
    "dyn_ratio",
    "dyn_knee",
    "dyn_attack",
    "dyn_release",
    "dyn_shape",
    "dyn_range",
    "dyn_src_own",
    "dyn_src_full",
    "dyn_offset",
];
const SAT_IDS: [&str; 6] = [
    "sat_pre_drive",
    "sat_pre_mix",
    "sat_pre_trim",
    "sat_post_drive",
    "sat_post_mix",
    "sat_post_trim",
];

#[test]
fn param_map_lists_every_band_parameter_with_unique_ids() {
    let params = EqParams::default();
    let map = params.param_map();
    // 1 global bypass + 24 bands × (6 filter + 15 dynamics + 6 saturation) host parameters.
    assert_eq!(
        map.len(),
        1 + NUM_BANDS * (FILTER_IDS.len() + DYNAMICS_IDS.len() + SAT_IDS.len())
    );
    let ids: HashSet<String> = map.iter().map(|(id, _, _)| id.clone()).collect();
    assert_eq!(ids.len(), map.len(), "parameter IDs must be unique");

    // Mode/topology settings are persisted state, not host parameters: they must not appear in
    // the host's parameter list at all (so hosts cannot automate or show them).
    for band in 1..=NUM_BANDS {
        for name in ["band_phase", "band_kernel", "sat_pre_type", "sat_post_type", "sat_os"] {
            let id = format!("{name}_{band}");
            assert!(!ids.contains(&id), "non-parameter setting leaked into param map: {id}");
        }
    }

    // ID scheme: "bypass" and "<name>_<band 1..=24>" for the nested band array. Pinned here so
    // accidental renames (which would break host automation/preset compatibility) are noticed.
    let ids: HashSet<&str> = map.iter().map(|(id, _, _)| id.as_str()).collect();
    for band in 1..=NUM_BANDS {
        for name in FILTER_IDS.iter().chain(DYNAMICS_IDS.iter()).chain(SAT_IDS.iter()) {
            let id = format!("{name}_{band}");
            assert!(ids.contains(id.as_str()), "missing parameter ID {id}");
        }
    }
    assert!(ids.contains("bypass"));
}

#[test]
fn fresh_instance_has_no_bands_on() {
    let params = EqParams::default();
    assert!(!params.bypass.value());
    for (i, band) in params.bands.iter().enumerate() {
        assert!(!band.enabled.value(), "band {i} must start off");
        assert_eq!(band.kind.value(), BandKindParam::Bell);
        assert_eq!(band.gain.value(), 0.0);
        assert_eq!(band.order.value(), 1);
        assert!((band.q.value() - NEUTRAL_Q as f32).abs() < 1e-6);
        assert_eq!(band.phase(), PhaseModeParam::Minimum);
        assert_eq!(band.kernel(), KernelPresetParam::Balanced);
        assert_eq!(band.sat_pre_type(), eq_plugin::SaturationKindParam::Off);
        assert_eq!(band.sat_post_type(), eq_plugin::SaturationKindParam::Off);
        assert_eq!(band.sat_os(), eq_plugin::OversampleParam::X2);
        assert!(!band.is_used(), "fresh slots are unused");
    }
    assert_eq!(params.bands[0].freq.value(), 1000.0);
    // Frequencies of the remaining slots are spread over the audio range.
    assert!(params.bands[1].freq.value() >= 20.0 && params.bands[1].freq.value() <= 20_000.0);
    let core0 = params.bands[0].to_core();
    assert_eq!(core0.kind, BandKind::Bell);
    assert_eq!(core0.slope_db_oct, 6.0);
}

#[test]
fn parameter_names_include_the_band_prefix() {
    let params = EqParams::default();
    for (i, band) in params.bands.iter().enumerate() {
        let prefix = format!("B{}: ", i + 1);
        assert!(band.enabled.name().starts_with(&prefix), "{}", band.enabled.name());
        assert!(band.freq.name().starts_with(&prefix), "{}", band.freq.name());
        assert!(band.dyn_threshold.name().starts_with(&prefix), "{}", band.dyn_threshold.name());
        assert!(band.sat_post_drive.name().starts_with(&prefix), "{}", band.sat_post_drive.name());
    }
    assert_eq!(params.bands[0].freq.name(), "B1: Frequency");
    assert_eq!(params.bands[23].freq.name(), "B24: Frequency");
    assert_eq!(params.bypass.name(), "Bypass");
}

#[test]
fn persisted_mode_settings_survive_state_round_trip() {
    use eq_plugin::{OversampleParam, SaturationKindParam};

    let source = EqParams::default();
    let b = &source.bands[4];
    b.set_phase(PhaseModeParam::Linear);
    b.set_kernel(KernelPresetParam::Long);
    b.set_sat_pre_type(SaturationKindParam::Tape);
    b.set_sat_post_type(SaturationKindParam::Tube);
    b.set_sat_os(OversampleParam::X8);
    let fields = source.serialize_fields();
    // One persisted key per mode setting per band (phase, kernel, sat pre/post type, sat OS,
    // used flag), uniquely suffixed.
    assert_eq!(fields.len(), NUM_BANDS * 6);
    assert!(fields.keys().any(|k| k.contains("phase")), "missing phase key: {:?}", fields.keys().take(6).collect::<Vec<_>>());

    let restored = EqParams::default();
    restored.deserialize_fields(&fields);
    let rb = &restored.bands[4];
    assert_eq!(rb.phase(), PhaseModeParam::Linear);
    assert_eq!(rb.kernel(), KernelPresetParam::Long);
    assert_eq!(rb.sat_pre_type(), SaturationKindParam::Tape);
    assert_eq!(rb.sat_post_type(), SaturationKindParam::Tube);
    assert_eq!(rb.sat_os(), OversampleParam::X8);
    // Other bands and untouched bands keep their defaults.
    assert_eq!(restored.bands[0].phase(), PhaseModeParam::Minimum);
    assert_eq!(restored.bands[3].sat_pre_type(), SaturationKindParam::Off);
}

#[test]
fn mode_settings_are_not_host_parameters() {
    // Automation-hostile settings (phase engine, kernel, saturation type/on-off, saturation OS)
    // used to be NON_AUTOMATABLE parameters. REAPER's CLAP host ignored that flag, so they are
    // now persisted state fields instead and never reach the host parameter list.
    let params = EqParams::default();
    let map = params.param_map();
    for (id, _, _) in &map {
        for needle in ["phase", "kernel", "sat_pre_type", "sat_post_type", "sat_os"] {
            assert!(!id.contains(needle), "unexpected host parameter {id}");
        }
    }
}

#[test]
fn band_kind_round_trips() {
    for kind in BandKind::ALL {
        assert_eq!(BandKindParam::from_core(kind).to_core(), kind);
    }
}

#[test]
fn persisted_enum_discriminants_match_all_indices_and_round_trip() {
    use eq_plugin::{OversampleParam, SaturationKindParam};

    macro_rules! check {
        ($ty:ty, $default:expr) => {
            for (i, &v) in <$ty>::ALL.iter().enumerate() {
                assert_eq!(v as u32, i as u32, "{}: discriminant must equal ALL index", stringify!($ty));
                assert_eq!(<$ty>::from_u32(i as u32), v, "{}: from_u32 round trip", stringify!($ty));
            }
            // Out-of-range persisted values fall back to the documented default.
            assert_eq!(<$ty>::from_u32(u32::MAX), $default, "{}: fallback", stringify!($ty));
        };
    }

    check!(PhaseModeParam, PhaseModeParam::Minimum);
    check!(KernelPresetParam, KernelPresetParam::Balanced);
    check!(SaturationKindParam, SaturationKindParam::Off);
    check!(OversampleParam, OversampleParam::X2);
}

#[test]
fn compact_button_labels_are_short_unique_and_keep_the_full_tooltip() {
    use eq_plugin::{OversampleParam, SaturationKindParam, ShapeParam};

    fn check(control: &str, max_len: usize, options: &[(&str, &str)]) {
        let mut seen = std::collections::HashSet::new();
        for &(short, full) in options {
            assert!(!short.is_empty(), "{control}: empty short label");
            assert!(
                short.chars().count() <= max_len,
                "{control}: button label {short:?} is longer than {max_len} chars"
            );
            assert!(seen.insert(short), "{control}: duplicate button label {short:?}");
            // The tooltip always carries the full label that the dropdown used to show.
            assert!(!full.is_empty(), "{control}: missing tooltip label for {short:?}");
        }
    }

    check(
        "band type",
        5,
        &BandKindParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    // Phase mode and kernel quality have room for their full names.
    check(
        "phase",
        8,
        &PhaseModeParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    check(
        "kernel quality",
        8,
        &KernelPresetParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    check(
        "saturation",
        5,
        &SaturationKindParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    check(
        "oversampling",
        5,
        &OversampleParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    check(
        "dynamics mode",
        5,
        &DynamicsModeParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    check(
        "detector",
        5,
        &DetectorParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    check(
        "weighting",
        5,
        &WeightingParam::ALL.map(|v| (v.short_label(), v.label())),
    );
    check("ballistics", 5, &ShapeParam::ALL.map(|v| (v.short_label(), v.label())));

    // Kernel quality presets: Fast / Balanced / High / Higher / Highest, each twice as long.
    assert_eq!(KernelPresetParam::ALL.len(), 5);
    let halves: Vec<usize> = KernelPresetParam::ALL
        .iter()
        .map(|p| p.to_core().half_length())
        .collect();
    assert_eq!(halves, vec![512, 1024, 2048, 4096, 8192]);
    assert_eq!(KernelPresetParam::from_u32(4), KernelPresetParam::Highest);
    assert_eq!(KernelPresetParam::from_u32(3), KernelPresetParam::Higher);
    assert_eq!(KernelPresetParam::Long.label(), "High");
    assert_eq!(KernelPresetParam::Short.label(), "Fast");
    // Phase mode buttons use the full names.
    assert_eq!(PhaseModeParam::Minimum.short_label(), "Minimum");
    assert_eq!(PhaseModeParam::Linear.short_label(), "Linear");

    // Spot-check that tooltips are the original human-readable labels, not the abbreviations.
    assert_eq!(BandKindParam::LowShelf.short_label(), "LS");
    assert_eq!(BandKindParam::LowShelf.label(), "Low shelf");
    assert_eq!(DynamicsModeParam::DownwardCompression.short_label(), "DnC");
    assert_eq!(DynamicsModeParam::DownwardCompression.label(), "Downward compression");
    assert_eq!(WeightingParam::K.short_label(), "K");
    assert_eq!(WeightingParam::K.label(), "K-weighting");
}

/// A band parameter set with specific plain values (parameters are otherwise only writable by
/// the host / `ParamSetter`).
fn band_with(kind: BandKindParam, freq: f32, gain: f32, q: f32, order: i32) -> BandParamSet {
    let mut b = BandParamSet::new(0);
    b.enabled = BoolParam::new("On", true);
    b.kind = EnumParam::new("Type", kind);
    b.freq = FloatParam::new("Frequency", freq, FloatRange::Linear { min: 20.0, max: 20_000.0 });
    b.gain = FloatParam::new("Gain", gain, FloatRange::Linear { min: -36.0, max: 36.0 });
    b.q = FloatParam::new("Q", q, FloatRange::Linear { min: 0.1, max: 30.0 });
    b.order = IntParam::new("Order", order, IntRange::Linear { min: 1, max: 16 });
    b
}

#[test]
fn dynamics_defaults_and_snapshot_mapping() {
    let params = EqParams::default();
    let b = &params.bands[0];
    assert!(!b.dyn_on.value());
    let snap = b.dynamics_snapshot();
    assert!(!snap.on);
    assert_eq!(snap.params.mode, DynamicsMode::DownwardCompression);
    assert_eq!(snap.params.weighting, Weighting::None);
    assert_eq!(snap.params.threshold_db, -24.0);
    assert_eq!(snap.params.ratio, 4.0);
    assert_eq!(snap.params.knee_db, 6.0);
    assert_eq!(snap.params.attack_ms, 10.0);
    assert_eq!(snap.params.release_ms, 100.0);
    assert_eq!(snap.params.max_range_db, 12.0);
    assert_eq!(snap.detector, DetectorMode::Rms { window_ms: 10.0 });
    assert_eq!((snap.own, snap.full, snap.offset), (1.0, 0.0, 0.0));

    // Matrix: two sources (own band, fullband input) on the level path, same detector for both.
    let m = snap.matrix();
    assert_eq!(m.num_sources(), 2);
    let weights: Vec<f64> = m.sources().iter().map(|s| s.level_weight).collect();
    let detectors: Vec<DetectorMode> = m.sources().iter().map(|s| s.level_detector).collect();
    assert_eq!(weights, vec![1.0, 0.0]);
    assert_eq!(detectors, vec![DetectorMode::Rms { window_ms: 10.0 }; 2]);
    assert_eq!(m.level_offset_db(), 0.0);
    assert!(!m.has_audio_path());

    // Structure changes only when a structural control changes; continuous controls do not.
    let s0 = snap.structure();
    let mut changed = snap;
    changed.params.threshold_db = -12.0;
    assert_eq!(changed.structure(), s0, "threshold must not rebuild the unit");
    changed.params.mode = DynamicsMode::UpwardCompression;
    assert_ne!(changed.structure(), s0, "mode change must rebuild the unit");

    // Parameter enums map to the core enums.
    for (p, c) in [
        (DynamicsModeParam::DownwardCompression, DynamicsMode::DownwardCompression),
        (DynamicsModeParam::UpwardCompression, DynamicsMode::UpwardCompression),
        (DynamicsModeParam::DownwardExpansion, DynamicsMode::DownwardExpansion),
        (DynamicsModeParam::UpwardExpansion, DynamicsMode::UpwardExpansion),
    ] {
        assert_eq!(p.to_core(), c);
    }
    let mut peak = band_with(BandKindParam::Bell, 1000.0, 0.0, 0.707, 2);
    peak.dyn_detector = EnumParam::new("Detector", DetectorParam::Peak);
    peak.dyn_weighting = EnumParam::new("Detector weighting", WeightingParam::K);
    peak.dyn_src_full = FloatParam::new("Fullband level weight", -0.5, FloatRange::Linear { min: -2.0, max: 2.0 });
    peak.dyn_threshold = FloatParam::new("Threshold", -18.0, FloatRange::Linear { min: -80.0, max: 0.0 });
    peak.dyn_on = BoolParam::new("Dynamics on", true);
    let snap = peak.dynamics_snapshot();
    assert!(snap.on);
    assert_eq!(snap.detector, DetectorMode::Peak);
    assert_eq!(snap.params.weighting, Weighting::K);
    assert_eq!(snap.params.threshold_db, -18.0);
    assert_eq!(snap.own, 1.0);
    assert_eq!(snap.full, -0.5);
    let m = snap.matrix();
    let weights: Vec<f64> = m.sources().iter().map(|s| s.level_weight).collect();
    assert_eq!(weights, vec![1.0, -0.5]);
}

#[test]
fn core_mapping_clamps_and_snaps() {
    // Tilt: gain is the maximum tilt gain in dB, clamped to ±12.
    let tilt = band_with(BandKindParam::Tilt, 1000.0, 30.0, 0.707, 2);
    assert_eq!(tilt.to_core().gain_db, TILT_MAX_GAIN_DB);
    assert_eq!(tilt.to_core().kind, BandKind::Tilt);

    // Bell keeps odd orders now: order 3 = 18 dB/oct (three biquad sections).
    let bell = band_with(BandKindParam::Bell, 1000.0, 6.0, 1.0, 3);
    assert_eq!(bell.to_core().slope_db_oct, 18.0);
    let bell1 = band_with(BandKindParam::Bell, 1000.0, 6.0, 1.0, 1);
    assert_eq!(bell1.to_core().slope_db_oct, 6.0);

    // Low-pass keeps odd orders and reaches the top of the ladder (order 16 = 96 dB/oct).
    let lp = band_with(BandKindParam::LowPass, 500.0, 24.0, 2.0, 16);
    let core = lp.to_core();
    assert_eq!(core.kind, BandKind::LowPass);
    assert_eq!(core.slope_db_oct, 96.0);
    assert_eq!(core.gain_db, 24.0); // ignored by LP in the core, but passed through
    assert!(core.gain_db.abs() <= GAIN_MAX_DB);

    // Frequency is clamped to the core range.
    let sub = band_with(BandKindParam::Bell, 5.0, 0.0, 0.707, 2);
    assert_eq!(sub.to_core().freq, eq_core::params::F_MIN);
}
