//! Parameter-model tests for the plugin wrapper (no audio processing here; that is `eq-core`).

use std::collections::HashSet;

use eq_core::dynamics::{DetectorMode, DynamicsMode, SidechainEqBand, SidechainEqChain, Weighting};
use eq_core::params::{GAIN_MAX_DB, TILT_MAX_GAIN_DB};
use eq_core::{BandKind, NEUTRAL_Q};
use eq_plugin::{
    AnalyzerResolutionParam, AnalyzerTiltParam, BandKindParam, BandParamSet, ChannelModeParam,
    DetectorParam, DynamicsModeParam, EqParams, KernelPresetParam, MAX_DYN_INSTANCES, NUM_BANDS,
    PhaseModeParam, SC_SRC_FULL, SC_SRC_OWN, ScEntry, ScSection, WeightingParam,
};
use nice_plug::prelude::*;

const FILTER_IDS: [&str; 3] = ["band_freq", "band_gain", "band_q"];
const DYNAMICS_IDS: [&str; 13] = [
    "dyn_on",
    "dyn_mode",
    "dyn_feedback",
    "dyn_threshold",
    "dyn_ratio",
    "dyn_knee",
    "dyn_attack",
    "dyn_release",
    "dyn_shape",
    "dyn_skew",
    "dyn_range",
    "dyn_amount",
    "dyn_offset",
];
const SAT_IDS: [&str; 16] = [
    "sat_pre_drive",
    "sat_pre_bias",
    "sat_pre_fold",
    "sat_pre_soften",
    "sat_pre_hysteresis",
    "sat_pre_memory",
    "sat_pre_mix",
    "sat_pre_trim",
    "sat_post_drive",
    "sat_post_bias",
    "sat_post_fold",
    "sat_post_soften",
    "sat_post_hysteresis",
    "sat_post_memory",
    "sat_post_mix",
    "sat_post_trim",
];

#[test]
fn param_map_lists_every_band_parameter_with_unique_ids() {
    let params = EqParams::default();
    let map = params.param_map();
    // 1 global bypass + 24 bands × (3 filter + 4×13 dynamics + 16 saturation + 1 mix) host
    // parameters.
    assert_eq!(
        map.len(),
        1 + NUM_BANDS
            * (FILTER_IDS.len() + MAX_DYN_INSTANCES * DYNAMICS_IDS.len() + SAT_IDS.len() + 1)
    );
    let ids: HashSet<String> = map.iter().map(|(id, _, _)| id.clone()).collect();
    assert_eq!(ids.len(), map.len(), "parameter IDs must be unique");

    // Mode/topology settings are persisted state, not host parameters: they must not appear in
    // the host's parameter list at all (so hosts cannot automate or show them).
    for band in 1..=NUM_BANDS {
        for name in [
            "band_on",
            "band_type",
            "band_order",
            "band_phase",
            "band_channel",
            "band_kernel",
            "sat_pre_type",
            "sat_post_type",
            "sat_pre_os",
            "sat_post_os",
            "sc_matrix",
        ] {
            let id = format!("{name}_{band}");
            assert!(
                !ids.contains(&id),
                "non-parameter setting leaked into param map: {id}"
            );
        }
    }

    // ID scheme: "bypass", "<name>_<band 1..=24>" for filter/saturation, and
    // "<name>_<instance 1..=4>_<band 1..=24>" for nested dynamics instances. Pinned here so
    // accidental renames (which would break host automation/preset compatibility) are noticed.
    let ids: HashSet<&str> = map.iter().map(|(id, _, _)| id.as_str()).collect();
    for band in 1..=NUM_BANDS {
        for name in FILTER_IDS.iter().chain(SAT_IDS.iter()) {
            let id = format!("{name}_{band}");
            assert!(ids.contains(id.as_str()), "missing parameter ID {id}");
        }
        for instance in 1..=MAX_DYN_INSTANCES {
            for name in DYNAMICS_IDS.iter() {
                let id = format!("{name}_{instance}_{band}");
                assert!(ids.contains(id.as_str()), "missing parameter ID {id}");
            }
        }
    }
    assert!(ids.contains("bypass"));
}

#[test]
fn fresh_instance_has_no_bands_on() {
    let params = EqParams::default();
    assert!(!params.bypass.value());
    for (i, band) in params.bands.iter().enumerate() {
        assert!(!band.is_enabled(), "band {i} must start off");
        assert_eq!(band.kind(), BandKindParam::Bell);
        assert_eq!(band.gain.value(), 0.0);
        assert_eq!(band.order(), 1);
        assert_eq!(band.mix.value(), 100.0);
        assert!((band.q.value() - NEUTRAL_Q as f32).abs() < 1e-6);
        assert_eq!(band.phase(), PhaseModeParam::Minimum);
        assert_eq!(band.channel(), ChannelModeParam::Stereo);
        assert_eq!(band.kernel(), KernelPresetParam::Balanced);
        assert_eq!(band.sat_pre_type(), eq_plugin::SaturationKindParam::Off);
        assert_eq!(band.sat_post_type(), eq_plugin::SaturationKindParam::Off);
        assert_eq!(band.sat_pre_os(), eq_plugin::OversampleParam::X2);
        assert_eq!(band.sat_post_os(), eq_plugin::OversampleParam::X2);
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
        assert!(
            band.freq.name().starts_with(&prefix),
            "{}",
            band.freq.name()
        );
        let dyn_prefix = format!("B{} D1: ", i + 1);
        assert!(
            band.dynamics[0].threshold.name().starts_with(&dyn_prefix),
            "{}",
            band.dynamics[0].threshold.name()
        );
        assert!(
            band.sat_post_drive.name().starts_with(&prefix),
            "{}",
            band.sat_post_drive.name()
        );
    }
    assert_eq!(params.bands[0].freq.name(), "B1: Frequency");
    assert_eq!(params.bands[23].freq.name(), "B24: Frequency");
    assert_eq!(
        params.bands[0].dynamics[0].threshold.name(),
        "B1 D1: Threshold"
    );
    assert_eq!(
        params.bands[23].dynamics[3].release.name(),
        "B24 D4: Release"
    );
    assert_eq!(params.bypass.name(), "Bypass");
}

#[test]
fn persisted_mode_settings_survive_state_round_trip() {
    use eq_plugin::{OversampleParam, SaturationKindParam};

    let source = EqParams::default();
    let b = &source.bands[4];
    b.set_enabled(true);
    b.set_kind(BandKindParam::HighShelf);
    b.set_order(8);
    b.set_phase(PhaseModeParam::Linear);
    b.set_channel(ChannelModeParam::Side);
    b.set_kernel(KernelPresetParam::Long);
    b.set_sat_pre_type(SaturationKindParam::Tape);
    b.set_sat_post_type(SaturationKindParam::Tube);
    b.set_sat_pre_os(OversampleParam::X8);
    b.set_sat_post_os(OversampleParam::Off);
    let fields = source.serialize_fields();

    let restored = EqParams::default();
    restored.deserialize_fields(&fields);
    let rb = &restored.bands[4];
    assert!(rb.is_enabled());
    assert_eq!(rb.kind(), BandKindParam::HighShelf);
    assert_eq!(rb.order(), 8);
    assert_eq!(rb.phase(), PhaseModeParam::Linear);
    assert_eq!(rb.channel(), ChannelModeParam::Side);
    assert_eq!(rb.kernel(), KernelPresetParam::Long);
    assert_eq!(rb.sat_pre_type(), SaturationKindParam::Tape);
    assert_eq!(rb.sat_post_type(), SaturationKindParam::Tube);
    assert_eq!(rb.sat_pre_os(), OversampleParam::X8);
    assert_eq!(rb.sat_post_os(), OversampleParam::Off);
    // Each slot's oversampling feeds only its own saturator parameters.
    assert_eq!(rb.pre_sat().oversample, eq_core::OversampleFactor::X8);
    assert_eq!(rb.post_sat().oversample, eq_core::OversampleFactor::X1);
    // Other bands and untouched bands keep their defaults.
    assert_eq!(restored.bands[0].phase(), PhaseModeParam::Minimum);
    assert_eq!(restored.bands[3].sat_pre_type(), SaturationKindParam::Off);
}

#[test]
fn persisted_analyzer_settings_survive_state_round_trip() {
    let source = EqParams::default();
    assert!(source.analyzer_io());
    assert!(!source.analyzer_ext());
    assert_eq!(source.analyzer_range_db(), 80.0);
    assert_eq!(source.analyzer_resolution(), AnalyzerResolutionParam::Max);
    assert_eq!(source.analyzer_attack_ms(), 15.0);
    assert_eq!(source.analyzer_release_ms(), 150.0);
    assert_eq!(source.analyzer_tilt(), AnalyzerTiltParam::DbOct3);
    source.set_analyzer_io(false);
    source.set_analyzer_ext(true);
    source.set_analyzer_range_db(120.0);
    source.set_analyzer_resolution(AnalyzerResolutionParam::Bpo3);
    source.set_analyzer_attack_ms(40.0);
    source.set_analyzer_release_ms(400.0);
    source.set_analyzer_tilt(AnalyzerTiltParam::Iso226_80Phon);
    let fields = source.serialize_fields();

    let restored = EqParams::default();
    restored.deserialize_fields(&fields);
    assert!(!restored.analyzer_io());
    assert!(restored.analyzer_ext());
    assert_eq!(restored.analyzer_range_db(), 120.0);
    assert_eq!(
        restored.analyzer_resolution(),
        AnalyzerResolutionParam::Bpo3
    );
    assert_eq!(restored.analyzer_attack_ms(), 40.0);
    assert_eq!(restored.analyzer_release_ms(), 400.0);
    assert_eq!(restored.analyzer_tilt(), AnalyzerTiltParam::Iso226_80Phon);
}

#[test]
fn persisted_sidechain_matrix_survives_state_round_trip() {
    use eq_plugin::ScSourcePreset;

    let source = EqParams::default();
    let b = &source.bands[5].dynamics[1];
    b.set_sc_preset(ScSourcePreset::Custom);
    b.set_sc_entry(
        ScSection::Additive,
        SC_SRC_OWN,
        ScEntry::new(DetectorParam::Peak, 12.5, WeightingParam::K),
    );
    b.set_sc_entry(
        ScSection::Relative,
        SC_SRC_OWN,
        ScEntry::new(DetectorParam::Rms, 33.0, WeightingParam::A),
    );
    let mut disabled = ScEntry::new(DetectorParam::Peak, 8.0, WeightingParam::C);
    disabled.enabled = false;
    b.set_sc_entry(ScSection::Relative, SC_SRC_FULL, disabled);
    b.set_sc_entry(
        ScSection::Additive,
        SC_SRC_FULL,
        ScEntry::new(DetectorParam::Peak, 5.0, WeightingParam::None),
    );
    let mut chain = SidechainEqChain::default();
    chain.bands[0] = SidechainEqBand {
        kind: BandKind::HighPass,
        order: 3,
        freq: 120.0,
        gain_db: 0.0,
        q: 0.8,
    };
    chain.bands[1] = SidechainEqBand {
        kind: BandKind::Bell,
        order: 2,
        freq: 2500.0,
        gain_db: -6.0,
        q: 1.4,
    };
    chain.len = 2;
    b.set_sc_eq(ScSection::Additive, SC_SRC_FULL, &chain);
    source.bands[5].set_dynamics_order([2, 1, 3, 0]);
    source.bands[5].dynamics[2].set_present(true);
    let fields = source.serialize_fields();

    let restored = EqParams::default();
    restored.deserialize_fields(&fields);
    let rb = &restored.bands[5].dynamics[1];
    assert_eq!(
        rb.sc_entry(ScSection::Additive, SC_SRC_OWN),
        b.sc_entry(ScSection::Additive, SC_SRC_OWN)
    );
    assert_eq!(
        rb.sc_entry(ScSection::Relative, SC_SRC_OWN),
        b.sc_entry(ScSection::Relative, SC_SRC_OWN)
    );
    assert_eq!(rb.sc_entry(ScSection::Relative, SC_SRC_FULL), disabled);
    assert!(rb.sc_entry(ScSection::Additive, SC_SRC_FULL).present);
    assert_eq!(
        rb.sc_eq(ScSection::Additive, SC_SRC_FULL),
        b.sc_eq(ScSection::Additive, SC_SRC_FULL)
    );
    assert!(rb.sc_eq(ScSection::Relative, SC_SRC_FULL).is_empty());
    assert_eq!(restored.bands[5].dynamics_order(), [2, 1, 3, 0]);
    assert!(restored.bands[5].dynamics[2].is_present());
    assert!(
        restored.bands[4].dynamics[0]
            .sc_entry(ScSection::Additive, SC_SRC_OWN)
            .present
    );
    assert!(
        !restored.bands[4].dynamics[0]
            .sc_entry(ScSection::Relative, SC_SRC_FULL)
            .present
    );
}

#[test]
fn mode_settings_are_not_host_parameters() {
    // Automation-hostile settings (phase engine, kernel, saturation type/on-off, saturation OS)
    // used to be NON_AUTOMATABLE parameters. REAPER's CLAP host ignored that flag, so they are
    // now persisted state fields instead and never reach the host parameter list.
    let params = EqParams::default();
    let map = params.param_map();
    for (id, _, _) in &map {
        for needle in [
            "phase",
            "channel",
            "kernel",
            "sat_pre_type",
            "sat_post_type",
            "sat_pre_os",
            "sat_post_os",
            "sc_matrix",
        ] {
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
                assert_eq!(
                    v as u32,
                    i as u32,
                    "{}: discriminant must equal ALL index",
                    stringify!($ty)
                );
                assert_eq!(
                    <$ty>::from_u32(i as u32),
                    v,
                    "{}: from_u32 round trip",
                    stringify!($ty)
                );
            }
            // Out-of-range persisted values fall back to the documented default.
            assert_eq!(
                <$ty>::from_u32(u32::MAX),
                $default,
                "{}: fallback",
                stringify!($ty)
            );
        };
    }

    check!(PhaseModeParam, PhaseModeParam::Minimum);
    check!(ChannelModeParam, ChannelModeParam::Stereo);
    check!(AnalyzerResolutionParam, AnalyzerResolutionParam::Max);
    check!(AnalyzerTiltParam, AnalyzerTiltParam::DbOct3);
    check!(KernelPresetParam, KernelPresetParam::Balanced);
    check!(SaturationKindParam, SaturationKindParam::Off);
    check!(OversampleParam, OversampleParam::X2);
}

/// A band parameter set with specific plain values (parameters are otherwise only writable by
/// the host / `ParamSetter`).
fn band_with(kind: BandKindParam, freq: f32, gain: f32, q: f32, order: i32) -> BandParamSet {
    let mut b = BandParamSet::new(0);
    b.set_enabled(true);
    b.set_kind(kind);
    b.freq = FloatParam::new(
        "Frequency",
        freq,
        FloatRange::Linear {
            min: 20.0,
            max: 20_000.0,
        },
    );
    b.gain = FloatParam::new(
        "Gain",
        gain,
        FloatRange::Linear {
            min: -36.0,
            max: 36.0,
        },
    );
    b.q = FloatParam::new(
        "Q",
        q,
        FloatRange::Linear {
            min: 0.1,
            max: 30.0,
        },
    );
    b.set_order(order);
    b
}

#[test]
fn dynamics_defaults_and_snapshot_mapping() {
    use eq_core::dynamics::SidechainRole;

    let params = EqParams::default();
    let b = &params.bands[0];
    let d = &b.dynamics[0];
    assert!(!d.on.value());
    assert!(!d.is_present());
    assert!(!b.dynamics_snapshot().any_on());
    let snap = d.dynamics_snapshot();
    assert!(!snap.on);
    assert_eq!(snap.params.mode, DynamicsMode::DownwardCompression);
    assert_eq!(snap.params.threshold_db, -24.0);
    assert_eq!(snap.params.ratio, 4.0);
    assert_eq!(snap.params.knee_db, 6.0);
    assert_eq!(snap.params.attack_ms, 10.0);
    assert_eq!(snap.params.release_ms, 100.0);
    assert_eq!(snap.params.skew, 0.0);
    assert_eq!(snap.params.max_range_db, 12.0);
    assert!(!snap.feedback);
    assert!(snap.has_own_band());
    assert_eq!(snap.amount, 1.0);
    assert_eq!(snap.offset, -24.0);
    assert_eq!(snap.add[SC_SRC_OWN].detector, DetectorParam::Rms);
    assert_eq!(snap.add[SC_SRC_OWN].weighting, WeightingParam::None);
    assert!(snap.rel.iter().all(|e| !e.is_active()));

    // Matrix: one additive own-band contributor with RMS detector and no weighting.
    let m = snap.matrix();
    assert_eq!(m.contributors().len(), 1);
    let c = m.contributors()[0];
    assert_eq!(c.source, SC_SRC_OWN);
    assert_eq!(c.role, SidechainRole::Additive);
    assert_eq!(c.weight, 1.0);
    assert_eq!(c.detector, DetectorMode::Rms { window_ms: 5.0 });
    assert_eq!(c.weighting, Weighting::None);
    assert_eq!(m.amount(), 1.0);
    assert_eq!(m.offset_db(), -24.0);

    // Only contributor topology rebuilds the unit; continuous params, detector/weighting,
    // amount/offset and weights update in place.
    let s0 = snap.structure();
    let mut changed = snap;
    changed.params.threshold_db = -12.0;
    assert_eq!(
        changed.structure(),
        s0,
        "threshold must not rebuild the unit"
    );
    changed.params.mode = DynamicsMode::UpwardCompression;
    assert_eq!(
        changed.structure(),
        s0,
        "mode change must not rebuild the unit"
    );
    changed.add[SC_SRC_OWN].detector = DetectorParam::Peak;
    changed.add[SC_SRC_OWN].weighting = WeightingParam::K;
    changed.offset = -18.0;
    changed.amount = 0.5;
    assert_eq!(
        changed.structure(),
        s0,
        "per-contributor settings update in place"
    );
    let mut topology = snap;
    topology.rel[SC_SRC_FULL] = ScEntry::new(DetectorParam::Peak, 10.0, WeightingParam::None);
    assert_ne!(
        topology.structure(),
        s0,
        "additive topology change rebuilds"
    );

    // Parameter enums map to the core enums.
    for (p, c) in [
        (
            DynamicsModeParam::DownwardCompression,
            DynamicsMode::DownwardCompression,
        ),
        (
            DynamicsModeParam::UpwardCompression,
            DynamicsMode::UpwardCompression,
        ),
        (
            DynamicsModeParam::DownwardExpansion,
            DynamicsMode::DownwardExpansion,
        ),
        (
            DynamicsModeParam::UpwardExpansion,
            DynamicsMode::UpwardExpansion,
        ),
    ] {
        assert_eq!(p.to_core(), c);
    }

    // Empty slots and preset-created sources default to RMS 5 ms / no weighting / weight 1.
    let fresh = &params.bands[1].dynamics[0];
    let empty = fresh.sc_entry(ScSection::Additive, SC_SRC_FULL);
    assert_eq!(empty.detector, DetectorParam::Rms);
    assert_eq!(empty.rms_ms, 5.0);
    assert_eq!(empty.weighting, WeightingParam::None);
    assert_eq!(empty.weight, 1.0);
    fresh.set_sc_preset(eq_plugin::ScSourcePreset::Full);
    let full = fresh.sc_entry(ScSection::Additive, SC_SRC_FULL);
    assert!(full.is_active());
    assert_eq!(full.detector, DetectorParam::Rms);
    assert_eq!(full.rms_ms, 5.0);
    fresh.set_sc_preset(eq_plugin::ScSourcePreset::Rel);
    let rel = fresh.sc_entry(ScSection::Relative, SC_SRC_FULL);
    assert!(rel.is_active());
    assert_eq!(rel.detector, DetectorParam::Rms);
    assert_eq!(rel.rms_ms, 5.0);
    fresh.set_sc_preset(eq_plugin::ScSourcePreset::Ext);
    let ext = fresh.sc_entry(ScSection::Additive, eq_plugin::SC_SRC_EXT);
    assert!(ext.is_active());
    assert_eq!(ext.rms_ms, 5.0);
    assert!(!fresh.sc_entry(ScSection::Additive, SC_SRC_OWN).present);
    fresh.set_sc_preset(eq_plugin::ScSourcePreset::RelExt);
    assert!(fresh.sc_entry(ScSection::Additive, SC_SRC_OWN).is_active());
    let rel_ext = fresh.sc_entry(ScSection::Relative, eq_plugin::SC_SRC_EXT);
    assert!(rel_ext.is_active());
    assert_eq!(rel_ext.rms_ms, 5.0);

    // Same source may appear once in Additive and once in Relative with independent settings.
    let mut peak = band_with(BandKindParam::Bell, 1000.0, 0.0, 0.707, 2);
    peak.dynamics[0].set_present(true);
    peak.dynamics[0].set_sc_entry(
        ScSection::Additive,
        SC_SRC_OWN,
        ScEntry::new(DetectorParam::Peak, 10.0, WeightingParam::K),
    );
    peak.dynamics[0].set_sc_entry(
        ScSection::Relative,
        SC_SRC_OWN,
        ScEntry::new(DetectorParam::Rms, 25.0, WeightingParam::A),
    );
    peak.dynamics[0].threshold = FloatParam::new(
        "Threshold",
        -18.0,
        FloatRange::Linear {
            min: -80.0,
            max: 0.0,
        },
    );
    peak.dynamics[0].on = BoolParam::new("Dynamics on", true);
    let band_snap = peak.dynamics_snapshot();
    assert!(band_snap.any_on());
    assert!(band_snap.present[0]);
    let snap = band_snap.instances[0];
    assert!(snap.on);
    assert_eq!(snap.params.threshold_db, -18.0);
    let m = snap.matrix();
    assert_eq!(m.contributors().len(), 2);
    assert_eq!(m.contributors()[0].role, SidechainRole::Additive);
    assert_eq!(m.contributors()[0].detector, DetectorMode::Peak);
    assert_eq!(m.contributors()[0].weighting, Weighting::K);
    assert_eq!(m.contributors()[1].role, SidechainRole::Relative);
    assert_eq!(
        m.contributors()[1].detector,
        DetectorMode::Rms { window_ms: 25.0 }
    );
    assert_eq!(m.contributors()[1].weighting, Weighting::A);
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
