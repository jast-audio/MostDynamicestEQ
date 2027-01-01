//! Per-band host parameters and persisted band state (filter and saturation).

use eq_core::params::{
    F_MAX, F_MIN, GAIN_MAX_DB, ORDER_MAX, ORDER_MIN, Q_MAX, Q_MIN, SLOPE_STEP_DB_OCT,
};
use eq_core::saturate::{SaturationKind, SaturatorParams};
use eq_core::{BandParams as CoreBandParams, NEUTRAL_Q};
use nice_plug::prelude::*;

use super::{
    BandDynSnap, BandKindParam, ChannelModeParam, DynOrder, DynSnap, DynamicsParamSet,
    KernelPresetParam, MAX_DYN_INSTANCES, NUM_BANDS, OversampleParam, Persisted, PhaseModeParam,
    SaturationKindParam,
};

/// Parameters of one band: filter section, saturation and fixed dynamics instance slots.
#[derive(Params)]
pub struct BandParamSet {
    // --- Filter ---------------------------------------------------------------------------
    // Band on/off, type and order change filter topology/stage layout and can click or gap, so
    // they are persisted state rather than host parameters (REAPER's CLAP host ignores
    // NON_AUTOMATABLE). The same applies to phase, kernel and saturation type/oversampling below.
    #[persist = "band_on"]
    enabled_state: Persisted<bool>,
    /// `BandKindParam` discriminant.
    #[persist = "band_type"]
    kind_state: Persisted<BandKindParam>,
    #[id = "band_freq"]
    pub freq: FloatParam,
    /// Gain in dB for shelves/bell, maximum tilt gain in dB for tilt.
    #[id = "band_gain"]
    pub gain: FloatParam,
    #[id = "band_q"]
    pub q: FloatParam,
    /// Pole order 1..=16 (6..96 dB/oct in 6 dB/oct steps; for bells this is the number of
    /// biquad sections / transition steepness step).
    #[persist = "band_order"]
    order_state: Persisted<u32>,
    /// `PhaseModeParam` discriminant.
    #[persist = "phase"]
    phase: Persisted<PhaseModeParam>,
    /// `ChannelModeParam` discriminant.
    #[persist = "channel"]
    channel: Persisted<ChannelModeParam>,
    /// `KernelPresetParam` discriminant.
    #[persist = "kernel"]
    kernel: Persisted<KernelPresetParam>,
    /// `SaturationKindParam` discriminant of the pre-filter slot (Off = disabled).
    #[persist = "sat_pre_type"]
    sat_pre_kind: Persisted<SaturationKindParam>,
    /// `SaturationKindParam` discriminant of the post-filter slot (Off = disabled).
    #[persist = "sat_post_type"]
    sat_post_kind: Persisted<SaturationKindParam>,
    /// `OversampleParam` discriminant of the pre-filter saturator.
    #[persist = "sat_pre_os"]
    sat_pre_os_factor: Persisted<OversampleParam>,
    /// `OversampleParam` discriminant of the post-filter saturator.
    #[persist = "sat_post_os"]
    sat_post_os_factor: Persisted<OversampleParam>,
    /// 1 between "band added" and "band deleted", 0 for untouched slots. Persisted so a band
    /// switched off stays visible (greyed out) in the graph and band list.
    #[persist = "used"]
    used_state: Persisted<bool>,
    /// Processing/display order of the fixed dynamics instance slots (persisted permutation).
    #[persist = "dyn_order"]
    dyn_order: Persisted<DynOrder>,
    /// Fixed dynamics instance slots for this band.
    #[nested(array, group = "Dynamics")]
    pub dynamics: [DynamicsParamSet; MAX_DYN_INSTANCES],

    // --- Saturation (pre-filter and post-filter slots) ------------------------------------
    #[id = "sat_pre_drive"]
    pub sat_pre_drive: FloatParam,
    #[id = "sat_pre_bias"]
    pub sat_pre_bias: FloatParam,
    #[id = "sat_pre_fold"]
    pub sat_pre_fold: FloatParam,
    #[id = "sat_pre_soften"]
    pub sat_pre_soften: FloatParam,
    #[id = "sat_pre_hysteresis"]
    pub sat_pre_hysteresis: FloatParam,
    #[id = "sat_pre_memory"]
    pub sat_pre_memory: FloatParam,
    #[id = "sat_pre_mix"]
    pub sat_pre_mix: FloatParam,
    #[id = "sat_pre_trim"]
    pub sat_pre_trim: FloatParam,
    #[id = "sat_post_drive"]
    pub sat_post_drive: FloatParam,
    #[id = "sat_post_bias"]
    pub sat_post_bias: FloatParam,
    #[id = "sat_post_fold"]
    pub sat_post_fold: FloatParam,
    #[id = "sat_post_soften"]
    pub sat_post_soften: FloatParam,
    #[id = "sat_post_hysteresis"]
    pub sat_post_hysteresis: FloatParam,
    #[id = "sat_post_memory"]
    pub sat_post_memory: FloatParam,
    #[id = "sat_post_mix"]
    pub sat_post_mix: FloatParam,
    #[id = "sat_post_trim"]
    pub sat_post_trim: FloatParam,
    /// Dry/wet blend of the band's effect (0 = clean dry, 1 = fully processed).
    #[id = "band_mix"]
    pub mix: FloatParam,
}

impl BandParamSet {
    /// Defaults for band `index`: all bands start off, so a fresh instance has no bands.
    /// Slot 0 defaults to 1 kHz; the other slots are spread over the audio range.
    pub fn new(index: usize) -> Self {
        let default_freq = if index == 0 {
            1000.0
        } else {
            (F_MIN * (F_MAX / F_MIN).powf(index as f64 / (NUM_BANDS - 1) as f64)) as f32
        };
        let prefix = format!("B{}: ", index + 1);
        let name = |s: &str| format!("{prefix}{s}");
        Self {
            enabled_state: Persisted::new(false),
            kind_state: Persisted::new(BandKindParam::Bell),
            freq: FloatParam::new(
                name("Frequency"),
                default_freq,
                FloatRange::Skewed {
                    min: F_MIN as f32,
                    max: F_MAX as f32,
                    factor: FloatRange::skew_factor(-2.0),
                },
            )
            .with_unit(" Hz")
            .with_step_size(0.01),
            gain: FloatParam::new(
                name("Gain"),
                0.0,
                FloatRange::Linear {
                    min: -(GAIN_MAX_DB as f32),
                    max: GAIN_MAX_DB as f32,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            q: FloatParam::new(
                name("Q"),
                NEUTRAL_Q as f32,
                FloatRange::Skewed {
                    min: Q_MIN as f32,
                    max: Q_MAX as f32,
                    factor: FloatRange::skew_factor(-2.0),
                },
            )
            .with_step_size(0.001),
            order_state: Persisted::new(1),
            phase: Persisted::new(PhaseModeParam::Minimum),
            channel: Persisted::new(ChannelModeParam::Stereo),
            kernel: Persisted::new(KernelPresetParam::Balanced),
            sat_pre_kind: Persisted::new(SaturationKindParam::Off),
            sat_post_kind: Persisted::new(SaturationKindParam::Off),
            sat_pre_os_factor: Persisted::new(OversampleParam::X2),
            sat_post_os_factor: Persisted::new(OversampleParam::X2),
            used_state: Persisted::new(false),
            dyn_order: Persisted::new(DynOrder::identity()),
            dynamics: std::array::from_fn(|instance| DynamicsParamSet::new(index, instance)),

            sat_pre_drive: FloatParam::new(
                name("Pre drive"),
                0.0,
                FloatRange::Linear {
                    min: -24.0,
                    max: 36.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            sat_pre_bias: FloatParam::new(
                name("Pre bias"),
                0.28,
                FloatRange::Linear {
                    min: 0.0,
                    max: 0.75,
                },
            )
            .with_step_size(0.001),
            sat_pre_fold: FloatParam::new(
                name("Pre fold"),
                60.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.1),
            sat_pre_soften: FloatParam::new(
                name("Pre soften"),
                20.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.1),
            sat_pre_hysteresis: FloatParam::new(
                name("Pre hysteresis"),
                45.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.1),
            sat_pre_memory: FloatParam::new(
                name("Pre memory time"),
                0.1,
                FloatRange::Skewed {
                    min: 0.01,
                    max: 5.0,
                    factor: FloatRange::skew_factor(-2.0),
                },
            )
            .with_step_size(0.001),
            sat_pre_mix: FloatParam::new(
                name("Pre mix"),
                100.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.01),
            sat_pre_trim: FloatParam::new(
                name("Pre output trim"),
                0.0,
                FloatRange::Linear {
                    min: -24.0,
                    max: 24.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            sat_post_drive: FloatParam::new(
                name("Post drive"),
                0.0,
                FloatRange::Linear {
                    min: -24.0,
                    max: 36.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            sat_post_bias: FloatParam::new(
                name("Post bias"),
                0.28,
                FloatRange::Linear {
                    min: 0.0,
                    max: 0.75,
                },
            )
            .with_step_size(0.001),
            sat_post_fold: FloatParam::new(
                name("Post fold"),
                60.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.1),
            sat_post_soften: FloatParam::new(
                name("Post soften"),
                20.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.1),
            sat_post_hysteresis: FloatParam::new(
                name("Post hysteresis"),
                45.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.1),
            sat_post_memory: FloatParam::new(
                name("Post memory time"),
                0.1,
                FloatRange::Skewed {
                    min: 0.01,
                    max: 5.0,
                    factor: FloatRange::skew_factor(-2.0),
                },
            )
            .with_step_size(0.001),
            sat_post_mix: FloatParam::new(
                name("Post mix"),
                100.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_step_size(0.01),
            sat_post_trim: FloatParam::new(
                name("Post output trim"),
                0.0,
                FloatRange::Linear {
                    min: -24.0,
                    max: 24.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            mix: FloatParam::new(
                name("Mix"),
                100.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_unit("%")
            .with_step_size(1.0),
        }
    }

    // --- Persisted (non-parameter) mode settings ---------------------------------------------

    pub fn is_enabled(&self) -> bool {
        self.enabled_state.get()
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled_state.set(enabled);
    }

    pub fn kind(&self) -> BandKindParam {
        self.kind_state.get()
    }

    pub fn set_kind(&self, kind: BandKindParam) {
        self.kind_state.set(kind);
    }

    /// Pole order 1..=16 (6..96 dB/oct in 6 dB/oct steps).
    pub fn order(&self) -> i32 {
        (self.order_state.get() as i32).clamp(ORDER_MIN as i32, ORDER_MAX as i32)
    }

    pub fn set_order(&self, order: i32) {
        self.order_state
            .set(order.clamp(ORDER_MIN as i32, ORDER_MAX as i32) as u32);
    }

    pub fn phase(&self) -> PhaseModeParam {
        self.phase.get()
    }
    pub fn set_phase(&self, v: PhaseModeParam) {
        self.phase.set(v);
    }
    pub fn channel(&self) -> ChannelModeParam {
        self.channel.get()
    }
    pub fn set_channel(&self, v: ChannelModeParam) {
        self.channel.set(v);
    }
    pub fn kernel(&self) -> KernelPresetParam {
        self.kernel.get()
    }
    pub fn set_kernel(&self, v: KernelPresetParam) {
        self.kernel.set(v);
    }
    pub fn sat_pre_type(&self) -> SaturationKindParam {
        self.sat_pre_kind.get()
    }
    pub fn set_sat_pre_type(&self, v: SaturationKindParam) {
        self.sat_pre_kind.set(v);
    }
    pub fn sat_post_type(&self) -> SaturationKindParam {
        self.sat_post_kind.get()
    }
    pub fn set_sat_post_type(&self, v: SaturationKindParam) {
        self.sat_post_kind.set(v);
    }
    pub fn sat_pre_os(&self) -> OversampleParam {
        self.sat_pre_os_factor.get()
    }
    pub fn set_sat_pre_os(&self, v: OversampleParam) {
        self.sat_pre_os_factor.set(v);
    }
    pub fn sat_post_os(&self) -> OversampleParam {
        self.sat_post_os_factor.get()
    }
    pub fn set_sat_post_os(&self, v: OversampleParam) {
        self.sat_post_os_factor.set(v);
    }

    /// Saturation type of the pre- (`pre = true`) or post-filter slot.
    pub fn sat_kind(&self, pre: bool) -> SaturationKindParam {
        if pre {
            self.sat_pre_type()
        } else {
            self.sat_post_type()
        }
    }

    pub fn set_sat_kind(&self, pre: bool, kind: SaturationKindParam) {
        if pre {
            self.set_sat_pre_type(kind);
        } else {
            self.set_sat_post_type(kind);
        }
    }

    pub fn sat_drive(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_drive
        } else {
            &self.sat_post_drive
        }
    }

    pub fn sat_bias(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_bias
        } else {
            &self.sat_post_bias
        }
    }

    pub fn sat_fold(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_fold
        } else {
            &self.sat_post_fold
        }
    }

    pub fn sat_soften(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_soften
        } else {
            &self.sat_post_soften
        }
    }

    pub fn sat_hysteresis(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_hysteresis
        } else {
            &self.sat_post_hysteresis
        }
    }

    pub fn sat_memory(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_memory
        } else {
            &self.sat_post_memory
        }
    }

    pub fn sat_mix(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_mix
        } else {
            &self.sat_post_mix
        }
    }

    pub fn sat_trim(&self, pre: bool) -> &FloatParam {
        if pre {
            &self.sat_pre_trim
        } else {
            &self.sat_post_trim
        }
    }

    pub fn sat_os(&self, pre: bool) -> OversampleParam {
        if pre {
            self.sat_pre_os()
        } else {
            self.sat_post_os()
        }
    }

    pub fn set_sat_os(&self, pre: bool, os: OversampleParam) {
        if pre {
            self.set_sat_pre_os(os);
        } else {
            self.set_sat_post_os(os);
        }
    }

    /// Section title for the pre- or post-filter saturation slot.
    pub fn sat_label(pre: bool) -> &'static str {
        if pre {
            "Pre-saturation"
        } else {
            "Post-saturation"
        }
    }

    /// Persistent-ID salt of the pre- or post-filter saturation section of `band`.
    pub fn sat_id_salt(band: usize, pre: bool) -> (&'static str, usize) {
        if pre {
            ("pre_sat", band)
        } else {
            ("post_sat", band)
        }
    }
    /// Whether this slot holds a band (set when a band is added, cleared when it is deleted).
    pub fn is_used(&self) -> bool {
        self.used_state.get()
    }
    pub fn set_used(&self, used: bool) {
        self.used_state.set(used);
    }

    fn sat_params(&self, pre: bool) -> SaturatorParams {
        let kind = match self.sat_kind(pre) {
            SaturationKindParam::Off => SaturationKind::Off,
            SaturationKindParam::SoftClip => SaturationKind::SoftClip,
            SaturationKindParam::Tube => SaturationKind::Tube {
                bias: self.sat_bias(pre).value().clamp(0.0, 0.75) as f64,
            },
            SaturationKindParam::DiodeFold => SaturationKind::DiodeFold {
                fold: (self.sat_fold(pre).value().clamp(0.0, 100.0) / 100.0) as f64,
                soften: (self.sat_soften(pre).value().clamp(0.0, 100.0) / 100.0) as f64,
            },
            SaturationKindParam::Tape => SaturationKind::Tape {
                hysteresis: (self.sat_hysteresis(pre).value().clamp(0.0, 100.0) / 100.0) as f64,
                memory_ms: self.sat_memory(pre).value().max(0.001) as f64,
            },
        };
        SaturatorParams {
            kind,
            drive_db: self.sat_drive(pre).value() as f64,
            mix: (self.sat_mix(pre).value().clamp(0.0, 100.0) / 100.0) as f64,
            output_db: self.sat_trim(pre).value() as f64,
            oversample: self.sat_os(pre).to_core(),
        }
    }

    pub fn pre_sat(&self) -> SaturatorParams {
        self.sat_params(true)
    }

    pub fn post_sat(&self) -> SaturatorParams {
        self.sat_params(false)
    }

    /// Current filter values mapped into the DSP core. Clamping (including the tilt gain limit)
    /// and slope snapping are owned by `BandParams::clamped`.
    pub fn to_core(&self) -> CoreBandParams {
        CoreBandParams {
            kind: self.kind().to_core(),
            freq: self.freq.value() as f64,
            gain_db: self.gain.value() as f64,
            q: self.q.value() as f64,
            slope_db_oct: self.order() as f64 * SLOPE_STEP_DB_OCT,
        }
        .clamped()
    }

    /// Persisted processing/display order of the fixed dynamics instance slots.
    pub fn dynamics_order(&self) -> [u8; MAX_DYN_INSTANCES] {
        self.dyn_order.get().slots()
    }

    pub fn set_dynamics_order(&self, order: [u8; MAX_DYN_INSTANCES]) {
        self.dyn_order.set(DynOrder::from_slots(order));
    }

    /// True while any present dynamics instance is enabled (`on`) and the band's filter type
    /// supports dynamics.
    pub fn any_dynamics_on(&self) -> bool {
        self.kind().to_core().supports_dynamics()
            && self
                .dynamics
                .iter()
                .any(|instance| instance.is_present() && instance.on.value())
    }

    /// Snapshot of all dynamics instances (read once per block).
    pub fn dynamics_snapshot(&self) -> BandDynSnap {
        BandDynSnap {
            present: std::array::from_fn(|i| self.dynamics[i].is_present()),
            instances: std::array::from_fn(|i| {
                let instance = &self.dynamics[i];
                if instance.is_present() {
                    instance.dynamics_snapshot()
                } else {
                    DynSnap::default()
                }
            }),
            order: self.dynamics_order(),
        }
    }
}
