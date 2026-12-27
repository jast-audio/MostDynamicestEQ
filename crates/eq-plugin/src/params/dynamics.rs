//! Per-instance dynamics host parameters and per-block snapshots.

use eq_core::dynamics::{
    DetectorMode, DynamicsParams, SidechainContributor, SidechainEqChain, SidechainMatrix,
    SidechainRole,
};
use nice_plug::prelude::*;

use super::{
    DetectorParam, DynamicsModeParam, Persisted, PersistedSidechain, ScEntry, ScSection,
    ScSourcePreset, ShapeParam, WeightingParam, MAX_DYN_INSTANCES, NUM_SC_SOURCES, SC_SRC_EXT,
    SC_SRC_FULL, SC_SRC_OWN,
};

/// Parameters of one dynamics mode instance.
#[derive(Params)]
pub struct DynamicsParamSet {
    /// Per-instance bypass / enable.
    #[id = "dyn_on"]
    pub on: BoolParam,
    #[id = "dyn_mode"]
    pub mode: EnumParam<DynamicsModeParam>,
    /// Detect the band signal after this instance's gain reduction instead of before it.
    #[id = "dyn_feedback"]
    pub feedback: BoolParam,
    #[id = "dyn_threshold"]
    pub threshold: FloatParam,
    #[id = "dyn_ratio"]
    pub ratio: FloatParam,
    #[id = "dyn_knee"]
    pub knee: FloatParam,
    #[id = "dyn_attack"]
    pub attack: FloatParam,
    #[id = "dyn_release"]
    pub release: FloatParam,
    #[id = "dyn_shape"]
    pub shape: EnumParam<ShapeParam>,
    /// Ballistics curve skew in -1..=1 (ignored for `Exponential`).
    #[id = "dyn_skew"]
    pub skew: FloatParam,
    /// Maximum magnitude of the reduction in dB.
    #[id = "dyn_range"]
    pub range: FloatParam,
    /// Relative section influence, in percent (0-100).
    #[id = "dyn_amount"]
    pub amount: FloatParam,
    /// Offset shifting the relative difference centre, in dB (ignored without relative
    /// contributors).
    #[id = "dyn_offset"]
    pub offset: FloatParam,
    /// 1 while this slot is part of the band's dynamics list.
    #[persist = "used"]
    present_state: Persisted<bool>,
    /// Persisted sidechain matrix (contributors + per-contributor detector/weighting).
    #[persist = "sc_matrix"]
    sc_matrix: PersistedSidechain,
}

impl DynamicsParamSet {
    pub fn new(band: usize, instance: usize) -> Self {
        let d = DynamicsParams::default();
        let prefix = format!("B{} D{}: ", band + 1, instance + 1);
        let name = |s: &str| format!("{prefix}{s}");
        Self {
            on: BoolParam::new(name("On"), false),
            mode: EnumParam::new(name("Mode"), DynamicsModeParam::DownwardCompression),
            feedback: BoolParam::new(name("Feedback"), false),
            threshold: FloatParam::new(
                name("Threshold"),
                d.threshold_db as f32,
                FloatRange::Linear {
                    min: -80.0,
                    max: 0.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            ratio: FloatParam::new(
                name("Ratio"),
                d.ratio as f32,
                FloatRange::Skewed {
                    min: 1.0,
                    max: 20.0,
                    factor: FloatRange::skew_factor(-1.5),
                },
            )
            .with_step_size(0.01),
            knee: FloatParam::new(
                name("Knee"),
                d.knee_db as f32,
                FloatRange::Linear {
                    min: 0.0,
                    max: 24.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            attack: FloatParam::new(
                name("Attack"),
                d.attack_ms as f32,
                FloatRange::Skewed {
                    min: 0.02,
                    max: 500.0,
                    factor: FloatRange::skew_factor(-2.0),
                },
            )
            .with_unit(" ms")
            .with_step_size(0.01),
            release: FloatParam::new(
                name("Release"),
                d.release_ms as f32,
                FloatRange::Skewed {
                    min: 1.0,
                    max: 5000.0,
                    factor: FloatRange::skew_factor(-2.0),
                },
            )
            .with_unit(" ms")
            .with_step_size(0.01),
            shape: EnumParam::new(name("Ballistics"), ShapeParam::Exponential),
            skew: FloatParam::new(
                name("Skew"),
                d.skew as f32,
                FloatRange::Linear {
                    min: -1.0,
                    max: 1.0,
                },
            )
            .with_step_size(0.01),
            range: FloatParam::new(
                name("Max range"),
                d.max_range_db as f32,
                FloatRange::Linear {
                    min: 0.0,
                    max: 36.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            amount: FloatParam::new(
                name("Relative amount"),
                100.0,
                FloatRange::Linear {
                    min: 0.0,
                    max: 100.0,
                },
            )
            .with_unit("%")
            .with_step_size(1.0),
            offset: FloatParam::new(
                name("Sidechain offset"),
                -24.0,
                FloatRange::Linear {
                    min: -60.0,
                    max: 0.0,
                },
            )
            .with_unit(" dB")
            .with_step_size(0.01),
            present_state: Persisted::new(false),
            sc_matrix: PersistedSidechain::default(),
        }
    }

    pub fn is_present(&self) -> bool {
        self.present_state.get()
    }

    pub fn set_present(&self, present: bool) {
        self.present_state.set(present);
    }

    pub fn sc_entry(&self, section: ScSection, source: usize) -> ScEntry {
        self.sc_matrix.entry(section, source)
    }

    pub fn set_sc_entry(&self, section: ScSection, source: usize, entry: ScEntry) {
        self.sc_matrix.set_entry(section, source, entry);
    }

    /// Persisted minimum-phase sidechain EQ chain for a contributor. Only wideband and external
    /// sources have a chain; other sources return an empty chain.
    pub fn sc_eq(&self, section: ScSection, source: usize) -> SidechainEqChain {
        self.sc_matrix.eq_chain(section, source)
    }

    pub fn set_sc_eq(&self, section: ScSection, source: usize, chain: &SidechainEqChain) {
        self.sc_matrix.set_eq_chain(section, source, chain);
    }

    fn sc_entries_for(&self, section: ScSection) -> [ScEntry; NUM_SC_SOURCES] {
        self.sc_matrix.entries(section)
    }

    /// Reset the persisted sidechain matrix to the fresh-instance default (own band additive).
    pub fn reset_sc_matrix(&self) {
        for section in [ScSection::Additive, ScSection::Relative] {
            for source in 0..NUM_SC_SOURCES {
                self.sc_matrix.set_entry(section, source, ScEntry::empty());
            }
        }
        self.sc_matrix.set_entry(
            ScSection::Additive,
            SC_SRC_OWN,
            ScEntry::new(DetectorParam::Rms, 5.0, WeightingParam::None),
        );
        self.sc_matrix.clear_eq_chains();
    }

    pub fn has_active_relative(&self) -> bool {
        self.sc_entries_for(ScSection::Relative)
            .iter()
            .any(|e| e.is_active())
    }

    /// True when this instance's sidechain uses the band's own signal (additive or relative).
    pub fn has_own_band(&self) -> bool {
        self.sc_entry(ScSection::Additive, SC_SRC_OWN).is_active()
            || self.sc_entry(ScSection::Relative, SC_SRC_OWN).is_active()
    }

    /// Rewrite the matrix for a preset (Band/Full/Rel); Custom leaves the matrix untouched.
    /// Detector/weighting settings on reused sources are preserved where possible.
    pub fn set_sc_preset(&self, preset: ScSourcePreset) {
        if preset == ScSourcePreset::Custom {
            return;
        }
        let mut add = self.sc_entries_for(ScSection::Additive);
        let mut rel = self.sc_entries_for(ScSection::Relative);
        for e in add.iter_mut().chain(rel.iter_mut()) {
            e.present = false;
            e.enabled = false;
        }
        let enable = |entries: &mut [ScEntry; NUM_SC_SOURCES], source: usize| {
            let old = entries[source];
            entries[source] = ScEntry {
                present: true,
                enabled: true,
                weight: 1.0,
                detector: old.detector,
                rms_ms: old.rms_ms,
                weighting: old.weighting,
            };
        };
        match preset {
            ScSourcePreset::Band => enable(&mut add, SC_SRC_OWN),
            ScSourcePreset::Full => enable(&mut add, SC_SRC_FULL),
            ScSourcePreset::Ext => enable(&mut add, SC_SRC_EXT),
            ScSourcePreset::Rel => {
                enable(&mut add, SC_SRC_OWN);
                enable(&mut rel, SC_SRC_FULL);
            }
            ScSourcePreset::RelExt => {
                enable(&mut add, SC_SRC_OWN);
                enable(&mut rel, SC_SRC_EXT);
            }
            ScSourcePreset::Custom => {}
        }
        for (i, e) in add.into_iter().enumerate() {
            self.sc_matrix.set_entry(ScSection::Additive, i, e);
        }
        for (i, e) in rel.into_iter().enumerate() {
            self.sc_matrix.set_entry(ScSection::Relative, i, e);
        }
    }

    /// Snapshot of this instance's dynamics controls (read once per block).
    pub fn dynamics_snapshot(&self) -> DynSnap {
        DynSnap {
            on: self.is_present() && self.on.value(),
            params: DynamicsParams {
                mode: self.mode.value().to_core(),
                threshold_db: self.threshold.value() as f64,
                ratio: self.ratio.value() as f64,
                knee_db: self.knee.value() as f64,
                attack_ms: self.attack.value() as f64,
                release_ms: self.release.value() as f64,
                shape: self.shape.value().to_core(),
                skew: self.skew.value() as f64,
                max_range_db: self.range.value() as f64,
            },
            feedback: self.feedback.value(),
            amount: (self.amount.value() / 100.0) as f64,
            offset: self.offset.value() as f64,
            add: self.sc_entries_for(ScSection::Additive),
            rel: self.sc_entries_for(ScSection::Relative),
            eq_chains: std::array::from_fn(|idx| {
                let (section, source) = sc_eq_slot(idx);
                self.sc_matrix.eq_chain(section, source)
            }),
        }
    }
}

/// The four chain-capable `(section, source)` slots, indexed by the `DynSnap::eq_chains` array.
fn sc_eq_slot(idx: usize) -> (ScSection, usize) {
    match idx {
        0 => (ScSection::Additive, SC_SRC_FULL),
        1 => (ScSection::Additive, SC_SRC_EXT),
        2 => (ScSection::Relative, SC_SRC_FULL),
        _ => (ScSection::Relative, SC_SRC_EXT),
    }
}

fn default_sc_entries(section: ScSection) -> [ScEntry; NUM_SC_SOURCES] {
    let mut entries = [ScEntry::empty(); NUM_SC_SOURCES];
    if section == ScSection::Additive {
        entries[SC_SRC_OWN] = ScEntry::new(DetectorParam::Rms, 5.0, WeightingParam::None);
    }
    entries
}

/// Plain snapshot of one dynamics instance's parameters, taken once per audio block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynSnap {
    pub on: bool,
    pub params: DynamicsParams,
    /// Detect the band after this instance's gain reduction (only effective with an own-band
    /// contributor).
    pub feedback: bool,
    /// Relative section influence in 0..=1.
    pub amount: f64,
    pub offset: f64,
    pub add: [ScEntry; NUM_SC_SOURCES],
    pub rel: [ScEntry; NUM_SC_SOURCES],
    /// Sidechain EQ chains for additive/relative × (wideband, external).
    pub eq_chains: [SidechainEqChain; 4],
}

impl Default for DynSnap {
    fn default() -> Self {
        Self {
            on: false,
            params: DynamicsParams::default(),
            feedback: false,
            amount: 1.0,
            offset: -24.0,
            add: default_sc_entries(ScSection::Additive),
            rel: default_sc_entries(ScSection::Relative),
            eq_chains: [SidechainEqChain::default(); 4],
        }
    }
}

impl DynSnap {
    /// True when either sidechain section uses the band's own signal.
    pub fn has_own_band(&self) -> bool {
        self.add[SC_SRC_OWN].is_active() || self.rel[SC_SRC_OWN].is_active()
    }

    /// Sidechain EQ chain for one contributor section/source.
    pub fn eq_chain(&self, section: ScSection, source: usize) -> SidechainEqChain {
        let idx = match (section, source) {
            (ScSection::Additive, SC_SRC_FULL) => 0,
            (ScSection::Additive, SC_SRC_EXT) => 1,
            (ScSection::Relative, SC_SRC_FULL) => 2,
            (ScSection::Relative, SC_SRC_EXT) => 3,
            _ => return SidechainEqChain::default(),
        };
        self.eq_chains[idx]
    }

    /// Build the core sidechain matrix from the persisted contributor entries.
    pub fn matrix(&self) -> SidechainMatrix {
        let mut contributors = Vec::new();
        let mut push =
            |section: &[ScEntry; NUM_SC_SOURCES], role: SidechainRole, sc_section: ScSection| {
                for (source, e) in section.iter().enumerate() {
                    if !e.is_active() {
                        continue;
                    }
                    let detector = match e.detector {
                        DetectorParam::Peak => DetectorMode::Peak,
                        DetectorParam::Rms => DetectorMode::Rms {
                            window_ms: e.rms_ms.max(0.05) as f64,
                        },
                    };
                    contributors.push(
                        SidechainContributor::new(
                            source,
                            role,
                            e.weight as f64,
                            detector,
                            e.weighting.to_core(),
                        )
                        .with_eq(self.eq_chain(sc_section, source)),
                    );
                }
            };
        push(&self.add, SidechainRole::Additive, ScSection::Additive);
        push(&self.rel, SidechainRole::Relative, ScSection::Relative);
        SidechainMatrix::new(contributors, self.amount, self.offset)
    }

    /// Contributor topology only (active entries per section). Weights, Amount, Offset,
    /// detector and weighting changes update the unit in place.
    pub fn structure(&self) -> DynStructure {
        let mut topology = [0u8; 2 * NUM_SC_SOURCES];
        for (i, e) in self.add.iter().enumerate() {
            topology[i] = e.is_active() as u8;
        }
        for (i, e) in self.rel.iter().enumerate() {
            topology[NUM_SC_SOURCES + i] = e.is_active() as u8;
        }
        DynStructure { topology }
    }
}

/// Plain snapshot of one band's dynamics instances, taken once per audio block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandDynSnap {
    pub present: [bool; MAX_DYN_INSTANCES],
    pub instances: [DynSnap; MAX_DYN_INSTANCES],
    pub order: [u8; MAX_DYN_INSTANCES],
}

impl Default for BandDynSnap {
    fn default() -> Self {
        Self {
            present: [false; MAX_DYN_INSTANCES],
            instances: [DynSnap::default(); MAX_DYN_INSTANCES],
            order: std::array::from_fn(|i| i as u8),
        }
    }
}

impl BandDynSnap {
    /// True while any present dynamics instance is enabled.
    pub fn any_on(&self) -> bool {
        (0..MAX_DYN_INSTANCES).any(|i| self.present[i] && self.instances[i].on)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynStructure {
    pub topology: [u8; 2 * NUM_SC_SOURCES],
}
