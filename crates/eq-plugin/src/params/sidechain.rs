//! Persisted per-instance sidechain matrix state.

use std::sync::Arc;

use arc_swap::ArcSwap;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use eq_core::dynamics::{SidechainEqBand, SidechainEqChain, SC_EQ_MAX_BANDS};
use nice_plug::params::persist::PersistentField;
use serde::{Deserialize, Serialize};

use super::{
    BandKindParam, DetectorParam, WeightingParam, NUM_SC_SOURCES, SC_SRC_EXT, SC_SRC_FULL,
    SC_SRC_OWN,
};

/// Sidechain EQ is offered only for wideband input and external sidechain contributors.
pub fn sc_eq_supported(source: usize) -> bool {
    matches!(source, SC_SRC_FULL | SC_SRC_EXT)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScSourcePreset {
    Band,
    Full,
    Ext,
    Rel,
    RelExt,
    Custom,
}

/// Which matrix section a contributor entry belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScSection {
    Additive,
    Relative,
}

/// Persisted per-source contributor entry for one section. `present` records that the user added
/// the source to this section (so the add menu greys it out); `enabled` is the per-element bypass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScEntry {
    pub present: bool,
    pub enabled: bool,
    pub weight: f32,
    pub detector: DetectorParam,
    pub rms_ms: f32,
    pub weighting: WeightingParam,
}

impl ScEntry {
    pub fn empty() -> Self {
        Self {
            present: false,
            enabled: false,
            weight: 1.0,
            detector: DetectorParam::Rms,
            rms_ms: 5.0,
            weighting: WeightingParam::None,
        }
    }

    pub fn new(detector: DetectorParam, rms_ms: f32, weighting: WeightingParam) -> Self {
        Self {
            present: true,
            enabled: true,
            weight: 1.0,
            detector,
            rms_ms,
            weighting,
        }
    }

    /// Fresh-instance default contributor: the band's own signal, RMS 5 ms, unweighted.
    pub fn own_band() -> Self {
        Self::new(DetectorParam::Rms, 5.0, WeightingParam::None)
    }

    pub fn is_active(&self) -> bool {
        self.present && self.enabled && self.weight.is_finite() && self.weight > 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct ScEqBandState {
    kind: BandKindParam,
    order: u8,
    freq: f32,
    gain_db: f32,
    q: f32,
}

impl From<SidechainEqBand> for ScEqBandState {
    fn from(b: SidechainEqBand) -> Self {
        Self {
            kind: BandKindParam::from_core(b.kind),
            order: b.order,
            freq: b.freq,
            gain_db: b.gain_db,
            q: b.q,
        }
    }
}

impl ScEqBandState {
    fn to_core(self) -> SidechainEqBand {
        let kind = self.kind.to_core();
        let band = SidechainEqBand {
            kind,
            order: self.order,
            freq: self.freq,
            gain_db: self.gain_db,
            q: self.q,
        };
        if band.freq.is_finite() && band.gain_db.is_finite() && band.q.is_finite() {
            band.clamped()
        } else {
            SidechainEqBand::new(kind, 1000.0)
        }
    }
}

fn chain_enabled_default() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ScEqChainState {
    #[serde(default = "chain_enabled_default")]
    enabled: bool,
    #[serde(default)]
    bands: Vec<ScEqBandState>,
}

impl Default for ScEqChainState {
    fn default() -> Self {
        Self {
            enabled: true,
            bands: Vec::new(),
        }
    }
}

impl From<&SidechainEqChain> for ScEqChainState {
    fn from(chain: &SidechainEqChain) -> Self {
        Self {
            enabled: chain.enabled,
            bands: chain.bands().iter().copied().map(Into::into).collect(),
        }
    }
}

impl ScEqChainState {
    fn to_core(&self) -> SidechainEqChain {
        let mut chain = SidechainEqChain {
            enabled: self.enabled,
            ..SidechainEqChain::default()
        };
        let len = self.bands.len().min(SC_EQ_MAX_BANDS);
        for (dst, src) in chain.bands.iter_mut().zip(self.bands.iter()).take(len) {
            *dst = src.to_core();
        }
        chain.len = len as u8;
        chain
    }
}

/// One stored contributor: its entry settings and optional sidechain EQ chain. Only present
/// contributors are stored, so unused sources contribute nothing to the persisted state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct StoredContributor {
    source: usize,
    entry: ScEntry,
    /// Optional chain. Kept in the encoding even when `None` so positional codecs such as
    /// Postcard stay symmetric (a skipped field cannot be read back on deserialization).
    #[serde(default)]
    eq: Option<ScEqChainState>,
}

/// Version tag of the overall persisted sidechain snapshot. Remain 0 until the first official
/// release; bump it when the snapshot layout needs a migration.
pub const SIDECHAIN_STATE_VERSION: u32 = 0;

/// Dynamically sized persisted sidechain state for one dynamics instance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SidechainState {
    version: u32,
    #[serde(default)]
    add: Vec<StoredContributor>,
    #[serde(default)]
    rel: Vec<StoredContributor>,
}

impl Default for SidechainState {
    fn default() -> Self {
        Self {
            version: SIDECHAIN_STATE_VERSION,
            add: vec![StoredContributor {
                source: SC_SRC_OWN,
                entry: ScEntry::own_band(),
                eq: None,
            }],
            rel: Vec::new(),
        }
    }
}

impl SidechainState {
    fn section(&self, section: ScSection) -> &Vec<StoredContributor> {
        match section {
            ScSection::Additive => &self.add,
            ScSection::Relative => &self.rel,
        }
    }

    fn section_mut(&mut self, section: ScSection) -> &mut Vec<StoredContributor> {
        match section {
            ScSection::Additive => &mut self.add,
            ScSection::Relative => &mut self.rel,
        }
    }

    fn contributor(&self, section: ScSection, source: usize) -> Option<&StoredContributor> {
        self.section(section).iter().find(|c| c.source == source)
    }

    fn contributor_mut(
        &mut self,
        section: ScSection,
        source: usize,
    ) -> Option<&mut StoredContributor> {
        self.section_mut(section)
            .iter_mut()
            .find(|c| c.source == source)
    }
}

/// Persisted non-parameter sidechain matrix for one band. The state is immutable and swapped as
/// an `Arc`, so reading it on the audio thread is lock-free. Unused sources, dynamics instances
/// and sidechain EQ bands simply don't appear in the serialized state.
pub struct PersistedSidechain {
    state: ArcSwap<SidechainState>,
}

impl Default for PersistedSidechain {
    fn default() -> Self {
        Self {
            state: ArcSwap::from_pointee(SidechainState::default()),
        }
    }
}

impl PersistedSidechain {
    fn update(&self, f: impl FnOnce(&mut SidechainState)) {
        let mut next = (*self.state.load_full()).clone();
        f(&mut next);
        self.state.store(Arc::new(next));
    }

    pub(super) fn entry(&self, section: ScSection, source: usize) -> ScEntry {
        let state = self.state.load_full();
        state
            .contributor(section, source)
            .map(|c| c.entry)
            .unwrap_or_else(ScEntry::empty)
    }

    pub(super) fn set_entry(&self, section: ScSection, source: usize, e: ScEntry) {
        if source >= NUM_SC_SOURCES {
            return;
        }
        self.update(|state| {
            if !e.present {
                state.section_mut(section).retain(|c| c.source != source);
                return;
            }
            if let Some(c) = state.contributor_mut(section, source) {
                c.entry = e;
            } else {
                state.section_mut(section).push(StoredContributor {
                    source,
                    entry: e,
                    eq: None,
                });
            }
        });
    }

    pub(super) fn entries(&self, section: ScSection) -> [ScEntry; NUM_SC_SOURCES] {
        let state = self.state.load_full();
        let mut out = [ScEntry::empty(); NUM_SC_SOURCES];
        for c in state.section(section) {
            if c.source < NUM_SC_SOURCES && c.entry.present {
                out[c.source] = c.entry;
            }
        }
        out
    }

    pub(super) fn eq_chain(&self, section: ScSection, source: usize) -> SidechainEqChain {
        if !sc_eq_supported(source) {
            return SidechainEqChain::default();
        }
        let state = self.state.load_full();
        state
            .contributor(section, source)
            .and_then(|c| c.eq.as_ref())
            .map(ScEqChainState::to_core)
            .unwrap_or_default()
    }

    pub(super) fn set_eq_chain(&self, section: ScSection, source: usize, chain: &SidechainEqChain) {
        if !sc_eq_supported(source) {
            return;
        }
        self.update(|state| {
            if let Some(c) = state.contributor_mut(section, source) {
                c.eq = (!chain.is_empty()).then(|| ScEqChainState::from(chain));
            }
        });
    }

    pub(super) fn clear_eq_chains(&self) {
        self.update(|state| {
            for c in state.add.iter_mut().chain(state.rel.iter_mut()) {
                c.eq = None;
            }
        });
    }
}

/// nice-plug stores each persisted field as a JSON string, so the compact Postcard encoding is
/// base64-wrapped to keep it valid UTF-8 inside that string.
impl<'a> PersistentField<'a, String> for PersistedSidechain {
    fn set(&self, new_value: String) {
        let state = STANDARD
            .decode(new_value.as_bytes())
            .ok()
            .and_then(|bytes| postcard::from_bytes::<SidechainState>(&bytes).ok())
            .filter(|state| state.version == SIDECHAIN_STATE_VERSION)
            .unwrap_or_default();
        self.state.store(Arc::new(state));
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&String) -> R,
    {
        let state = self.state.load_full();
        let encoded = postcard::to_allocvec(&*state)
            .map(|bytes| STANDARD.encode(bytes))
            .unwrap_or_default();
        f(&encoded)
    }
}
