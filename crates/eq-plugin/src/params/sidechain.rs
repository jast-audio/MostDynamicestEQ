//! Persisted per-instance sidechain matrix state.

use std::sync::atomic::{AtomicU32, Ordering};

use nice_plug::params::persist::PersistentField;

use super::{DetectorParam, WeightingParam, NUM_SC_SOURCES, SC_SRC_OWN};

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScSection {
    Additive,
    Relative,
}

/// Persisted per-source contributor entry for one section. `present` records that the user added
/// the source to this section (so the add menu greys it out); `enabled` is the per-element bypass.
#[derive(Clone, Copy, Debug, PartialEq)]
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

    pub fn is_active(&self) -> bool {
        self.present && self.enabled && self.weight.is_finite() && self.weight > 0.0
    }
}

fn detector_to_u32(d: DetectorParam) -> u32 {
    match d {
        DetectorParam::Peak => 0,
        DetectorParam::Rms => 1,
    }
}

fn detector_from_u32(v: u32) -> DetectorParam {
    match v {
        0 => DetectorParam::Peak,
        _ => DetectorParam::Rms,
    }
}

fn weighting_to_u32(w: WeightingParam) -> u32 {
    WeightingParam::ALL
        .iter()
        .position(|&v| v == w)
        .unwrap_or(0) as u32
}

fn weighting_from_u32(v: u32) -> WeightingParam {
    WeightingParam::ALL
        .get(v as usize)
        .copied()
        .unwrap_or(WeightingParam::None)
}

/// Number of persisted matrix sections (additive, relative).
const SC_SECTIONS: usize = 2;

/// Persisted non-parameter sidechain matrix for one band, lock-free via atomics. Each
/// (section, source) slot uses three u32 cells: metadata (present/enabled/detector/weighting),
/// weight bits, RMS ms bits. Persisted as a JSON number array.
pub struct PersistedSidechain {
    cells: [AtomicU32; SC_SECTIONS * NUM_SC_SOURCES * 3],
}

impl Default for PersistedSidechain {
    fn default() -> Self {
        let p = Self {
            cells: std::array::from_fn(|_| AtomicU32::new(0)),
        };
        p.set_entry(
            ScSection::Additive,
            SC_SRC_OWN,
            ScEntry::new(DetectorParam::Rms, 5.0, WeightingParam::None),
        );
        p
    }
}

impl PersistedSidechain {
    fn cell_index(section: ScSection, source: usize) -> usize {
        let sec = match section {
            ScSection::Additive => 0,
            ScSection::Relative => 1,
        };
        (sec * NUM_SC_SOURCES + source) * 3
    }

    pub(super) fn entry(&self, section: ScSection, source: usize) -> ScEntry {
        if source >= NUM_SC_SOURCES {
            return ScEntry::empty();
        }
        let i = Self::cell_index(section, source);
        let meta = self.cells[i].load(Ordering::Relaxed);
        let weight_bits = self.cells[i + 1].load(Ordering::Relaxed);
        let rms_bits = self.cells[i + 2].load(Ordering::Relaxed);
        if meta == 0 && weight_bits == 0 && rms_bits == 0 {
            return ScEntry::empty();
        }
        let present = (meta & 0x1) != 0;
        let enabled = (meta & 0x2) != 0;
        let detector = detector_from_u32((meta >> 2) & 0x1);
        let weighting = weighting_from_u32((meta >> 3) & 0x3);
        let weight = f32::from_bits(weight_bits);
        let rms_ms = f32::from_bits(rms_bits);
        if !present {
            // Fresh cells are all zero: return canonical empty defaults.
            let weight = if weight.is_finite() && weight > 0.0 {
                weight.clamp(0.1, 5.0)
            } else {
                1.0
            };
            let rms_ms = if rms_ms.is_finite() && rms_ms > 0.0 {
                rms_ms
            } else {
                5.0
            };
            return ScEntry {
                present: false,
                enabled: false,
                weight,
                detector,
                rms_ms,
                weighting,
            };
        }
        ScEntry {
            present: true,
            enabled,
            weight: if weight.is_finite() {
                weight.clamp(0.1, 5.0)
            } else {
                1.0
            },
            detector,
            rms_ms: if rms_ms.is_finite() { rms_ms } else { 5.0 },
            weighting,
        }
    }

    pub(super) fn set_entry(&self, section: ScSection, source: usize, e: ScEntry) {
        if source >= NUM_SC_SOURCES {
            return;
        }
        let i = Self::cell_index(section, source);
        let meta = (e.present as u32)
            | ((e.enabled as u32) << 1)
            | (detector_to_u32(e.detector) << 2)
            | (weighting_to_u32(e.weighting) << 3);
        self.cells[i].store(meta, Ordering::Relaxed);
        self.cells[i + 1].store(e.weight.to_bits(), Ordering::Relaxed);
        self.cells[i + 2].store(e.rms_ms.to_bits(), Ordering::Relaxed);
    }

    pub(super) fn entries(&self, section: ScSection) -> [ScEntry; NUM_SC_SOURCES] {
        std::array::from_fn(|i| self.entry(section, i))
    }
}

impl<'a> PersistentField<'a, Vec<u32>> for PersistedSidechain {
    fn set(&self, new_value: Vec<u32>) {
        for (i, cell) in self.cells.iter().enumerate() {
            cell.store(new_value.get(i).copied().unwrap_or(0), Ordering::Relaxed);
        }
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&Vec<u32>) -> R,
    {
        let v: Vec<u32> = self
            .cells
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        f(&v)
    }
}
