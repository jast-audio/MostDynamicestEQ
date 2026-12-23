//! Per-band dynamics lifecycle shared by the minimum-phase chain and the linear-phase engine.
//!
//! Both engines keep one [`DynamicsUnit`] per channel plus the cached keys that decide between a
//! rebuild and an in-place parameter update. Keeping that in one type means the rebuild rules
//! and the live-reduction readout exist once.

use eq_core::dynamics::{DynamicsParams, DynamicsUnit, SidechainMatrix};

use crate::params::{DynSnap, DynStructure};

/// One band's dynamics units: one per channel (independent detector/ballistics/filter state,
/// so stereo channels never share envelope state; linked modes arrive with M7) and the cached
/// structure/parameter snapshots that drive rebuilds.
#[derive(Default)]
pub struct DynamicsSlot {
    unit: [Option<DynamicsUnit>; 2],
    structure: Option<DynStructure>,
    params: Option<DynamicsParams>,
    matrix: Option<SidechainMatrix>,
}

impl DynamicsSlot {
    pub fn new() -> Self {
        Self::default()
    }

    /// True while no units have been built (dynamics inactive).
    pub fn is_inactive(&self) -> bool {
        self.unit[0].is_none()
    }

    /// Drop the units; the next [`Self::sync`] rebuilds them from scratch.
    pub fn clear(&mut self) {
        self.unit = [None, None];
        self.structure = None;
        self.params = None;
        self.matrix = None;
    }

    /// Reset the state of the existing units (keeps the units themselves).
    pub fn reset(&mut self) {
        for unit in self.unit.iter_mut().flatten() {
            unit.reset();
        }
    }

    /// Bring the units in line with `snap`. Only active-contributor topology changes rebuild the
    /// units; continuous controls, matrix weights, Amount/Offset and per-contributor
    /// detector/weighting settings are updated in place.
    pub fn sync(&mut self, snap: &DynSnap, sample_rate: f64) {
        let structure = snap.structure();
        let matrix = snap.matrix();
        if self.is_inactive() || self.structure != Some(structure) {
            self.unit = [
                Some(DynamicsUnit::new(snap.params, &matrix, sample_rate)),
                Some(DynamicsUnit::new(snap.params, &matrix, sample_rate)),
            ];
            self.structure = Some(structure);
            self.params = Some(snap.params);
            self.matrix = Some(matrix);
            return;
        }
        if self.params != Some(snap.params) {
            for unit in self.unit.iter_mut().flatten() {
                unit.set_params(snap.params);
            }
            self.params = Some(snap.params);
        }
        if self.matrix != Some(matrix.clone()) {
            for unit in self.unit.iter_mut().flatten() {
                unit.set_sidechain(&matrix);
            }
            self.matrix = Some(matrix);
        }
    }

    /// Feed one sample of each sidechain source on channel `ch` and return the signed reduction
    /// `R` in dB (0 when no units are active).
    #[inline]
    pub fn process(&mut self, ch: usize, sources: &[f64]) -> f64 {
        match &mut self.unit[ch & 1] {
            Some(unit) => unit.process(sources),
            None => 0.0,
        }
    }

    /// Mean live reduction `R` in dB over the per-channel units, or `None` when no units exist.
    /// Used for the editor's live dynamics readout/curves.
    pub fn reduction_db(&self) -> Option<f64> {
        let mut sum = 0.0;
        let mut count = 0.0;
        for unit in self.unit.iter().flatten() {
            sum += unit.reduction_db();
            count += 1.0;
        }
        (count > 0.0).then(|| sum / count)
    }
}
