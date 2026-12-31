//! Per-band dynamics lifecycle shared by the minimum-phase chain and the linear-phase engine.
//!
//! Each band owns up to [`MAX_DYN_INSTANCES`] fixed instance slots. A slot keeps one
//! [`DynamicsUnit`] per channel plus the cached keys that decide between a rebuild and an
//! in-place parameter update. Processing runs the slots in the band's persisted order and feeds
//! each instance the own-band tap scaled by the preceding instances' cumulative smoothed
//! reduction (the serial control cascade).

use eq_core::dynamics::{DynamicsParams, DynamicsUnit, SidechainMatrix};

use crate::params::{
    BandDynSnap, DynSnap, DynStructure, MAX_DYN_INSTANCES, NUM_SC_SOURCES, SC_SRC_OWN,
};

#[derive(Default)]
struct InstanceSlot {
    /// One linked unit per instance (shared gain computer/ballistics across working channels;
    /// per-channel contributor detector state lives inside the unit).
    unit: Option<DynamicsUnit>,
    /// True when feedback is enabled and the instance has an active own-band contributor.
    feedback: bool,
    structure: Option<DynStructure>,
    params: Option<DynamicsParams>,
    matrix: Option<SidechainMatrix>,
}

impl InstanceSlot {
    fn is_inactive(&self) -> bool {
        self.unit.is_none()
    }

    fn clear(&mut self) {
        self.unit = None;
        self.feedback = false;
        self.structure = None;
        self.params = None;
        self.matrix = None;
    }

    fn reset(&mut self) {
        if let Some(unit) = &mut self.unit {
            unit.reset();
        }
    }

    /// Bring the unit in line with `snap`. Only active-contributor topology changes rebuild
    /// the unit; continuous controls, matrix weights, Amount/Offset and per-contributor
    /// detector/weighting settings are updated in place.
    fn sync(&mut self, snap: &DynSnap, sample_rate: f64) {
        let structure = snap.structure();
        let matrix = snap.matrix();
        if self.is_inactive() || self.structure != Some(structure) {
            self.unit = Some(DynamicsUnit::new(snap.params, &matrix, sample_rate));
            self.structure = Some(structure);
            self.params = Some(snap.params);
            self.matrix = Some(matrix);
            return;
        }
        if self.params != Some(snap.params) {
            if let Some(unit) = &mut self.unit {
                unit.set_params(snap.params);
            }
            self.params = Some(snap.params);
        }
        if self.matrix != Some(matrix.clone()) {
            if let Some(unit) = &mut self.unit {
                unit.set_sidechain(&matrix);
            }
            self.matrix = Some(matrix);
        }
    }

    fn reduction_db(&self) -> Option<f64> {
        self.unit.as_ref().map(|unit| unit.reduction_db())
    }

    fn detector_db(&self) -> Option<f64> {
        self.unit.as_ref().map(|unit| unit.detector_db())
    }
}

pub struct DynamicsSlot {
    instances: [InstanceSlot; MAX_DYN_INSTANCES],
    order: [u8; MAX_DYN_INSTANCES],
    active: [bool; MAX_DYN_INSTANCES],
}

impl Default for DynamicsSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicsSlot {
    pub fn new() -> Self {
        Self {
            instances: std::array::from_fn(|_| InstanceSlot::default()),
            order: std::array::from_fn(|i| i as u8),
            active: [false; MAX_DYN_INSTANCES],
        }
    }

    /// True while no instance has built units (dynamics inactive).
    pub fn is_inactive(&self) -> bool {
        self.instances.iter().all(InstanceSlot::is_inactive)
    }

    /// Drop all units; the next [`Self::sync`] rebuilds them from scratch.
    pub fn clear(&mut self) {
        for instance in &mut self.instances {
            instance.clear();
        }
        self.order = std::array::from_fn(|i| i as u8);
        self.active = [false; MAX_DYN_INSTANCES];
    }

    /// Reset the state of the existing units (keeps the units themselves).
    pub fn reset(&mut self) {
        for instance in &mut self.instances {
            instance.reset();
        }
    }

    /// Bring the instances in line with `snap`. `present` slots keep their units across a
    /// bypass (`on = false`) so toggling never rebuilds the unit; slots that are both absent
    /// and bypassed are cleared.
    pub fn sync(&mut self, snap: &BandDynSnap, sample_rate: f64) {
        self.order = snap.order;
        for slot in 0..MAX_DYN_INSTANCES {
            let present = snap.present[slot];
            let instance_snap = &snap.instances[slot];
            let on = present && instance_snap.on;
            self.active[slot] = on;
            if !present {
                self.instances[slot].clear();
                continue;
            }
            if on || !self.instances[slot].is_inactive() {
                self.instances[slot].sync(instance_snap, sample_rate);
            }
            self.instances[slot].feedback =
                on && instance_snap.feedback && instance_snap.has_own_band();
        }
    }

    /// Feed one stereo frame of each sidechain source in the band's working domain and the
    /// own-band tap per working channel, returning the total signed reduction `R` in dB
    /// (positive = reduce, negative = boost). `active` selects the processed working channels.
    #[inline]
    pub fn process(
        &mut self,
        sources: &mut [[f64; NUM_SC_SOURCES]; 2],
        own: [f64; 2],
        active: [bool; 2],
    ) -> f64 {
        let mut cumulative_db = 0.0;
        for &slot in &self.order {
            let slot = slot as usize;
            if slot >= MAX_DYN_INSTANCES || !self.active[slot] {
                continue;
            }
            let feedback = self.instances[slot].feedback;
            let Some(unit) = self.instances[slot].unit.as_mut() else {
                continue;
            };
            let scale_db = cumulative_db + if feedback { unit.reduction_db() } else { 0.0 };
            let scale = if scale_db == 0.0 {
                1.0
            } else {
                10f64.powf(-scale_db / 20.0)
            };
            sources[0][SC_SRC_OWN] = own[0] * scale;
            sources[1][SC_SRC_OWN] = own[1] * scale;
            cumulative_db += unit.process_frame([&sources[0], &sources[1]], active);
        }
        cumulative_db
    }

    /// Mean live reduction `R` in dB of one fixed instance slot (both channels averaged), or
    /// `None` when that slot is inactive.
    pub fn instance_reduction_db(&self, slot: usize) -> Option<f64> {
        if slot >= MAX_DYN_INSTANCES || !self.active[slot] {
            return None;
        }
        self.instances[slot].reduction_db()
    }

    /// Effective detector level in dB from the last processed frame of one fixed instance slot,
    /// or `None` when that slot is inactive.
    pub fn instance_detector_db(&self, slot: usize) -> Option<f64> {
        if slot >= MAX_DYN_INSTANCES || !self.active[slot] {
            return None;
        }
        self.instances[slot].detector_db()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DetectorParam, ScEntry, WeightingParam, SC_SRC_FULL};
    use eq_core::dynamics::DynamicsParams;

    fn dyn_snap(
        params: DynamicsParams,
        source: usize,
        setup: impl FnOnce(&mut [ScEntry; NUM_SC_SOURCES]),
    ) -> DynSnap {
        let mut snap = DynSnap {
            on: true,
            params,
            ..DynSnap::default()
        };
        for entry in snap.add.iter_mut().chain(snap.rel.iter_mut()) {
            *entry = ScEntry::empty();
        }
        snap.add[source] = ScEntry::new(DetectorParam::Peak, 5.0, WeightingParam::None);
        setup(&mut snap.add);
        snap
    }

    fn band_snap(order: [u8; MAX_DYN_INSTANCES]) -> BandDynSnap {
        let leveler = DynamicsParams {
            threshold_db: -30.0,
            ratio: 2.0,
            knee_db: 0.0,
            attack_ms: 0.02,
            release_ms: 5.0,
            max_range_db: 36.0,
            ..DynamicsParams::default()
        };
        let limiter = DynamicsParams {
            threshold_db: -24.0,
            ratio: 4.0,
            knee_db: 0.0,
            attack_ms: 0.02,
            release_ms: 5.0,
            max_range_db: 36.0,
            ..DynamicsParams::default()
        };
        let first = dyn_snap(leveler, SC_SRC_FULL, |_| {});
        let second = dyn_snap(limiter, SC_SRC_OWN, |_| {});
        BandDynSnap {
            present: [true, true, false, false],
            instances: [first, second, DynSnap::default(), DynSnap::default()],
            order,
        }
    }

    fn run(slot: &mut DynamicsSlot, snap: &BandDynSnap) -> f64 {
        slot.sync(snap, 48_000.0);
        let mut sources = [[0.0; NUM_SC_SOURCES]; 2];
        sources[0][SC_SRC_FULL] = 0.5;
        let mut reduction = 0.0;
        for _ in 0..4800 {
            reduction = slot.process(&mut sources, [0.5, 0.0], [true, false]);
        }
        reduction
    }

    fn single_band_snap(instance: DynSnap) -> BandDynSnap {
        let mut snap = BandDynSnap::default();
        snap.present[0] = true;
        snap.instances[0] = instance;
        snap
    }

    #[test]
    fn feedback_scales_own_band_and_is_ignored_without_an_own_band_contributor() {
        let params = DynamicsParams {
            threshold_db: -24.0,
            ratio: 4.0,
            knee_db: 0.0,
            attack_ms: 0.02,
            release_ms: 1.0,
            max_range_db: 36.0,
            ..DynamicsParams::default()
        };
        let feedforward = dyn_snap(params, SC_SRC_OWN, |_| {});
        let mut feedback = feedforward;
        feedback.feedback = true;

        let ff_r = run(&mut DynamicsSlot::new(), &single_band_snap(feedforward));
        let fb_r = run(&mut DynamicsSlot::new(), &single_band_snap(feedback));
        let expected_ff = 0.75 * (20.0 * 0.5f64.log10() + 24.0);
        // Feedback equilibrium: R = 0.75 * (L + 24 - R).
        let expected_fb = expected_ff / 1.75;
        assert!(
            (ff_r - expected_ff).abs() < 0.05,
            "feedforward {ff_r:.3}, expected {expected_ff:.3}"
        );
        assert!(
            (fb_r - expected_fb).abs() < 0.1,
            "feedback {fb_r:.3}, expected {expected_fb:.3}"
        );

        // Without an own-band contributor feedback is ignored (fullband source only).
        let full_feedforward = dyn_snap(params, SC_SRC_FULL, |_| {});
        let mut full_feedback = full_feedforward;
        full_feedback.feedback = true;
        assert!(!full_feedback.has_own_band());
        let rr = run(
            &mut DynamicsSlot::new(),
            &single_band_snap(full_feedforward),
        );
        let fr = run(&mut DynamicsSlot::new(), &single_band_snap(full_feedback));
        assert!(
            (rr - fr).abs() < 1e-12,
            "feedback must be ignored without own band: {rr} vs {fr}"
        );
    }

    #[test]
    fn detector_is_linked_with_max_across_active_channels() {
        let params = DynamicsParams {
            threshold_db: -24.0,
            ratio: 4.0,
            knee_db: 0.0,
            attack_ms: 0.02,
            release_ms: 1.0,
            max_range_db: 36.0,
            ..DynamicsParams::default()
        };
        let snap = single_band_snap(dyn_snap(params, SC_SRC_FULL, |_| {}));
        let expected_loud = 0.75 * (20.0 * 0.5f64.log10() + 24.0);
        let expected_quiet = 0.75 * (20.0 * 0.2f64.log10() + 24.0);

        let mut slot = DynamicsSlot::new();
        slot.sync(&snap, 48_000.0);
        let mut sources = [[0.0; NUM_SC_SOURCES]; 2];
        sources[0][SC_SRC_FULL] = 0.2;
        sources[1][SC_SRC_FULL] = 0.5;
        let mut linked = 0.0;
        for _ in 0..4800 {
            linked = slot.process(&mut sources, [0.0; 2], [true, true]);
        }
        assert!(
            (linked - expected_loud).abs() < 0.05,
            "linked max should follow louder channel: {linked:.3} vs {expected_loud:.3}"
        );

        // A single-channel mode only detects its active channel, ignoring the loud other one.
        let mut slot = DynamicsSlot::new();
        slot.sync(&snap, 48_000.0);
        let mut quiet = 0.0;
        for _ in 0..4800 {
            quiet = slot.process(&mut sources, [0.0; 2], [true, false]);
        }
        assert!(
            (quiet - expected_quiet).abs() < 0.05,
            "inactive channel must not drive detection: {quiet:.3} vs {expected_quiet:.3}"
        );
    }

    #[test]
    fn own_band_tap_is_scaled_by_preceding_instance_reduction() {
        // Instance 0 (fullband) reduces by 12 dB; instance 1 (own band) then sees its own band
        // proxy attenuated by that 12 dB instead of the raw -6 dB level.
        let mut slot = DynamicsSlot::new();
        let reduction = run(&mut slot, &band_snap([0, 1, 2, 3]));
        let r0 = 0.5 * (20.0 * 0.5f64.log10() + 30.0);
        let own_scaled = 0.5 * 10f64.powf(-r0 / 20.0);
        let r1 = 0.75 * (20.0 * own_scaled.log10() + 24.0);
        assert!(
            (reduction - (r0 + r1)).abs() < 0.05,
            "cascade reduction {reduction:.3}, expected {:.3}",
            r0 + r1
        );

        // The opposite order feeds the own-band instance the unscaled proxy first; the fullband
        // instance's reduction is independent of order, so the total is much larger.
        let mut reversed = DynamicsSlot::new();
        let reduction_reversed = run(&mut reversed, &band_snap([1, 0, 2, 3]));
        let r1_unscaled = 0.75 * (20.0 * 0.5f64.log10() + 24.0);
        assert!(
            (reduction_reversed - (r0 + r1_unscaled)).abs() < 0.05,
            "reversed cascade reduction {reduction_reversed:.3}, expected {:.3}",
            r0 + r1_unscaled
        );
        assert!(reduction_reversed > reduction + 5.0);
    }
}
