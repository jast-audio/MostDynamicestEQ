//! Real-time processing for a designed band (parallel branches of transposed direct form II
//! sections). Allocation-free after construction.

use crate::design::{BandDesign, StageState};
use crate::saturate::{Saturator, SaturatorParams};

/// Stereo processor for one band. Processing channel `ch` only touches that channel's state, so
/// independent L/R processing is just `process(0, l)` / `process(1, r)`.
#[derive(Clone, Debug)]
pub struct BandProcessor {
    design: BandDesign,
    /// `state[branch][stage][channel]`
    state: Vec<Vec<[StageState; 2]>>,
}

impl BandProcessor {
    fn fresh_state(design: &BandDesign) -> Vec<Vec<[StageState; 2]>> {
        design
            .branches
            .iter()
            .map(|b| vec![[StageState::default(); 2]; b.stages.len()])
            .collect()
    }

    pub fn new(design: BandDesign) -> Self {
        let state = Self::fresh_state(&design);
        Self { design, state }
    }

    pub fn design(&self) -> &BandDesign {
        &self.design
    }

    /// Replace the filter design and clear the state. Use only when a click-free crossfade
    /// between the old and new processor is in place, or when the band was inactive.
    pub fn set_design(&mut self, design: BandDesign) {
        // Rebuild the state arrays too: the new design may have more/fewer stages than the old
        // one (e.g. enabling a previously unused band slot with a multi-section filter).
        self.state = Self::fresh_state(&design);
        self.design = design;
    }

    /// Replace the filter design, keeping the filter state when the new design has the same
    /// branch/stage layout (the usual case for frequency, gain, Q or kernel changes). This makes
    /// such parameter changes click-free. If the layout differs (e.g. a slope/order change), the
    /// state is cleared.
    pub fn set_design_preserving_state(&mut self, design: BandDesign) {
        let same_layout = self.design.branches.len() == design.branches.len()
            && self
                .design
                .branches
                .iter()
                .zip(design.branches.iter())
                .all(|(a, b)| a.stages.len() == b.stages.len());
        if same_layout {
            // Same branch/stage counts: the existing state arrays stay valid.
            self.design = design;
        } else {
            self.state = Self::fresh_state(&design);
            self.design = design;
        }
    }

    pub fn reset(&mut self) {
        for branch in &mut self.state {
            for st in branch {
                *st = [StageState::default(); 2];
            }
        }
    }

    /// Process one sample on channel `ch` (0 or 1, clamped).
    #[inline]
    pub fn process(&mut self, ch: usize, x: f64) -> f64 {
        let ch = ch & 1;
        let mut y = 0.0;
        for (branch, states) in self.design.branches.iter().zip(self.state.iter_mut()) {
            let mut v = x;
            for (stage, st) in branch.stages.iter().zip(states.iter_mut()) {
                v = stage.process(&mut st[ch], v);
            }
            y += branch.gain * v;
        }
        y
    }

    /// Process one sample on channel `ch` and also return the un-gained output of the first
    /// branch. For a single-branch gain band that is the band-shaped signal `B(x)` before its
    /// gain — the "band signal" used by dynamics and detector taps.
    #[inline]
    pub fn process_tap(&mut self, ch: usize, x: f64) -> (f64, f64) {
        let ch = ch & 1;
        let mut y = 0.0;
        let mut tap = 0.0;
        for (bi, (branch, states)) in self
            .design
            .branches
            .iter()
            .zip(self.state.iter_mut())
            .enumerate()
        {
            let mut v = x;
            for (stage, st) in branch.stages.iter().zip(states.iter_mut()) {
                v = stage.process(&mut st[ch], v);
            }
            if bi == 0 {
                tap = v;
            }
            y += branch.gain * v;
        }
        (y, tap)
    }

    /// Process a stereo pair.
    #[inline]
    pub fn process_stereo(&mut self, l: f64, r: f64) -> (f64, f64) {
        (self.process(0, l), self.process(1, r))
    }
}

/// Output of a band's dry + effect branch: the latency-aligned dry signal plus the band's
/// effect signal after optional post-saturation, scaled by `mix` (0 = clean dry, 1 = fully
/// processed). `effect` is the band's filtered-minus-input difference (already scaled by
/// dynamics gain where applicable). Used by the minimum-phase band slots and the linear-phase
/// stages so the branch arithmetic is defined once.
#[inline]
pub fn dry_effect_sum(
    x_delayed: f64,
    effect: f64,
    mix: f64,
    post: &mut Saturator,
    post_params: &SaturatorParams,
) -> f64 {
    x_delayed + mix.clamp(0.0, 1.0) * post.process(effect, post_params)
}
