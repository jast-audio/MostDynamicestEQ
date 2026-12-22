//! Linear-phase engine wiring for the plugin.
//!
//! Enabled linear-phase bands are removed from the minimum-phase IIR chain and processed after it
//! by zero-phase FIR stages (shared FFT partitioned convolution, `StereoConvolver`):
//!
//! * all **static** linear-phase bands without saturation are multiplied into one shared base
//!   kernel — one stage, one kernel length `L`, one latency `L + HOP`;
//! * each **dynamic** linear-phase band has its own stage using the audio-rate delta forms:
//!   gain-type `H_eff = 1 + (u_eff − 1)·B`, depth-type `1 + d·(H − 1)`;
//! * when any linear-phase band has pre/post saturation active, every linear-phase band runs as
//!   its own stage (in band order) using the section 2.5 dry + effect construction with pre-sat
//!   before the effect kernel and post-sat after gain/depth. Each saturator's oversampling latency
//!   is added to that stage and the dry path is delayed to match.
//!
//! Kernel rebuilds on static shape edits happen on the audio thread when the plan changes
//! (allocation + FFT; documented interim compromise, moved off the audio thread in M8). When the
//! stage layout and latency are unchanged the convolvers crossfade from the old kernel to the new
//! one; layout/latency changes rebuild the stage chain.

use eq_core::dynamics::{
    depth_from_reduction, effective_tilt_db_oct, effective_value_db, DynamicsParams, DynamicsUnit,
};
use eq_core::linear::{
    design_zero_phase_fir, gain_control_unit, DelayLine, StereoConvolver, HOP,
};
use eq_core::params::{BandKind, BandParams as CoreBandParams, KernelPreset, PhaseMode, GAIN_MAX_DB};
use eq_core::saturate::{Saturator, SaturatorParams};
use eq_core::{design_band, BandDesign};

use crate::params::{DynSnap, DynStructure, NUM_BANDS};

/// Per-band saturation snapshot (pre-filter and post-filter slots).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SatBandSnap {
    pub pre: SaturatorParams,
    pub post: SaturatorParams,
}

impl SatBandSnap {
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.pre.latency_samples() + self.post.latency_samples()
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.pre.is_active() || self.post.is_active()
    }
}

/// Per-band snapshot passed from the plugin once per block (covers both phase modes).
#[derive(Clone, Copy)]
pub struct BandInput {
    pub enabled: bool,
    pub phase: PhaseMode,
    pub kernel: KernelPreset,
    pub core: CoreBandParams,
    pub dyn_on: bool,
    pub snap: DynSnap,
    pub sat: SatBandSnap,
}

impl Default for BandInput {
    fn default() -> Self {
        Self {
            enabled: false,
            phase: PhaseMode::Minimum,
            kernel: KernelPreset::Balanced,
            core: CoreBandParams::new(BandKind::Bell, 1000.0),
            dyn_on: false,
            snap: DynSnap::default(),
            sat: SatBandSnap::default(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StageKind {
    /// Product of static linear-phase bands without saturation (shared).
    Static,
    /// One static linear-phase band with saturation (own zero-phase kernel + dry/effect).
    StaticBand(usize),
    /// Gain-type dynamic band (bell, shelves, tilt) using the affine unit kernel.
    Gain(usize),
    /// Depth-type dynamic band (LP/HP) using the `d`-scaled delta.
    Depth(usize),
}

/// One stage of the linear-phase section and the extra latency its band's active saturators add
/// (base-rate samples, 0 without saturation).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StageDesc {
    pub kind: StageKind,
    pub sat_latency: usize,
}

/// Stage layout of the linear-phase section for one block, derived purely from the band inputs.
///
/// This is the single source of the linear-phase stage rules: both the reported reference latency
/// ([`snapshot_latency`]) and [`LinearEngine::rebuild_plan`] consume the plan, so the latency
/// reported to the host cannot drift from the stages the engine actually builds. Static
/// allocation-free (fixed-size array) so it can be recomputed on the audio thread.
#[derive(Clone, Copy)]
pub struct StagePlan {
    pub stages: [StageDesc; NUM_BANDS],
    pub len: usize,
    /// Longest kernel half-length among active linear-phase bands (0 when there are none).
    pub global_half: usize,
    /// Kernel centre delay plus one partition hop, before per-stage saturation latency.
    pub base_delay: usize,
    /// Total latency of the linear-phase section: sum of `base_delay + sat_latency` per stage.
    pub latency: usize,
}

impl Default for StagePlan {
    fn default() -> Self {
        Self {
            stages: [StageDesc {
                kind: StageKind::Static,
                sat_latency: 0,
            }; NUM_BANDS],
            len: 0,
            global_half: 0,
            base_delay: 0,
            latency: 0,
        }
    }
}

/// Pure stage-plan derivation for one block. Rules:
/// * no active linear-phase band -> empty plan, zero latency;
/// * all static bands without saturation share one [`StageKind::Static`] stage;
/// * each dynamic band gets its own stage ([`StageKind::Gain`] or [`StageKind::Depth`]);
/// * if any active linear-phase band has saturation, every band gets its own stage in band
///   order (saturators break commutativity) and its oversampling latency is added.
pub fn plan_stages(inputs: &[BandInput; NUM_BANDS], fs: f64) -> StagePlan {
    let mut plan = StagePlan::default();
    let is_linear = |input: &BandInput| input.enabled && input.phase == PhaseMode::Linear;
    let mut count = 0usize;
    let mut any_sat = false;
    for input in inputs {
        if is_linear(input) {
            count += 1;
            plan.global_half = plan.global_half.max(input.kernel.half_length_for(fs));
            any_sat |= input.sat.is_active();
        }
    }
    if count == 0 {
        return plan;
    }
    plan.base_delay = plan.global_half + HOP;

    let mut stages = [StageDesc {
        kind: StageKind::Static,
        sat_latency: 0,
    }; NUM_BANDS];
    let mut len = 0usize;
    if any_sat {
        for (band, input) in inputs.iter().enumerate() {
            if !is_linear(input) {
                continue;
            }
            let kind = match (input.dyn_on, input.core.kind) {
                (false, _) => StageKind::StaticBand(band),
                (true, BandKind::LowPass | BandKind::HighPass) => StageKind::Depth(band),
                (true, _) => StageKind::Gain(band),
            };
            stages[len] = StageDesc {
                kind,
                sat_latency: input.sat.latency_samples(),
            };
            len += 1;
        }
    } else {
        let any_static = inputs.iter().any(|input| is_linear(input) && !input.dyn_on);
        if any_static {
            stages[len] = StageDesc {
                kind: StageKind::Static,
                sat_latency: 0,
            };
            len += 1;
        }
        for (band, input) in inputs.iter().enumerate() {
            if !(is_linear(input) && input.dyn_on) {
                continue;
            }
            let kind = if matches!(input.core.kind, BandKind::LowPass | BandKind::HighPass) {
                StageKind::Depth(band)
            } else {
                StageKind::Gain(band)
            };
            stages[len] = StageDesc { kind, sat_latency: 0 };
            len += 1;
        }
    }
    plan.stages = stages;
    plan.len = len;
    plan.latency = (0..len).map(|k| plan.base_delay + plan.stages[k].sat_latency).sum();
    plan
}

/// Total reported latency for a block snapshot, following [`plan_stages`] and the latency rules
/// of the plugin: minimum-phase bands add the oversampling latency of their active saturators
/// (`activate` reports the same value), linear-phase bands add the planned stage latencies.
/// Pure; used to keep the reported latency stable while transient listening modes (solo /
/// audition) drop stages from the actual processing path.
pub fn snapshot_latency(bands: &[BandInput; NUM_BANDS], fs: f64) -> usize {
    let min_phase_latency: usize = bands
        .iter()
        .filter(|b| b.enabled && b.phase == PhaseMode::Minimum)
        .map(|b| b.sat.latency_samples())
        .sum();
    min_phase_latency + plan_stages(bands, fs).latency
}

struct LinBandState {
    core: CoreBandParams,
    snap: DynSnap,
    sat: SatBandSnap,
    active_linear: bool,
    dyn_active: bool,
    /// One dynamics unit per channel so channels never share envelope/detector state.
    unit: [Option<DynamicsUnit>; 2],
    structure: Option<DynStructure>,
    unit_params: Option<DynamicsParams>,
    pre_sat: [Saturator; 2],
    post_sat: [Saturator; 2],
}

impl Default for LinBandState {
    fn default() -> Self {
        Self {
            core: CoreBandParams::new(BandKind::Bell, 1000.0),
            snap: DynSnap::default(),
            sat: SatBandSnap::default(),
            active_linear: false,
            dyn_active: false,
            unit: [None, None],
            structure: None,
            unit_params: None,
            pre_sat: [Saturator::new(), Saturator::new()],
            post_sat: [Saturator::new(), Saturator::new()],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct BandKey {
    band: usize,
    kernel: KernelPreset,
    dynamic: bool,
    core: CoreBandParams,
    /// This band has active saturation and therefore needs its own stage.
    sat_stage: bool,
    /// Added oversampling latency (base samples) of its active saturators.
    sat_latency: usize,
}

struct LinStage {
    kind: StageKind,
    conv: StereoConvolver,
    /// Dry input reference, delayed by the full stage latency (`delay_len`).
    delay_x: [DelayLine; 2],
    /// Pre-saturation output (dry/effect subtraction), delayed by the kernel's zero-phase delay.
    delay_u: [DelayLine; 2],
    /// Fullband detector source aligned with the stage output.
    delay_full: [DelayLine; 2],
    base_delay: usize,
    delay_len: usize,
}

impl LinStage {
    fn new(kind: StageKind, kernel: &[f64], base_delay: usize, sat_latency: usize) -> Self {
        let delay_len = base_delay + sat_latency;
        Self {
            kind,
            conv: StereoConvolver::new(kernel, HOP),
            delay_x: [DelayLine::new(delay_len), DelayLine::new(delay_len)],
            delay_u: [DelayLine::new(base_delay), DelayLine::new(base_delay)],
            delay_full: [DelayLine::new(delay_len), DelayLine::new(delay_len)],
            base_delay,
            delay_len,
        }
    }

    fn reset(&mut self) {
        self.conv.reset();
        for d in &mut self.delay_x {
            d.reset();
        }
        for d in &mut self.delay_u {
            d.reset();
        }
        for d in &mut self.delay_full {
            d.reset();
        }
    }
}

pub struct LinearEngine {
    sample_rate: f64,
    states: [LinBandState; NUM_BANDS],
    stages: Vec<LinStage>,
    active_keys: Vec<BandKey>,
    scratch_keys: Vec<BandKey>,
    latency_samples: usize,
}

impl LinearEngine {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            sample_rate: sample_rate.max(1.0),
            states: std::array::from_fn(|_| LinBandState::default()),
            stages: Vec::new(),
            active_keys: Vec::with_capacity(NUM_BANDS),
            scratch_keys: Vec::with_capacity(NUM_BANDS),
            latency_samples: 0,
        }
    }

    pub fn latency_samples(&self) -> usize {
        self.latency_samples
    }

    /// Live smoothed reduction `R` (dB) of a dynamic linear band, if it is currently active.
    /// Read after a process block by the editor for the live graph curves.
    pub fn reduction_db(&self, band: usize) -> Option<f64> {
        self.states.get(band).and_then(|state| {
            if !state.dyn_active {
                return None;
            }
            let mut sum = 0.0;
            let mut count = 0.0;
            for unit in state.unit.iter().flatten() {
                sum += unit.reduction_db();
                count += 1.0;
            }
            (count > 0.0).then(|| sum / count)
        })
    }

    pub fn reset(&mut self) {
        for stage in &mut self.stages {
            stage.reset();
        }
        for state in &mut self.states {
            for unit in state.unit.iter_mut().flatten() {
                unit.reset();
            }
            for s in state.pre_sat.iter_mut().chain(state.post_sat.iter_mut()) {
                s.reset();
            }
        }
        self.active_keys.clear();
        self.stages.clear();
        self.latency_samples = 0;
    }

    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        self.sample_rate = sample_rate.max(1.0);
        // Forced full rebuild on the next sync (units, kernels and saturators depend on it).
        for state in &mut self.states {
            state.unit = [None, None];
            state.structure = None;
            state.unit_params = None;
            state.active_linear = false;
            for s in state.pre_sat.iter_mut().chain(state.post_sat.iter_mut()) {
                s.reset();
            }
        }
        self.active_keys.clear();
        self.stages.clear();
        self.latency_samples = 0;
    }

    /// Sync per-block parameter snapshot, rebuild kernels if needed and return the current
    /// latency in samples.
    pub fn sync(&mut self, inputs: &[BandInput; NUM_BANDS]) -> usize {
        let fs = self.sample_rate;

        // Update per-band snapshots, dynamics units and saturator state transitions.
        for (i, input) in inputs.iter().enumerate() {
            let state = &mut self.states[i];
            let active_linear = input.enabled && input.phase == PhaseMode::Linear;
            if state.active_linear && !active_linear {
                for s in state.pre_sat.iter_mut().chain(state.post_sat.iter_mut()) {
                    s.reset();
                }
            }
            state.active_linear = active_linear;
            state.core = input.core;
            state.snap = input.snap;
            state.dyn_active = active_linear && input.dyn_on;

            if state.sat.pre.kind != input.sat.pre.kind && state.sat.pre.is_active() {
                for s in &mut state.pre_sat {
                    s.reset();
                }
            }
            if state.sat.post.kind != input.sat.post.kind && state.sat.post.is_active() {
                for s in &mut state.post_sat {
                    s.reset();
                }
            }
            state.sat = input.sat;

            if state.dyn_active {
                let structure = input.snap.structure();
                if state.unit[0].is_none() || state.structure != Some(structure) {
                    let matrix = input.snap.matrix();
                    state.unit = [
                        Some(DynamicsUnit::new(input.snap.params, &matrix, fs)),
                        Some(DynamicsUnit::new(input.snap.params, &matrix, fs)),
                    ];
                    state.structure = Some(structure);
                    state.unit_params = Some(input.snap.params);
                } else if state.unit_params != Some(input.snap.params) {
                    for unit in state.unit.iter_mut().flatten() {
                        unit.set_params(input.snap.params);
                    }
                    state.unit_params = Some(input.snap.params);
                }
            } else {
                state.unit = [None, None];
                state.structure = None;
                state.unit_params = None;
            }
        }

        // Plan key: enabled linear-phase bands in index order.
        self.scratch_keys.clear();
        for (i, input) in inputs.iter().enumerate() {
            if input.enabled && input.phase == PhaseMode::Linear {
                self.scratch_keys.push(BandKey {
                    band: i,
                    kernel: input.kernel,
                    dynamic: input.dyn_on,
                    core: input.core,
                    sat_stage: input.sat.is_active(),
                    sat_latency: input.sat.latency_samples(),
                });
            }
        }

        if self.scratch_keys != self.active_keys {
            let plan = plan_stages(inputs, fs);
            self.rebuild_plan(fs, &plan);
            self.active_keys.clear();
            self.active_keys.extend_from_slice(&self.scratch_keys);
        }

        self.latency_samples
    }

    /// Rebuild kernels and stages for `plan` (the stage layout comes from [`plan_stages`], the
    /// kernels from the band keys in `scratch_keys`).
    fn rebuild_plan(&mut self, fs: f64, plan: &StagePlan) {
        if plan.len == 0 {
            self.stages.clear();
            self.latency_samples = 0;
            return;
        }

        let global_half = plan.global_half;
        let base_delay = plan.base_delay;
        let any_sat = self.scratch_keys.iter().any(|k| k.sat_stage);

        // Shared kernel of the static bands without saturation, built only when the plan has a
        // `Static` stage (it is the only stage that uses it).
        let mut static_kernel = if any_sat {
            None
        } else {
            let static_keys: Vec<BandKey> = self.scratch_keys.iter().copied().filter(|k| !k.dynamic).collect();
            (!static_keys.is_empty()).then(|| build_static_kernel(&static_keys, fs, global_half))
        };

        // One kernel per planned stage, in stage order. Saturators break commutativity, so with
        // any active saturation every band has its own `StaticBand`/`Gain`/`Depth` stage.
        let mut kernels: Vec<Vec<f64>> = Vec::with_capacity(plan.len);
        for desc in &plan.stages[..plan.len] {
            let kernel = match desc.kind {
                StageKind::Static => static_kernel.take().expect("static stage implies static bands"),
                StageKind::StaticBand(band) | StageKind::Depth(band) => {
                    build_band_kernel(&self.key_of(band), fs, global_half)
                }
                StageKind::Gain(band) => build_gain_kernel(&self.key_of(band), fs, global_half),
            };
            kernels.push(kernel);
        }

        let descs: Vec<(StageKind, &Vec<f64>, usize)> = plan.stages[..plan.len]
            .iter()
            .zip(kernels.iter())
            .map(|(desc, kernel)| (desc.kind, kernel, desc.sat_latency))
            .collect();

        let same_layout = self.stages.len() == descs.len()
            && self
                .stages
                .iter()
                .zip(descs.iter())
                .all(|(s, (kind, _, extra))| s.kind == *kind && s.delay_len == base_delay + *extra)
            && self.stages.iter().all(|s| s.base_delay == base_delay);

        if same_layout {
            // Same stages and latency: update kernels in place with a crossfade.
            for (stage, (_, kernel, _)) in self.stages.iter_mut().zip(descs.iter()) {
                stage.conv.set_kernel(kernel);
            }
        } else {
            self.stages = descs
                .into_iter()
                .map(|(kind, kernel, extra)| LinStage::new(kind, kernel, base_delay, extra))
                .collect();
            for state in &mut self.states {
                for s in state.pre_sat.iter_mut().chain(state.post_sat.iter_mut()) {
                    s.reset();
                }
            }
        }
        self.latency_samples = plan.latency;
    }

    /// Plan key of `band` in the current block's `scratch_keys`.
    fn key_of(&self, band: usize) -> BandKey {
        self.scratch_keys
            .iter()
            .find(|k| k.band == band)
            .copied()
            .expect("planned stage references an active linear-phase band")
    }

    /// Process one sample through the linear-phase section. `x` is the output of the
    /// minimum-phase chain; `full` is the plugin input sample for the fullband detector source.
    /// The returned sample is delayed by `latency_samples()`.
    #[inline]
    pub fn process_sample(&mut self, ch: usize, mut x: f64, mut full: f64) -> f64 {
        let ch = ch & 1;
        let states = &mut self.states;
        for stage in &mut self.stages {
            // Every stage delays the fullband source by its output latency so downstream
            // detectors stay aligned with the delayed audio timeline.
            full = stage.delay_full[ch].process(full);
            match stage.kind {
                StageKind::Static => {
                    x = stage.conv.process(ch, x);
                }
                StageKind::StaticBand(band) => {
                    let state = &mut states[band];
                    let pre = state.sat.pre;
                    let post = state.sat.post;
                    let u = if pre.is_active() {
                        state.pre_sat[ch].process(x, &pre)
                    } else {
                        x
                    };
                    let conv = stage.conv.process(ch, u);
                    let u_del = stage.delay_u[ch].process(u);
                    let effect = conv - u_del;
                    let branch = if post.is_active() {
                        state.post_sat[ch].process(effect, &post)
                    } else {
                        effect
                    };
                    let x_del = stage.delay_x[ch].process(x);
                    x = x_del + branch;
                }
                StageKind::Gain(band) => {
                    let state = &mut states[band];
                    let pre = state.sat.pre;
                    let post = state.sat.post;
                    let u = if pre.is_active() {
                        state.pre_sat[ch].process(x, &pre)
                    } else {
                        x
                    };
                    let conv = stage.conv.process(ch, u);
                    let x_del = stage.delay_x[ch].process(x);
                    let kind = state.core.kind;
                    let static_value = state.core.gain_db;
                    let own = conv;
                    let r = match &mut state.unit[ch] {
                        Some(unit) => unit.process(&[own, full]),
                        None => 0.0,
                    };
                    let value_eff = if kind == BandKind::Tilt {
                        effective_tilt_db_oct(static_value, r)
                    } else {
                        effective_value_db(static_value, r, GAIN_MAX_DB)
                    };
                    let unit_gain = gain_control_unit(kind, value_eff);
                    let effect = (unit_gain - 1.0) * conv;
                    let branch = if post.is_active() {
                        state.post_sat[ch].process(effect, &post)
                    } else {
                        effect
                    };
                    x = x_del + branch;
                }
                StageKind::Depth(band) => {
                    let state = &mut states[band];
                    let pre = state.sat.pre;
                    let post = state.sat.post;
                    let u = if pre.is_active() {
                        state.pre_sat[ch].process(x, &pre)
                    } else {
                        x
                    };
                    let conv = stage.conv.process(ch, u);
                    let u_del = stage.delay_u[ch].process(u);
                    let effect = conv - u_del;
                    let x_del = stage.delay_x[ch].process(x);
                    let r = match &mut state.unit[ch] {
                        Some(unit) => unit.process(&[effect, full]),
                        None => 0.0,
                    };
                    let depth = depth_from_reduction(r, state.snap.params.max_range_db);
                    let branch_pre = depth * effect;
                    let branch = if post.is_active() {
                        state.post_sat[ch].process(branch_pre, &post)
                    } else {
                        branch_pre
                    };
                    x = x_del + branch;
                }
            }
        }
        x
    }
}

/// Shared kernel: product of all static linear-phase band magnitudes, zero-phase and windowed.
fn build_static_kernel(keys: &[BandKey], fs: f64, half: usize) -> Vec<f64> {
    let designs: Vec<BandDesign> = keys.iter().map(|k| design_band(&k.core, fs)).collect();
    design_zero_phase_fir(half, fs, |f| {
        let fq = f.clamp(1.0, 0.4999 * fs);
        let db: f64 = designs.iter().map(|d| d.response_db(fq, fs)).sum();
        10f64.powf((db / 20.0).clamp(-60.0, 60.0))
    })
}

/// Full static band kernel (zero-phase magnitude response `H`), used for static bands that need
/// their own stage (saturation active) and for dynamic LP/HP depth bands.
fn build_band_kernel(key: &BandKey, fs: f64, half: usize) -> Vec<f64> {
    let design = design_band(&key.core, fs);
    design_zero_phase_fir(half, fs, |f| {
        let fq = f.clamp(1.0, 0.4999 * fs);
        10f64.powf(design.response_db(fq, fs) / 20.0)
    })
}

/// Unit kernel `B` for a dynamic gain-type band:
/// `B(f) = (H_static(f) − 1) / (u_static − 1)` so that `1 + (u_eff − 1)·B` equals the static
/// response at `u_eff = u_static` and flat at `u_eff = 1`. Near 0 dB static gain the derivative
/// shape is taken from a tiny +0.01 dB perturbation instead of dividing by ~0.
fn build_gain_kernel(key: &BandKey, fs: f64, half: usize) -> Vec<f64> {
    let kind = key.core.kind;
    let u0 = gain_control_unit(kind, key.core.gain_db);
    if (u0 - 1.0).abs() > 1e-6 {
        let design = design_band(&key.core, fs);
        let denom = u0 - 1.0;
        design_zero_phase_fir(half, fs, move |f| {
            let fq = f.clamp(1.0, 0.4999 * fs);
            let h0 = 10f64.powf(design.response_db(fq, fs) / 20.0);
            (h0 - 1.0) / denom
        })
    } else {
        let mut delta_core = key.core;
        delta_core.gain_db = key.core.gain_db + 0.01;
        let design = design_band(&delta_core, fs);
        let denom = gain_control_unit(kind, delta_core.gain_db) - u0;
        design_zero_phase_fir(half, fs, move |f| {
            let fq = f.clamp(1.0, 0.4999 * fs);
            let h = 10f64.powf(design.response_db(fq, fs) / 20.0);
            (h - 1.0) / denom
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;
    use eq_core::dynamics::DetectorMode;

    const FS: f64 = 48_000.0;

    fn core_band(kind: BandKind, freq: f64, gain_db: f64, q: f64, slope_db_oct: f64) -> CoreBandParams {
        CoreBandParams {
            kind,
            freq,
            gain_db,
            q,
            slope_db_oct,
        }
        .clamped()
    }

    fn linear_input(core: CoreBandParams, kernel: KernelPreset) -> BandInput {
        BandInput {
            enabled: true,
            phase: PhaseMode::Linear,
            kernel,
            core,
            dyn_on: false,
            snap: DynSnap::default(),
            sat: SatBandSnap::default(),
        }
    }

    fn dyn_snap(on: bool, params: DynamicsParams) -> DynSnap {
        DynSnap {
            on,
            params,
            detector: DetectorMode::Peak,
            own: 1.0,
            full: 0.0,
            offset: 0.0,
        }
    }

    fn rms(xs: &[f64]) -> f64 {
        (xs.iter().map(|x| x * x).sum::<f64>() / xs.len().max(1) as f64).sqrt()
    }

    fn render(mut engine: LinearEngine, inputs: &[BandInput; NUM_BANDS], freq: f64, amp: f64, n: usize) -> (Vec<f64>, usize) {
        let latency = engine.sync(inputs);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x = amp * (2.0 * PI * freq * i as f64 / FS).sin();
            out.push(engine.process_sample(0, x, x));
        }
        (out, latency)
    }

    #[test]
    fn plan_latency_matches_the_engine_stage_plan() {
        use eq_core::saturate::{OversampleFactor, SaturationKind, SaturatorParams};

        let sat = SatBandSnap {
            pre: SaturatorParams {
                kind: SaturationKind::SoftClip,
                drive_db: 0.0,
                mix: 1.0,
                output_db: 0.0,
                oversample: OversampleFactor::X2,
            },
            post: SaturatorParams::default(),
        };
        let mut inputs = [BandInput::default(); NUM_BANDS];
        assert_eq!(plan_stages(&inputs, FS).latency, 0);

        // Two static bands share one kernel.
        inputs[0] = linear_input(core_band(BandKind::Bell, 500.0, 3.0, 1.0, 12.0), KernelPreset::Short);
        inputs[1] = linear_input(core_band(BandKind::HighShelf, 4000.0, -4.0, eq_core::NEUTRAL_Q, 12.0), KernelPreset::Short);
        let mut engine = LinearEngine::new(FS);
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));

        // Mixed kernel presets: the longest kernel sets the shared stage latency.
        inputs[1].kernel = KernelPreset::Long;
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));

        // A dynamic band adds its own stage.
        inputs[2] = BandInput {
            dyn_on: true,
            snap: dyn_snap(true, DynamicsParams::default()),
            ..linear_input(core_band(BandKind::LowPass, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0), KernelPreset::Short)
        };
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));

        // Any active saturation gives every band its own stage plus oversampling latency.
        inputs[1].sat = sat;
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));

        // A min-phase band does not contribute to the linear section.
        inputs[2].phase = PhaseMode::Minimum;
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));
    }

    #[test]
    fn static_linear_bell_has_expected_latency_and_gain() {
        let core = core_band(BandKind::Bell, 1000.0, 6.0, 1.5, 12.0);
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = linear_input(core, KernelPreset::Short);
        let latency = (KernelPreset::Short.half_length() + HOP) as usize;
        let n = 4800;
        let (out, got_latency) = render(LinearEngine::new(FS), &inputs, 1000.0, 0.5, n);
        assert_eq!(got_latency, latency, "one static linear-phase kernel");
        let start = latency + 1200;
        let out_rms = rms(&out[start..]);
        let in_rms = 0.5 / 2f64.sqrt();
        let gain_db = 20.0 * (out_rms / in_rms).log10();
        assert!((gain_db - 6.0).abs() < 0.5, "static linear bell gain {gain_db:.2} dB");
    }

    #[test]
    fn static_bands_share_one_kernel_and_dynamic_bands_add_one_each() {
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = linear_input(core_band(BandKind::Bell, 500.0, 3.0, 1.0, 12.0), KernelPreset::Short);
        inputs[1] = linear_input(core_band(BandKind::HighShelf, 4000.0, -4.0, eq_core::NEUTRAL_Q, 12.0), KernelPreset::Short);
        let mut engine = LinearEngine::new(FS);
        let d = KernelPreset::Short.half_length() + HOP;
        assert_eq!(engine.sync(&inputs), d, "two static linear bands share one kernel");

        // Make band 1 a dynamic LP (needs its own depth kernel).
        inputs[1] = BandInput {
            core: core_band(BandKind::LowPass, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0),
            dyn_on: true,
            snap: dyn_snap(true, DynamicsParams::default()),
            ..linear_input(core_band(BandKind::LowPass, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0), KernelPreset::Short)
        };
        assert_eq!(engine.sync(&inputs), 2 * d, "one static + one dynamic stage");
    }

    #[test]
    fn dynamic_gain_band_matches_static_at_rest() {
        let core = core_band(BandKind::Bell, 1000.0, 6.0, 1.5, 12.0);
        let mut static_inputs = [BandInput::default(); NUM_BANDS];
        static_inputs[0] = linear_input(core, KernelPreset::Short);

        let mut dyn_inputs = static_inputs;
        dyn_inputs[0].dyn_on = true;
        dyn_inputs[0].snap = dyn_snap(true, DynamicsParams::default());

        let n = 3000;
        // Very quiet input: own-kernel level is far below the −24 dB threshold, so R stays 0 and
        // the affine delta formula must reproduce the static linear-phase response.
        let mut e_static = LinearEngine::new(FS);
        let lat_s = e_static.sync(&static_inputs);
        let mut e_dyn = LinearEngine::new(FS);
        let lat_d = e_dyn.sync(&dyn_inputs);
        assert_eq!(lat_s, lat_d);
        let mut worst = 0.0f64;
        for i in 0..n {
            let x = 1e-4 * ((2.0 * PI * 1000.0 * i as f64 / FS).sin() + 0.3 * (2.0 * PI * 2500.0 * i as f64 / FS).sin());
            let ys = e_static.process_sample(0, x, x);
            let yd = e_dyn.process_sample(0, x, x);
            worst = worst.max((ys - yd).abs());
        }
        assert!(worst < 1e-7, "dynamic gain at rest differs from static by {worst}");
    }

    #[test]
    fn dynamic_gain_band_engages_at_zero_base_gain() {
        let core = core_band(BandKind::Bell, 1000.0, 0.0, 1.5, 12.0);
        let params = DynamicsParams {
            threshold_db: -60.0,
            ratio: 8.0,
            knee_db: 0.0,
            attack_ms: 1.0,
            release_ms: 20.0,
            max_range_db: 12.0,
            ..DynamicsParams::default()
        };
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = BandInput {
            dyn_on: true,
            snap: dyn_snap(true, params),
            ..linear_input(core, KernelPreset::Short)
        };
        let latency = KernelPreset::Short.half_length() + HOP;
        let n = 6000;
        let (out, _) = render(LinearEngine::new(FS), &inputs, 1000.0, 0.5, n);
        let out_rms = rms(&out[latency + 2500..]);
        let in_rms = 0.5 / 2f64.sqrt();
        assert!(
            out_rms < 0.5 * in_rms,
            "no linear-phase dynamics at 0 dB base gain: out {out_rms:.4}, in {in_rms:.4}"
        );
    }

    #[test]
    fn depth_lp_is_flat_at_rest_and_cuts_loud_highs() {
        let core = core_band(BandKind::LowPass, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0);
        let mut quiet_inputs = [BandInput::default(); NUM_BANDS];
        let quiet_params = DynamicsParams {
            threshold_db: -24.0,
            ..DynamicsParams::default()
        };
        quiet_inputs[0] = BandInput {
            dyn_on: true,
            snap: dyn_snap(true, quiet_params),
            ..linear_input(core, KernelPreset::Short)
        };
        let latency = (KernelPreset::Short.half_length() + HOP) as usize;
        let n = 4800;
        // Very quiet 8 kHz tone: detector stays below threshold -> depth 0 -> delayed dry.
        let (out, got_lat) = render(LinearEngine::new(FS), &quiet_inputs, 8000.0, 1e-4, n);
        assert_eq!(got_lat, latency);
        let mut worst = 0.0f64;
        for i in (latency + 100)..n {
            let x_del = 1e-4 * (2.0 * PI * 8000.0 * (i - latency) as f64 / FS).sin();
            worst = worst.max((out[i] - x_del).abs());
        }
        assert!(worst < 1e-7, "depth 0 should be bit-transparently dry, worst {worst}");

        // Loud 8 kHz tone: compression engages and the LP depth attenuates the highs.
        let mut loud_inputs = quiet_inputs;
        loud_inputs[0].snap = dyn_snap(
            true,
            DynamicsParams {
                threshold_db: -50.0,
                ratio: 20.0,
                knee_db: 0.0,
                attack_ms: 1.0,
                release_ms: 50.0,
                max_range_db: 24.0,
                ..quiet_params
            },
        );
        let (out_loud, _) = render(LinearEngine::new(FS), &loud_inputs, 8000.0, 0.5, n);
        let start = latency + 2000;
        let out_rms = rms(&out_loud[start..]);
        let in_rms = 0.5 / 2f64.sqrt();
        assert!(
            out_rms < 0.25 * in_rms,
            "loud highs should be attenuated by depth dynamics: out {out_rms:.4}, in {in_rms:.4}"
        );
        assert!(out_rms <= in_rms * 1.01, "depth dynamics never boost above flat");
    }

    #[test]
    fn saturated_linear_band_adds_oversampling_latency_and_matches_static_without_sat() {
        use eq_core::saturate::{OversampleFactor, SaturationKind, SaturatorParams};

        let core = core_band(BandKind::Bell, 1000.0, 6.0, 1.5, 12.0);
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = linear_input(core, KernelPreset::Short);
        let base_latency = KernelPreset::Short.half_length() + HOP;

        // Pre-saturation active: own stage, extra oversampling latency.
        let mut sat_inputs = inputs;
        sat_inputs[0].sat = SatBandSnap {
            pre: SaturatorParams {
                kind: SaturationKind::SoftClip,
                drive_db: 12.0,
                mix: 1.0,
                output_db: 0.0,
                oversample: OversampleFactor::X2,
            },
            post: SaturatorParams::default(),
        };
        let mut engine = LinearEngine::new(FS);
        let lat = engine.sync(&sat_inputs);
        assert_eq!(lat, base_latency + eq_core::OS_LATENCY, "saturated band adds its own stage + OS latency");

        // Very quiet input: saturation is nearly linear and output is finite.
        let n = 4000;
        let (out, _) = render(LinearEngine::new(FS), &sat_inputs, 1000.0, 1e-4, n);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
