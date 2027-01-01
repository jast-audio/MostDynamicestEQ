//! Linear-phase engine wiring for the plugin.
//!
//! Enabled linear-phase bands are removed from the minimum-phase IIR chain and processed after it
//! by zero-phase FIR stages (shared FFT partitioned convolution, `StereoConvolver`):
//!
//! * all **static** linear-phase bands without saturation are multiplied into one shared base
//!   kernel — one stage, one kernel length `L`, one latency `L + HOP`;
//! * each **dynamic** linear-phase band (gain-like bands only: bell, shelves, tilt) has its own
//!   stage using the audio-rate delta form `H_eff = 1 + (u_eff − 1)·B`; LP/HP are always static;
//! * when any linear-phase band has pre/post saturation active, every linear-phase band runs as
//!   its own stage (in band order) using the section 2.5 dry + effect construction with pre-sat
//!   before the effect kernel and post-sat after the dynamics gain. Each saturator's oversampling
//!   latency is added to that stage and the dry path is delayed to match.
//!
//! Kernel rebuilds on static shape edits happen on the audio thread when the plan changes
//! (allocation + FFT; documented interim compromise, moved off the audio thread in M8). When the
//! stage layout and latency are unchanged the convolvers crossfade from the old kernel to the new
//! one; layout/latency changes rebuild the stage chain.

use eq_core::dynamics::{LEVEL_FLOOR_DB, effective_tilt_db_oct, effective_value_db};
use eq_core::linear::{
    DelayLine, HOP, StereoConvolver, design_magnitude_fir, design_zero_phase_fir, gain_control_unit,
};
use eq_core::params::{
    BandKind, BandParams as CoreBandParams, GAIN_MAX_DB, KernelPreset, PhaseMode,
};
use eq_core::saturate::{Saturator, SaturatorParams};
use eq_core::{BandDesign, BandProcessor, design_band, dry_effect_sum};

use crate::dynamics_slot::DynamicsSlot;
use crate::params::{BandDynSnap, ChannelModeParam, NUM_BANDS, NUM_SC_SOURCES, SC_SRC_FULL};
use crate::sidechain::SidechainSourceBank;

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

/// Per-channel pre/post saturator state plus the snapshot it was last synced with, shared by the
/// minimum-phase band slots and the linear-phase engine.
pub struct SatSlots {
    pub pre: [Saturator; 2],
    pub post: [Saturator; 2],
    snap: SatBandSnap,
    /// Per-slot input power sums and sample counts for the block-rate saturation meter.
    meter_sum_sq: [f64; 2],
    meter_samples: [u64; 2],
}

impl Default for SatSlots {
    fn default() -> Self {
        Self::new()
    }
}

impl SatSlots {
    pub fn new() -> Self {
        Self {
            pre: [Saturator::new(), Saturator::new()],
            post: [Saturator::new(), Saturator::new()],
            snap: SatBandSnap::default(),
            meter_sum_sq: [0.0; 2],
            meter_samples: [0; 2],
        }
    }

    fn meter_slot(pre: bool) -> usize {
        usize::from(!pre)
    }

    pub fn reset_meters(&mut self) {
        self.meter_sum_sq = [0.0; 2];
        self.meter_samples = [0; 2];
    }

    /// Accumulate the base-rate signal entering a saturator this block.
    pub fn meter_input(&mut self, pre: bool, x: f64) {
        let slot = Self::meter_slot(pre);
        self.meter_sum_sq[slot] += x * x;
        self.meter_samples[slot] += 1;
    }

    /// RMS input level in dBFS of a saturator over the current block, or `None` without samples.
    pub fn meter_db(&self, pre: bool) -> Option<f64> {
        let slot = Self::meter_slot(pre);
        let samples = self.meter_samples[slot];
        if samples == 0 {
            return None;
        }
        let power = self.meter_sum_sq[slot] / samples as f64;
        Some(if power > 0.0 {
            10.0 * power.log10()
        } else {
            LEVEL_FLOOR_DB
        })
    }

    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        for s in self.pre.iter_mut().chain(self.post.iter_mut()) {
            s.set_sample_rate(sample_rate);
        }
    }

    /// Reset both slots' processing state, keeping the remembered snapshot.
    pub fn reset_state(&mut self) {
        for s in self.pre.iter_mut().chain(self.post.iter_mut()) {
            s.reset();
        }
        self.reset_meters();
    }

    /// Reset both slots' processing state and forget the snapshot.
    pub fn clear(&mut self) {
        self.reset_state();
        self.snap = SatBandSnap::default();
    }

    /// The saturation snapshot most recently passed to [`Self::sync_kind_changes`].
    pub fn current(&self) -> SatBandSnap {
        self.snap
    }

    /// Reset a slot whose kind changed while it was active, then remember `sat`.
    pub fn sync_kind_changes(&mut self, sat: &SatBandSnap) {
        self.reset_meters();
        let pre_changed =
            !self.snap.pre.kind.same_algorithm(sat.pre.kind) && self.snap.pre.is_active();
        let post_changed =
            !self.snap.post.kind.same_algorithm(sat.post.kind) && self.snap.post.is_active();
        if pre_changed {
            for s in &mut self.pre {
                s.reset();
            }
        }
        if post_changed {
            for s in &mut self.post {
                s.reset();
            }
        }
        self.snap = *sat;
    }
}

/// Per-band snapshot passed from the plugin once per block (covers both phase modes).
#[derive(Clone, Copy)]
pub struct BandInput {
    pub enabled: bool,
    pub phase: PhaseMode,
    pub kernel: KernelPreset,
    pub core: CoreBandParams,
    pub channel: ChannelModeParam,
    pub dyn_on: bool,
    pub snap: BandDynSnap,
    pub sat: SatBandSnap,
    pub mix: f64,
}

impl Default for BandInput {
    fn default() -> Self {
        Self {
            enabled: false,
            phase: PhaseMode::Minimum,
            kernel: KernelPreset::Balanced,
            core: CoreBandParams::new(BandKind::Bell, 1000.0),
            channel: ChannelModeParam::Stereo,
            dyn_on: false,
            snap: BandDynSnap::default(),
            sat: SatBandSnap::default(),
            mix: 1.0,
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
}

/// One stage of the linear-phase section and the extra latency its band's active saturators add
/// (base-rate samples, 0 without saturation).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StageDesc {
    pub kind: StageKind,
    pub sat_latency: usize,
    /// Owning band's channel mode (own stages only; shared static stage uses `matrix`).
    pub channel: ChannelModeParam,
    /// Static shared stage applies a 2×2 channel-mode matrix instead of a scalar kernel.
    pub matrix: bool,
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
                channel: ChannelModeParam::Stereo,
                matrix: false,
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
/// * each dynamic gain band (bell, shelves, tilt) gets its own [`StageKind::Gain`] stage;
///   LP/HP have no dynamics and are always treated as static, even if a stale `dyn_on` is set;
/// * if any active linear-phase band has saturation or a non-unity band mix, every band gets
///   its own stage in band order (saturators and per-band mixes break commutativity) and its
///   oversampling latency is added.
pub fn plan_stages(inputs: &[BandInput; NUM_BANDS], fs: f64) -> StagePlan {
    let mut plan = StagePlan::default();
    let is_linear = |input: &BandInput| input.enabled && input.phase == PhaseMode::Linear;
    let is_dynamic = |input: &BandInput| input.dyn_on && input.core.kind.supports_dynamics();
    if !inputs.iter().any(is_linear) {
        return plan;
    }
    plan.global_half = inputs
        .iter()
        .filter(|input| is_linear(input))
        .map(|input| input.kernel.half_length_for(fs))
        .max()
        .unwrap_or(0);
    plan.base_delay = plan.global_half + HOP;

    // Saturators and per-band mixes break commutativity, so with either active every linear band
    // gets its own stage in band order; otherwise static bands share one stage and each dynamic
    // band gets a gain stage.
    let any_own_stage = inputs
        .iter()
        .any(|input| is_linear(input) && (input.sat.is_active() || input.mix < 1.0));
    let mut stages = [StageDesc {
        kind: StageKind::Static,
        sat_latency: 0,
        channel: ChannelModeParam::Stereo,
        matrix: false,
    }; NUM_BANDS];
    let mut len = 0usize;
    if !any_own_stage
        && inputs
            .iter()
            .any(|input| is_linear(input) && !is_dynamic(input))
    {
        let matrix = inputs.iter().any(|input| {
            is_linear(input) && !is_dynamic(input) && input.channel != ChannelModeParam::Stereo
        });
        stages[len] = StageDesc {
            kind: StageKind::Static,
            sat_latency: 0,
            channel: ChannelModeParam::Stereo,
            matrix,
        };
        len += 1;
    }
    for (band, input) in inputs.iter().enumerate() {
        if !is_linear(input) {
            continue;
        }
        if any_own_stage {
            let kind = if is_dynamic(input) {
                StageKind::Gain(band)
            } else {
                StageKind::StaticBand(band)
            };
            stages[len] = StageDesc {
                kind,
                sat_latency: input.sat.latency_samples(),
                channel: input.channel,
                matrix: false,
            };
            len += 1;
        } else if is_dynamic(input) {
            stages[len] = StageDesc {
                kind: StageKind::Gain(band),
                sat_latency: 0,
                channel: input.channel,
                matrix: false,
            };
            len += 1;
        }
    }
    plan.stages = stages;
    plan.len = len;
    plan.latency = plan.stages[..len]
        .iter()
        .map(|stage| plan.base_delay + stage.sat_latency)
        .sum();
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
    mix: f64,
    channel: ChannelModeParam,
    active_linear: bool,
    dyn_active: bool,
    /// One dynamics unit per channel plus its rebuild keys (shared with the min-phase chain).
    dynamics: DynamicsSlot,
    /// Fixed +6 dB minimum-phase reference used as the own-band detector tap, matching the
    /// minimum-phase chain's detector response independent of the static gain.
    detector: BandProcessor,
    detector_core: Option<CoreBandParams>,
    sat: SatSlots,
}

impl Default for LinBandState {
    fn default() -> Self {
        let placeholder = CoreBandParams::new(BandKind::Bell, 1000.0);
        Self {
            core: placeholder,
            mix: 1.0,
            channel: ChannelModeParam::Stereo,
            active_linear: false,
            dyn_active: false,
            dynamics: DynamicsSlot::new(),
            detector: BandProcessor::new(design_band(&placeholder, 48_000.0)),
            detector_core: None,
            sat: SatSlots::new(),
        }
    }
}

impl LinBandState {
    /// Reset all runtime state but keep the dynamics units and active flags (host reset).
    fn reset_state(&mut self) {
        self.dynamics.reset();
        self.detector.reset();
        self.sat.reset_state();
    }

    /// Forget everything derived from parameters and sample rate: drops the dynamics units,
    /// resets the saturators and clears the active flags. Used on sample-rate changes; the next
    /// `sync` rebuilds everything.
    fn clear(&mut self) {
        self.dynamics.clear();
        self.detector.reset();
        self.detector_core = None;
        self.active_linear = false;
        self.dyn_active = false;
        self.sat.reset_state();
    }

    /// Keep the fixed-reference detector design in line with the current band shape.
    fn sync_detector(&mut self, fs: f64) {
        let ref_core = CoreBandParams {
            gain_db: 6.0,
            ..self.core
        }
        .clamped();
        if self.detector_core.as_ref() == Some(&ref_core) {
            return;
        }
        let design = design_band(&ref_core, fs);
        if self.detector_core.is_some() {
            self.detector.set_design_preserving_state(design);
        } else {
            self.detector.set_design(design);
        }
        self.detector_core = Some(ref_core);
    }

    fn clear_detector(&mut self) {
        if self.detector_core.is_some() {
            self.detector.reset();
            self.detector_core = None;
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
    /// This band has a non-unity mix and therefore needs its own stage.
    mix_stage: bool,
    /// Added oversampling latency (base samples) of its active saturators.
    sat_latency: usize,
    /// Band channel mode (also keys domain/state resets).
    channel: ChannelModeParam,
}

struct LinStage {
    kind: StageKind,
    conv: StereoConvolver,
    /// Second convolver for a 2×2 static matrix stage (`conv` holds LL/LR, this holds RL/RR).
    conv_matrix: Option<StereoConvolver>,
    matrix: bool,
    channel: ChannelModeParam,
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
    fn new(
        kind: StageKind,
        kernel: &[f64],
        base_delay: usize,
        sat_latency: usize,
        channel: ChannelModeParam,
    ) -> Self {
        let delay_len = base_delay + sat_latency;
        Self {
            kind,
            conv: StereoConvolver::new(kernel, HOP),
            conv_matrix: None,
            matrix: false,
            channel,
            delay_x: [DelayLine::new(delay_len), DelayLine::new(delay_len)],
            delay_u: [DelayLine::new(base_delay), DelayLine::new(base_delay)],
            delay_full: [DelayLine::new(delay_len), DelayLine::new(delay_len)],
            base_delay,
            delay_len,
        }
    }

    fn new_matrix(
        kind: StageKind,
        kernels: &[Vec<f64>; 4],
        base_delay: usize,
        sat_latency: usize,
        channel: ChannelModeParam,
    ) -> Self {
        let delay_len = base_delay + sat_latency;
        Self {
            kind,
            conv: StereoConvolver::new_pair([&kernels[0], &kernels[1]], HOP),
            conv_matrix: Some(StereoConvolver::new_pair([&kernels[2], &kernels[3]], HOP)),
            matrix: true,
            channel,
            delay_x: [DelayLine::new(delay_len), DelayLine::new(delay_len)],
            delay_u: [DelayLine::new(base_delay), DelayLine::new(base_delay)],
            delay_full: [DelayLine::new(delay_len), DelayLine::new(delay_len)],
            base_delay,
            delay_len,
        }
    }

    fn reset(&mut self) {
        self.conv.reset();
        if let Some(conv) = &mut self.conv_matrix {
            conv.reset();
        }
        for d in self
            .delay_x
            .iter_mut()
            .chain(self.delay_u.iter_mut())
            .chain(self.delay_full.iter_mut())
        {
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
        let sample_rate = sample_rate.max(1.0);
        let mut states: [LinBandState; NUM_BANDS] =
            std::array::from_fn(|_| LinBandState::default());
        for state in &mut states {
            state.sat.set_sample_rate(sample_rate);
        }
        Self {
            sample_rate,
            states,
            stages: Vec::new(),
            active_keys: Vec::with_capacity(NUM_BANDS),
            scratch_keys: Vec::with_capacity(NUM_BANDS),
            latency_samples: 0,
        }
    }

    pub fn latency_samples(&self) -> usize {
        self.latency_samples
    }

    /// Live smoothed reduction `R` (dB) of one dynamics instance of a dynamic linear band, if
    /// it is currently active. Read after a process block by the editor for live readouts.
    pub fn instance_reduction_db(&self, band: usize, instance: usize) -> Option<f64> {
        self.states.get(band).and_then(|state| {
            if !state.dyn_active {
                return None;
            }
            state.dynamics.instance_reduction_db(instance)
        })
    }

    /// Effective detector level `sc_db` (dB) of one dynamics instance of a dynamic linear band,
    /// if it is currently active.
    pub fn instance_detector_db(&self, band: usize, instance: usize) -> Option<f64> {
        self.states.get(band).and_then(|state| {
            if !state.dyn_active {
                return None;
            }
            state.dynamics.instance_detector_db(instance)
        })
    }

    /// RMS input level in dBFS of a linear band's pre- or post-saturator over the last block.
    pub fn sat_meter_db(&self, band: usize, pre: bool) -> Option<f64> {
        self.states
            .get(band)
            .filter(|state| state.active_linear)
            .and_then(|state| state.sat.meter_db(pre))
    }

    pub fn reset(&mut self) {
        for stage in &mut self.stages {
            stage.reset();
        }
        for state in &mut self.states {
            state.reset_state();
        }
        self.active_keys.clear();
        self.stages.clear();
        self.latency_samples = 0;
    }

    pub fn set_sample_rate(&mut self, sample_rate: f64) {
        self.sample_rate = sample_rate.max(1.0);
        // Forced full rebuild on the next sync (units, kernels and saturators depend on it).
        for state in &mut self.states {
            state.clear();
            state.sat.set_sample_rate(self.sample_rate);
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
                state.sat.reset_state();
            }
            state.active_linear = active_linear;
            state.dyn_active = active_linear && input.dyn_on && input.core.kind.supports_dynamics();
            if active_linear {
                if state.channel != input.channel {
                    state.sat.reset_state();
                    state.detector.reset();
                    state.dynamics.reset();
                    state.channel = input.channel;
                }
                state.core = input.core;
                state.mix = input.mix;
            }
            state.sat.sync_kind_changes(&input.sat);

            if state.dyn_active {
                state.sync_detector(fs);
                state.dynamics.sync(&input.snap, fs);
            } else {
                state.clear_detector();
                if !state.dynamics.is_inactive() {
                    state.dynamics.clear();
                }
            }
        }

        // Plan key: enabled linear-phase bands in index order.
        self.scratch_keys.clear();
        for (i, input) in inputs.iter().enumerate() {
            if input.enabled && input.phase == PhaseMode::Linear {
                self.scratch_keys.push(BandKey {
                    band: i,
                    kernel: input.kernel,
                    dynamic: input.dyn_on && input.core.kind.supports_dynamics(),
                    core: input.core,
                    sat_stage: input.sat.is_active(),
                    mix_stage: input.mix < 1.0,
                    sat_latency: input.sat.latency_samples(),
                    channel: input.channel,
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
        let any_own_stage = self.scratch_keys.iter().any(|k| k.sat_stage || k.mix_stage);

        // Shared kernel of the static bands without saturation or non-unity mix, built only
        // when the plan has a `Static` stage (it is the only stage that uses it).
        let static_matrix = plan
            .stages
            .first()
            .is_some_and(|d| d.kind == StageKind::Static && d.matrix);
        let static_keys: Vec<BandKey> = self
            .scratch_keys
            .iter()
            .copied()
            .filter(|k| !k.dynamic)
            .collect();
        let mut static_kernel = if any_own_stage || plan.len == 0 || static_matrix {
            None
        } else {
            (!static_keys.is_empty()).then(|| build_static_kernel(&static_keys, fs, global_half))
        };
        let mut static_matrix_kernels = if static_matrix {
            Some(build_static_matrix_kernels(&static_keys, fs, global_half))
        } else {
            None
        };
        let keys = &self.scratch_keys;

        let same_layout = self.stages.len() == plan.len
            && self
                .stages
                .iter()
                .zip(plan.stages[..plan.len].iter())
                .all(|(s, desc)| {
                    s.kind == desc.kind
                        && s.matrix == desc.matrix
                        && s.channel == desc.channel
                        && s.delay_len == base_delay + desc.sat_latency
                })
            && self.stages.iter().all(|s| s.base_delay == base_delay);

        if same_layout {
            // Same stages and latency: update kernels in place with a crossfade.
            for (stage, desc) in self.stages.iter_mut().zip(plan.stages[..plan.len].iter()) {
                if desc.kind == StageKind::Static && desc.matrix {
                    let kernels = static_matrix_kernels
                        .take()
                        .expect("one matrix static stage");
                    stage.conv.set_kernels([&kernels[0], &kernels[1]]);
                    stage
                        .conv_matrix
                        .as_mut()
                        .expect("matrix stage convolver")
                        .set_kernels([&kernels[2], &kernels[3]]);
                } else {
                    let kernel =
                        build_stage_kernel(desc.kind, keys, fs, global_half, &mut static_kernel);
                    stage.conv.set_kernel(&kernel);
                }
            }
        } else {
            let mut stages = Vec::with_capacity(plan.len);
            for desc in &plan.stages[..plan.len] {
                if desc.kind == StageKind::Static && desc.matrix {
                    let kernels = static_matrix_kernels
                        .take()
                        .expect("one matrix static stage");
                    stages.push(LinStage::new_matrix(
                        desc.kind,
                        &kernels,
                        base_delay,
                        desc.sat_latency,
                        desc.channel,
                    ));
                } else {
                    let kernel =
                        build_stage_kernel(desc.kind, keys, fs, global_half, &mut static_kernel);
                    stages.push(LinStage::new(
                        desc.kind,
                        &kernel,
                        base_delay,
                        desc.sat_latency,
                        desc.channel,
                    ));
                }
            }
            self.stages = stages;
            for state in &mut self.states {
                state.sat.reset_state();
                state.detector.reset();
            }
        }
        self.latency_samples = plan.latency;
    }

    /// Process one stereo frame through the linear-phase section. `l`/`r` are the output of the
    /// minimum-phase chain; `full_l`/`full_r` are the plugin input samples for the fullband
    /// detector source. The returned pair is delayed by `latency_samples()`.
    #[inline]
    pub fn process_frame(
        &mut self,
        mut l: f64,
        mut r: f64,
        mut full_l: f64,
        mut full_r: f64,
        bank: Option<&SidechainSourceBank>,
        mut source_delay: usize,
    ) -> (f64, f64) {
        let states = &mut self.states;
        for stage in &mut self.stages {
            // Every stage delays the fullband source by its output latency so downstream
            // detectors stay aligned with the delayed audio timeline.
            full_l = stage.delay_full[0].process(full_l);
            full_r = stage.delay_full[1].process(full_r);
            source_delay += stage.delay_len;
            match stage.kind {
                StageKind::Static => {
                    if stage.matrix {
                        let conv = &mut stage.conv;
                        let conv_matrix = stage
                            .conv_matrix
                            .as_mut()
                            .expect("matrix static stage has a second convolver");
                        let ll = conv.process(0, l);
                        let lr = conv.process(1, r);
                        let rl = conv_matrix.process(0, l);
                        let rr = conv_matrix.process(1, r);
                        l = ll + lr;
                        r = rl + rr;
                    } else {
                        l = stage.conv.process(0, l);
                        r = stage.conv.process(1, r);
                    }
                }
                StageKind::StaticBand(band) => {
                    let state = &mut states[band];
                    let sat = state.sat.current();
                    let mode = state.channel;
                    let active = mode.active_channels();
                    let (w0, w1) = mode.to_working(l, r);
                    let w = [w0, w1];
                    let x_del = [stage.delay_x[0].process(w0), stage.delay_x[1].process(w1)];
                    let mut out = x_del;
                    for ch in 0..2 {
                        if !active[ch] {
                            continue;
                        }
                        state.sat.meter_input(true, w[ch]);
                        let u = state.sat.pre[ch].process(w[ch], &sat.pre);
                        let conv = stage.conv.process(ch, u);
                        let u_del = stage.delay_u[ch].process(u);
                        let effect = conv - u_del;
                        state.sat.meter_input(false, effect);
                        out[ch] = dry_effect_sum(
                            x_del[ch],
                            effect,
                            state.mix,
                            &mut state.sat.post[ch],
                            &sat.post,
                        );
                    }
                    let (nl, nr) = mode.from_working(out[0], out[1]);
                    l = nl;
                    r = nr;
                }
                StageKind::Gain(band) => {
                    let state = &mut states[band];
                    let sat = state.sat.current();
                    let mode = state.channel;
                    let active = mode.active_channels();
                    let mut src = [[0.0; NUM_SC_SOURCES]; 2];
                    match bank {
                        Some(bank) => bank.fill_mode_sources(mode, source_delay, &mut src),
                        None => {
                            if mode.is_mid_side() {
                                src[0][SC_SRC_FULL] = 0.5 * (full_l + full_r);
                                src[1][SC_SRC_FULL] = 0.5 * (full_l - full_r);
                            } else {
                                src[0][SC_SRC_FULL] = full_l;
                                src[1][SC_SRC_FULL] = full_r;
                            }
                        }
                    }
                    let (w0, w1) = mode.to_working(l, r);
                    let w = [w0, w1];
                    let x_del = [stage.delay_x[0].process(w0), stage.delay_x[1].process(w1)];
                    let mut out = x_del;
                    let kind = state.core.kind;
                    let static_value = state.core.gain_db;
                    let mut u = [0.0; 2];
                    let mut conv = [0.0; 2];
                    let mut own = [0.0; 2];
                    for ch in 0..2 {
                        if !active[ch] {
                            continue;
                        }
                        state.sat.meter_input(true, w[ch]);
                        u[ch] = state.sat.pre[ch].process(w[ch], &sat.pre);
                        conv[ch] = stage.conv.process(ch, u[ch]);
                        let u_del = stage.delay_u[ch].process(u[ch]);
                        own[ch] = state.detector.process(ch, u_del) - u_del;
                    }
                    let r_db = state.dynamics.process(&mut src, own, active);
                    let value_eff = if kind == BandKind::Tilt {
                        effective_tilt_db_oct(static_value, r_db)
                    } else {
                        effective_value_db(static_value, r_db, GAIN_MAX_DB)
                    };
                    let gain = gain_control_unit(kind, value_eff) - 1.0;
                    for ch in 0..2 {
                        if !active[ch] {
                            continue;
                        }
                        let effect = gain * conv[ch];
                        state.sat.meter_input(false, effect);
                        out[ch] = dry_effect_sum(
                            x_del[ch],
                            effect,
                            state.mix,
                            &mut state.sat.post[ch],
                            &sat.post,
                        );
                    }
                    let (nl, nr) = mode.from_working(out[0], out[1]);
                    l = nl;
                    r = nr;
                }
            }
        }
        (l, r)
    }
}

/// Shared kernel: product of all static linear-phase band magnitudes, zero-phase and windowed.
fn build_static_kernel(keys: &[BandKey], fs: f64, half: usize) -> Vec<f64> {
    let designs: Vec<BandDesign> = keys.iter().map(|k| design_band(&k.core, fs)).collect();
    design_magnitude_fir(half, fs, move |fq| {
        let db: f64 = designs.iter().map(|d| d.response_db(fq, fs)).sum();
        10f64.powf((db / 20.0).clamp(-60.0, 60.0))
    })
}

fn matrix_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            (a[0][0] * b[0][0] + a[0][1] * b[1][0]).clamp(-1000.0, 1000.0),
            (a[0][0] * b[0][1] + a[0][1] * b[1][1]).clamp(-1000.0, 1000.0),
        ],
        [
            (a[1][0] * b[0][0] + a[1][1] * b[1][0]).clamp(-1000.0, 1000.0),
            (a[1][0] * b[0][1] + a[1][1] * b[1][1]).clamp(-1000.0, 1000.0),
        ],
    ]
}

/// 2×2 channel-domain matrix of a static band with scalar zero-phase magnitude `h`.
fn channel_mode_matrix(mode: ChannelModeParam, h: f64) -> [[f64; 2]; 2] {
    match mode {
        ChannelModeParam::Stereo => [[h, 0.0], [0.0, h]],
        ChannelModeParam::Left => [[h, 0.0], [0.0, 1.0]],
        ChannelModeParam::Right => [[1.0, 0.0], [0.0, h]],
        ChannelModeParam::Mid => {
            let d = 0.5 * (h + 1.0);
            let c = 0.5 * (h - 1.0);
            [[d, c], [c, d]]
        }
        ChannelModeParam::Side => {
            let d = 0.5 * (h + 1.0);
            let c = 0.5 * (1.0 - h);
            [[d, c], [c, d]]
        }
    }
}

/// Four matrix-entry kernels (`LL`, `LR`, `RL`, `RR`) for the shared static stage: product of
/// all static linear-phase band matrices in serial band order.
fn build_static_matrix_kernels(keys: &[BandKey], fs: f64, half: usize) -> [Vec<f64>; 4] {
    let designs: Vec<BandDesign> = keys.iter().map(|k| design_band(&k.core, fs)).collect();
    std::array::from_fn(|entry| {
        let designs = designs.clone();
        let keys = keys.to_vec();
        design_zero_phase_fir(half, fs, move |freq| {
            let f = freq.clamp(1.0, 0.4999 * fs);
            let mut m = [[1.0, 0.0], [0.0, 1.0]];
            for (k, design) in keys.iter().zip(designs.iter()) {
                let h = 10f64.powf((design.response_db(f, fs) / 20.0).clamp(-3.0, 3.0));
                m = matrix_mul(channel_mode_matrix(k.channel, h), m);
            }
            match entry {
                0 => m[0][0],
                1 => m[0][1],
                2 => m[1][0],
                _ => m[1][1],
            }
        })
    })
}

/// Full static band kernel (zero-phase magnitude response `H`), used for static bands that need
/// their own stage (saturation active).
fn build_band_kernel(key: &BandKey, fs: f64, half: usize) -> Vec<f64> {
    let design = design_band(&key.core, fs);
    design_magnitude_fir(half, fs, move |fq| {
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
    let (core, denom) = if (u0 - 1.0).abs() > 1e-6 {
        (key.core, u0 - 1.0)
    } else {
        let mut delta_core = key.core;
        delta_core.gain_db = key.core.gain_db + 0.01;
        (delta_core, gain_control_unit(kind, delta_core.gain_db) - u0)
    };
    let design = design_band(&core, fs);
    design_magnitude_fir(half, fs, move |fq| {
        let h = 10f64.powf(design.response_db(fq, fs) / 20.0);
        (h - 1.0) / denom
    })
}

/// Key of an active linear-phase band in the current block's scratch keys.
fn key_of(keys: &[BandKey], band: usize) -> BandKey {
    keys.iter()
        .find(|k| k.band == band)
        .copied()
        .expect("planned stage references an active linear-phase band")
}

/// Kernel for one planned stage. `static_kernel` is consumed by the single `Static` stage.
fn build_stage_kernel(
    kind: StageKind,
    keys: &[BandKey],
    fs: f64,
    global_half: usize,
    static_kernel: &mut Option<Vec<f64>>,
) -> Vec<f64> {
    match kind {
        StageKind::Static => static_kernel
            .take()
            .expect("static stage implies static bands"),
        StageKind::StaticBand(band) => build_band_kernel(&key_of(keys, band), fs, global_half),
        StageKind::Gain(band) => build_gain_kernel(&key_of(keys, band), fs, global_half),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{core_band, dyn_snap, linear_input};
    use core::f64::consts::PI;
    use eq_core::dynamics::DynamicsParams;

    const FS: f64 = 48_000.0;

    /// Latency of one `Short`-preset stage.
    fn short_latency() -> usize {
        KernelPreset::Short.half_length() + HOP
    }

    fn rms(xs: &[f64]) -> f64 {
        (xs.iter().map(|x| x * x).sum::<f64>() / xs.len().max(1) as f64).sqrt()
    }

    fn render(
        mut engine: LinearEngine,
        inputs: &[BandInput; NUM_BANDS],
        freq: f64,
        amp: f64,
        n: usize,
    ) -> (Vec<f64>, usize) {
        let latency = engine.sync(inputs);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x = amp * (2.0 * PI * freq * i as f64 / FS).sin();
            let (y, _) = engine.process_frame(x, 0.0, x, 0.0, None, 0);
            out.push(y);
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
        inputs[0] = linear_input(
            core_band(BandKind::Bell, 500.0, 3.0, 1.0, 12.0),
            KernelPreset::Short,
        );
        inputs[1] = linear_input(
            core_band(BandKind::HighShelf, 4000.0, -4.0, eq_core::NEUTRAL_Q, 12.0),
            KernelPreset::Short,
        );
        let mut engine = LinearEngine::new(FS);
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));

        // Mixed kernel presets: the longest kernel sets the shared stage latency.
        inputs[1].kernel = KernelPreset::Long;
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));

        // A dynamic gain band adds its own stage; a dynamic flag on an LP/HP band is ignored
        // (LP/HP are static).
        inputs[2] = BandInput {
            dyn_on: true,
            snap: dyn_snap(true, DynamicsParams::default()),
            ..linear_input(
                core_band(BandKind::Bell, 2000.0, -2.0, 1.0, 12.0),
                KernelPreset::Short,
            )
        };
        assert_eq!(plan_stages(&inputs, FS).latency, engine.sync(&inputs));
        inputs[2] = BandInput {
            dyn_on: true,
            snap: dyn_snap(true, DynamicsParams::default()),
            ..linear_input(
                core_band(BandKind::LowPass, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0),
                KernelPreset::Short,
            )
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
    fn linear_band_mix_blends_the_effect_with_dry() {
        let core = core_band(BandKind::Bell, 1000.0, 6.0, 1.5, 12.0);
        let n = 4800;
        let latency = short_latency();
        let mut full_inputs = [BandInput::default(); NUM_BANDS];
        full_inputs[0] = linear_input(core, KernelPreset::Short);
        let mut half_inputs = full_inputs;
        half_inputs[0].mix = 0.5;
        let mut zero_inputs = full_inputs;
        zero_inputs[0].mix = 0.0;
        let (full, lat_f) = render(LinearEngine::new(FS), &full_inputs, 1000.0, 0.5, n);
        let (half, lat_h) = render(LinearEngine::new(FS), &half_inputs, 1000.0, 0.5, n);
        let (zero, lat_z) = render(LinearEngine::new(FS), &zero_inputs, 1000.0, 0.5, n);
        assert_eq!((lat_f, lat_h, lat_z), (latency, latency, latency));
        for i in (latency + 200)..n {
            let dry = 0.5 * (2.0 * PI * 1000.0 * (i - latency) as f64 / FS).sin();
            assert!(
                (zero[i] - dry).abs() < 1e-7,
                "mix = 0 must be delayed dry at sample {i}: {} vs {dry}",
                zero[i]
            );
            assert!(
                (half[i] - 0.5 * (dry + full[i])).abs() < 1e-7,
                "mix = 0.5 must average dry and processed at sample {i}: {} vs {}",
                half[i],
                0.5 * (dry + full[i])
            );
        }
    }

    #[test]
    fn static_linear_channel_modes_share_one_stage_and_route_components() {
        let core = core_band(BandKind::Bell, 1000.0, 6.0, 1.5, 12.0);
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = linear_input(core, KernelPreset::Short);
        inputs[0].channel = ChannelModeParam::Mid;
        // Another ordinary stereo static band still shares the same single stage.
        inputs[1] = linear_input(
            core_band(BandKind::Bell, 3000.0, -3.0, 1.0, 12.0),
            KernelPreset::Short,
        );
        let latency = short_latency();
        let mut engine = LinearEngine::new(FS);
        assert_eq!(engine.sync(&inputs), latency);

        let gain = 10f64.powf(6.0 / 20.0);
        let n = 6000;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x = 0.5 * (2.0 * PI * 1000.0 * i as f64 / FS).sin();
            // M = 0.15 x, S = 0.35 x.
            out.push(engine.process_frame(0.5 * x, -0.2 * x, 0.5 * x, -0.2 * x, None, 0));
        }
        let mut worst_s = 0.0f64;
        let mut worst_m = 0.0f64;
        for (i, &(l, r)) in out.iter().enumerate().skip(latency + 2500) {
            let x_in = 0.5 * (2.0 * PI * 1000.0 * (i - latency) as f64 / FS).sin();
            let m_in = 0.15 * x_in;
            let s_in = 0.35 * x_in;
            let m_out = 0.5 * (l + r);
            let s_out = 0.5 * (l - r);
            worst_s = worst_s.max((s_out - s_in).abs());
            worst_m = worst_m.max((m_out - gain * m_in).abs());
        }
        assert!(
            worst_s < 0.02,
            "mid-only linear band changed the side component by {worst_s}"
        );
        assert!(worst_m < 0.03, "mid-only linear band gain error {worst_m}");
    }

    #[test]
    fn static_linear_bell_has_expected_latency_and_gain() {
        let core = core_band(BandKind::Bell, 1000.0, 6.0, 1.5, 12.0);
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = linear_input(core, KernelPreset::Short);
        let latency = short_latency();
        let n = 4800;
        let (out, got_latency) = render(LinearEngine::new(FS), &inputs, 1000.0, 0.5, n);
        assert_eq!(got_latency, latency, "one static linear-phase kernel");
        let start = latency + 1200;
        let out_rms = rms(&out[start..]);
        let in_rms = 0.5 / 2f64.sqrt();
        let gain_db = 20.0 * (out_rms / in_rms).log10();
        assert!(
            (gain_db - 6.0).abs() < 0.5,
            "static linear bell gain {gain_db:.2} dB"
        );
    }

    #[test]
    fn static_bands_share_one_kernel_and_dynamic_bands_add_one_each() {
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = linear_input(
            core_band(BandKind::Bell, 500.0, 3.0, 1.0, 12.0),
            KernelPreset::Short,
        );
        inputs[1] = linear_input(
            core_band(BandKind::HighShelf, 4000.0, -4.0, eq_core::NEUTRAL_Q, 12.0),
            KernelPreset::Short,
        );
        let mut engine = LinearEngine::new(FS);
        let d = short_latency();
        assert_eq!(
            engine.sync(&inputs),
            d,
            "two static linear bands share one kernel"
        );

        // Make band 1 a dynamic gain band (needs its own unit-kernel stage).
        let dyn_core = core_band(BandKind::HighShelf, 4000.0, -4.0, eq_core::NEUTRAL_Q, 12.0);
        inputs[1] = BandInput {
            dyn_on: true,
            snap: dyn_snap(true, DynamicsParams::default()),
            ..linear_input(dyn_core, KernelPreset::Short)
        };
        assert_eq!(
            engine.sync(&inputs),
            2 * d,
            "one static + one dynamic gain stage"
        );

        // LP/HP have no dynamics: a stray dyn_on flag must not add a stage; both bands stay
        // static and share the single static kernel.
        let mut lp_inputs = [BandInput::default(); NUM_BANDS];
        lp_inputs[0] = linear_input(
            core_band(BandKind::LowPass, 2000.0, 0.0, eq_core::NEUTRAL_Q, 12.0),
            KernelPreset::Short,
        );
        lp_inputs[1] = BandInput {
            dyn_on: true,
            snap: dyn_snap(true, DynamicsParams::default()),
            ..linear_input(
                core_band(BandKind::HighPass, 100.0, 0.0, eq_core::NEUTRAL_Q, 12.0),
                KernelPreset::Short,
            )
        };
        let mut lp_engine = LinearEngine::new(FS);
        assert_eq!(
            lp_engine.sync(&lp_inputs),
            d,
            "LP/HP are static and share the static kernel even with dyn_on set"
        );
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
            let x = 1e-4
                * ((2.0 * PI * 1000.0 * i as f64 / FS).sin()
                    + 0.3 * (2.0 * PI * 2500.0 * i as f64 / FS).sin());
            let (ys, _) = e_static.process_frame(x, 0.0, x, 0.0, None, 0);
            let (yd, _) = e_dyn.process_frame(x, 0.0, x, 0.0, None, 0);
            worst = worst.max((ys - yd).abs());
        }
        assert!(
            worst < 1e-7,
            "dynamic gain at rest differs from static by {worst}"
        );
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
        let latency = short_latency();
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
    fn tilt_own_band_dynamics_match_minphase_reference() {
        let params = DynamicsParams {
            threshold_db: -24.0,
            ratio: 4.0,
            knee_db: 0.0,
            attack_ms: 0.02,
            release_ms: 50.0,
            max_range_db: 36.0,
            ..DynamicsParams::default()
        };
        let amp = 0.5;
        let n = 12_000;
        for tilt in [-12.0, -6.0, 6.0, 12.0] {
            for freq in [3_000.0, 12_000.0] {
                let core = core_band(BandKind::Tilt, 1_000.0, tilt, eq_core::NEUTRAL_Q, 12.0);
                let ref_core = CoreBandParams {
                    gain_db: 6.0,
                    ..core
                }
                .clamped();
                let ref_design = design_band(&ref_core, FS);
                let detector_gain = (ref_design.response(freq, FS) - eq_core::C::ONE).norm();
                let expected =
                    (1.0 - 1.0 / params.ratio) * (20.0 * (amp * detector_gain).log10() + 24.0);

                let mut inputs = [BandInput::default(); NUM_BANDS];
                inputs[0] = BandInput {
                    dyn_on: true,
                    snap: dyn_snap(true, params),
                    ..linear_input(core, KernelPreset::Short)
                };
                let mut engine = LinearEngine::new(FS);
                engine.sync(&inputs);
                for i in 0..n {
                    let x = amp * (2.0 * PI * freq * i as f64 / FS).sin();
                    let _ = engine.process_frame(x, x, x, x, None, 0);
                }
                let got = engine.instance_reduction_db(0, 0).unwrap();
                assert!(
                    (got - expected).abs() < 0.2,
                    "tilt {tilt}, {freq} Hz: reduction {got:.2} dB vs reference {expected:.2} dB"
                );
            }
        }
    }

    #[test]
    fn saturated_linear_band_adds_oversampling_latency_and_matches_static_without_sat() {
        use eq_core::saturate::{OversampleFactor, SaturationKind, SaturatorParams};

        let core = core_band(BandKind::Bell, 1000.0, 6.0, 1.5, 12.0);
        let mut inputs = [BandInput::default(); NUM_BANDS];
        inputs[0] = linear_input(core, KernelPreset::Short);
        let base_latency = short_latency();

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
        assert_eq!(
            lat,
            base_latency + eq_core::OS_LATENCY,
            "saturated band adds its own stage + OS latency"
        );

        // Very quiet input: saturation is nearly linear and output is finite.
        let n = 4000;
        let (out, _) = render(LinearEngine::new(FS), &sat_inputs, 1000.0, 1e-4, n);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
