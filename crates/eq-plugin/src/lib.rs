//! MostDynamicestEQ plugin wrapper: a 24-band serial parametric EQ with per-band dynamics and
//! saturation.
//!
//! Each band is minimum phase (IIR ladder from `eq_core::design_band`) or linear phase
//! (zero-phase FIR in `LinearEngine`). The minimum-phase chain runs first; linear-phase bands
//! run after it, and the total latency (saturation oversampling plus linear-phase stages) is
//! reported to the host from the shared stage plan. Per-band dynamics (own-band + fullband
//! sidechain, detectors/weightings/ballistics from `eq_core::dynamics`) and pre/post saturation
//! sit on a dry + effect branch. The editor lives in `ui/`, the lock-free analyzer/listening
//! state in `analyzer`, and parameter mapping + persisted mode fields in `params`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use eq_core::dynamics::{LEVEL_FLOOR_DB, effective_tilt_db_oct, effective_value_db};
use eq_core::linear::{DelayLine, HOP, StereoConvolver, design_magnitude_fir};
use eq_core::{
    BandKind, BandParams as CoreBandParams, BandProcessor, GainBandFilter, KernelPreset, PhaseMode,
    audition_design, design_band, dry_effect_sum,
};
use nice_plug::prelude::*;
use nice_plug_egui::{
    EguiEditor, EguiEditorState, EguiNiceSettings, RepaintNotifier, create_egui_editor,
};

mod analyzer;
mod dynamics_slot;
mod linear_phase;
mod params;
mod sidechain;
mod ui;

use analyzer::{
    AnalyzerShared, AuditionState, DelayRing, ListenMode, ModeDelay, StereoCaptureRing,
};
use dynamics_slot::DynamicsSlot;
use sidechain::SidechainSourceBank;

pub use params::{
    AnalyzerResolutionParam, AnalyzerTiltParam, BandDynSnap, BandKindParam, BandParamSet,
    ChannelModeParam, DetectorParam, DynSnap, DynStructure, DynamicsModeParam, EqParams,
    KernelPresetParam, MAX_DYN_INSTANCES, NUM_BANDS, NUM_SC_SOURCES, OversampleParam,
    PhaseModeParam, SC_BAND_BASE, SC_SRC_EXT, SC_SRC_FULL, SC_SRC_OWN, SaturationKindParam,
    ScEntry, ScSection, ScSourcePreset, ShapeParam, WeightingParam, sc_band_source,
};

use linear_phase::{BandInput, LinearEngine, SatBandSnap, SatSlots, snapshot_latency};

/// One playing band: filter processor, dynamics unit and the cached state used to detect changes.
struct BandSlot {
    processor: BandProcessor,
    /// Filter parameters the processor was last designed for (`None` while the band is off).
    key: Option<CoreBandParams>,
    /// Fixed-reference band filter for the feedforward own-band detector tap. It uses a fixed
    /// +6 dB reference shape instead of the static gain so the detector keeps a gain-independent,
    /// non-zero band signal even when the band's base gain is exactly 0 dB.
    detector: BandProcessor,
    detector_core: Option<CoreBandParams>,
    /// One dynamics unit per channel plus its rebuild keys (shared lifecycle with the
    /// linear-phase engine).
    dynamics: DynamicsSlot,
    /// Gain-variable filters used while dynamics are active (bell / shelves / tilt), one per
    /// channel so stereo channels never share filter state.
    gain_filter: Option<[GainBandFilter; 2]>,
    gain_key: Option<CoreBandParams>,
    /// Per-channel pre/post saturator state and the band's dry-path latency alignment.
    sat: SatSlots,
    dry_delay: Option<[DelayLine; 2]>,
    dry_delay_len: usize,
    sat_enabled: bool,
    /// Channel routing mode (working domain and processed components).
    channel: ChannelModeParam,
}

impl BandSlot {
    fn new() -> Self {
        // Placeholder design until the band is first enabled and synced to real parameters.
        let placeholder = CoreBandParams::new(BandKind::Bell, 1000.0);
        Self {
            processor: BandProcessor::new(design_band(&placeholder, 48_000.0)),
            key: None,
            detector: BandProcessor::new(design_band(&placeholder, 48_000.0)),
            detector_core: None,
            dynamics: DynamicsSlot::new(),
            gain_filter: None,
            gain_key: None,
            sat: SatSlots::new(),
            dry_delay: None,
            dry_delay_len: 0,
            sat_enabled: false,
            channel: ChannelModeParam::Stereo,
        }
    }

    /// Switch the channel mode, resetting runtime state when the working domain or target set
    /// changes so filter/dynamics/saturation states never carry across domains.
    fn set_channel_mode(&mut self, mode: ChannelModeParam) {
        if self.channel == mode {
            return;
        }
        self.channel = mode;
        self.processor.reset();
        self.detector.reset();
        self.dynamics.reset();
        if let Some(filters) = &mut self.gain_filter {
            for f in filters {
                f.reset();
            }
        }
        self.sat.reset_state();
        if let Some(delay) = &mut self.dry_delay {
            for d in delay {
                d.reset();
            }
        }
    }

    /// Delay a bypassed working channel by the band's latency contribution.
    #[inline]
    fn delay_only(&mut self, ch: usize, x: f64) -> f64 {
        match &mut self.dry_delay {
            Some(delay) => delay[ch & 1].process(x),
            None => x,
        }
    }

    /// Clear the dynamics path: detector tap, gain-variable filters and dynamics units.
    fn clear_dynamics(&mut self) {
        self.detector.reset();
        self.detector_core = None;
        self.dynamics.clear();
        self.gain_filter = None;
        self.gain_key = None;
    }

    /// Reset saturator state and drop the dry-path delay alignment.
    fn clear_saturation(&mut self) {
        self.sat.clear();
        self.dry_delay = None;
        self.dry_delay_len = 0;
        self.sat_enabled = false;
    }

    /// Forget the filter design and clear all dynamics/saturation state (engine `activate` and
    /// `reset`). The filter state is cleared implicitly: `key = None` makes the next `sync` call
    /// `set_design`, which starts from a fresh state.
    fn reset_all(&mut self) {
        self.key = None;
        self.clear_dynamics();
        self.clear_saturation();
    }

    /// Sync the saturation slots and dry-path latency alignment. Returns the band's own latency
    /// (pre + post oversampling latency, zero when no oversampled saturator is active).
    ///
    /// A saturator whose kind changes while it was active has its state reset (same rule as the
    /// linear-phase engine in `LinearEngine::sync`); disabling the band resets both slots.
    #[inline]
    fn sync_sat(&mut self, enabled: bool, sat: &SatBandSnap) -> usize {
        if !enabled {
            if self.sat_enabled {
                self.sat.clear();
                self.dry_delay = None;
                self.dry_delay_len = 0;
                self.sat_enabled = false;
            }
            self.sat.clear();
            return 0;
        }
        self.sat.sync_kind_changes(sat);
        self.sat_enabled = true;
        let lat = sat.pre.latency_samples() + sat.post.latency_samples();
        if lat != self.dry_delay_len {
            self.dry_delay = if lat > 0 {
                Some([DelayLine::new(lat), DelayLine::new(lat)])
            } else {
                None
            };
            self.dry_delay_len = lat;
        }
        lat
    }

    /// Bring the filter in line with the current parameters. Returns whether the band is active.
    ///
    /// Topology-preserving changes (frequency, gain, Q, most slope stays the same, kernel swap)
    /// keep the filter state, so dragging controls is click-free. Type/order changes, or a band
    /// being re-enabled, start from a clean state.
    ///
    /// NOTE: redesigns allocate in `design_band` and happen on the audio thread when a parameter
    /// changes. Fine for now; before release the redesign should move to preallocated coefficient
    /// buffers or a worker with a lock-free hand-off.
    #[inline]
    fn sync(&mut self, enabled: bool, params: &CoreBandParams, sample_rate: f64) -> bool {
        if !enabled {
            // Forget the design so that re-enabling starts with clean state.
            self.key = None;
            return false;
        }
        if self.key.as_ref() == Some(params) {
            return true;
        }
        let design = design_band(params, sample_rate);
        if self.key.is_some() {
            self.processor.set_design_preserving_state(design);
        } else {
            self.processor.set_design(design);
        }
        self.key = Some(*params);
        true
    }

    /// Process one sample of a static minimum-phase band using the dry + effect branch
    /// (pre-saturation before the filter, post-saturation on the effect signal).
    #[inline]
    fn process_static_sample(&mut self, ch: usize, x: f64, sat: &SatBandSnap, mix: f64) -> f64 {
        let dry = x;
        self.sat.meter_input(true, x);
        let u = self.sat.pre[ch].process(x, &sat.pre);
        let filtered = self.processor.process(ch, u);
        self.finish_sample(ch, dry, filtered - u, sat, mix)
    }

    /// Process one stereo frame of a static minimum-phase band in the band's channel mode.
    #[inline]
    fn process_static_frame(&mut self, l: f64, r: f64, sat: &SatBandSnap, mix: f64) -> (f64, f64) {
        let (a, b) = self.channel.to_working(l, r);
        let active = self.channel.active_channels();
        let out_a = if active[0] {
            self.process_static_sample(0, a, sat, mix)
        } else {
            self.delay_only(0, a)
        };
        let out_b = if active[1] {
            self.process_static_sample(1, b, sat, mix)
        } else {
            self.delay_only(1, b)
        };
        self.channel.from_working(out_a, out_b)
    }

    /// Mix a band's dry signal (delayed to match the oversampling latency) with its effect
    /// signal and post-saturation.
    #[inline]
    fn finish_sample(
        &mut self,
        ch: usize,
        dry: f64,
        effect: f64,
        sat: &SatBandSnap,
        mix: f64,
    ) -> f64 {
        let x_del = match &mut self.dry_delay {
            Some(d) => d[ch].process(dry),
            None => dry,
        };
        self.sat.meter_input(false, effect);
        dry_effect_sum(x_del, effect, mix, &mut self.sat.post[ch], &sat.post)
    }

    /// Process one stereo frame of a dynamic minimum-phase gain band in the band's channel mode.
    /// `sources` are already transformed into the working domain per working channel.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn process_dynamic_frame(
        &mut self,
        l: f64,
        r: f64,
        sources: &mut [[f64; NUM_SC_SOURCES]; 2],
        sat: &SatBandSnap,
        kind: BandKind,
        static_value: f64,
        mix: f64,
    ) -> (f64, f64) {
        let (a, b) = self.channel.to_working(l, r);
        let active = self.channel.active_channels();
        let w = [a, b];
        let mut u = [0.0; 2];
        let mut own = [0.0; 2];
        for ch in 0..2 {
            if !active[ch] {
                continue;
            }
            self.sat.meter_input(true, w[ch]);
            u[ch] = self.sat.pre[ch].process(w[ch], &sat.pre);
            // Feedforward own-band detector tap: fixed-reference band effect signal before the
            // dynamics gain, gain-independent and non-zero even at 0 dB base gain.
            own[ch] = self.detector.process(ch, u[ch]) - u[ch];
        }
        let r_db = self.dynamics.process(sources, own, active);
        let value = if kind == BandKind::Tilt {
            effective_tilt_db_oct(static_value, r_db)
        } else {
            effective_value_db(static_value, r_db, eq_core::params::GAIN_MAX_DB)
        };
        let mut out = [0.0; 2];
        for ch in 0..2 {
            if active[ch] {
                let filtered = match &mut self.gain_filter {
                    Some(filters) => filters[ch].process(u[ch], value),
                    None => u[ch],
                };
                out[ch] = self.finish_sample(ch, w[ch], filtered - u[ch], sat, mix);
            } else {
                out[ch] = self.delay_only(ch, w[ch]);
            }
        }
        self.channel.from_working(out[0], out[1])
    }

    /// Bring the dynamics instances in line with the current controls. Returns whether the band's
    /// dynamic gain path is active.
    ///
    /// Dynamics are available on gain-type bands (bell, shelves, tilt). The sidechain has two
    /// level-path sources: the band's own effect signal (previous sample) and the fullband input.
    /// Structural changes (mode, weighting, detector, weights) rebuild the affected instance;
    /// continuous controls are updated in place so dragging them is smooth.
    #[inline]
    fn sync_dynamics(
        &mut self,
        active: bool,
        snap: &BandDynSnap,
        core: &CoreBandParams,
        sample_rate: f64,
    ) -> bool {
        let eligible = active && core.kind.supports_dynamics() && snap.any_on();
        if !eligible {
            if self.detector_core.is_some()
                || self.gain_filter.is_some()
                || !self.dynamics.is_inactive()
            {
                self.clear_dynamics();
            }
            return false;
        }
        // Own-band detector reference: a fixed +6 dB version of the band. For a bell/shelf its
        // effect magnitude at the centre/extremes is ≈ the band input level, independent of the
        // band's static gain, and it remains non-zero at exactly 0 dB base gain.
        let ref_core = CoreBandParams {
            gain_db: 6.0,
            ..*core
        }
        .clamped();
        if self.detector_core.as_ref() != Some(&ref_core) {
            let design = design_band(&ref_core, sample_rate);
            if self.detector_core.is_some() {
                self.detector.set_design_preserving_state(design);
            } else {
                self.detector.set_design(design);
            }
            self.detector_core = Some(ref_core);
        }
        if self.gain_key.as_ref() != Some(core) {
            if let Some(filters) = &mut self.gain_filter {
                filters[0].set_design_preserving_state(core, sample_rate);
                filters[1].set_design_preserving_state(core, sample_rate);
            } else {
                self.gain_filter = Some([
                    GainBandFilter::new(core, sample_rate),
                    GainBandFilter::new(core, sample_rate),
                ]);
            }
            self.gain_key = Some(*core);
        }
        self.dynamics.sync(snap, sample_rate);
        true
    }
}

/// What the sample loop should do with a band in the current block.
#[derive(Clone, Copy)]
enum BandRun {
    Off,
    /// Static filter: `y = processor(x)`.
    Static,
    /// Gain dynamics: the gain-like control value becomes `static − R` and is applied by the
    /// slot's `GainBandFilter` every sample.
    Dynamic {
        kind: BandKind,
        static_value: f64,
    },
}

pub struct EqPlugin {
    params: Arc<EqParams>,
    sample_rate: f64,
    /// Sample rate shared with the editor (f32 bits) for an accurate curve preview.
    sample_rate_bits: Arc<AtomicU32>,
    /// Current total reported latency in samples, shared with the editor.
    latency_bits: Arc<AtomicU32>,
    /// Per-band live dynamics reduction `R` in dB (f32 bits), shared with the editor.
    live_reduction_bits: Arc<Vec<AtomicU32>>,
    /// Per-band live effective detector level in dB (f32 bits), shared with the editor.
    live_detector_bits: Arc<Vec<AtomicU32>>,
    /// Per-band pre/post saturator input levels in dBFS (f32 bits), shared with the editor.
    live_sat_level_bits: Arc<Vec<AtomicU32>>,
    last_reported_latency: u32,
    bands: Vec<BandSlot>,
    linear: LinearEngine,
    /// Canonical pre-dynamics sidechain sources and their per-channel history rings.
    sources: Box<SidechainSourceBank>,
    /// Lock-free analyzer input/output capture shared with the editor.
    analyzer: Arc<AnalyzerShared>,
    /// Transient solo/delta listening state shared UI → audio.
    audition: Arc<AuditionState>,
    /// Latency-aligned dry input delay used while delta listening is active.
    delta_delay: ModeDelay,
    /// True after a block with no enabled bands has synced all engines to idle. Lets completely
    /// empty plugin instances bypass the per-block snapshot/linear sync work.
    idle_ready: bool,
    /// Audition (headphones) min-phase filter for the focused band and its key.
    audition_iir: Option<(CoreBandParams, BandProcessor)>,
    /// Audition zero-phase FIR filter for a linear-phase band and its key.
    audition_fir: Option<(CoreBandParams, KernelPreset, StereoConvolver)>,
    /// Extra delay that pads the audition output up to the reported (full-chain) latency.
    audition_delay: ModeDelay,
    /// Extra delay that pads a soloed output up to the reported (full-chain) latency.
    solo_delay: ModeDelay,
    egui_state: Arc<EguiEditorState>,
}

impl Default for EqPlugin {
    fn default() -> Self {
        let params = Arc::new(EqParams::default());
        Self {
            params,
            sample_rate: 48_000.0,
            sample_rate_bits: Arc::new(AtomicU32::new(48_000.0f32.to_bits())),
            latency_bits: Arc::new(AtomicU32::new(0)),
            live_reduction_bits: Arc::new(
                (0..NUM_BANDS * MAX_DYN_INSTANCES)
                    .map(|_| AtomicU32::new(0))
                    .collect(),
            ),
            live_detector_bits: Arc::new(
                (0..NUM_BANDS * MAX_DYN_INSTANCES)
                    .map(|_| AtomicU32::new((LEVEL_FLOOR_DB as f32).to_bits()))
                    .collect(),
            ),
            live_sat_level_bits: Arc::new(
                (0..NUM_BANDS * 2)
                    .map(|_| AtomicU32::new((LEVEL_FLOOR_DB as f32).to_bits()))
                    .collect(),
            ),
            last_reported_latency: 0,
            bands: (0..NUM_BANDS).map(|_| BandSlot::new()).collect(),
            linear: LinearEngine::new(48_000.0),
            sources: Box::new(SidechainSourceBank::new()),
            analyzer: Arc::new(AnalyzerShared::new()),
            audition: Arc::new(AuditionState::new()),
            delta_delay: ModeDelay::new(),
            idle_ready: false,
            audition_iir: None,
            audition_fir: None,
            audition_delay: ModeDelay::new(),
            solo_delay: ModeDelay::new(),
            egui_state: EguiEditorState::from_size(
                nice_plug::editor::dpi::Size::Logical(nice_plug::editor::dpi::LogicalSize::new(
                    ui::INITIAL_WINDOW_SIZE.0 as f64,
                    ui::INITIAL_WINDOW_SIZE.1 as f64,
                )),
                1.0,
            ),
        }
    }
}

impl EqPlugin {
    fn publish_live_meters(&self, run: &[BandRun; NUM_BANDS]) {
        for (i, band_run) in run.iter().enumerate() {
            for instance in 0..MAX_DYN_INSTANCES {
                let (reduction, detector) = match band_run {
                    BandRun::Dynamic { .. } => (
                        self.bands[i].dynamics.instance_reduction_db(instance),
                        self.bands[i].dynamics.instance_detector_db(instance),
                    ),
                    _ => (
                        self.linear.instance_reduction_db(i, instance),
                        self.linear.instance_detector_db(i, instance),
                    ),
                };
                let index = i * MAX_DYN_INSTANCES + instance;
                self.live_reduction_bits[index].store(
                    (reduction.unwrap_or(0.0) as f32).to_bits(),
                    Ordering::Relaxed,
                );
                self.live_detector_bits[index].store(
                    (detector.unwrap_or(LEVEL_FLOOR_DB) as f32).to_bits(),
                    Ordering::Relaxed,
                );
            }
            let (pre, post) = match band_run {
                BandRun::Off => (
                    self.linear.sat_meter_db(i, true),
                    self.linear.sat_meter_db(i, false),
                ),
                _ => (
                    self.bands[i].sat.meter_db(true),
                    self.bands[i].sat.meter_db(false),
                ),
            };
            for (slot, level) in [pre, post].into_iter().enumerate() {
                self.live_sat_level_bits[i * 2 + slot].store(
                    (level.unwrap_or(LEVEL_FLOOR_DB) as f32).to_bits(),
                    Ordering::Relaxed,
                );
            }
        }
    }

    fn clear_live_meters(&self) {
        for a in self.live_reduction_bits.iter() {
            a.store(0, Ordering::Relaxed);
        }
        for a in self.live_detector_bits.iter() {
            a.store((LEVEL_FLOOR_DB as f32).to_bits(), Ordering::Relaxed);
        }
        for a in self.live_sat_level_bits.iter() {
            a.store((LEVEL_FLOOR_DB as f32).to_bits(), Ordering::Relaxed);
        }
    }

    /// Reset everything that belongs to the playing bands rather than to the sample rate or the
    /// host transport (shared by `activate` and `reset`).
    fn reset_bands(&mut self) {
        for band in &mut self.bands {
            band.reset_all();
        }
        self.sources.reset();
        self.idle_ready = false;
        self.audition_iir = None;
        self.audition_fir = None;
    }

    /// Publish `reference` as the plugin's reported latency when it changed since the last block.
    /// Returns the latency in samples clamped to `u32`.
    fn report_latency(&mut self, context: &mut impl ProcessContext<Self>, reference: usize) -> u32 {
        let latency = reference.min(u32::MAX as usize) as u32;
        if latency != self.last_reported_latency {
            context.set_latency_samples(latency);
            self.last_reported_latency = latency;
        }
        self.latency_bits.store(latency, Ordering::Relaxed);
        latency
    }

    /// Resolve the listening mode into the soloed band (if any) and whether delta is active.
    fn solo_and_delta(&self, listen: ListenMode) -> (Option<usize>, bool) {
        match listen {
            ListenMode::Solo(band) | ListenMode::SoloDelta(band) => {
                let idx = band as usize;
                let valid = idx < NUM_BANDS && self.params.bands[idx].is_enabled();
                (
                    valid.then_some(idx),
                    matches!(listen, ListenMode::SoloDelta(_)),
                )
            }
            ListenMode::Delta => (None, true),
            _ => (None, false),
        }
    }

    /// Sync the minimum-phase band slots and compute the per-band processing plan for a block.
    /// Bands bypassed by Solo are masked out of `inputs`.
    fn sync_bands(
        &mut self,
        inputs: &mut [BandInput; NUM_BANDS],
        fs: f64,
        solo_band: Option<usize>,
    ) -> ([BandRun; NUM_BANDS], [usize; NUM_BANDS], usize) {
        let mut run = [BandRun::Off; NUM_BANDS];
        let mut prefix_latency = [0usize; NUM_BANDS];
        let mut min_phase_latency = 0usize;
        for i in 0..NUM_BANDS {
            let input = &mut inputs[i];
            let enabled = input.enabled && solo_band.is_none_or(|s| s == i);
            input.enabled = enabled;
            let core = input.core;
            prefix_latency[i] = min_phase_latency;
            let slot = &mut self.bands[i];
            slot.set_channel_mode(input.channel);
            if enabled && input.phase == PhaseMode::Linear {
                // Linear-phase bands are handled by the FIR engine below, never by the IIR slot.
                slot.sync(false, &core, fs);
                slot.sync_dynamics(false, &input.snap, &core, fs);
                slot.sync_sat(false, &input.sat);
                run[i] = BandRun::Off;
                continue;
            }
            let active = slot.sync(enabled, &core, fs);
            let dynamic = slot.sync_dynamics(active, &input.snap, &core, fs);
            let band_latency = slot.sync_sat(active, &input.sat);
            if active {
                min_phase_latency += band_latency;
            }
            run[i] = if !active {
                BandRun::Off
            } else if dynamic {
                BandRun::Dynamic {
                    kind: core.kind,
                    static_value: core.gain_db,
                }
            } else {
                BandRun::Static
            };
        }
        (run, prefix_latency, min_phase_latency)
    }

    /// Audition (headphones): output only the focused band's isolated contribution. Dynamics and
    /// saturation are disabled; the filter follows the band's phase mode (min-phase IIR or a
    /// separate zero-phase FIR design). Returns `Some` when audition handled the block.
    fn process_audition(
        &mut self,
        listen: ListenMode,
        channels: &mut [&mut [f32]],
        num_channels: usize,
        samples: usize,
        analyzer_on: bool,
        context: &mut impl ProcessContext<Self>,
    ) -> Option<ProcessStatus> {
        let audition = match listen {
            ListenMode::Audition(band) if (band as usize) < NUM_BANDS => {
                let b = &self.params.bands[band as usize];
                let core = b.to_core();
                (b.is_enabled() && core.kind != BandKind::Tilt)
                    .then(|| (core, b.phase().to_core(), b.kernel().to_core(), b.channel()))
            }
            _ => None,
        };
        let Some((core, phase, kernel, channel)) = audition else {
            self.audition_delay.deactivate();
            return None;
        };
        if self.params.bypass.value() {
            return Some(self.finish_passthrough(analyzer_on, channels, num_channels, samples));
        }
        let fs = self.sample_rate;
        let filter_latency = match phase {
            PhaseMode::Minimum => {
                let design = audition_design(&core, fs).expect("non-tilt audition band");
                match self.audition_iir.as_mut() {
                    Some((key, proc_)) => {
                        if *key != core {
                            proc_.set_design_preserving_state(design);
                            *key = core;
                        }
                    }
                    None => self.audition_iir = Some((core, BandProcessor::new(design))),
                }
                0usize
            }
            PhaseMode::Linear => {
                let half = kernel.half_length_for(fs);
                let rebuild_kernel = |core: &CoreBandParams| {
                    let design = audition_design(core, fs).expect("non-tilt audition band");
                    design_magnitude_fir(half, fs, |fq| {
                        10f64.powf(design.response_db(fq, fs) / 20.0)
                    })
                };
                match self.audition_fir.as_mut() {
                    Some((key, kp, conv)) if *kp == kernel && conv.half() == half => {
                        if *key != core {
                            let k = rebuild_kernel(&core);
                            conv.set_kernel(&k);
                            *key = core;
                        }
                    }
                    _ => {
                        let k = rebuild_kernel(&core);
                        self.audition_fir = Some((core, kernel, StereoConvolver::new(&k, HOP)));
                    }
                }
                self.audition_fir
                    .as_ref()
                    .map_or(0, |(_, _, conv)| conv.latency_samples())
            }
        };
        // Keep the reported latency at the full-chain value and pad the audition output up to
        // it, so toggling audition never changes host latency (which would restart the plugin).
        let reference = self.reference_latency(fs);
        let extra_delay = reference.saturating_sub(filter_latency);
        self.report_latency(context, reference);
        let delay = self.audition_delay.activate(extra_delay);
        match phase {
            PhaseMode::Minimum => {
                if let Some((_, proc_)) = self.audition_iir.as_mut() {
                    render_filter_mode(
                        channels,
                        num_channels,
                        samples,
                        channel,
                        |ch, x| proc_.process(ch, x),
                        delay,
                    );
                }
            }
            PhaseMode::Linear => {
                if let Some((_, _, conv)) = self.audition_fir.as_mut() {
                    render_filter_mode(
                        channels,
                        num_channels,
                        samples,
                        channel,
                        |ch, x| conv.process(ch, x),
                        delay,
                    );
                }
            }
        }
        Some(self.finish_passthrough(analyzer_on, channels, num_channels, samples))
    }

    /// Early exit for blocks that pass the audio through untouched (bypass, no active bands):
    /// clear the live dynamics readouts and feed the unchanged output to the analyzer.
    fn finish_passthrough(
        &self,
        analyzer_on: bool,
        channels: &[&mut [f32]],
        num_channels: usize,
        samples: usize,
    ) -> ProcessStatus {
        self.clear_live_meters();
        if analyzer_on {
            capture_stereo(channels, num_channels, samples, &self.analyzer.output);
        }
        ProcessStatus::Normal
    }

    /// Read every band's parameters once for this block (filter, phase engine, dynamics,
    /// saturation). The same snapshot feeds the minimum-phase chain, the linear-phase engine
    /// and the reference latency, so all three see identical inputs.
    fn snapshot(&self) -> [BandInput; NUM_BANDS] {
        let off = BandInput::default();
        std::array::from_fn(|i| {
            let b = &self.params.bands[i];
            if !b.is_enabled() {
                return off;
            }
            let core = b.to_core();
            // LP/HP bands are static: ignore stale dynamics state so no dynamics units or
            // stages are built for them.
            let supports_dynamics = core.kind.supports_dynamics();
            // Only read the persisted dynamics/sidechain matrices when the band can run
            // dynamics; a static band needs none of the heavy per-contributor atomic loads.
            let snap = if supports_dynamics {
                b.dynamics_snapshot()
            } else {
                BandDynSnap::default()
            };
            let dyn_on = supports_dynamics && snap.any_on();
            BandInput {
                enabled: true,
                phase: b.phase().to_core(),
                kernel: b.kernel().to_core(),
                core,
                channel: b.channel(),
                dyn_on,
                snap,
                sat: SatBandSnap {
                    pre: b.pre_sat(),
                    post: b.post_sat(),
                },
                mix: (b.mix.value() / 100.0) as f64,
            }
        })
    }

    /// Reported latency of the full enabled chain, ignoring the transient solo/audition/delta
    /// modes. Matches what `activate` reports, so toggling listening modes never changes the
    /// latency reported to the host (which would make hosts restart the plugin and stutter).
    fn reference_latency(&self, fs: f64) -> usize {
        snapshot_latency(&self.snapshot(), fs)
    }
}

impl Plugin for EqPlugin {
    const NAME: &'static str = "MostDynamicestEQ";
    const VENDOR: &'static str = "Jan Krüger";
    const URL: &'static str = "https://github.com/jast/MostDynamicestEQ";
    const EMAIL: &'static str = "jk@jk.gs";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: Some(new_nonzero_u32(2)),
        main_output_channels: Some(new_nonzero_u32(2)),
        aux_input_ports: &[new_nonzero_u32(2)],
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::None;
    const MIDI_OUTPUT: MidiConfig = MidiConfig::None;
    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type SysExMessage = ();
    type BackgroundTask = ();
    type Editor = EguiEditor<ui::EqUi>;

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Self::Editor> {
        create_egui_editor(
            self.egui_state.clone(),
            RepaintNotifier::new(),
            EguiNiceSettings {
                title: "MostDynamicestEQ".to_owned(),
                resize_hint: ResizeHint::resizable().with_min_logical_size(
                    nice_plug::editor::dpi::LogicalSize::new(
                        ui::MIN_WINDOW_SIZE.0,
                        ui::MIN_WINDOW_SIZE.1,
                    ),
                ),
                ..Default::default()
            },
            ui::EqUi::new(
                self.params.clone(),
                self.sample_rate_bits.clone(),
                self.latency_bits.clone(),
                self.live_reduction_bits.clone(),
                self.live_detector_bits.clone(),
                self.live_sat_level_bits.clone(),
                self.analyzer.clone(),
                self.audition.clone(),
            ),
        )
    }

    fn activate(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl ActivateContext<Self>,
    ) -> bool {
        self.sample_rate = buffer_config.sample_rate as f64;
        self.sample_rate_bits
            .store(buffer_config.sample_rate.to_bits(), Ordering::Relaxed);
        self.linear.set_sample_rate(self.sample_rate);
        for band in &mut self.bands {
            band.sat.set_sample_rate(self.sample_rate);
        }
        self.reset_bands();
        self.delta_delay.clear();
        self.audition_delay.clear();
        self.solo_delay.clear();
        self.analyzer.input.clear();
        self.analyzer.output.clear();
        self.analyzer.ext_input.clear();

        // Sync the linear-phase engine and report the correct latency immediately on activation
        // instead of starting at 0 and changing it from the first process call (VST3/CLAP would
        // otherwise have to restart the component just to pick up the latency of a loaded state).
        let inputs = self.snapshot();
        self.linear.sync(&inputs);
        let latency = snapshot_latency(&inputs, self.sample_rate) as u32;
        self.last_reported_latency = latency;
        self.latency_bits.store(latency, Ordering::Relaxed);
        context.set_latency_samples(latency);
        true
    }

    fn reset(&mut self) {
        self.reset_bands();
        self.linear.reset();
        self.delta_delay.reset();
        self.audition_delay.reset();
        self.solo_delay.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let samples = buffer.samples();
        let channels = buffer.as_slice();
        let num_channels = channels.len().min(2);
        if num_channels == 0 || samples == 0 {
            return ProcessStatus::Normal;
        }

        let analyzer_on = self.analyzer.enabled.load(Ordering::Relaxed);
        if analyzer_on {
            capture_stereo(channels, num_channels, samples, &self.analyzer.input);
            if let Some(bus) = aux.inputs.first_mut() {
                let ext = bus.as_slice();
                let ext_channels = ext.len().min(2);
                if ext_channels > 0 {
                    capture_stereo(ext, ext_channels, samples, &self.analyzer.ext_input);
                }
            }
        }

        // Transient listening mode (not a host parameter), read once per block.
        let listen = self.audition.get();
        if let Some(status) = self.process_audition(
            listen,
            channels,
            num_channels,
            samples,
            analyzer_on,
            context,
        ) {
            return status;
        }

        // Transient listening modes: solo bypasses every other band, delta subtracts the
        // latency-aligned plugin input from the output; SoloDelta is both (the soloed band's
        // added signal). A soloed band only takes effect while it is enabled.
        let (solo_band, delta_on) = self.solo_and_delta(listen);

        // Completely empty instance: once the engines have been synced to idle, skip the whole
        // per-block snapshot/sync path (the editor's parameter polling keeps bands enabled flags
        // live, so enabling a band on a later block drops back into the full path).
        let any_enabled = self.params.bands.iter().any(|b| b.is_enabled());
        if !any_enabled && !delta_on && self.idle_ready {
            return self.finish_passthrough(analyzer_on, channels, num_channels, samples);
        }
        if any_enabled || delta_on {
            self.idle_ready = false;
        }

        // One parameter snapshot for the whole block, split into the minimum-phase IIR chain and
        // the linear-phase FIR section (bands bypassed by Solo are masked out of `inputs`).
        let fs = self.sample_rate;
        let mut inputs = self.snapshot();
        // Report the full-chain latency even while Solo drops stages from the processing path,
        // and pad the soloed output by the difference (keeps host PDC stable; no restart loop).
        // Computed before masking Solo-bypassed bands.
        let reference = snapshot_latency(&inputs, fs);
        let (run, prefix_latency, min_phase_latency) = self.sync_bands(&mut inputs, fs, solo_band);

        let linear_latency = self.linear.sync(&inputs);
        let path_latency = min_phase_latency + linear_latency;
        let latency = self.report_latency(context, reference);
        let extra_delay = reference.saturating_sub(path_latency);
        if extra_delay > 0 {
            self.solo_delay.activate(extra_delay);
        } else {
            self.solo_delay.deactivate();
        }

        // Delta listening needs the dry lead input delayed by the current total latency.
        if delta_on {
            self.delta_delay.activate(latency as usize);
        } else {
            self.delta_delay.deactivate();
        }

        if self.params.bypass.value() {
            return self.finish_passthrough(analyzer_on, channels, num_channels, samples);
        }

        let any_min_phase = run.iter().any(|r| !matches!(r, BandRun::Off));
        let any_linear = self.linear.latency_samples() > 0;
        if !any_min_phase && !any_linear && !delta_on {
            if !any_enabled {
                self.idle_ready = true;
            }
            return self.finish_passthrough(analyzer_on, channels, num_channels, samples);
        }

        // Canonical sidechain source histories are only needed when a dynamics consumer is
        // actually active somewhere in the chain (min-phase or linear-phase).
        let any_dynamic = run.iter().any(|r| matches!(r, BandRun::Dynamic { .. }))
            || inputs
                .iter()
                .any(|inp| inp.enabled && inp.dyn_on && inp.phase == PhaseMode::Linear);
        if any_dynamic {
            self.sources.sync(&inputs, fs);
        }
        let aux_channels = if any_dynamic {
            aux.inputs.first_mut().map(|b| b.as_slice())
        } else {
            None
        };

        // Serial chain, sample by sample: minimum-phase bands (dry + effect branch) first, then
        // the linear-phase FIR section. Canonical pre-dynamics sidechain sources are pushed into
        // the source bank once per sample and read with each consumer's alignment delay.
        let has_right = num_channels >= 2;
        for si in 0..samples {
            let full_l = channels[0][si] as f64;
            // Mono hosts are presented as duplicated L/R; only channel 0 is written back.
            let full_r = if has_right {
                channels[1][si] as f64
            } else {
                full_l
            };
            let (ext_l, ext_r) = if any_dynamic {
                if let Some(ref chs) = aux_channels {
                    let sample = |ch: usize| {
                        chs.get(ch)
                            .or_else(|| chs.first())
                            .and_then(|d| d.get(si))
                            .copied()
                            .unwrap_or(0.0) as f64
                    };
                    (sample(0), sample(1))
                } else {
                    (0.0, 0.0)
                }
            } else {
                (0.0, 0.0)
            };
            if any_dynamic {
                self.sources.push_sample(0, full_l, ext_l);
                self.sources.push_sample(1, full_r, ext_r);
            }
            let (dry_delayed_l, dry_delayed_r) = if delta_on {
                (
                    self.delta_delay.process(0, full_l),
                    self.delta_delay.process(1, full_r),
                )
            } else {
                (0.0, 0.0)
            };
            let mut x_l = full_l;
            let mut x_r = full_r;
            for i in 0..NUM_BANDS {
                match run[i] {
                    BandRun::Off => {}
                    BandRun::Static => {
                        let (nl, nr) = self.bands[i].process_static_frame(
                            x_l,
                            x_r,
                            &inputs[i].sat,
                            inputs[i].mix,
                        );
                        x_l = nl;
                        x_r = nr;
                    }
                    BandRun::Dynamic { kind, static_value } => {
                        let mut src = [[0.0; NUM_SC_SOURCES]; 2];
                        self.sources.fill_mode_sources(
                            inputs[i].channel,
                            prefix_latency[i],
                            &mut src,
                        );
                        let (nl, nr) = self.bands[i].process_dynamic_frame(
                            x_l,
                            x_r,
                            &mut src,
                            &inputs[i].sat,
                            kind,
                            static_value,
                            inputs[i].mix,
                        );
                        x_l = nl;
                        x_r = nr;
                    }
                }
            }
            if any_linear {
                let lin_full_l = if min_phase_latency > 0 {
                    self.sources.full_sample(0, min_phase_latency)
                } else {
                    full_l
                };
                let lin_full_r = if min_phase_latency > 0 {
                    self.sources.full_sample(1, min_phase_latency)
                } else {
                    full_r
                };
                let (nl, nr) = self.linear.process_frame(
                    x_l,
                    x_r,
                    lin_full_l,
                    lin_full_r,
                    Some(&self.sources),
                    min_phase_latency,
                );
                x_l = nl;
                x_r = nr;
            }
            if extra_delay > 0 {
                x_l = self.solo_delay.process(0, x_l);
                x_r = self.solo_delay.process(1, x_r);
            }
            if delta_on {
                x_l -= dry_delayed_l;
                x_r -= dry_delayed_r;
            }
            channels[0][si] = x_l as f32;
            if has_right {
                channels[1][si] = x_r as f32;
            }
            if any_dynamic {
                self.sources.advance(0);
                self.sources.advance(1);
            }
        }

        if analyzer_on {
            capture_stereo(channels, num_channels, samples, &self.analyzer.output);
        }
        self.publish_live_meters(&run);
        ProcessStatus::Normal
    }
}

/// Run a per-sample stereo filter in the band's channel mode over the (up to two) channels.
/// Channels/components not targeted by the mode are muted; then the audition output delay runs.
fn render_filter_mode(
    channels: &mut [&mut [f32]],
    num_channels: usize,
    samples: usize,
    mode: ChannelModeParam,
    mut process: impl FnMut(usize, f64) -> f64,
    delay: &mut DelayRing,
) {
    let has_right = num_channels >= 2;
    let active = mode.active_channels();
    for si in 0..samples {
        let l = channels[0][si] as f64;
        let r = if has_right { channels[1][si] as f64 } else { l };
        let (w0, w1) = mode.to_working(l, r);
        let w = [w0, w1];
        let out = [
            if active[0] { process(0, w[0]) } else { 0.0 },
            if active[1] { process(1, w[1]) } else { 0.0 },
        ];
        let (ol, or) = mode.from_working(out[0], out[1]);
        let dl = delay.process(0, ol);
        let dr = delay.process(1, or);
        channels[0][si] = dl as f32;
        if has_right {
            channels[1][si] = dr as f32;
        }
    }
}

/// Push the input channels as stereo pairs into an analyzer capture ring, duplicating mono input
/// into both channels.
fn capture_stereo(
    channels: &[&mut [f32]],
    num_channels: usize,
    samples: usize,
    ring: &StereoCaptureRing,
) {
    if num_channels >= 2 {
        for (&l, &r) in channels[0][..samples].iter().zip(&channels[1][..samples]) {
            ring.push(l, r);
        }
    } else {
        for &x in &channels[0][..samples] {
            ring.push(x, x);
        }
    }
}

impl ClapPlugin for EqPlugin {
    const CLAP_ID: &'static str = "gs.jk.audio.mostdynamicesteq";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("The most dynamicest EQ, with fancy tricks");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Equalizer,
        ClapFeature::Stereo,
    ];
}

impl Vst3Plugin for EqPlugin {
    const VST3_CLASS_ID: [u8; 16] = [
        0x75, 0x18, 0x5c, 0xed, 0xe3, 0x8a, 0x4d, 0xb4, 0xa3, 0xe4, 0xd6, 0xa8, 0xa6, 0x1c, 0x44,
        0x32,
    ];
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Eq];
}

nice_plug::nice_export_clap!(EqPlugin);
nice_plug::nice_export_vst3!(EqPlugin);

#[cfg(test)]
pub(crate) mod test_util {
    use super::*;
    use eq_core::dynamics::DynamicsParams;

    pub(crate) fn core_band(
        kind: BandKind,
        freq: f64,
        gain_db: f64,
        q: f64,
        slope_db_oct: f64,
    ) -> CoreBandParams {
        CoreBandParams {
            kind,
            freq,
            gain_db,
            q,
            slope_db_oct,
        }
        .clamped()
    }

    pub(crate) fn band_input(core: CoreBandParams) -> BandInput {
        BandInput {
            enabled: true,
            phase: PhaseMode::Minimum,
            kernel: KernelPreset::Balanced,
            core,
            channel: ChannelModeParam::Stereo,
            dyn_on: false,
            snap: BandDynSnap::default(),
            sat: SatBandSnap::default(),
            mix: 1.0,
        }
    }

    pub(crate) fn linear_input(core: CoreBandParams, kernel: KernelPreset) -> BandInput {
        BandInput {
            kernel,
            phase: PhaseMode::Linear,
            ..band_input(core)
        }
    }

    /// Band snapshot with one present instance using `params`, sidechain source 0 (own band) and
    /// peak detection.
    pub(crate) fn dyn_snap(on: bool, params: DynamicsParams) -> BandDynSnap {
        let mut snap = BandDynSnap::default();
        snap.present[0] = true;
        snap.instances[0] = DynSnap {
            on,
            params,
            ..DynSnap::default()
        };
        snap.instances[0].add[0].detector = params::DetectorParam::Peak;
        snap
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::*;
    use super::*;
    use core::f64::consts::PI;
    use eq_core::dynamics::DynamicsParams;

    fn single_dyn_snap(snap: DynSnap) -> BandDynSnap {
        let mut out = BandDynSnap::default();
        out.present[0] = true;
        out.instances[0] = snap;
        out
    }

    #[test]
    fn dynamic_minphase_filter_state_is_per_channel() {
        let fs = 44_100.0;
        let core = core_band(BandKind::Bell, 743.0, 12.0, eq_core::NEUTRAL_Q, 12.0);
        let snap = single_dyn_snap(DynSnap {
            on: true,
            ..DynSnap::default()
        });
        let mut slot = BandSlot::new();
        assert!(slot.sync(true, &core, fs));
        assert!(slot.sync_dynamics(true, &snap, &core, fs));

        let filters = slot.gain_filter.as_mut().expect("dynamic filters");
        // Drive the left channel hard at the bell centre.
        for i in 0..2048 {
            let x = 0.5 * (2.0 * PI * 743.0 * i as f64 / fs).sin();
            let _ = filters[0].process(x, core.gain_db);
        }
        // The right channel starts from silence and must have its own zeroed state; sharing the
        // left state would leak ringing into the right channel.
        for i in 0..2048 {
            let y = filters[1].process(0.0, core.gain_db);
            assert!(
                y.abs() < 1e-12,
                "right channel leaked state at sample {i}: {y:e}"
            );
        }
    }

    #[test]
    fn dynamic_minphase_engages_at_zero_base_gain() {
        let fs = 44_100.0;
        let core = core_band(BandKind::Bell, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0);
        let params = DynamicsParams {
            threshold_db: -60.0,
            ratio: 8.0,
            knee_db: 0.0,
            attack_ms: 1.0,
            release_ms: 20.0,
            max_range_db: 12.0,
            ..DynamicsParams::default()
        };
        let mut snap = DynSnap {
            on: true,
            params,
            ..DynSnap::default()
        };
        snap.add[0].detector = params::DetectorParam::Peak;
        let snap = single_dyn_snap(snap);
        let mut slot = BandSlot::new();
        assert!(slot.sync(true, &core, fs));
        assert!(slot.sync_dynamics(true, &snap, &core, fs));
        let sat = SatBandSnap::default();
        assert_eq!(slot.sync_sat(true, &sat), 0);

        let mut last_y = 0.0;
        for i in 0..8820 {
            let x = 0.5 * (2.0 * PI * 1000.0 * i as f64 / fs).sin();
            let mut src = [[0.0; NUM_SC_SOURCES]; 2];
            src[0][params::SC_SRC_FULL] = x;
            let (y, _) =
                slot.process_dynamic_frame(x, 0.0, &mut src, &sat, core.kind, core.gain_db, 1.0);
            last_y = y;
        }
        // With compression engaged the 1 kHz tone must be well below the 0.5 input amplitude.
        assert!(
            last_y.abs() < 0.25,
            "no dynamics at 0 dB base gain: output amplitude {:.3}",
            last_y.abs()
        );
    }

    #[test]
    fn static_minphase_saturation_matches_clean_filter_and_distorts_when_driven() {
        let fs = 48_000.0;
        let core = core_band(BandKind::Bell, 1000.0, 9.0, 2.0, 12.0);
        let mut slot = BandSlot::new();
        let mut clean = BandProcessor::new(design_band(&core, fs));
        assert!(slot.sync(true, &core, fs));
        let sat = SatBandSnap::default();
        assert_eq!(slot.sync_sat(true, &sat), 0);

        let mut worst = 0.0f64;
        for i in 0..2000 {
            let x = 0.4 * (2.0 * PI * 1000.0 * i as f64 / fs).sin()
                + 0.1 * (2.0 * PI * 2500.0 * i as f64 / fs).sin();
            let y_clean = clean.process(0, x);
            let y_sat = slot.process_static_sample(0, x, &sat, 1.0);
            worst = worst.max((y_clean - y_sat).abs());
        }
        assert!(
            worst < 1e-12,
            "sat-off branch differs from clean filter: {worst}"
        );

        // Drive the post saturator hard: the band output must differ from the clean filter.
        let driven = SatBandSnap {
            pre: eq_core::SaturatorParams::default(),
            post: eq_core::SaturatorParams {
                kind: eq_core::SaturationKind::SoftClip,
                drive_db: 24.0,
                mix: 1.0,
                output_db: 0.0,
                oversample: eq_core::OversampleFactor::X8,
            },
        };
        let mut slot2 = BandSlot::new();
        let mut clean2 = BandProcessor::new(design_band(&core, fs));
        assert!(slot2.sync(true, &core, fs));
        let latency = slot2.sync_sat(true, &driven);
        assert_eq!(latency, eq_core::OS_LATENCY);
        let mut max_diff = 0.0f64;
        for i in 0..3000 {
            let x = 0.5 * (2.0 * PI * 1000.0 * i as f64 / fs).sin();
            let y_clean = clean2.process(0, x);
            let y_sat = slot2.process_static_sample(0, x, &driven, 1.0);
            if i >= latency + 500 {
                max_diff = max_diff.max((y_clean - y_sat).abs());
            }
        }
        assert!(
            max_diff > 1e-3,
            "driven saturation should change the output (diff {max_diff})"
        );
    }

    #[test]
    fn minphase_saturation_latency_delays_band_output() {
        let fs = 48_000.0;
        let core = core_band(BandKind::Bell, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0);
        let sat = SatBandSnap {
            pre: eq_core::SaturatorParams {
                kind: eq_core::SaturationKind::SoftClip,
                drive_db: 0.0,
                mix: 1.0,
                output_db: 0.0,
                oversample: eq_core::OversampleFactor::X4,
            },
            post: eq_core::SaturatorParams {
                kind: eq_core::SaturationKind::SoftClip,
                drive_db: 0.0,
                mix: 1.0,
                output_db: 0.0,
                oversample: eq_core::OversampleFactor::X2,
            },
        };
        let expected = 2 * eq_core::OS_LATENCY;
        let mut slot = BandSlot::new();
        assert!(slot.sync(true, &core, fs));
        assert_eq!(slot.sync_sat(true, &sat), expected);
        let mut first_nonzero = None;
        for i in 0..(expected + 64) {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let y = slot.process_static_sample(0, x, &sat, 1.0);
            if first_nonzero.is_none() && y.abs() > 1e-12 {
                first_nonzero = Some(i);
            }
        }
        assert!(
            first_nonzero.map(|i| i >= expected).unwrap_or(false),
            "latency {expected} not respected, first non-zero at {first_nonzero:?}"
        );
    }

    #[test]
    fn band_mix_blends_the_minphase_effect_with_dry() {
        let fs = 48_000.0;
        let core = core_band(BandKind::Bell, 1000.0, 9.0, eq_core::NEUTRAL_Q, 12.0);
        let sat = SatBandSnap::default();
        let mut full = BandSlot::new();
        let mut half = BandSlot::new();
        let mut clean = BandProcessor::new(design_band(&core, fs));
        assert!(full.sync(true, &core, fs));
        assert!(half.sync(true, &core, fs));
        assert_eq!(full.sync_sat(true, &sat), 0);
        assert_eq!(half.sync_sat(true, &sat), 0);

        for i in 0..2000 {
            let x = 0.5 * (2.0 * PI * 1000.0 * i as f64 / fs).sin();
            let y_clean = clean.process(0, x);
            let y_full = full.process_static_sample(0, x, &sat, 1.0);
            let y_half = half.process_static_sample(0, x, &sat, 0.5);
            assert!((y_full - y_clean).abs() < 1e-12);
            assert!((y_half - (x + 0.5 * (y_full - x))).abs() < 1e-12);
        }
    }

    #[test]
    fn static_minphase_channel_modes_route_the_filter_to_the_targeted_component() {
        let fs = 48_000.0;
        let core = core_band(BandKind::Bell, 1000.0, 12.0, eq_core::NEUTRAL_Q, 12.0);
        let sat = SatBandSnap::default();
        let gain = 10f64.powf(12.0 / 20.0);

        let mut left = BandSlot::new();
        left.set_channel_mode(ChannelModeParam::Left);
        assert!(left.sync(true, &core, fs));
        let mut right = BandSlot::new();
        right.set_channel_mode(ChannelModeParam::Right);
        assert!(right.sync(true, &core, fs));
        let mut mid = BandSlot::new();
        mid.set_channel_mode(ChannelModeParam::Mid);
        assert!(mid.sync(true, &core, fs));
        let mut side = BandSlot::new();
        side.set_channel_mode(ChannelModeParam::Side);
        assert!(side.sync(true, &core, fs));

        let n = 4800;
        let samples: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let x = (2.0 * PI * 1000.0 * i as f64 / fs).sin();
                (0.5 * x, -0.2 * x)
            })
            .collect();
        for (i, &(l, r)) in samples.iter().enumerate() {
            let (yl, yr) = left.process_static_frame(l, r, &sat, 1.0);
            assert_eq!(yr, r, "Left must leave R untouched at sample {i}");
            let (yl_r, yr_r) = right.process_static_frame(l, r, &sat, 1.0);
            assert_eq!(yl_r, l, "Right must leave L untouched at sample {i}");
            if i > 100 {
                assert_ne!(yl, l);
                assert_ne!(yr_r, r);
            }

            let (m, s) = (0.5 * (l + r), 0.5 * (l - r));
            let (yml, ymr) = mid.process_static_frame(l, r, &sat, 1.0);
            let (o_m, o_s) = (0.5 * (yml + ymr), 0.5 * (yml - ymr));
            assert!((o_s - s).abs() < 1e-12, "Mid must preserve S at sample {i}");
            if i > 1500 {
                // Steady state: M is scaled by the bell gain at 1 kHz.
                let expected_m = gain * m;
                assert!(
                    (o_m - expected_m).abs() < 5e-3,
                    "Mid gain mismatch at {i}: {o_m} vs {expected_m}"
                );
            }

            let (ysl, ysr) = side.process_static_frame(l, r, &sat, 1.0);
            let (s_m, s_out) = (0.5 * (ysl + ysr), 0.5 * (ysl - ysr));
            assert!(
                (s_m - m).abs() < 1e-12,
                "Side must preserve M at sample {i}"
            );
            if i > 1500 {
                let expected_s = gain * s;
                assert!(
                    (s_out - expected_s).abs() < 5e-3,
                    "Side gain mismatch at {i}: {s_out} vs {expected_s}"
                );
            }
        }
    }

    #[test]
    fn dynamic_minphase_channel_mode_processes_only_the_target_component() {
        let fs = 48_000.0;
        let core = core_band(BandKind::Bell, 1000.0, 0.0, eq_core::NEUTRAL_Q, 12.0);
        let params = DynamicsParams {
            threshold_db: -60.0,
            ratio: 8.0,
            knee_db: 0.0,
            attack_ms: 1.0,
            release_ms: 20.0,
            max_range_db: 12.0,
            ..DynamicsParams::default()
        };
        let mut snap = DynSnap {
            on: true,
            params,
            ..DynSnap::default()
        };
        snap.add[0].detector = params::DetectorParam::Peak;
        snap.add[1] = params::ScEntry::empty();
        let snap = single_dyn_snap(snap);
        let mut slot = BandSlot::new();
        slot.set_channel_mode(ChannelModeParam::Mid);
        assert!(slot.sync(true, &core, fs));
        assert!(slot.sync_dynamics(true, &snap, &core, fs));
        let sat = SatBandSnap::default();
        let mut last = (0.0, 0.0);
        for i in 0..8820 {
            let x = 0.5 * (2.0 * PI * 1000.0 * i as f64 / fs).sin();
            // Left-only dry input: M = x/2, S = x/2.
            let mut src = [[0.0; NUM_SC_SOURCES]; 2];
            src[0][params::SC_SRC_FULL] = 0.5 * x;
            src[1][params::SC_SRC_FULL] = 0.5 * x;
            last = slot.process_dynamic_frame(x, 0.0, &mut src, &sat, core.kind, core.gain_db, 1.0);
        }
        let (m_out, s_out) = (0.5 * (last.0 + last.1), 0.5 * (last.0 - last.1));
        // Side is untouched: S = x/2 at the last sample.
        let x_last = 0.5 * (2.0 * PI * 1000.0 * 8819.0 / fs).sin();
        assert!(
            (s_out - 0.5 * x_last).abs() < 1e-12,
            "Mid-mode dynamics must leave S untouched: {s_out} vs {}",
            0.5 * x_last
        );
        assert!(
            m_out.abs() < 0.25 * x_last.abs(),
            "Mid component should be compressed: {m_out}"
        );
    }

    #[test]
    fn plugin_struct_stays_small_enough_for_host_wrapper_stack() {
        // nice-plug's CLAP wrapper builds the plugin and the Wrapper<EqPlugin> value on the stack
        // before boxing it (~2× size_of::<EqPlugin>() + locals). Inline arrays pushed this to
        // 565 KB and overflowed REAPER's CLAP loader stack (__chkstk fault). Keep the plugin
        // struct small: large buffers belong behind Box/Vec.
        let size = std::mem::size_of::<EqPlugin>();
        assert!(
            size < 150_000,
            "EqPlugin is {size} bytes; box large inline buffers"
        );
        assert!(
            std::mem::size_of::<eq_core::Saturator>() <= 64,
            "Saturator grew past its boxed footprint"
        );
    }
}
