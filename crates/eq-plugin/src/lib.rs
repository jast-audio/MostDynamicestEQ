//! MostDynamicestEQ plugin wrapper: a 24-band minimum-phase EQ with per-band gain dynamics.
//!
//! Current scope: 24-band parameter model (filter + one dynamics mode instance), stereo serial
//! chain of `eq_core::BandProcessor`s, gain dynamics on bell/shelf bands (own-band + fullband
//! sidechain mix, detectors/weightings/ballistics from `eq_core::dynamics`), click-free
//! coefficient updates where the filter topology is unchanged, latency reporting hook (currently
//! always zero), and the graph editor.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use eq_core::dynamics::{effective_tilt_db_oct, effective_value_db, DynamicsParams, DynamicsUnit};
use eq_core::linear::{design_zero_phase_fir, DelayLine, StereoConvolver, HOP};
use eq_core::saturate::Saturator;
use eq_core::{
    audition_design, design_band, BandKind, BandParams as CoreBandParams, BandProcessor, GainBandFilter, KernelPreset, PhaseMode,
};
use nice_plug::prelude::*;
use nice_plug_egui::{create_egui_editor, EguiEditor, EguiEditorState, EguiNiceSettings, RepaintNotifier};

mod analyzer;
mod linear_phase;
mod params;
mod ui;

use analyzer::{AnalyzerShared, AuditionState, CaptureRing, DelayRing};

pub use params::{
    BandKindParam, BandParamSet, DetectorParam, DynSnap, DynStructure, DynamicsModeParam, EqParams, KernelPresetParam,
    OversampleParam, PhaseModeParam, SaturationKindParam, ShapeParam, WeightingParam, NUM_BANDS, NUM_SC_SOURCES,
};

use linear_phase::{plan_latency, LinBandInput, LinearEngine, SatBandSnap};

/// Length of the per-channel input history ring used to align the fullband sidechain tap with
/// bands delayed by upstream saturation oversampling. Worst case: 24 bands × 2 slots × 54
/// samples (OS_LATENCY) = 2592 < 4096. Lookahead (M6) replaces this ring.
const FULL_HIST_LEN: usize = 4096;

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
    /// One dynamics unit per channel (independent filter/tap state; linked modes arrive with
    /// channel linking in M7).
    dyn_unit: [Option<DynamicsUnit>; 2],
    dyn_structure: Option<DynStructure>,
    dyn_params: Option<DynamicsParams>,
    /// Gain-variable filters used while dynamics are active (bell / shelves / tilt), one per
    /// channel so stereo channels never share filter state.
    gain_filter: Option<[GainBandFilter; 2]>,
    gain_key: Option<CoreBandParams>,
    /// Per-channel pre/post saturator state and the band's dry-path latency alignment.
    pre_sat: [Saturator; 2],
    post_sat: [Saturator; 2],
    dry_delay: Option<[DelayLine; 2]>,
    dry_delay_len: usize,
    sat_enabled: bool,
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
            dyn_unit: [None, None],
            dyn_structure: None,
            dyn_params: None,
            gain_filter: None,
            gain_key: None,
            pre_sat: [Saturator::new(), Saturator::new()],
            post_sat: [Saturator::new(), Saturator::new()],
            dry_delay: None,
            dry_delay_len: 0,
            sat_enabled: false,
        }
    }

    /// Sync the saturation slots and dry-path latency alignment. Returns the band's own latency
    /// (pre + post oversampling latency, zero when no oversampled saturator is active).
    #[inline]
    fn sync_sat(&mut self, enabled: bool, sat: &SatBandSnap) -> usize {
        if !enabled {
            if self.sat_enabled {
                for s in &mut self.pre_sat {
                    s.reset();
                }
                for s in &mut self.post_sat {
                    s.reset();
                }
                self.dry_delay = None;
                self.dry_delay_len = 0;
                self.sat_enabled = false;
            }
            return 0;
        }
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
    fn process_static_sample(&mut self, ch: usize, x: f64, sat: &SatBandSnap) -> f64 {
        let dry = x;
        let u = if sat.pre.is_active() {
            self.pre_sat[ch].process(x, &sat.pre)
        } else {
            x
        };
        let filtered = self.processor.process(ch, u);
        let effect = filtered - u;
        let branch = if sat.post.is_active() {
            self.post_sat[ch].process(effect, &sat.post)
        } else {
            effect
        };
        let x_del = match &mut self.dry_delay {
            Some(d) => d[ch].process(dry),
            None => dry,
        };
        x_del + branch
    }

    /// Process one sample of a dynamic minimum-phase gain band using the dry + effect branch.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn process_dynamic_sample(
        &mut self,
        ch: usize,
        x: f64,
        full: f64,
        sat: &SatBandSnap,
        kind: BandKind,
        static_value: f64,
    ) -> f64 {
        let dry = x;
        let u = if sat.pre.is_active() {
            self.pre_sat[ch].process(x, &sat.pre)
        } else {
            x
        };
        // Feedforward own-band detector tap: fixed-reference band effect signal before the
        // dynamics gain, gain-independent and non-zero even at 0 dB base gain.
        let own = self.detector.process(ch, u) - u;
        let r = match &mut self.dyn_unit[ch] {
            Some(unit) => unit.process(&[own, full]),
            None => 0.0,
        };
        let value = if kind == BandKind::Tilt {
            effective_tilt_db_oct(static_value, r)
        } else {
            effective_value_db(static_value, r, eq_core::params::GAIN_MAX_DB)
        };
        let filtered = match &mut self.gain_filter {
            Some(filters) => filters[ch].process(u, value),
            None => u,
        };
        let effect = filtered - u;
        let branch = if sat.post.is_active() {
            self.post_sat[ch].process(effect, &sat.post)
        } else {
            effect
        };
        let x_del = match &mut self.dry_delay {
            Some(d) => d[ch].process(dry),
            None => dry,
        };
        x_del + branch
    }

    /// Bring the dynamics unit in line with the current controls. Returns whether the band's
    /// dynamic gain path is active.
    ///
    /// Dynamics are available on gain-type bands (bell, shelves, tilt). The sidechain has two
    /// level-path sources: the band's own effect signal (previous sample) and the fullband input.
    /// Structural changes (mode, weighting, detector, weights) rebuild the unit; continuous
    /// controls are updated in place so dragging them is smooth.
    #[inline]
    fn sync_dynamics(&mut self, active: bool, dyn_on: bool, snap: &DynSnap, core: &CoreBandParams, sample_rate: f64) -> bool {
        let eligible = active && dyn_on && matches!(core.kind, BandKind::Bell | BandKind::LowShelf | BandKind::HighShelf | BandKind::Tilt);
        if !eligible {
            self.detector.reset();
            self.detector_core = None;
            self.dyn_unit = [None, None];
            self.dyn_structure = None;
            self.dyn_params = None;
            self.gain_filter = None;
            self.gain_key = None;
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
        let structure = snap.structure();
        if self.dyn_unit[0].is_none() || self.dyn_structure != Some(structure) {
            let matrix = snap.matrix();
            self.dyn_unit = [
                Some(DynamicsUnit::new(snap.params, &matrix, sample_rate)),
                Some(DynamicsUnit::new(snap.params, &matrix, sample_rate)),
            ];
            self.dyn_structure = Some(structure);
            self.dyn_params = Some(snap.params);
        } else if self.dyn_params != Some(snap.params) {
            for unit in self.dyn_unit.iter_mut().flatten() {
                unit.set_params(snap.params);
            }
            self.dyn_params = Some(snap.params);
        }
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
    Dynamic { kind: BandKind, static_value: f64 },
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
    last_reported_latency: u32,
    bands: Vec<BandSlot>,
    linear: LinearEngine,
    /// Per-channel plugin-input history for aligning the fullband sidechain source with bands
    /// delayed by upstream saturation oversampling latency (see `FULL_HIST_LEN`).
    full_hist: [[f64; FULL_HIST_LEN]; 2],
    full_pos: [usize; 2],
    /// Lock-free analyzer input/output capture shared with the editor.
    analyzer: Arc<AnalyzerShared>,
    /// Transient solo/delta listening state shared UI → audio.
    audition: Arc<AuditionState>,
    /// Latency-aligned dry input delay used while delta listening is active.
    delta_delay: DelayRing,
    delta_was_on: bool,
    /// Audition (headphones) min-phase filter for the focused band and its key.
    audition_iir: Option<(CoreBandParams, BandProcessor)>,
    /// Audition zero-phase FIR filter for a linear-phase band and its key.
    audition_fir: Option<(CoreBandParams, KernelPreset, StereoConvolver)>,
    /// Extra delay that pads the audition output up to the reported (full-chain) latency.
    audition_delay: DelayRing,
    audition_was_on: bool,
    /// Extra delay that pads a soloed output up to the reported (full-chain) latency.
    solo_delay: DelayRing,
    solo_was_on: bool,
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
            live_reduction_bits: Arc::new((0..NUM_BANDS).map(|_| AtomicU32::new(0)).collect()),
            last_reported_latency: 0,
            bands: (0..NUM_BANDS).map(|_| BandSlot::new()).collect(),
            linear: LinearEngine::new(48_000.0),
            full_hist: [[0.0; FULL_HIST_LEN]; 2],
            full_pos: [0; 2],
            analyzer: Arc::new(AnalyzerShared::new()),
            audition: Arc::new(AuditionState::new()),
            delta_delay: DelayRing::new(),
            delta_was_on: false,
            audition_iir: None,
            audition_fir: None,
            audition_delay: DelayRing::new(),
            audition_was_on: false,
            solo_delay: DelayRing::new(),
            solo_was_on: false,
            egui_state: EguiEditorState::from_size(
                nice_plug::editor::dpi::Size::Logical(nice_plug::editor::dpi::LogicalSize::new(1040.0, 640.0)),
                1.0,
            ),
        }
    }
}

impl EqPlugin {
    fn publish_reductions(&self, run: &[BandRun; NUM_BANDS]) {
        for i in 0..NUM_BANDS {
            let r = match run[i] {
                BandRun::Dynamic { .. } => {
                    let mut sum = 0.0;
                    let mut count = 0.0;
                    for unit in self.bands[i].dyn_unit.iter().flatten() {
                        sum += unit.reduction_db();
                        count += 1.0;
                    }
                    if count > 0.0 {
                        sum / count
                    } else {
                        0.0
                    }
                }
                _ => self.linear.reduction_db(i).unwrap_or(0.0),
            };
            self.live_reduction_bits[i].store((r as f32).to_bits(), Ordering::Relaxed);
        }
    }

    fn clear_live_reductions(&self) {
        for a in self.live_reduction_bits.iter() {
            a.store(0, Ordering::Relaxed);
        }
    }

    /// Reported latency of the full enabled chain, ignoring the transient solo/audition/delta
    /// modes. Matches what `activate` reports, so toggling listening modes never changes the
    /// latency reported to the host (which would make hosts restart the plugin and stutter).
    fn reference_latency(&self, fs: f64) -> usize {
        let mut lin_inputs = [LinBandInput::default(); NUM_BANDS];
        let mut min_phase_latency = 0usize;
        for (i, input) in lin_inputs.iter_mut().enumerate() {
            let b = &self.params.bands[i];
            let enabled = b.enabled.value();
            let phase = b.phase().to_core();
            let sat = SatBandSnap {
                pre: b.pre_sat(),
                post: b.post_sat(),
            };
            let snap = b.dynamics_snapshot();
            *input = LinBandInput {
                enabled,
                phase,
                kernel: b.kernel().to_core(),
                core: b.to_core(),
                dyn_on: snap.on,
                snap,
                sat,
            };
            if enabled && phase == PhaseMode::Minimum {
                min_phase_latency += sat.latency_samples();
            }
        }
        min_phase_latency + plan_latency(&lin_inputs, fs)
    }
}

impl Plugin for EqPlugin {
    const NAME: &'static str = "MostDynamicestEQ";
    const VENDOR: &'static str = "MostDynamicestEQ";
    const URL: &'static str = "https://example.invalid/mostdynamicesteq";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: Some(new_nonzero_u32(2)),
        main_output_channels: Some(new_nonzero_u32(2)),
        aux_input_ports: &[],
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
                ..Default::default()
            },
            ui::EqUi::new(
                self.params.clone(),
                self.sample_rate_bits.clone(),
                self.latency_bits.clone(),
                self.live_reduction_bits.clone(),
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
        self.sample_rate_bits.store(buffer_config.sample_rate.to_bits(), Ordering::Relaxed);
        self.linear.set_sample_rate(self.sample_rate);
        for band in &mut self.bands {
            band.key = None;
            band.dyn_unit = [None, None];
            band.dyn_structure = None;
            band.dyn_params = None;
            band.gain_filter = None;
            band.gain_key = None;
            band.detector.reset();
            band.detector_core = None;
            for s in band.pre_sat.iter_mut().chain(band.post_sat.iter_mut()) {
                s.reset();
            }
            band.dry_delay = None;
            band.dry_delay_len = 0;
            band.sat_enabled = false;
        }
        self.full_hist = [[0.0; FULL_HIST_LEN]; 2];
        self.full_pos = [0; 2];
        self.delta_delay.reset(0);
        self.delta_was_on = false;
        self.audition_iir = None;
        self.audition_fir = None;
        self.audition_delay.reset(0);
        self.audition_was_on = false;
        self.solo_delay.reset(0);
        self.solo_was_on = false;
        self.analyzer.input.clear();
        self.analyzer.output.clear();

        // Report the correct latency immediately on activation instead of starting at 0 and
        // changing it from the first process call (VST3/CLAP would otherwise have to restart the
        // component just to pick up the latency of a loaded state).
        let mut lin_inputs = [LinBandInput::default(); NUM_BANDS];
        let mut min_phase_latency = 0usize;
        for (i, input) in lin_inputs.iter_mut().enumerate() {
            let b = &self.params.bands[i];
            let sat = SatBandSnap {
                pre: b.pre_sat(),
                post: b.post_sat(),
            };
            let enabled = b.enabled.value();
            let phase = b.phase().to_core();
            *input = LinBandInput {
                enabled,
                phase,
                kernel: b.kernel().to_core(),
                core: b.to_core(),
                dyn_on: b.dyn_on.value(),
                snap: b.dynamics_snapshot(),
                sat,
            };
            if enabled && phase == eq_core::params::PhaseMode::Minimum {
                min_phase_latency += sat.latency_samples();
            }
        }
        let latency = (min_phase_latency + self.linear.sync(&lin_inputs)) as u32;
        self.last_reported_latency = latency;
        self.latency_bits.store(latency, Ordering::Relaxed);
        context.set_latency_samples(latency);
        true
    }

    fn reset(&mut self) {
        for band in &mut self.bands {
            band.key = None;
            band.processor.reset();
            band.dyn_unit = [None, None];
            band.dyn_structure = None;
            band.dyn_params = None;
            band.gain_filter = None;
            band.gain_key = None;
            band.detector.reset();
            band.detector_core = None;
            for s in band.pre_sat.iter_mut().chain(band.post_sat.iter_mut()) {
                s.reset();
            }
            band.dry_delay = None;
            band.dry_delay_len = 0;
            band.sat_enabled = false;
        }
        self.linear.reset();
        self.full_hist = [[0.0; FULL_HIST_LEN]; 2];
        self.full_pos = [0; 2];
        let delay_len = self.delta_delay.len();
        if delay_len > 0 {
            self.delta_delay.reset(delay_len);
        }
        self.delta_was_on = false;
        self.audition_iir = None;
        self.audition_fir = None;
        self.audition_delay.reset(0);
        self.audition_was_on = false;
        self.solo_delay.reset(0);
        self.solo_was_on = false;
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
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
            capture_mono(channels, num_channels, samples, &self.analyzer.input);
        }

        // Audition (headphones): output only the focused band's isolated contribution. Dynamics
        // and saturation are disabled; the filter follows the band's phase mode (min-phase IIR or
        // a separate zero-phase FIR design).
        let audition_raw = self.audition.audition.load(Ordering::Relaxed);
        let audition = if audition_raw >= 0 && (audition_raw as usize) < NUM_BANDS {
            let b = &self.params.bands[audition_raw as usize];
            let core = b.to_core();
            (b.enabled.value() && core.kind != BandKind::Tilt).then(|| (core, b.phase().to_core(), b.kernel().to_core()))
        } else {
            None
        };
        if let Some((core, phase, kernel)) = audition {
            if self.params.bypass.value() {
                self.clear_live_reductions();
                if analyzer_on {
                    capture_mono(channels, num_channels, samples, &self.analyzer.output);
                }
                return ProcessStatus::Normal;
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
                        design_zero_phase_fir(half, fs, |f| {
                            let fq = f.clamp(1.0, 0.4999 * fs);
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
                    self.audition_fir.as_ref().map_or(0, |(_, _, conv)| conv.latency_samples())
                }
            };
            // Keep the reported latency at the full-chain value and pad the audition output up to
            // it, so toggling audition never changes host latency (which would restart the plugin).
            let reference = self.reference_latency(fs);
            let extra_delay = reference.saturating_sub(filter_latency);
            if !self.audition_was_on || self.audition_delay.len() != extra_delay {
                self.audition_delay.reset(extra_delay);
            }
            self.audition_was_on = true;
            let latency_u32 = reference.min(u32::MAX as usize) as u32;
            if latency_u32 != self.last_reported_latency {
                context.set_latency_samples(latency_u32);
                self.last_reported_latency = latency_u32;
            }
            self.latency_bits.store(latency_u32, Ordering::Relaxed);
            match phase {
                PhaseMode::Minimum => {
                    if let Some((_, proc_)) = self.audition_iir.as_mut() {
                        for ch in 0..num_channels {
                            let data: &mut [f32] = &mut channels[ch][..samples];
                            for s in data.iter_mut() {
                                let y = proc_.process(ch & 1, *s as f64);
                                *s = self.audition_delay.process(ch, y) as f32;
                            }
                        }
                    }
                }
                PhaseMode::Linear => {
                    if let Some((_, _, conv)) = self.audition_fir.as_mut() {
                        for ch in 0..num_channels {
                            let data: &mut [f32] = &mut channels[ch][..samples];
                            for s in data.iter_mut() {
                                let y = conv.process(ch & 1, *s as f64);
                                *s = self.audition_delay.process(ch, y) as f32;
                            }
                        }
                    }
                }
            }
            self.clear_live_reductions();
            if analyzer_on {
                capture_mono(channels, num_channels, samples, &self.analyzer.output);
            }
            return ProcessStatus::Normal;
        }

        // Transient listening modes (not host parameters): solo bypasses every other band, delta
        // subtracts the latency-aligned plugin input from the output.
        let solo_raw = self.audition.solo.load(Ordering::Relaxed);
        let solo_band = if solo_raw >= 0
            && (solo_raw as usize) < NUM_BANDS
            && self.params.bands[solo_raw as usize].enabled.value()
        {
            Some(solo_raw as usize)
        } else {
            None
        };
        let delta_on = self.audition.delta.load(Ordering::Relaxed);

        // One parameter snapshot per band for this block, split into the minimum-phase IIR chain
        // and the linear-phase FIR section.
        let fs = self.sample_rate;
        let mut run = [BandRun::Off; NUM_BANDS];
        let mut lin_inputs = [LinBandInput::default(); NUM_BANDS];
        let mut sat_snaps = [SatBandSnap::default(); NUM_BANDS];
        let mut prefix_latency = [0usize; NUM_BANDS];
        let mut min_phase_latency = 0usize;
        for i in 0..NUM_BANDS {
            let b = &self.params.bands[i];
            let enabled = b.enabled.value() && solo_band.map_or(true, |s| s == i);
            let core = b.to_core();
            let snap = b.dynamics_snapshot();
            let phase = b.phase().to_core();
            let kernel = b.kernel().to_core();
            let sat = SatBandSnap {
                pre: b.pre_sat(),
                post: b.post_sat(),
            };
            sat_snaps[i] = sat;
            prefix_latency[i] = min_phase_latency;
            lin_inputs[i] = LinBandInput {
                enabled,
                phase,
                kernel,
                core,
                dyn_on: snap.on,
                snap,
                sat,
            };
            let slot = &mut self.bands[i];
            if enabled && phase == eq_core::params::PhaseMode::Linear {
                // Linear-phase bands are handled by the FIR engine below, never by the IIR slot.
                slot.sync(false, &core, fs);
                slot.sync_dynamics(false, false, &snap, &core, fs);
                slot.sync_sat(false, &sat);
                run[i] = BandRun::Off;
                continue;
            }
            let active = slot.sync(enabled, &core, fs);
            let dynamic = slot.sync_dynamics(active, snap.on, &snap, &core, fs);
            let band_latency = slot.sync_sat(active, &sat);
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

        let linear_latency = self.linear.sync(&lin_inputs);
        let path_latency = min_phase_latency + linear_latency;
        // Report the full-chain latency even while Solo drops stages from the processing path,
        // and pad the soloed output by the difference (keeps host PDC stable; no restart loop).
        let reference = self.reference_latency(fs);
        let latency = reference.min(u32::MAX as usize) as u32;
        if latency != self.last_reported_latency {
            context.set_latency_samples(latency);
            self.last_reported_latency = latency;
        }
        self.latency_bits.store(latency, Ordering::Relaxed);
        let extra_delay = reference.saturating_sub(path_latency);
        if extra_delay > 0 {
            if !self.solo_was_on || self.solo_delay.len() != extra_delay {
                self.solo_delay.reset(extra_delay);
            }
            self.solo_was_on = true;
        } else {
            self.solo_was_on = false;
        }

        // Delta listening needs the dry lead input delayed by the current total latency.
        if delta_on {
            let want = latency as usize;
            if !self.delta_was_on || self.delta_delay.len() != want {
                self.delta_delay.reset(want);
            }
            self.delta_was_on = true;
        } else {
            self.delta_was_on = false;
        }

        if self.params.bypass.value() {
            self.clear_live_reductions();
            if analyzer_on {
                capture_mono(channels, num_channels, samples, &self.analyzer.output);
            }
            return ProcessStatus::Normal;
        }

        let any_min_phase = run.iter().any(|r| !matches!(r, BandRun::Off));
        let any_linear = self.linear.latency_samples() > 0;
        if !any_min_phase && !any_linear && !delta_on {
            self.clear_live_reductions();
            if analyzer_on {
                capture_mono(channels, num_channels, samples, &self.analyzer.output);
            }
            return ProcessStatus::Normal;
        }

        // Serial chain, sample by sample: minimum-phase bands (dry + effect branch) first, then
        // the linear-phase FIR section. `full` is the plugin input of this sample (fullband
        // detector source), kept in a ring so it can be aligned with bands delayed by upstream
        // saturation oversampling.
        for ch in 0..num_channels {
            let data: &mut [f32] = &mut channels[ch][..samples];
            let mut pos = self.full_pos[ch];
            for s in data.iter_mut() {
                let full = *s as f64;
                self.full_hist[ch][pos] = full;
                let dry_delayed = if delta_on { self.delta_delay.process(ch, full) } else { 0.0 };
                let mut x = full;
                for i in 0..NUM_BANDS {
                    match run[i] {
                        BandRun::Off => {}
                        BandRun::Static => {
                            let sat = sat_snaps[i];
                            x = self.bands[i].process_static_sample(ch & 1, x, &sat);
                        }
                        BandRun::Dynamic { kind, static_value } => {
                            let sat = sat_snaps[i];
                            let d = prefix_latency[i].min(FULL_HIST_LEN - 1);
                            let full_band = self.full_hist[ch][(pos + FULL_HIST_LEN - d) % FULL_HIST_LEN];
                            x = self.bands[i].process_dynamic_sample(ch & 1, x, full_band, &sat, kind, static_value);
                        }
                    }
                }
                if any_linear {
                    let lin_full = if min_phase_latency > 0 {
                        let d = min_phase_latency.min(FULL_HIST_LEN - 1);
                        self.full_hist[ch][(pos + FULL_HIST_LEN - d) % FULL_HIST_LEN]
                    } else {
                        full
                    };
                    x = self.linear.process_sample(ch, x, lin_full);
                }
                if extra_delay > 0 {
                    x = self.solo_delay.process(ch, x);
                }
                if delta_on {
                    x -= dry_delayed;
                }
                *s = x as f32;
                pos += 1;
                if pos == FULL_HIST_LEN {
                    pos = 0;
                }
            }
            self.full_pos[ch] = pos;
        }

        if analyzer_on {
            capture_mono(channels, num_channels, samples, &self.analyzer.output);
        }
        self.publish_reductions(&run);
        ProcessStatus::Normal
    }
}

/// Average the input/output channels to mono and append to an analyzer capture ring.
fn capture_mono(channels: &[&mut [f32]], num_channels: usize, samples: usize, ring: &CaptureRing) {
    if num_channels >= 2 {
        for s in 0..samples {
            ring.push(0.5 * (channels[0][s] + channels[1][s]));
        }
    } else {
        for s in 0..samples {
            ring.push(channels[0][s]);
        }
    }
}

impl ClapPlugin for EqPlugin {
    const CLAP_ID: &'static str = "com.mostdynamicesteq.eq";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("24-band dynamic-capable parametric EQ");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[ClapFeature::AudioEffect, ClapFeature::Equalizer, ClapFeature::Stereo];
}

impl Vst3Plugin for EqPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"MostDynEqPlug001";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Fx, Vst3SubCategory::Eq];
}

nice_plug::nice_export_clap!(EqPlugin);
nice_plug::nice_export_vst3!(EqPlugin);

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    #[test]
    fn dynamic_minphase_filter_state_is_per_channel() {
        let fs = 44_100.0;
        let core = CoreBandParams {
            kind: BandKind::Bell,
            freq: 743.0,
            gain_db: 12.0,
            q: eq_core::NEUTRAL_Q,
            slope_db_oct: 12.0,
        }
        .clamped();
        let snap = DynSnap {
            on: true,
            ..DynSnap::default()
        };
        let mut slot = BandSlot::new();
        assert!(slot.sync(true, &core, fs));
        assert!(slot.sync_dynamics(true, true, &snap, &core, fs));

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
            assert!(y.abs() < 1e-12, "right channel leaked state at sample {i}: {y:e}");
        }
    }

    #[test]
    fn dynamic_minphase_engages_at_zero_base_gain() {
        let fs = 44_100.0;
        let core = CoreBandParams {
            kind: BandKind::Bell,
            freq: 1000.0,
            gain_db: 0.0,
            q: eq_core::NEUTRAL_Q,
            slope_db_oct: 12.0,
        }
        .clamped();
        let params = DynamicsParams {
            threshold_db: -60.0,
            ratio: 8.0,
            knee_db: 0.0,
            attack_ms: 1.0,
            release_ms: 20.0,
            max_range_db: 12.0,
            ..DynamicsParams::default()
        };
        let snap = DynSnap {
            on: true,
            params,
            detector: eq_core::DetectorMode::Peak,
            own: 1.0,
            full: 0.0,
            offset: 0.0,
        };
        let mut slot = BandSlot::new();
        assert!(slot.sync(true, &core, fs));
        assert!(slot.sync_dynamics(true, true, &snap, &core, fs));
        let sat = SatBandSnap::default();
        assert_eq!(slot.sync_sat(true, &sat), 0);

        let mut last_y = 0.0;
        for i in 0..8820 {
            let x = 0.5 * (2.0 * PI * 1000.0 * i as f64 / fs).sin();
            last_y = slot.process_dynamic_sample(0, x, x, &sat, core.kind, core.gain_db);
        }
        // With compression engaged the 1 kHz tone must be well below the 0.5 input amplitude.
        assert!(last_y.abs() < 0.25, "no dynamics at 0 dB base gain: output amplitude {:.3}", last_y.abs());
    }

    #[test]
    fn static_minphase_saturation_matches_clean_filter_and_distorts_when_driven() {
        let fs = 48_000.0;
        let core = CoreBandParams {
            kind: BandKind::Bell,
            freq: 1000.0,
            gain_db: 9.0,
            q: 2.0,
            slope_db_oct: 12.0,
        }
        .clamped();
        let mut slot = BandSlot::new();
        let mut clean = BandProcessor::new(design_band(&core, fs));
        assert!(slot.sync(true, &core, fs));
        let sat = SatBandSnap::default();
        assert_eq!(slot.sync_sat(true, &sat), 0);

        let mut worst = 0.0f64;
        for i in 0..2000 {
            let x = 0.4 * (2.0 * PI * 1000.0 * i as f64 / fs).sin() + 0.1 * (2.0 * PI * 2500.0 * i as f64 / fs).sin();
            let y_clean = clean.process(0, x);
            let y_sat = slot.process_static_sample(0, x, &sat);
            worst = worst.max((y_clean - y_sat).abs());
        }
        assert!(worst < 1e-12, "sat-off branch differs from clean filter: {worst}");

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
            let y_sat = slot2.process_static_sample(0, x, &driven);
            if i >= latency + 500 {
                max_diff = max_diff.max((y_clean - y_sat).abs());
            }
        }
        assert!(max_diff > 1e-3, "driven saturation should change the output (diff {max_diff})");
    }

    #[test]
    fn minphase_saturation_latency_delays_band_output() {
        let fs = 48_000.0;
        let core = CoreBandParams {
            kind: BandKind::Bell,
            freq: 1000.0,
            gain_db: 0.0,
            q: eq_core::NEUTRAL_Q,
            slope_db_oct: 12.0,
        }
        .clamped();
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
            let y = slot.process_static_sample(0, x, &sat);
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
    fn plugin_struct_stays_small_enough_for_host_wrapper_stack() {
        // nice-plug's CLAP wrapper builds the plugin and the Wrapper<EqPlugin> value on the stack
        // before boxing it (~2× size_of::<EqPlugin>() + locals). Inline arrays pushed this to
        // 565 KB and overflowed REAPER's CLAP loader stack (__chkstk fault). Keep the plugin
        // struct small: large buffers belong behind Box/Vec.
        let size = std::mem::size_of::<EqPlugin>();
        assert!(size < 150_000, "EqPlugin is {size} bytes; box large inline buffers");
        assert!(std::mem::size_of::<eq_core::Saturator>() <= 64, "Saturator grew past its boxed footprint");
    }
}
