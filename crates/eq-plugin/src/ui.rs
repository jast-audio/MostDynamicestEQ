//! egui editor: interactive magnitude graph, focused-band editor (Filter / Dynamics /
//! Saturation sections), phase engine popout, active-band list, analyzer overlay and
//! Solo/Delta/Audition listening.
//!
//! Submodules: `theme` (colours and band colours), `widgets` (shared controls, value formatting
//! and host-parameter setters), `graph` (coordinate mapping, graph drawing and interaction),
//! `analyzer_view` (FFT overlay), `editor` (toolbar and focused-band controls) and `band_list`
//! (active/configured band list). This module owns the `EqUi` state, listening-mode arbitration
//! and the `NiceEguiApp` glue.

mod analyzer_view;
mod band_list;
mod editor;
mod graph;
mod modifiers;
mod theme;
mod widgets;

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use egui::{Color32, Rect, Stroke, Vec2};
use eq_core::dynamics::LEVEL_FLOOR_DB;
use eq_core::{BandKind, BandParams as CoreBandParams};
use nice_plug::context::gui::{GuiContext, ParamSetter};
use nice_plug_egui::baseview::dpi::{LogicalSize, Size as BaseviewSize};
use nice_plug_egui::resizable_window::paint_resize_corner;
use nice_plug_egui::{Frame, NiceEguiApp};

use crate::analyzer::{ANALYZER_FFT_SIZE, AnalyzerShared, AuditionState, ListenMode};
use crate::params::{EqParams, MAX_DYN_INSTANCES, NUM_BANDS, SC_SRC_EXT, SC_SRC_FULL, ScSection};
use modifiers::UiMods;
use widgets::{apply_core, release_transient_focus, reset_band};

pub(crate) const INITIAL_WINDOW_SIZE: (f32, f32) = (1040.0, 640.0);
const PANEL_MARGIN: i8 = 8;
const PANEL_MARGIN_SIZE: f32 = PANEL_MARGIN as f32;
const SIDEBAR_DEFAULT_WIDTH: f32 = 340.0;
/// Narrower sidebars clip their control rows, so the minimum matches the default.
const SIDEBAR_MIN_WIDTH: f32 = SIDEBAR_DEFAULT_WIDTH;
const SIDEBAR_MAX_WIDTH: f32 = 520.0;
/// Graph width at the initial window size and default sidebar width.
const REFERENCE_GRAPH_WIDTH: f32 =
    INITIAL_WINDOW_SIZE.0 - SIDEBAR_DEFAULT_WIDTH - 2.0 * PANEL_MARGIN_SIZE;
/// Half the reference graph width and height. The minimum window keeps at least this much graph.
const MIN_GRAPH_WIDTH: f32 = REFERENCE_GRAPH_WIDTH * 0.5;
/// Graph height at the initial window size with the one-line toolbar and panel margins.
const REFERENCE_GRAPH_HEIGHT: f32 = 591.0;
const MIN_GRAPH_HEIGHT: f32 = REFERENCE_GRAPH_HEIGHT * 0.5;
pub(crate) const MIN_WINDOW_SIZE: (f32, f32) = (
    SIDEBAR_MIN_WIDTH + MIN_GRAPH_WIDTH + 2.0 * PANEL_MARGIN_SIZE,
    // Round the half-point minimum up so a whole-point window stays above the graph floor.
    INITIAL_WINDOW_SIZE.1 - REFERENCE_GRAPH_HEIGHT + MIN_GRAPH_HEIGHT + 0.5,
);
/// Minimal smoothing for the live meter fills on the threshold and saturation drive sliders.
const LIVE_METER_ATTACK_MS: f32 = 15.0;
const LIVE_METER_RELEASE_MS: f32 = 25.0;
/// How long we wait until a too-small window during a resize gets corrected, to avoid flickering.
const MIN_SIZE_SETTLE: std::time::Duration = std::time::Duration::from_millis(100);
/// Retry interval for a minimum-size request the host may have ignored or dropped.
const MIN_SIZE_RETRY: std::time::Duration = std::time::Duration::from_millis(150);
const SCALE_OPTIONS: [(f32, &str, &str); 6] = [
    (0.75, "75%", "Scale the interface to 75%"),
    (1.0, "100%", "Scale the interface to 100%"),
    (1.25, "125%", "Scale the interface to 125%"),
    (1.5, "150%", "Scale the interface to 150%"),
    (1.75, "175%", "Scale the interface to 175%"),
    (2.0, "200%", "Scale the interface to 200%"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SettingsTab {
    Visualizer,
    Appearance,
}

/// Transient UI target for the trimmed sidechain EQ editor: a contributor of one dynamics
/// instance. Chain settings themselves persist in that instance's sidechain matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SidechainEqTarget {
    pub band: usize,
    pub instance: usize,
    pub section: ScSection,
    pub source: usize,
    pub hovering: bool,
}

pub struct EqUi {
    params: Arc<EqParams>,
    /// Actual sample rate, shared with the audio thread (f32 bits).
    sample_rate_bits: Arc<AtomicU32>,
    /// Current total reported latency in samples, shared with the audio thread.
    latency_bits: Arc<AtomicU32>,
    /// Per-band live dynamics reduction `R` in dB (f32 bits), shared with the audio thread.
    live_reduction_bits: Arc<Vec<AtomicU32>>,
    /// Per-band live effective detector level in dB (f32 bits), shared with the audio thread.
    live_detector_bits: Arc<Vec<AtomicU32>>,
    /// Per-band pre/post saturator input levels in dBFS (f32 bits), shared with the audio thread.
    live_sat_level_bits: Arc<Vec<AtomicU32>>,
    /// UI-smoothed detector level per band and dynamics instance.
    detector_smooth: [[f32; MAX_DYN_INSTANCES]; NUM_BANDS],
    /// UI-smoothed saturator input level per band and slot (pre = 0, post = 1).
    sat_smooth: [[f32; 2]; NUM_BANDS],
    meter_smooth_last: Option<std::time::Instant>,
    gui_context: Option<GuiContext>,
    /// Focused band.
    selected: Option<usize>,
    /// Band currently being dragged.
    drag: Option<usize>,
    /// Drag gesture origin: pointer y and the band's starting Q (for vertical LP/HP Q drags).
    drag_origin: Option<(f32, f64)>,
    /// Band whose graph-handle context menu is open (right-click on a handle).
    menu_band: Option<usize>,
    /// Graph dB range (±).
    db_range: f32,
    /// Last graph rectangle in screen coordinates (used to anchor the phase popout).
    graph_rect: Option<Rect>,
    /// Shared analyzer capture rings (audio → UI).
    analyzer: Arc<AnalyzerShared>,
    /// Shared transient solo/delta state (UI → audio).
    audition: Arc<AuditionState>,
    /// UI-local toggle: draw the input/output FFT overlay. Defaults to the persisted setting.
    analyzer_on: bool,
    /// UI-local toggle: draw the external-sidechain FFT overlay.
    analyzer_ext_on: bool,
    /// Analyzer vertical range in dB below 0 dBFS (the floor is minus this value).
    analyzer_range_db: f32,
    /// UI-local toggle: overlay the combined wrapped EQ phase on the lower half of the graph.
    phase_view: bool,
    /// Delta listening toggle: processed − dry; with Solo active it is the focused band's added
    /// signal. Mutually exclusive with Audition.
    delta: bool,
    /// Solo toggle for the focused band: bypass every other band. Mutually exclusive with
    /// Audition; may be combined with Delta.
    solo_on: bool,
    /// Audition (headphones) toggle for the focused band: listen only to that band's isolated
    /// contribution. Mutually exclusive with Solo and Delta; unavailable for tilt bands.
    audition_on: bool,
    /// Per-band, per-instance UI-local flag: the sidechain source row is in Custom mode
    /// (weights may still equal a preset value right after clicking Custom; editing them keeps
    /// Custom selected).
    sidechain_custom: [[bool; MAX_DYN_INSTANCES]; NUM_BANDS],
    /// Sidechain EQ editor target while the trimmed editor is shown instead of the band editor.
    sidechain_eq_editor: Option<SidechainEqTarget>,
    /// Selected band inside the edited sidechain EQ chain.
    sidechain_eq_selected: usize,
    /// Snapshot of the keyboard modifiers for the current frame.
    mods: UiMods,
    /// Active tab in the toolbar Settings popover.
    settings_tab: SettingsTab,
    /// Pin the band list at the bottom of the sidebar instead of scrolling it with the editor.
    band_list_fixed: bool,
    /// Last undersized viewport, minimum-size request and when it was sent. Repeating requests
    /// are rate limited, but retried because a request made during a resize drag may be dropped.
    last_min_size_request: Option<(Vec2, Vec2, std::time::Instant)>,
    /// Undersized viewport and when it was last seen to change, used to wait for the user to
    /// finish resizing before restoring the minimum.
    undersized_since: Option<(Vec2, std::time::Instant)>,
    /// Zoom factor seen on the previous pass. egui reports a transiently scaled viewport on the
    /// pass where a zoom change takes effect, which must not trigger the minimum-size fallback.
    last_zoom: f32,
    // Analyzer scratch buffers and per-band curve cache (allocated once).
    curves: graph::CurveCache,
    an_raw_l: Vec<f32>,
    an_raw_r: Vec<f32>,
    an_fft: Vec<eq_core::C>,
    an_tmp_l: Vec<f32>,
    an_tmp_r: Vec<f32>,
    an_db_in: Vec<f32>,
    an_db_out: Vec<f32>,
    an_db_ext: Vec<f32>,
    an_vals_in: Vec<f32>,
    an_vals_out: Vec<f32>,
    an_vals_ext: Vec<f32>,
    an_smooth_in: Vec<f32>,
    an_smooth_out: Vec<f32>,
    an_smooth_ext: Vec<f32>,
    an_smooth_key: Option<u64>,
    an_weight_db: Vec<f32>,
    an_prefix: Vec<f32>,
    an_freqs: Vec<f64>,
    an_x: Vec<f32>,
    an_last_time: Option<std::time::Instant>,
}

impl EqUi {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: Arc<EqParams>,
        sample_rate_bits: Arc<AtomicU32>,
        latency_bits: Arc<AtomicU32>,
        live_reduction_bits: Arc<Vec<AtomicU32>>,
        live_detector_bits: Arc<Vec<AtomicU32>>,
        live_sat_level_bits: Arc<Vec<AtomicU32>>,
        analyzer: Arc<AnalyzerShared>,
        audition: Arc<AuditionState>,
    ) -> Self {
        let bins = ANALYZER_FFT_SIZE / 2 + 1;
        // Fresh editor: listening modes always start off; analyzer toggles/range load from
        // persisted state.
        let analyzer_on = params.analyzer_io();
        let analyzer_ext_on = params.analyzer_ext();
        let analyzer_range_db = params.analyzer_range_db();
        analyzer
            .enabled
            .store(analyzer_on || analyzer_ext_on, Ordering::Relaxed);
        audition.clear();
        Self {
            params,
            sample_rate_bits,
            latency_bits,
            live_reduction_bits,
            live_detector_bits,
            live_sat_level_bits,
            detector_smooth: [[LEVEL_FLOOR_DB as f32; MAX_DYN_INSTANCES]; NUM_BANDS],
            sat_smooth: [[LEVEL_FLOOR_DB as f32; 2]; NUM_BANDS],
            meter_smooth_last: None,
            gui_context: None,
            selected: None,
            drag: None,
            drag_origin: None,
            menu_band: None,
            db_range: 12.0,
            graph_rect: None,
            analyzer,
            audition,
            analyzer_on,
            analyzer_ext_on,
            analyzer_range_db,
            phase_view: false,
            delta: false,
            solo_on: false,
            audition_on: false,
            sidechain_custom: [[false; MAX_DYN_INSTANCES]; NUM_BANDS],
            sidechain_eq_editor: None,
            sidechain_eq_selected: 0,
            mods: UiMods::default(),
            settings_tab: SettingsTab::Visualizer,
            band_list_fixed: false,
            last_min_size_request: None,
            undersized_since: None,
            last_zoom: 1.0,
            curves: graph::CurveCache::default(),
            an_raw_l: vec![0.0; ANALYZER_FFT_SIZE],
            an_raw_r: vec![0.0; ANALYZER_FFT_SIZE],
            an_fft: vec![eq_core::C::ZERO; ANALYZER_FFT_SIZE],
            an_tmp_l: vec![-120.0; bins],
            an_tmp_r: vec![-120.0; bins],
            an_db_in: vec![-120.0; bins],
            an_db_out: vec![-120.0; bins],
            an_db_ext: vec![-120.0; bins],
            an_vals_in: vec![0.0; bins],
            an_vals_out: vec![0.0; bins],
            an_vals_ext: vec![0.0; bins],
            an_smooth_in: vec![-80.0; bins],
            an_smooth_out: vec![-80.0; bins],
            an_smooth_ext: vec![-80.0; bins],
            an_smooth_key: None,
            an_weight_db: vec![0.0; bins],
            an_prefix: vec![0.0; bins + 1],
            an_freqs: vec![0.0; bins],
            an_x: vec![0.0; bins],
            an_last_time: None,
        }
    }

    pub(super) fn analyzer_visible(&self) -> bool {
        self.analyzer_on || self.analyzer_ext_on
    }

    fn sync_analyzer_enabled(&self) {
        self.analyzer
            .enabled
            .store(self.analyzer_visible(), Ordering::Relaxed);
    }

    fn sample_rate(&self) -> f64 {
        f32::from_bits(self.sample_rate_bits.load(Ordering::Relaxed)).clamp(8_000.0, 768_000.0)
            as f64
    }

    fn latency_samples(&self) -> u32 {
        self.latency_bits.load(Ordering::Relaxed)
    }

    fn live_instance_reduction(&self, band: usize, instance: usize) -> f64 {
        self.live_reduction_bits
            .get(band * MAX_DYN_INSTANCES + instance)
            .map(|a| f32::from_bits(a.load(Ordering::Relaxed)) as f64)
            .unwrap_or(0.0)
    }

    /// UI-smoothed effective detector level in dB of one dynamics instance.
    fn smoothed_instance_detector_db(&self, band: usize, instance: usize) -> f32 {
        self.detector_smooth[band][instance]
    }

    /// UI-smoothed base-rate input level in dBFS of a band's pre- or post-saturator.
    fn smoothed_sat_input_db(&self, band: usize, pre: bool) -> f32 {
        self.sat_smooth[band][usize::from(!pre)]
    }

    /// Advance the live meter smoothing once per editor frame.
    fn advance_meter_smoothing(&mut self) {
        let now = std::time::Instant::now();
        let dt_ms = match self.meter_smooth_last {
            Some(t) => (now - t).as_secs_f32() * 1000.0,
            None => 1000.0 / 60.0,
        };
        self.meter_smooth_last = Some(now);
        let dt_ms = dt_ms.clamp(0.1, 200.0);
        let attack_a = 1.0 - (-dt_ms / LIVE_METER_ATTACK_MS).exp();
        let release_a = 1.0 - (-dt_ms / LIVE_METER_RELEASE_MS).exp();
        for (band, states) in self.detector_smooth.iter_mut().enumerate() {
            for (instance, state) in states.iter_mut().enumerate() {
                let index = band * MAX_DYN_INSTANCES + instance;
                let target = self
                    .live_detector_bits
                    .get(index)
                    .map(|a| f32::from_bits(a.load(Ordering::Relaxed)))
                    .unwrap_or(LEVEL_FLOOR_DB as f32);
                smooth_db_curve(&[target], std::slice::from_mut(state), attack_a, release_a);
            }
        }
        for (band, states) in self.sat_smooth.iter_mut().enumerate() {
            for (slot, state) in states.iter_mut().enumerate() {
                let index = band * 2 + slot;
                let target = self
                    .live_sat_level_bits
                    .get(index)
                    .map(|a| f32::from_bits(a.load(Ordering::Relaxed)))
                    .unwrap_or(LEVEL_FLOOR_DB as f32);
                smooth_db_curve(&[target], std::slice::from_mut(state), attack_a, release_a);
            }
        }
    }

    /// Total live dynamics reduction `R` in dB across all instances of `band`.
    fn live_reduction(&self, band: usize) -> f64 {
        (0..MAX_DYN_INSTANCES)
            .map(|instance| self.live_instance_reduction(band, instance))
            .sum()
    }

    /// Number of enabled bands.
    fn active_band_count(&self) -> usize {
        (0..NUM_BANDS)
            .filter(|&i| self.params.bands[i].is_enabled())
            .count()
    }

    /// The focused band, if it is enabled. Solo and audition are locked to this band.
    fn focused_enabled_band(&self) -> Option<usize> {
        self.selected
            .filter(|&i| i < NUM_BANDS && self.params.bands[i].is_enabled())
    }

    /// Mark bands enabled from outside the UI (e.g. host automation) as used so they show up.
    /// Must run before interaction/drawing only: editing a parameter through `ParamSetter` is
    /// queued to the host and its new value is not visible in the parameter until a later audio
    /// cycle, so a band removed this frame would otherwise look "enabled but unused" and be
    /// marked used again (leaving it behind as a greyed-out disabled band).
    fn reconcile_used_flags(&mut self) {
        for b in &self.params.bands {
            if b.is_enabled() && !b.is_used() {
                b.set_used(true);
            }
        }
    }

    /// Reconcile the transient listening modes with the current focus and publish them to the
    /// audio thread.
    ///
    /// Solo and audition are locked to the focused band (switching focus moves them with it, as
    /// long as the new band is a valid target). Audition is mutually exclusive with both Solo and
    /// Delta; Solo + Delta remain combinable and mean the focused band's added signal, while
    /// Delta without Solo is the global (all bands) delta. Audition is not available for tilt.
    fn sync_listening_state(&mut self) {
        let focused = self.focused_enabled_band();
        // Solo is only meaningful with at least two active bands.
        if self.active_band_count() <= 1 || focused.is_none() {
            self.solo_on = false;
        }
        let focused_is_tilt =
            focused.is_some_and(|i| self.params.bands[i].kind().to_core() == BandKind::Tilt);
        if focused.is_none() || focused_is_tilt {
            self.audition_on = false;
        }
        if self.audition_on {
            self.solo_on = false;
            self.delta = false;
        }
        // Publish the single listening mode. After the checks above: Audition excludes Solo and
        // Delta, Solo/Audition require a valid focused band, and Delta without Solo is the global
        // processed-minus-dry delta.
        let mode = match focused {
            Some(band) if self.audition_on => ListenMode::Audition(band as u8),
            Some(band) if self.solo_on => {
                if self.delta {
                    ListenMode::SoloDelta(band as u8)
                } else {
                    ListenMode::Solo(band as u8)
                }
            }
            _ if self.delta && !self.audition_on && !self.solo_on => ListenMode::Delta,
            _ => ListenMode::Off,
        };
        self.audition.set(mode);
    }

    /// Whether a switched-off band should still be shown (greyed, draggable) in the graph/list:
    /// the persisted "used" flag is 1 between band added and band deleted. Untouched slots stay
    /// hidden.
    fn disabled_band_visible(&self, i: usize) -> bool {
        self.params.bands[i].is_used()
    }

    /// Remove band `i`: reset every one of its parameters to the slot default and clear any UI
    /// state pointing at it (selection, drag, context menu). Listening modes locked to it are
    /// cleared by `sync_listening_state`.
    fn remove_band(&mut self, setter: &ParamSetter, i: usize) {
        reset_band(setter, &self.params.bands[i], i);
        if self.selected == Some(i) {
            self.selected = None;
        }
        if self.drag == Some(i) {
            self.drag = None;
            self.drag_origin = None;
        }
        if self.menu_band == Some(i) {
            self.menu_band = None;
        }
        self.sidechain_custom[i] = [false; MAX_DYN_INSTANCES];
        if self
            .sidechain_eq_editor
            .is_some_and(|target| target.band == i)
        {
            self.sidechain_eq_editor = None;
        }
    }

    /// Validate the sidechain EQ editor target against the current parameters. Only wideband and
    /// external contributors have a sidechain EQ; close the editor if its target disappeared
    /// (e.g. the dynamics instance was removed or the band was switched off).
    fn validate_sidechain_eq_editor(&mut self) {
        let Some(target) = self.sidechain_eq_editor else {
            return;
        };
        let valid = target.band < NUM_BANDS
            && target.instance < MAX_DYN_INSTANCES
            && matches!(target.source, SC_SRC_FULL | SC_SRC_EXT)
            && self.params.bands[target.band].is_enabled()
            && self.params.bands[target.band].dynamics[target.instance].is_present()
            && self.params.bands[target.band].dynamics[target.instance]
                .sc_entry(target.section, target.source)
                .present;
        if !valid {
            self.sidechain_eq_editor = None;
        }
    }

    /// Create a band from a zone ghost in the first inactive slot.
    fn create_band(&mut self, core: &CoreBandParams, setter: &ParamSetter) -> bool {
        // Prefer an untouched inactive slot so a configured (greyed-out) disabled band is not
        // overwritten by a double-click on empty graph space.
        let idx = (0..NUM_BANDS)
            .find(|&i| !self.params.bands[i].is_enabled() && !self.disabled_band_visible(i))
            .or_else(|| (0..NUM_BANDS).find(|&i| !self.params.bands[i].is_enabled()));
        let Some(idx) = idx else {
            return false;
        };
        let b = &self.params.bands[idx];
        apply_core(setter, b, core);
        b.set_enabled(true);
        b.set_used(true);
        self.selected = Some(idx);
        true
    }

    /// Read the current viewport size as egui sees it (logical points). If the host has resized
    /// below the minimum, ask it for the missing axis back at the minimum size.
    fn request_minimum_window_size(&mut self, ctx: &egui::Context, frame: &mut Frame) {
        let current = ctx.content_rect().size();
        let min = Vec2::new(MIN_WINDOW_SIZE.0, MIN_WINDOW_SIZE.1);
        let Some(target) = min_size_request(current, min) else {
            self.last_min_size_request = None;
            self.undersized_since = None;
            return;
        };
        let now = std::time::Instant::now();
        let stable_since = match self.undersized_since {
            Some((last, since)) if sizes_close(last, current) => since,
            _ => {
                self.undersized_since = Some((current, now));
                ctx.request_repaint_after(MIN_SIZE_SETTLE);
                return;
            }
        };
        let stable_for = now.saturating_duration_since(stable_since);
        if stable_for < MIN_SIZE_SETTLE {
            ctx.request_repaint_after(MIN_SIZE_SETTLE - stable_for);
            return;
        }
        if let Some((last_current, last_target, sent_at)) = self.last_min_size_request
            && sizes_close(last_current, current)
            && sizes_close(last_target, target)
        {
            let elapsed = now.saturating_duration_since(sent_at);
            if elapsed < MIN_SIZE_RETRY {
                ctx.request_repaint_after(MIN_SIZE_RETRY - elapsed);
                return;
            }
        }
        // A zoom-aware ResizeHint in nice-plug-egui would let the host enforce the scaled minimum
        // directly. Until we get that, this is our ugly fallback.
        request_host_window_size(frame, target * ctx.zoom_factor());
        self.last_min_size_request = Some((current, target, now));
        ctx.request_repaint_after(MIN_SIZE_RETRY);
    }

    /// Resize grip at the bottom-right corner. It clamps to the minimum in egui points and asks
    /// the host for the resulting host-logical size.
    fn draw_resize_grip(&self, ui: &mut egui::Ui, frame: &mut Frame) {
        const GRIP_ID: &str = "editor_resize_grip";
        let viewport = ui.clip_rect();
        let corner = Rect::from_min_size(viewport.max - Vec2::splat(16.0), Vec2::splat(16.0));
        let response = ui.interact(corner, egui::Id::unique(GRIP_ID), egui::Sense::drag());
        let state_id = egui::Id::unique((GRIP_ID, "drag_start"));
        if response.dragged() {
            if let Some(delta) = response.total_drag_delta() {
                let start = ui.data_mut(|data| {
                    *data.get_persisted_mut_or_insert_with(state_id, || viewport.max.to_vec2())
                });
                let min = Vec2::new(MIN_WINDOW_SIZE.0, MIN_WINDOW_SIZE.1);
                let desired = (start + delta).max(min);
                request_host_window_size(frame, desired * ui.ctx().zoom_factor());
            }
        } else if response.drag_stopped() {
            ui.data_mut(|data| data.remove::<Vec2>(state_id));
        }
        paint_resize_corner(ui, &response);
    }

    fn draw_editor(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
        self.advance_meter_smoothing();
        // Header with a small margin from the view border; the sidebar and graph share the same
        // top margin so their contents start on the same line.
        egui::Frame::new()
            .inner_margin(egui::Margin {
                left: 8,
                right: 8,
                top: 8,
                bottom: 2,
            })
            .show(ui, |ui| self.draw_toolbar(ui, gui_context));
        let panel_margin = egui::Margin::same(PANEL_MARGIN);
        let sidebar_max = sidebar_max_width(ui.available_width());
        egui::Panel::right("band_panel")
            .resizable(true)
            .default_size(SIDEBAR_DEFAULT_WIDTH)
            .size_range(SIDEBAR_MIN_WIDTH..=sidebar_max)
            .frame(egui::Frame::new().inner_margin(panel_margin))
            .show(ui, |ui| {
                self.draw_side_panel(ui, gui_context);
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(panel_margin))
            .show(ui, |ui| self.draw_graph(ui, gui_context));
        let any_dynamics = (0..NUM_BANDS)
            .any(|i| self.params.bands[i].is_enabled() && self.params.bands[i].any_dynamics_on());
        // Publish button clicks made this frame and clear modes whose target became invalid.
        self.sync_listening_state();
        if any_dynamics || self.analyzer_visible() {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(33));
        }
        release_transient_focus(ui.ctx());
    }
}

/// One-pole attack/release smoothing step for dB curves and scalar level readouts.
pub(super) fn smooth_db_curve(vals: &[f32], state: &mut [f32], attack: f32, release: f32) {
    for (target, s) in vals.iter().zip(state.iter_mut()) {
        let a = if *target > *s { attack } else { release };
        *s += (*target - *s) * a;
    }
}

/// Upper bound for the sidebar's outer width at the current window width: the graph must keep
/// its minimum width even when the sidebar is dragged as wide as possible.
fn sidebar_max_width(available_width: f32) -> f32 {
    (available_width - MIN_GRAPH_WIDTH - 2.0 * PANEL_MARGIN_SIZE)
        .clamp(SIDEBAR_MIN_WIDTH, SIDEBAR_MAX_WIDTH)
}

/// Requested viewport size when either axis is below `min`, leaving the other axis unchanged.
fn min_size_request(current: Vec2, min: Vec2) -> Option<Vec2> {
    const TOLERANCE: f32 = 0.5;
    let mut target = current;
    if current.x + TOLERANCE < min.x {
        target.x = min.x;
    }
    if current.y + TOLERANCE < min.y {
        target.y = min.y;
    }
    (target != current).then_some(target)
}

fn sizes_close(a: Vec2, b: Vec2) -> bool {
    (a.x - b.x).abs() < 0.5 && (a.y - b.y).abs() < 0.5
}

/// Ask the host to resize the editor window. `host_logical` is in the host's logical units
/// (egui points multiplied by the zoom factor).
fn request_host_window_size(frame: &Frame, host_logical: Vec2) {
    let size = BaseviewSize::Logical(LogicalSize::new(
        host_logical.x as f64,
        host_logical.y as f64,
    ));
    let _ = frame.baseview_window().request_resize(size);
}

impl NiceEguiApp for EqUi {
    fn build(
        &mut self,
        egui_ctx: egui::Context,
        nice_gui_ctx: GuiContext,
        _frame: &mut Frame,
    ) -> Result<(), nice_plug_egui::baseview::HandlerError> {
        egui_ctx.all_styles_mut(|style| {
            // Subtler hover border than egui's default gray(150).
            style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_gray(96));
            style.visuals.widgets.active.bg_stroke = Stroke::new(1.0, Color32::from_gray(120));
            // Labels and hints are not selectable text.
            style.interaction.selectable_labels = false;
            style.interaction.multi_widget_text_select = false;
            style.visuals.widgets.active.corner_radius = 3.0.into();
            style.visuals.widgets.hovered.corner_radius = 3.0.into();
            style.visuals.widgets.inactive.corner_radius = 2.0.into();
        });
        // Scale changes go through the fixed presets in Appearance; egui's built-in shortcuts
        // step by 10% over a much wider range.
        egui_ctx.options_mut(|options| options.zoom_with_keyboard = false);
        self.gui_context = Some(nice_gui_ctx);
        Ok(())
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut Frame) {
        let Some(gui_context) = self.gui_context.clone() else {
            return;
        };
        let zoom = ui.ctx().zoom_factor();
        if (zoom - self.last_zoom).abs() > 0.001 {
            self.last_zoom = zoom;
            self.last_min_size_request = None;
            self.undersized_since = None;
        } else {
            self.request_minimum_window_size(ui.ctx(), frame);
        }
        self.mods = UiMods::from_ui(ui);
        self.reconcile_used_flags();
        self.sync_listening_state();
        self.validate_sidechain_eq_editor();
        self.draw_editor(ui, &gui_context);
        self.draw_resize_grip(ui, frame);
    }
}

impl Drop for EqUi {
    fn drop(&mut self) {
        // Listening/analyzer modes are transient: never leave them active after the editor closes.
        self.analyzer.enabled.store(false, Ordering::Relaxed);
        self.audition.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{BandKindParam, BandParamSet};
    use nice_plug::prelude::*;

    #[test]
    fn minimum_window_keeps_half_the_initial_graph() {
        struct MockCtx;
        impl GuiContextInner for MockCtx {
            fn plugin_api(&self) -> PluginApi {
                PluginApi::Clap
            }
            unsafe fn raw_begin_set_parameter(&self, _param: ParamPtr) {}
            unsafe fn raw_set_parameter_normalized(&self, _param: ParamPtr, _normalized: f32) {}
            unsafe fn raw_end_set_parameter(&self, _param: ParamPtr) {}
            fn get_state(&self) -> PluginState {
                unimplemented!("not needed for layout")
            }
            fn set_state(&self, _state: PluginState) {}
            fn request_restart(&self) {}
        }

        fn graph_rect_at(size: Vec2) -> Rect {
            let params = Arc::new(EqParams::default());
            let mut ui_state = EqUi::new(
                params,
                Arc::new(AtomicU32::new(48_000.0f32.to_bits())),
                Arc::new(AtomicU32::new(0)),
                Arc::new((0..NUM_BANDS).map(|_| AtomicU32::new(0)).collect()),
                Arc::new(
                    (0..NUM_BANDS * MAX_DYN_INSTANCES)
                        .map(|_| AtomicU32::new(0))
                        .collect(),
                ),
                Arc::new((0..NUM_BANDS * 2).map(|_| AtomicU32::new(0)).collect()),
                Arc::new(AnalyzerShared::new()),
                Arc::new(AuditionState::new()),
            );
            let gui_context = GuiContext::new(Arc::new(MockCtx));
            ui_state.gui_context = Some(gui_context.clone());
            let ctx = egui::Context::default();
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, size)),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| ui_state.draw_editor(ui, &gui_context));
            output.textures_delta.clear();
            ui_state.graph_rect.expect("graph drawn")
        }

        let initial = graph_rect_at(Vec2::new(INITIAL_WINDOW_SIZE.0, INITIAL_WINDOW_SIZE.1));
        let minimum = graph_rect_at(Vec2::new(MIN_WINDOW_SIZE.0, MIN_WINDOW_SIZE.1));
        assert!(
            minimum.width() >= initial.width() * 0.5 - 0.5,
            "initial graph {} wide, minimum graph {} wide",
            initial.width(),
            minimum.width()
        );
        assert!(
            minimum.height() >= initial.height() * 0.5 - 0.5,
            "initial graph {} tall, minimum graph {} tall",
            initial.height(),
            minimum.height()
        );
    }

    #[test]
    fn minimum_size_request_only_raises_undersized_axes() {
        let min = Vec2::new(698.0, 345.0);
        assert_eq!(min_size_request(Vec2::new(900.0, 500.0), min), None);
        assert_eq!(
            min_size_request(Vec2::new(600.0, 500.0), min),
            Some(Vec2::new(698.0, 500.0))
        );
        assert_eq!(
            min_size_request(Vec2::new(900.0, 300.0), min),
            Some(Vec2::new(900.0, 345.0))
        );
        assert_eq!(min_size_request(Vec2::new(600.0, 300.0), min), Some(min));
        assert_eq!(
            min_size_request(Vec2::new(698.2, 345.2), min),
            None,
            "sub-pixel rounding must not trigger a resize"
        );
    }

    #[test]
    fn used_flag_tracks_band_added_to_band_deleted() {
        let b = BandParamSet::new(0);
        assert!(!b.is_used(), "fresh slots are unused");
        b.set_used(true);
        assert!(b.is_used());
        // Persisted state round-trips the flag.
        let fields = b.serialize_fields();
        let restored = BandParamSet::new(0);
        restored.deserialize_fields(&fields);
        assert!(restored.is_used());
    }

    #[test]
    fn removing_a_band_clears_used_flag_and_reconcile_tracks_enabled() {
        use nice_plug::context::gui::GuiContextInner;
        use nice_plug::prelude::{ParamPtr, PluginApi, PluginState};

        struct MockCtx;
        impl GuiContextInner for MockCtx {
            fn plugin_api(&self) -> PluginApi {
                PluginApi::Clap
            }
            unsafe fn raw_begin_set_parameter(&self, _param: ParamPtr) {}
            unsafe fn raw_set_parameter_normalized(&self, _param: ParamPtr, _normalized: f32) {}
            unsafe fn raw_end_set_parameter(&self, _param: ParamPtr) {}
            fn get_state(&self) -> PluginState {
                unimplemented!("not needed for band removal")
            }
            fn set_state(&self, _state: PluginState) {}
            fn request_restart(&self) {}
        }

        let params = EqParams::default();
        params.bands[0].set_enabled(true);
        params.bands[0].set_used(true);
        let params = Arc::new(params);
        let mut ui = EqUi::new(
            params.clone(),
            Arc::new(AtomicU32::new(48_000.0f32.to_bits())),
            Arc::new(AtomicU32::new(0)),
            Arc::new((0..NUM_BANDS).map(|_| AtomicU32::new(0)).collect()),
            Arc::new(
                (0..NUM_BANDS * MAX_DYN_INSTANCES)
                    .map(|_| AtomicU32::new(0))
                    .collect(),
            ),
            Arc::new((0..NUM_BANDS * 2).map(|_| AtomicU32::new(0)).collect()),
            Arc::new(AnalyzerShared::new()),
            Arc::new(AuditionState::new()),
        );

        let ctx = MockCtx;
        let setter = ParamSetter::new(&ctx);
        ui.remove_band(&setter, 0);
        assert!(!params.bands[0].is_used(), "remove clears the used flag");
        ui.sync_listening_state();
        assert!(
            !params.bands[0].is_used(),
            "removed band stayed marked used"
        );

        // Reconcile marks enabled bands as used and leaves disabled ones hidden.
        let params = EqParams::default();
        params.bands[0].set_enabled(false);
        params.bands[1].set_enabled(true);
        let params = Arc::new(params);
        let mut ui = EqUi::new(
            params.clone(),
            Arc::new(AtomicU32::new(48_000.0f32.to_bits())),
            Arc::new(AtomicU32::new(0)),
            Arc::new((0..NUM_BANDS).map(|_| AtomicU32::new(0)).collect()),
            Arc::new(
                (0..NUM_BANDS * MAX_DYN_INSTANCES)
                    .map(|_| AtomicU32::new(0))
                    .collect(),
            ),
            Arc::new((0..NUM_BANDS * 2).map(|_| AtomicU32::new(0)).collect()),
            Arc::new(AnalyzerShared::new()),
            Arc::new(AuditionState::new()),
        );
        ui.reconcile_used_flags();
        assert!(!params.bands[0].is_used());
        assert!(!ui.disabled_band_visible(0));
        assert!(params.bands[1].is_used());
    }

    #[test]
    fn listening_modes_are_locked_to_focus_and_mutually_exclusive() {
        let make_ui = |enabled: [bool; 3]| -> (EqUi, Arc<EqParams>, Arc<AuditionState>) {
            let params = EqParams::default();
            for (i, kind) in [
                BandKindParam::Bell,
                BandKindParam::Bell,
                BandKindParam::Tilt,
            ]
            .into_iter()
            .enumerate()
            {
                params.bands[i].set_enabled(enabled[i]);
                params.bands[i].set_kind(kind);
            }
            let params = Arc::new(params);
            let audition = Arc::new(AuditionState::new());
            let ui = EqUi::new(
                params.clone(),
                Arc::new(AtomicU32::new(48_000.0f32.to_bits())),
                Arc::new(AtomicU32::new(0)),
                Arc::new((0..NUM_BANDS).map(|_| AtomicU32::new(0)).collect()),
                Arc::new(
                    (0..NUM_BANDS * MAX_DYN_INSTANCES)
                        .map(|_| AtomicU32::new(0))
                        .collect(),
                ),
                Arc::new((0..NUM_BANDS * 2).map(|_| AtomicU32::new(0)).collect()),
                Arc::new(AnalyzerShared::new()),
                audition.clone(),
            );
            (ui, params, audition)
        };
        let (mut ui, _params, audition) = make_ui([true, true, true]);

        // Solo + delta are combinable and locked to the focused band; switching focus moves solo.
        ui.selected = Some(0);
        ui.solo_on = true;
        ui.delta = true;
        ui.sync_listening_state();
        assert_eq!(audition.get(), ListenMode::SoloDelta(0));

        ui.selected = Some(1);
        ui.sync_listening_state();
        assert!(ui.solo_on, "solo follows the focused band");
        assert_eq!(audition.get(), ListenMode::SoloDelta(1));

        // Audition is exclusive with both solo and delta.
        ui.audition_on = true;
        ui.sync_listening_state();
        assert!(ui.audition_on);
        assert!(!ui.solo_on && !ui.delta, "audition clears solo and delta");
        assert_eq!(audition.get(), ListenMode::Audition(1));

        // Audition follows focus too, but is unavailable for tilt (button hidden, state cleared).
        ui.selected = Some(2);
        ui.sync_listening_state();
        assert!(!ui.audition_on);
        assert_eq!(audition.get(), ListenMode::Off);

        // Delta without solo is the global delta; with solo it is the focused band's delta.
        ui.selected = Some(0);
        ui.delta = true;
        ui.solo_on = false;
        ui.sync_listening_state();
        assert_eq!(audition.get(), ListenMode::Delta);
        ui.solo_on = true;
        ui.sync_listening_state();
        assert_eq!(audition.get(), ListenMode::SoloDelta(0));

        // Solo needs at least two active bands.
        let (mut ui1, _p1, audition1) = make_ui([true, false, false]);
        ui1.selected = Some(0);
        ui1.solo_on = true;
        ui1.sync_listening_state();
        assert!(!ui1.solo_on, "solo clears when only one band is active");
        assert_eq!(audition1.get(), ListenMode::Off);
    }

    #[test]
    fn visualizer_defaults_to_analyzer_on_and_phase_off() {
        let analyzer = Arc::new(AnalyzerShared::new());
        let ui = EqUi::new(
            Arc::new(EqParams::default()),
            Arc::new(AtomicU32::new(48_000.0f32.to_bits())),
            Arc::new(AtomicU32::new(0)),
            Arc::new((0..NUM_BANDS).map(|_| AtomicU32::new(0)).collect()),
            Arc::new(
                (0..NUM_BANDS * MAX_DYN_INSTANCES)
                    .map(|_| AtomicU32::new(0))
                    .collect(),
            ),
            Arc::new((0..NUM_BANDS * 2).map(|_| AtomicU32::new(0)).collect()),
            analyzer.clone(),
            Arc::new(AuditionState::new()),
        );
        assert!(ui.analyzer_on, "analyzer starts enabled");
        assert_eq!(
            ui.analyzer_range_db, 80.0,
            "default analyzer floor is −80 dBFS"
        );
        assert!(!ui.phase_view, "phase overlay starts hidden");
        assert!(
            analyzer.enabled.load(Ordering::Relaxed),
            "audio-thread analyzer capture starts enabled too"
        );
        drop(ui);
        assert!(
            !analyzer.enabled.load(Ordering::Relaxed),
            "closing the editor turns analyzer capture off"
        );
    }
}
