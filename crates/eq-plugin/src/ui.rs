//! egui editor: interactive magnitude graph, focused-band editor (Filter / Dynamics / Saturation
//! tabs), phase engine popout, active-band list, analyzer overlay and Solo/Delta listening.
//!
//! Enum-like controls are rows of abbreviated text buttons (the original dropdown label is in
//! each button's tooltip; icons replace the text later). Slope keeps a dropdown surrounded by
//! previous/next arrows. Sliders reset to their default on double-click, and keyboard focus is
//! surrendered unless a slider's number field is being edited so host shortcuts keep working.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use egui::{Align2, Color32, CursorIcon, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use eq_core::params::{F_MAX, F_MIN, GAIN_MAX_DB, Q_MAX, Q_MIN, TILT_MAX_GAIN_DB};
use eq_core::{
    audition_design, depth_from_reduction, design_band, effective_tilt_db_oct, effective_value_db, BandKind,
    BandParams as CoreBandParams, NEUTRAL_Q,
};
use nice_plug::context::gui::{GuiContext, ParamSetter};
use nice_plug::prelude::*;
use nice_plug_egui::{Frame, NiceEguiApp};

use crate::analyzer::{spectrum_db, AnalyzerShared, AuditionState, ListenMode, ANALYZER_FFT_SIZE};
use crate::params::{
    BandKindParam, BandParamSet, DetectorParam, DynamicsModeParam, EqParams, KernelPresetParam, OversampleParam, PhaseModeParam,
    SaturationKindParam, ShapeParam, WeightingParam, NUM_BANDS,
};

/// Fraction of the graph height (from the bottom) that acts as the HP/LP hot strip.
const BOTTOM_STRIP: f32 = 0.22;
/// Fraction of the graph width on each side that acts as the shelf zone.
const SIDE_ZONE: f32 = 0.3;
/// Whether the Filter tab shows the Q slider: order-1 LP/HP and shelves are a single real pole
/// with no resonance control, and tilt has no Q. Bell keeps Q at every order.
fn q_control_visible(kind: BandKind, order: i32) -> bool {
    kind.uses_q() && !(order == 1 && kind != BandKind::Bell)
}

/// Handle hit radius in pixels.
const HANDLE_HIT_RADIUS: f32 = 14.0;
/// Drawn handle radius (normal / selected or hovered).
const HANDLE_RADIUS: f32 = 8.0;
const HANDLE_RADIUS_ACTIVE: f32 = 9.5;

const COL_BG: Color32 = Color32::from_rgb(22, 24, 28);
const COL_GRID: Color32 = Color32::from_rgb(44, 48, 55);
const COL_GRID_STRONG: Color32 = Color32::from_rgb(70, 76, 86);
const COL_TEXT: Color32 = Color32::from_rgb(150, 156, 166);
const COL_OVERALL: Color32 = Color32::from_rgb(240, 242, 246);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Zone {
    LowPass,
    HighPass,
    LowShelf,
    HighShelf,
    Bell,
}

impl Zone {
    fn kind(self) -> BandKind {
        match self {
            Zone::LowPass => BandKind::LowPass,
            Zone::HighPass => BandKind::HighPass,
            Zone::LowShelf => BandKind::LowShelf,
            Zone::HighShelf => BandKind::HighShelf,
            Zone::Bell => BandKind::Bell,
        }
    }

    fn label(self) -> &'static str {
        self.kind().label()
    }

    /// Hover-ghost / freshly created band parameters for this zone at the cursor position.
    fn params(self, freq: f64, gain_db: f64) -> CoreBandParams {
        let kind = self.kind();
        CoreBandParams {
            kind,
            freq,
            gain_db: match kind {
                BandKind::Bell | BandKind::LowShelf | BandKind::HighShelf => gain_db.clamp(-(GAIN_MAX_DB as f64), GAIN_MAX_DB as f64),
                _ => 0.0,
            },
            q: NEUTRAL_Q,
            slope_db_oct: kind.default_slope_db_oct(),
        }
        .clamped()
    }
}

fn post_sat_warning(b: &BandParamSet) -> Option<&'static str> {
    if b.sat_post_type() == SaturationKindParam::Off || b.phase() == PhaseModeParam::Linear {
        return None;
    }
    let core = b.to_core();
    match core.kind {
        BandKind::Bell => None,
        BandKind::LowPass | BandKind::HighPass => Some(
            "Post-saturation on a minimum-phase LP/HP can sag or notch where the filter's full phase passes 180° at a matching drive level. Usable, but check the result; linear phase is immune.",
        ),
        BandKind::LowShelf | BandKind::HighShelf => {
            let risky = core.order() >= 3 || core.q > 1.0 || core.gain_db.abs() >= 6.0;
            if risky {
                Some(
                    "Post-saturation on a steep, high-Q or large-gain minimum-phase shelf can sag or notch when the 180° phase crossing sits at a matching magnitude. Usable, but check the result; linear phase is immune.",
                )
            } else {
                None
            }
        }
        BandKind::Tilt => Some(
            "Post-saturation on a minimum-phase tilt can interact with its phase rotation around the pivot; check the result. Linear phase is immune.",
        ),
    }
}

/// Fixed-width label column shared by the control rows so the controls line up even for long
/// labels.
const LABEL_COL_WIDTH: f32 = 80.0;
/// Fixed-width, right-aligned value column for slider rows.
const VALUE_COL_WIDTH: f32 = 72.0;

/// Display precision class for slider values.
#[derive(Clone, Copy)]
enum Precision {
    /// Frequency / dB / timing / ratio / mix: 0.01 below 100, 0.1 for 100..1000, 1 above.
    General,
    /// Q: 0.001 below 1, 0.01 above.
    Q,
}

fn display_decimals(precision: Precision, value: f32) -> usize {
    let a = value.abs();
    match precision {
        Precision::General => {
            if a < 100.0 {
                2
            } else if a < 1000.0 {
                1
            } else {
                0
            }
        }
        Precision::Q => {
            if a < 1.0 {
                3
            } else {
                2
            }
        }
    }
}

fn label_cell(ui: &mut egui::Ui, label: &str) {
    // Allocate the full column width and paint the label directly: child-UI helpers shrink the
    // allocated space to the text width, which would shift the slider rail left for short labels.
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(LABEL_COL_WIDTH, ui.spacing().interact_size.y),
        Sense::hover(),
    );
    let font = egui::TextStyle::Body.resolve(ui.style());
    let color = if ui.is_enabled() {
        ui.visuals().text_color()
    } else {
        ui.visuals().text_color().gamma_multiply(0.5)
    };
    ui.painter().text(
        Pos2::new(rect.left(), rect.center().y),
        Align2::LEFT_CENTER,
        label,
        font,
        color,
    );
}

/// One option of a [`choice_row`]: value, abbreviated button label, full tooltip text.
type Choice<T> = (T, &'static str, &'static str);

/// Build the option list for [`choice_row`] from an enum's values: abbreviated button labels now,
/// with the original full labels in tooltips (icons replace the text later).
fn choices<T: Copy>(
    values: impl IntoIterator<Item = T>,
    short: fn(T) -> &'static str,
    full: fn(T) -> &'static str,
) -> Vec<Choice<T>> {
    values.into_iter().map(|v| (v, short(v), full(v))).collect()
}

/// Row of side-by-side selectable text buttons for an enum-like control. Returns the newly picked
/// value when the user selects a different option than `current`; each button's tooltip is the
/// full label of the replaced dropdown.
fn choice_row<T: Copy + PartialEq>(ui: &mut egui::Ui, label: &str, current: T, options: &[Choice<T>]) -> Option<T> {
    let mut picked = None;
    ui.horizontal(|ui| {
        label_cell(ui, label);
        for &(value, short, tip) in options {
            let selected = value == current;
            if toggle_button(ui, selected, short).on_hover_text(tip).clicked() && !selected {
                picked = Some(value);
            }
        }
    });
    picked
}

/// One step along the slope ladder with wraparound (`dir` = −1 previous, +1 next). Unknown
/// `current` values start from the first ladder step.
fn step_slope(options: &[f64], current: f64, dir: i32) -> f64 {
    if options.is_empty() {
        return current;
    }
    let n = options.len() as i32;
    let idx = options.iter().position(|s| (s - current).abs() < 1e-6).unwrap_or(0) as i32;
    options[(idx + dir).rem_euclid(n) as usize]
}

/// Selectable graph dB ranges (symmetric around 0 dB).
const DB_RANGES: [f32; 4] = [12.0, 18.0, 24.0, 36.0];

/// Compact step-arrow button for cycling a dropdown: square corners, tight left/right padding
/// and tighter spacing to the neighbours placed after it (so the arrow hugs its dropdown).
fn step_arrow(ui: &mut egui::Ui, glyph: &str, tip: &str) -> bool {
    ui.spacing_mut().button_padding.x = 2.0;
    ui.spacing_mut().item_spacing.x = 2.0;
    ui.add(egui::Button::new(glyph).small().corner_radius(0.0))
        .on_hover_text(tip)
        .clicked()
}

/// Lighten a colour towards white by `amount` (0..=1), keeping its alpha.
fn lighten(c: Color32, amount: f32) -> Color32 {
    let lift = |v: u8| (v as f32 + (255.0 - v as f32) * amount).clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(lift(c.r()), lift(c.g()), lift(c.b()), c.a())
}

/// Paint the frame of a selectable button-like widget: selected buttons are blue and get a
/// slightly lighter background on hover; unselected buttons use the normal hover fill/border.
/// Returns the foreground colour for the content.
fn paint_toggle_frame(ui: &egui::Ui, rect: Rect, response: &egui::Response, selected: bool) -> Color32 {
    let enabled = ui.is_enabled();
    let visuals = ui.style().interact_selectable(response, selected);
    let hovered = response.hovered() && enabled;
    let bg = if selected {
        if hovered {
            lighten(ui.visuals().selection.bg_fill, 0.14)
        } else {
            ui.visuals().selection.bg_fill
        }
    } else {
        visuals.weak_bg_fill
    };
    let fg = if !enabled {
        visuals.fg_stroke.color.gamma_multiply(0.5)
    } else {
        visuals.fg_stroke.color
    };
    let painter = ui.painter();
    painter.rect_filled(rect, visuals.corner_radius, bg);
    if visuals.bg_stroke.width > 0.0 {
        painter.rect_stroke(rect, visuals.corner_radius, visuals.bg_stroke, egui::StrokeKind::Inside);
    }
    fg
}

/// Selectable text button matching egui's selectable label look, with the selected+hover
/// background lightening that egui's built-in button does not provide.
fn toggle_button(ui: &mut egui::Ui, selected: bool, text: &str) -> egui::Response {
    let font = egui::TextStyle::Button.resolve(ui.style());
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font, Color32::PLACEHOLDER);
    let padding = ui.spacing().button_padding;
    let size = Vec2::new(
        galley.size().x + 2.0 * padding.x,
        (galley.size().y + 2.0 * padding.y).max(ui.spacing().interact_size.y),
    );
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, selected);
    ui.painter().galley(
        Pos2::new(rect.center().x - galley.size().x / 2.0, rect.center().y - galley.size().y / 2.0),
        galley,
        fg,
    );
    response
}

/// Simplified vector trash-can icon button (replaces the busy emoji glyph).
fn trash_button(ui: &mut egui::Ui) -> egui::Response {
    let height = ui.spacing().interact_size.y;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(26.0, height), Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, false);
    let painter = ui.painter();
    let c = rect.center();
    let stroke = Stroke::new(1.5, fg);
    // Lid with a small handle.
    painter.line_segment([Pos2::new(c.x - 4.5, c.y - 2.8), Pos2::new(c.x + 4.5, c.y - 2.8)], stroke);
    painter.line_segment([Pos2::new(c.x - 1.8, c.y - 2.8), Pos2::new(c.x - 1.8, c.y - 4.6)], stroke);
    painter.line_segment([Pos2::new(c.x + 1.8, c.y - 2.8), Pos2::new(c.x + 1.8, c.y - 4.6)], stroke);
    painter.line_segment([Pos2::new(c.x - 1.8, c.y - 4.6), Pos2::new(c.x + 1.8, c.y - 4.6)], stroke);
    // Body.
    let body = Rect::from_min_max(Pos2::new(c.x - 3.4, c.y - 1.6), Pos2::new(c.x + 3.4, c.y + 5.2));
    painter.rect_stroke(body, 1.0, stroke, egui::StrokeKind::Middle);
    response
}

/// Compact vector headphones icon button (the emoji glyph is too busy at small sizes). Draws a
/// headband arc and two ear cups with egui shapes and paints the same frame as a selectable
/// label (including hover/selected border and background).
fn headphones_button(ui: &mut egui::Ui, selected: bool) -> egui::Response {
    let height = ui.spacing().interact_size.y;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(26.0, height), Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, selected);
    let painter = ui.painter();
    let c = rect.center();
    let r = 5.2f32;
    // Centre the icon's bounding box (headband top to ear-cup bottom) vertically in the button.
    let cy = c.y - 0.1;
    let mut arc = Vec::with_capacity(13);
    for k in 0..=12 {
        let t = std::f64::consts::PI + std::f64::consts::PI * k as f64 / 12.0;
        arc.push(Pos2::new(c.x + r * t.cos() as f32, cy + r * t.sin() as f32));
    }
    painter.add(Shape::line(arc, Stroke::new(1.6, fg)));
    let cup = Vec2::new(3.4, 6.0);
    for sx in [-1.0f32, 1.0] {
        let cup_rect = Rect::from_center_size(Pos2::new(c.x + sx * r, cy + 2.4), cup);
        painter.rect_filled(cup_rect, 1.2, fg);
    }
    response
}

/// Plain min/max bounds of a parameter range (reversed ranges become an ordinary min..=max).
fn range_bounds(range: FloatRange) -> (f32, f32) {
    match range {
        FloatRange::Linear { min, max }
        | FloatRange::Skewed { min, max, .. }
        | FloatRange::SymmetricalSkewed { min, max, .. } => (min, max),
        FloatRange::Reversed(inner) => {
            let (min, max) = range_bounds(*inner);
            (max, min)
        }
    }
}

/// Whether a parameter's range is skewed (slider drags logarithmically, as before).
fn range_is_logarithmic(range: FloatRange) -> bool {
    match range {
        FloatRange::Linear { .. } => false,
        FloatRange::Skewed { .. } | FloatRange::SymmetricalSkewed { .. } => true,
        FloatRange::Reversed(inner) => range_is_logarithmic(*inner),
    }
}

/// One "label + slider" row bound to a float parameter; writes the parameter when changed.
/// Double-clicking the slider resets it to the parameter's default value; `tip` is an optional
/// hover explanation (empty = none).
///
/// The slider bounds and logarithmic dragging are derived from the parameter's own range
/// (`FloatParam::range`), so the editor can never drift from what the host parameter accepts.
fn slider_row(
    ui: &mut egui::Ui,
    label: &str,
    suffix: &str,
    precision: Precision,
    tip: &str,
    setter: &ParamSetter,
    param: &FloatParam,
) {
    let (min, max) = range_bounds(param.range());
    slider_row_with_range(ui, label, suffix, precision, tip, setter, param, min, max);
}

/// `slider_row` with an explicit, narrower display range (tilt shares the ±36 dB gain parameter
/// but only ±`TILT_MAX_GAIN_DB` is meaningful for it).
#[allow(clippy::too_many_arguments)]
fn slider_row_with_range(
    ui: &mut egui::Ui,
    label: &str,
    suffix: &str,
    precision: Precision,
    tip: &str,
    setter: &ParamSetter,
    param: &FloatParam,
    min: f32,
    max: f32,
) {
    let range = min..=max;
    let logarithmic = range_is_logarithmic(param.range());
    let value = param.value();
    // Three fixed columns: label | expanding slider rail | right-aligned value field. The rail
    // width is derived from the available row width minus the two fixed columns, so the row
    // always fits exactly (no panel-widening feedback loop) and values line up on the right.
    let row_width = ui.available_width();
    let spacing = ui.spacing().item_spacing.x;
    let rail = (row_width - LABEL_COL_WIDTH - VALUE_COL_WIDTH - 2.0 * spacing).max(40.0);
    ui.horizontal(|ui| {
        label_cell(ui, label);
        ui.spacing_mut().slider_width = rail;
        let mut v = value.clamp(min, max);
        // `smart_aim(false)`: no snapping to coarse "nice" steps; the value follows the pointer
        // at pixel resolution (float precision).
        let mut r = ui.add(
            egui::Slider::new(&mut v, range.clone())
                .logarithmic(logarithmic)
                .smart_aim(false)
                .show_value(false),
        );
        if !tip.is_empty() {
            r = r.on_hover_text(tip);
        }
        // The rail only senses drags, so `Response::double_clicked` never fires on it; detect a
        // primary double-click whose pointer is inside the rail rect instead. Double-clicking the
        // value field keeps its normal click-to-edit behaviour.
        let double_clicked = r.double_clicked()
            || ui.input(|i| {
                i.pointer.button_double_clicked(egui::PointerButton::Primary)
                    && i.pointer.interact_pos().is_some_and(|p| r.rect.contains(p))
            });
        if let Some(new_value) = slider_commit(double_clicked, r.changed(), v, param.default_plain_value()) {
            set_f32(setter, param, new_value);
            v = new_value;
        }
        if double_clicked {
            ui.ctx().request_repaint();
        }
        // Right-aligned value field in its own fixed-width column. Allocate the column rect
        // explicitly (an auto-sized child would shrink to the text and lose the alignment).
        let decimals = display_decimals(precision, v);
        let (value_rect, _) = ui.allocate_exact_size(
            Vec2::new(VALUE_COL_WIDTH, ui.spacing().interact_size.y),
            Sense::hover(),
        );
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(value_rect)
                .layout(egui::Layout::right_to_left(egui::Align::Center)),
            |ui| {
                let span = (max - min).abs().max(1e-6);
                let speed = (span / 300.0).max(0.001);
                let mut dv = v;
                let dr = ui.add(
                    egui::DragValue::new(&mut dv)
                        .range(range.clone())
                        .speed(speed)
                        .suffix(suffix)
                        .fixed_decimals(decimals),
                );
                if dr.changed() {
                    set_f32(setter, param, dv);
                }
            },
        );
    });
}

/// Which value a slider frame writes, if any. A double-click resets to `default` and wins over
/// the click-position jump (`changed`) of that same frame; otherwise a changed slider writes the
/// edited value.
fn slider_commit(double_clicked: bool, changed: bool, edited: f32, default: f32) -> Option<f32> {
    if double_clicked {
        Some(default)
    } else if changed {
        Some(edited)
    } else {
        None
    }
}

/// Keyboard pass-through: egui keeps keyboard focus on whatever was last clicked, which makes the
/// editor report that it wants all keyboard input even when a key does nothing there. Only an
/// active text field (editing a slider's number) needs the keyboard; any other focus is
/// surrendered at the end of the frame so unconsumed keys reach the host's shortcuts.
fn release_transient_focus(ctx: &egui::Context) {
    if ctx.memory(|m| m.focused()).is_some() && !ctx.text_edit_focused() {
        ctx.memory_mut(|m| m.stop_text_input());
    }
}

pub struct EqUi {
    params: Arc<EqParams>,
    /// Actual sample rate, shared with the audio thread (f32 bits).
    sample_rate_bits: Arc<AtomicU32>,
    /// Current total reported latency in samples, shared with the audio thread.
    latency_bits: Arc<AtomicU32>,
    /// Per-band live dynamics reduction `R` in dB (f32 bits), shared with the audio thread.
    live_reduction_bits: Arc<Vec<AtomicU32>>,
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
    /// Placeholder popout for the phase engine.
    phase_popup: bool,
    /// Last graph rectangle in screen coordinates (used to anchor the phase popout).
    graph_rect: Option<Rect>,
    /// Shared analyzer capture rings (audio → UI).
    analyzer: Arc<AnalyzerShared>,
    /// Shared transient solo/delta state (UI → audio).
    audition: Arc<AuditionState>,
    /// UI-local toggle: draw the input/output FFT overlay.
    analyzer_on: bool,
    /// Delta listening toggle: processed − dry; with Solo active it is the focused band's added
    /// signal. Mutually exclusive with Audition.
    delta: bool,
    /// Solo toggle for the focused band: bypass every other band. Mutually exclusive with
    /// Audition; may be combined with Delta.
    solo_on: bool,
    /// Audition (headphones) toggle for the focused band: listen only to that band's isolated
    /// contribution. Mutually exclusive with Solo and Delta; unavailable for tilt bands.
    audition_on: bool,
    /// Per-band UI-local flag: the sidechain source row is in Custom mode (weights may still
    /// equal a preset value right after clicking Custom; editing them keeps Custom selected).
    sidechain_custom: [bool; NUM_BANDS],
    // Analyzer scratch buffers (allocated once).
    an_raw_in: Vec<f32>,
    an_raw_out: Vec<f32>,
    an_fft: Vec<eq_core::C>,
    an_db_in: Vec<f32>,
    an_db_out: Vec<f32>,
    an_smooth_in: Vec<f32>,
    an_smooth_out: Vec<f32>,
}

impl EqUi {
    pub fn new(
        params: Arc<EqParams>,
        sample_rate_bits: Arc<AtomicU32>,
        latency_bits: Arc<AtomicU32>,
        live_reduction_bits: Arc<Vec<AtomicU32>>,
        analyzer: Arc<AnalyzerShared>,
        audition: Arc<AuditionState>,
    ) -> Self {
        let bins = ANALYZER_FFT_SIZE / 2 + 1;
        // Fresh editor: listening modes always start off.
        analyzer.enabled.store(false, Ordering::Relaxed);
        audition.clear();
        Self {
            params,
            sample_rate_bits,
            latency_bits,
            live_reduction_bits,
            gui_context: None,
            selected: None,
            drag: None,
            drag_origin: None,
            menu_band: None,
            db_range: 12.0,
            phase_popup: false,
            graph_rect: None,
            analyzer,
            audition,
            analyzer_on: false,
            delta: false,
            solo_on: false,
            audition_on: false,
            sidechain_custom: [false; NUM_BANDS],
            an_raw_in: vec![0.0; ANALYZER_FFT_SIZE],
            an_raw_out: vec![0.0; ANALYZER_FFT_SIZE],
            an_fft: vec![eq_core::C::ZERO; ANALYZER_FFT_SIZE],
            an_db_in: vec![-120.0; bins],
            an_db_out: vec![-120.0; bins],
            an_smooth_in: vec![-96.0; bins],
            an_smooth_out: vec![-96.0; bins],
        }
    }

    fn sample_rate(&self) -> f64 {
        f32::from_bits(self.sample_rate_bits.load(Ordering::Relaxed)).clamp(8_000.0, 768_000.0) as f64
    }

    fn latency_samples(&self) -> u32 {
        self.latency_bits.load(Ordering::Relaxed)
    }

    fn live_reduction(&self, band: usize) -> f64 {
        self.live_reduction_bits
            .get(band)
            .map(|a| f32::from_bits(a.load(Ordering::Relaxed)) as f64)
            .unwrap_or(0.0)
    }

    /// Number of enabled bands.
    fn active_band_count(&self) -> usize {
        (0..NUM_BANDS).filter(|&i| self.params.bands[i].enabled.value()).count()
    }

    /// The focused band, if it is enabled. Solo and audition are locked to this band.
    fn focused_enabled_band(&self) -> Option<usize> {
        self.selected
            .filter(|&i| i < NUM_BANDS && self.params.bands[i].enabled.value())
    }

    /// Reconcile the transient listening modes with the current focus and publish them to the
    /// audio thread.
    ///
    /// Solo and audition are locked to the focused band (switching focus moves them with it, as
    /// long as the new band is a valid target). Audition is mutually exclusive with both Solo and
    /// Delta; Solo + Delta remain combinable and mean the focused band's added signal, while
    /// Delta without Solo is the global (all bands) delta. Audition is not available for tilt.
    fn sync_listening_state(&mut self) {
        // A band enabled from outside the UI (e.g. host automation) still counts as used.
        for i in 0..NUM_BANDS {
            let b = &self.params.bands[i];
            if b.enabled.value() && !b.is_used() {
                b.set_used(true);
            }
        }
        let focused = self.focused_enabled_band();
        // Solo is only meaningful with at least two active bands.
        if self.active_band_count() <= 1 || focused.is_none() {
            self.solo_on = false;
        }
        let focused_is_tilt = focused.is_some_and(|i| self.params.bands[i].kind.value().to_core() == BandKind::Tilt);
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
    }
}

// ---------------------------------------------------------------------------------------------
// Parameter helpers
// ---------------------------------------------------------------------------------------------

fn set_f32(setter: &ParamSetter, p: &FloatParam, v: f32) {
    setter.begin_set_parameter(p);
    setter.set_parameter(p, v);
    setter.end_set_parameter(p);
}

fn set_i32(setter: &ParamSetter, p: &IntParam, v: i32) {
    setter.begin_set_parameter(p);
    setter.set_parameter(p, v);
    setter.end_set_parameter(p);
}

fn set_bool(setter: &ParamSetter, p: &BoolParam, v: bool) {
    setter.begin_set_parameter(p);
    setter.set_parameter(p, v);
    setter.end_set_parameter(p);
}

fn set_enum<T: Enum + PartialEq>(setter: &ParamSetter, p: &EnumParam<T>, v: T) {
    setter.begin_set_parameter(p);
    setter.set_parameter(p, v);
    setter.end_set_parameter(p);
}

/// Write a full core band description into a band's plugin parameters.
fn apply_core(setter: &ParamSetter, b: &BandParamSet, core: &CoreBandParams) {
    let p = core.clamped();
    set_enum(setter, &b.kind, BandKindParam::from_core(p.kind));
    set_f32(setter, &b.freq, p.freq as f32);
    set_f32(setter, &b.gain, p.gain_db as f32);
    set_f32(setter, &b.q, p.q as f32);
    set_i32(setter, &b.order, (p.slope_db_oct / 6.0).round() as i32);
}

/// Write every host parameter in one field list (grouped by setter kind) from `$d` into `$b`.
/// Keeping the list in one macro invocation means `reset_band` cannot silently skip a parameter
/// added to `BandParamSet`; the "every host parameter must be written" test guards the count.
macro_rules! reset_host_params {
    ($setter:expr, $b:expr, $d:expr;
        bool [$($b_field:ident),* $(,)?];
        f32 [$($f_field:ident),* $(,)?];
        i32 [$($i_field:ident),* $(,)?];
        enum [$($e_field:ident),* $(,)?]
    ) => {{
        $( set_bool($setter, &$b.$b_field, $d.$b_field.value()); )*
        $( set_f32($setter, &$b.$f_field, $d.$f_field.value()); )*
        $( set_i32($setter, &$b.$i_field, $d.$i_field.value()); )*
        $( set_enum($setter, &$b.$e_field, $d.$e_field.value()); )*
    }};
}

/// Reset every parameter of band `index` to its slot default (including turning it off), so a
/// later band created in this slot never inherits stale filter/dynamics/saturation settings.
fn reset_band(setter: &ParamSetter, b: &BandParamSet, index: usize) {
    let d = BandParamSet::new(index);
    reset_host_params!(
        setter, b, d;
        bool [enabled, dyn_on];
        f32 [
            freq, gain, q,
            dyn_rms_ms, dyn_threshold, dyn_ratio, dyn_knee, dyn_attack, dyn_release, dyn_range,
            dyn_src_own, dyn_src_full, dyn_offset,
            sat_pre_drive, sat_pre_mix, sat_pre_trim, sat_post_drive, sat_post_mix, sat_post_trim,
        ];
        i32 [order];
        enum [kind, dyn_mode, dyn_detector, dyn_weighting, dyn_shape]
    );
    // Persisted (non-parameter) mode settings live outside the host parameter list.
    b.set_phase(d.phase());
    b.set_kernel(d.kernel());
    b.set_sat_pre_type(d.sat_pre_type());
    b.set_sat_post_type(d.sat_post_type());
    b.set_sat_os(d.sat_os());
    b.set_used(false);
}

// ---------------------------------------------------------------------------------------------
// Graph coordinate mapping
// ---------------------------------------------------------------------------------------------

fn x_to_freq(x: f32, rect: Rect) -> f64 {
    let t = ((x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
    F_MIN * (F_MAX / F_MIN).powf(t)
}

fn freq_to_x(f: f64, rect: Rect) -> f32 {
    let t = ((f.clamp(F_MIN, F_MAX) / F_MIN).ln() / (F_MAX / F_MIN).ln()) as f32;
    rect.left() + t * rect.width()
}

fn y_to_db(y: f32, rect: Rect, range: f32) -> f32 {
    let t = ((y - rect.top()) / rect.height()).clamp(0.0, 1.0);
    range * (1.0 - 2.0 * t)
}

fn db_to_y(db: f32, rect: Rect, range: f32) -> f32 {
    rect.top() + rect.height() * (0.5 - 0.5 * db / range)
}

fn zone_at(pos: Pos2, rect: Rect) -> Zone {
    let fx = (pos.x - rect.left()) / rect.width();
    let fy = (pos.y - rect.top()) / rect.height();
    if fy >= 1.0 - BOTTOM_STRIP && (fx < 1.0 / 3.0 || fx > 2.0 / 3.0) {
        // Low frequencies are on the left: the bottom-left corner is the high-pass, the
        // bottom-right corner the low-pass.
        if fx < 1.0 / 3.0 {
            Zone::HighPass
        } else {
            Zone::LowPass
        }
    } else if fx < SIDE_ZONE {
        Zone::LowShelf
    } else if fx > 1.0 - SIDE_ZONE {
        Zone::HighShelf
    } else {
        Zone::Bell
    }
}

fn band_color(i: usize) -> Color32 {
    let h = (i as f32 * 0.618_034) % 1.0;
    hsv_to_rgb(h, 0.58, 0.96)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> Color32 {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    let (r, g, b) = match (i as i32).rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

fn fmt_freq(f: f64) -> String {
    if f < 1000.0 {
        format!("{f:.0} Hz")
    } else {
        format!("{:.2} kHz", f / 1000.0)
    }
}

// ---------------------------------------------------------------------------------------------
// View data
// ---------------------------------------------------------------------------------------------

struct BandView {
    index: usize,
    color: Color32,
    handle: Pos2,
    curve: Vec<f32>,
    /// Live dynamics adjustment text shown near the handle while dynamics are enabled.
    dyn_label: Option<String>,
    /// Switched off, or enabled but bypassed by Solo (not the soloed focused band): excluded
    /// from the combined curve and drawn greyed out (including its handle and band-list entry).
    /// Disabled bands stay draggable so they can be positioned before being switched back on.
    inactive: bool,
}

fn handle_position(core: &CoreBandParams, rect: Rect, range: f32) -> Pos2 {
    let x = freq_to_x(core.freq, rect);
    let y = match core.kind {
        BandKind::LowPass | BandKind::HighPass => db_to_y(0.0, rect, range),
        _ => db_to_y(core.gain_db as f32, rect, range),
    };
    Pos2::new(x, y)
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
        });
        self.gui_context = Some(nice_gui_ctx);
        Ok(())
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut Frame) {
        let Some(gui_context) = self.gui_context.clone() else {
            return;
        };
        self.sync_listening_state();
        // Header with a small margin from the view border; the sidebar and graph share the same
        // top margin so their contents start on the same line.
        egui::Frame::new()
            .inner_margin(egui::Margin {
                left: 8,
                right: 8,
                top: 8,
                bottom: 2,
            })
            .show(ui, |ui| self.draw_toolbar(ui, &gui_context));
        let panel_margin = egui::Margin::same(8);
        egui::Panel::right("band_panel")
            .resizable(true)
            .default_size(340.0)
            .size_range(320.0..=520.0)
            .frame(egui::Frame::new().inner_margin(panel_margin))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        self.draw_side_panel(ui, &gui_context);
                    });
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(panel_margin))
            .show(ui, |ui| self.draw_graph(ui, &gui_context));
        self.draw_phase_popup(ui.ctx());
        let any_dynamics = (0..NUM_BANDS).any(|i| {
            let b = &self.params.bands[i];
            b.enabled.value() && b.dyn_on.value()
        });
        // Publish button clicks made this frame and clear modes whose target became invalid.
        self.sync_listening_state();
        if any_dynamics || self.analyzer_on {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
        }
        release_transient_focus(ui.ctx());
    }
}

impl Drop for EqUi {
    fn drop(&mut self) {
        // Listening/analyzer modes are transient: never leave them active after the editor closes.
        self.analyzer.enabled.store(false, Ordering::Relaxed);
        self.audition.clear();
    }
}

impl EqUi {
    fn draw_toolbar(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
        let setter = gui_context.param_setter();
        let focused = self.focused_enabled_band();
        let active = self.active_band_count();
        let focused_is_tilt =
            focused.is_some_and(|i| self.params.bands[i].kind.value().to_core() == BandKind::Tilt);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("MostDynamicestEQ").strong().size(16.0));
            ui.separator();
            let bypass = self.params.bypass.value();
            if toggle_button(ui, bypass, "Bypass")
                .on_hover_text("Bypass the whole EQ")
                .clicked()
            {
                set_bool(&setter, &self.params.bypass, !bypass);
            }
            ui.separator();
            // Listening modes, locked to the focused band. Solo and audition are mutually
            // exclusive; audition is also exclusive with delta, while solo + delta give the
            // focused band's added signal.
            if active > 1 {
                let enabled = focused.is_some() && !self.audition_on;
                let r = ui
                    .add_enabled_ui(enabled, |ui| {
                        toggle_button(ui, self.solo_on, "S").on_hover_text(
                            "Solo: bypass all other bands (combine with Δ to hear only this band's added signal)",
                        )
                    })
                    .inner;
                if r.clicked() {
                    self.solo_on = !self.solo_on;
                }
            }
            if !focused_is_tilt {
                let enabled = focused.is_some() && !self.solo_on && !self.delta;
                let r = ui
                    .add_enabled_ui(enabled, |ui| {
                        headphones_button(ui, self.audition_on).on_hover_text(
                            "Audition: listen only to the focused band's isolated output (dynamics and saturation off)",
                        )
                    })
                    .inner;
                if enabled && r.clicked() {
                    self.audition_on = !self.audition_on;
                }
            }
            {
                let enabled = !self.audition_on;
                let tip = if self.solo_on {
                    "Δ (with Solo): listen only to the focused band's added signal"
                } else {
                    "Δ: processed output minus the dry input (all bands); combine with S for one band's added signal"
                };
                let r = ui
                    .add_enabled_ui(enabled, |ui| toggle_button(ui, self.delta, "Δ").on_hover_text(tip))
                    .inner;
                if r.clicked() {
                    self.delta = !self.delta;
                }
            }
            ui.separator();
            let latency = self.latency_samples();
            let ms = latency as f64 * 1000.0 / self.sample_rate();
            ui.label(egui::RichText::new(format!("Latency: {latency} samples ({ms:.2} ms)")).small().color(COL_TEXT));
            ui.separator();
            if toggle_button(ui, self.analyzer_on, "Analyzer")
                .on_hover_text("Overlay the input and output FFT spectra on the graph")
                .clicked()
            {
                self.analyzer_on = !self.analyzer_on;
                self.analyzer.enabled.store(self.analyzer_on, Ordering::Relaxed);
            }
        });
        ui.add_space(2.0);
    }

    fn draw_side_panel(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
        let setter = gui_context.param_setter();
        self.draw_band_editor(ui, &setter);
        ui.add_space(6.0);
        ui.separator();
        self.draw_band_list(ui, &setter);
    }

    // -----------------------------------------------------------------------------------------
    // Focused-band editor (Filter tab)
    // -----------------------------------------------------------------------------------------

    fn draw_band_editor(&mut self, ui: &mut egui::Ui, setter: &ParamSetter) {
        let Some(i) = self.selected else {
            ui.label("No band selected.");
            ui.small("Double-click the graph to add a band, or click a handle / list entry to select one.");
            return;
        };
        let b = &self.params.bands[i];

        let mut remove = false;
        // A band bypassed by Solo (not the soloed focused band) or switched off is greyed out.
        let soloed_out = self.solo_on
            && self.focused_enabled_band().is_some_and(|s| s != i);
        ui.horizontal(|ui| {
            let mut on = b.enabled.value();
            if ui.checkbox(&mut on, "").changed() {
                set_bool(setter, &b.enabled, on);
                if !on && self.drag == Some(i) {
                    self.drag = None;
                }
            }
            let title_color = if soloed_out || !b.enabled.value() { COL_TEXT } else { band_color(i) };
            ui.label(egui::RichText::new(format!("Band {}", i + 1)).strong().color(title_color));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if trash_button(ui).on_hover_text("Remove band").clicked() {
                    remove = true;
                }
            });
        });
        if remove {
            self.remove_band(setter, i);
            return;
        }

        if !b.enabled.value() {
            ui.small("This band is off. Enable it to edit; changing any control also turns it on.");
        }

        // Collapsible sections instead of tabs; open/closed state is remembered by egui.
        // Unindented bodies (no vertical line / extra left padding), separated by a subtle rule.
        egui::CollapsingHeader::new(egui::RichText::new("Filter").strong())
            .default_open(true)
            .show_unindented(ui, |ui| self.draw_filter_tab(ui, setter, i));
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        egui::CollapsingHeader::new(egui::RichText::new("Dynamics").strong())
            .default_open(true)
            .show_unindented(ui, |ui| self.draw_dynamics_tab(ui, setter, i));
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        egui::CollapsingHeader::new(egui::RichText::new("Saturation").strong())
            .default_open(true)
            .show_unindented(ui, |ui| self.draw_saturation_tab(ui, setter, i));
    }

    fn draw_sat_slot(ui: &mut egui::Ui, setter: &ParamSetter, b: &BandParamSet, pre: bool) {
        let (kind_of, drive_p, mix_p, trim_p) = if pre {
            (b.sat_pre_type(), &b.sat_pre_drive, &b.sat_pre_mix, &b.sat_pre_trim)
        } else {
            (b.sat_post_type(), &b.sat_post_drive, &b.sat_post_mix, &b.sat_post_trim)
        };
        let options = choices(
            SaturationKindParam::ALL,
            SaturationKindParam::short_label,
            SaturationKindParam::label,
        );
        if let Some(kind) = choice_row(ui, "Type", kind_of, &options) {
            if pre {
                b.set_sat_pre_type(kind);
            } else {
                b.set_sat_post_type(kind);
            }
        }
        // Hide drive/mix/trim while the slot is Off.
        if kind_of == SaturationKindParam::Off {
            return;
        }
        slider_row(
            ui,
            "Drive",
            " dB",
            Precision::General,
            "Input drive into the nonlinearity, in dB.",
            setter,
            drive_p,
        );
        slider_row(
            ui,
            "Mix",
            "",
            Precision::General,
            "Blend between clean (0) and saturated (1).",
            setter,
            mix_p,
        );
        slider_row(
            ui,
            "Trim",
            " dB",
            Precision::General,
            "Output trim of the saturation branch, in dB.",
            setter,
            trim_p,
        );
    }

    fn draw_saturation_tab(&mut self, ui: &mut egui::Ui, setter: &ParamSetter, i: usize) {
        let b = &self.params.bands[i];
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Pre-filter saturation").strong());
            ui.small("before the effect filter");
        });
        Self::draw_sat_slot(ui, setter, b, true);
        ui.add_space(8.0);
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Post-filter saturation").strong());
            ui.small("after gain / depth");
        });
        Self::draw_sat_slot(ui, setter, b, false);

        if let Some(msg) = post_sat_warning(b) {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("⚠ Post-saturation warning")
                    .color(Color32::from_rgb(255, 184, 92))
                    .strong(),
            )
            .on_hover_text(msg);
            ui.small(msg);
        }

        // Oversampling only matters while at least one saturation slot is active.
        if b.sat_pre_type() != SaturationKindParam::Off || b.sat_post_type() != SaturationKindParam::Off {
            ui.add_space(8.0);
            ui.separator();
            let os_options = choices(OversampleParam::ALL, OversampleParam::short_label, OversampleParam::label);
            if let Some(os) = choice_row(ui, "Oversmpl", b.sat_os(), &os_options) {
                b.set_sat_os(os);
            }
        }
    }

    /// Filter tab: type, frequency, gain/tilt, Q, slope ladder, phase placeholder.
    fn draw_filter_tab(&mut self, ui: &mut egui::Ui, setter: &ParamSetter, i: usize) {
        let b = &self.params.bands[i];

        // --- Type ---------------------------------------------------------------------------
        let kind_options = choices(BandKindParam::ALL, BandKindParam::short_label, BandKindParam::label);
        if let Some(kind) = choice_row(ui, "Type", b.kind.value(), &kind_options) {
            set_enum(setter, &b.kind, kind);
            // Tilt uses the gain control as the maximum tilt gain in dB.
            if kind == BandKindParam::Tilt {
                let g = b.gain.value();
                if g.abs() > TILT_MAX_GAIN_DB as f32 {
                    set_f32(setter, &b.gain, g.clamp(-(TILT_MAX_GAIN_DB as f32), TILT_MAX_GAIN_DB as f32));
                }
            }
        }
        let kind = b.kind.value();
        let core_kind = kind.to_core();

        // --- Frequency ----------------------------------------------------------------------
        slider_row(
            ui,
            "Frequency",
            " Hz",
            Precision::General,
            "Centre frequency (bell / tilt pivot) or cutoff frequency.",
            setter,
            &b.freq,
        );

        // --- Gain / Tilt (hidden entirely for LP/HP) ----------------------------------------
        if core_kind.uses_tilt() {
            slider_row_with_range(
                ui,
                "Tilt",
                " dB",
                Precision::General,
                "Tilt gain in dB: asymptotes ±gain around the pivot.",
                setter,
                &b.gain,
                -(TILT_MAX_GAIN_DB as f32),
                TILT_MAX_GAIN_DB as f32,
            );
        } else if core_kind.uses_gain() {
            slider_row(
                ui,
                "Gain",
                " dB",
                Precision::General,
                "Static gain in dB (positive boosts, negative cuts).",
                setter,
                &b.gain,
            );
        }

        // --- Q ------------------------------------------------------------------------------
        if q_control_visible(core_kind, order_of(b)) {
            slider_row(
                ui,
                "Q",
                "",
                Precision::Q,
                "Q / resonance. 0.707 is neutral for LP/HP and shelves; sets the bell's half-gain width.",
                setter,
                &b.q,
            );
        }

        // --- Slope (fixed ladder): dropdown plus previous/next arrows with wraparound ---------
        if core_kind.uses_slope() {
            let options = core_kind.slope_options();
            let current = b.to_core().slope_db_oct;
            let mut chosen = current;
            ui.horizontal(|ui| {
                label_cell(ui, "Slope");
                if step_arrow(ui, "⏴", "Previous slope") {
                    chosen = step_slope(&options, current, -1);
                }
                egui::ComboBox::from_id_salt("band_slope")
                    .selected_text(format!("{:.0} dB/oct", current))
                    .width(100.0)
                    .show_ui(ui, |ui| {
                        for s in &options {
                            ui.selectable_value(&mut chosen, *s, format!("{s:.0} dB/oct"));
                        }
                    });
                if step_arrow(ui, "⏵", "Next slope") {
                    chosen = step_slope(&options, current, 1);
                }
            });
            if (chosen - current).abs() > 1e-6 {
                set_i32(setter, &b.order, (chosen / 6.0).round() as i32);
            }
        } else {
            ui.horizontal(|ui| {
                label_cell(ui, "Slope");
                ui.small("set through the Tilt control");
            });
        }

        // --- Phase popout -------------------------------------------------------------------
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let phase = b.phase();
            if ui
                .button(format!("Phase: {}…", phase.label()))
                .on_hover_text("Open the phase engine settings (minimum / linear phase, kernel preset)")
                .clicked()
            {
                self.phase_popup = !self.phase_popup;
            }
        });
    }

    /// Dynamics tab: one gain-reduction (or depth-reduction) mode instance per band.
    fn draw_dynamics_tab(&mut self, ui: &mut egui::Ui, setter: &ParamSetter, i: usize) {
        let b = &self.params.bands[i];
        let kind = b.kind.value().to_core();
        let is_depth = matches!(kind, BandKind::LowPass | BandKind::HighPass);

        // LP/HP dynamics are only supported in linear phase: hide the controls entirely in
        // minimum phase and just explain why.
        if is_depth && b.phase() != PhaseModeParam::Linear {
            ui.small("LP/HP dynamics require Linear phase. Select Linear phase in the Filter section's phase controls.");
            return;
        }

        let mut on = b.dyn_on.value();
        if ui.checkbox(&mut on, "Enable dynamics").changed() {
            set_bool(setter, &b.dyn_on, on);
        }
        // Hide all sub-controls while dynamics are off.
        if !on {
            return;
        }
        if is_depth {
            ui.small("Depth dynamics (linear phase): R ≥ 0 modulates depth d = 1 − 10^(−R/20); the band starts flat and deepens. Cut-only.");
        }
        ui.add_space(4.0);

        // Mode: Compress / Expand plus an Upwards toggle. Depth bands are cut-only, so Upwards is
        // unavailable for LP/HP and an inherited upward mode is coerced to downward.
        let mode = b.dyn_mode.value();
        if is_depth && !mode.to_core().is_cut_only() {
            set_enum(setter, &b.dyn_mode, DynamicsModeParam::DownwardCompression);
        }
        let mode = b.dyn_mode.value();
        let expand = mode.is_expansion();
        let upward = mode.is_upward();
        ui.horizontal(|ui| {
            label_cell(ui, "Mode");
            if toggle_button(ui, !expand, "Compress")
                .on_hover_text("Compression: reduce gain above the threshold (or boost below it when Upwards is on)")
                .clicked()
                && expand
            {
                set_enum(setter, &b.dyn_mode, DynamicsModeParam::from_parts(false, upward));
            }
            if toggle_button(ui, expand, "Expand")
                .on_hover_text("Expansion: reduce gain below the threshold (or boost above it when Upwards is on)")
                .clicked()
                && !expand
            {
                set_enum(setter, &b.dyn_mode, DynamicsModeParam::from_parts(true, upward));
            }
            if !is_depth
                && toggle_button(ui, upward, "Upwards")
                    .on_hover_text("Upwards: boost quiet signals (upward compression) or loud signals (upward expansion)")
                    .clicked()
            {
                set_enum(setter, &b.dyn_mode, DynamicsModeParam::from_parts(expand, !upward));
            }
        });

        // Detector and RMS window.
        let det_options = choices(DetectorParam::ALL, DetectorParam::short_label, DetectorParam::label);
        let det = choice_row(ui, "Detector", b.dyn_detector.value(), &det_options).unwrap_or(b.dyn_detector.value());
        if det != b.dyn_detector.value() {
            set_enum(setter, &b.dyn_detector, det);
        }
        if det == DetectorParam::Rms {
            slider_row(
                ui,
                "RMS size",
                " ms",
                Precision::General,
                "Averaging window of the RMS detector.",
                setter,
                &b.dyn_rms_ms,
            );
        }

        // Weighting.
        let w_options = choices(WeightingParam::ALL, WeightingParam::short_label, WeightingParam::label);
        if let Some(w) = choice_row(ui, "Weighting", b.dyn_weighting.value(), &w_options) {
            set_enum(setter, &b.dyn_weighting, w);
        }

        ui.add_space(4.0);
        slider_row(
            ui,
            "Threshold",
            " dB",
            Precision::General,
            "Sidechain level (dB) where dynamics start.",
            setter,
            &b.dyn_threshold,
        );
        slider_row(
            ui,
            "Ratio",
            ":1",
            Precision::General,
            "Gain-change ratio.",
            setter,
            &b.dyn_ratio,
        );
        slider_row(
            ui,
            "Knee",
            " dB",
            Precision::General,
            "Soft-knee width in dB.",
            setter,
            &b.dyn_knee,
        );
        slider_row(
            ui,
            "Max range",
            " dB",
            Precision::General,
            "Maximum gain reduction (or depth) in dB.",
            setter,
            &b.dyn_range,
        );

        ui.add_space(4.0);
        slider_row(
            ui,
            "Attack",
            " ms",
            Precision::General,
            "Attack time (10–90 %) in ms.",
            setter,
            &b.dyn_attack,
        );
        slider_row(
            ui,
            "Release",
            " ms",
            Precision::General,
            "Release time (10–90 %) in ms.",
            setter,
            &b.dyn_release,
        );

        // Ballistics shape.
        let shape_options = choices(ShapeParam::ALL, ShapeParam::short_label, ShapeParam::label);
        if let Some(shape) = choice_row(ui, "Ballistics", b.dyn_shape.value(), &shape_options) {
            set_enum(setter, &b.dyn_shape, shape);
        }

        // Sidechain source: simplified presets over the two level weights; the manual weights
        // only show up in Custom mode.
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Sidechain").strong());
        let own = b.dyn_src_own.value();
        let full = b.dyn_src_full.value();
        let near = |a: f32, b: f32| (a - b).abs() < 0.005;
        let preset_source = if near(own, 1.0) && near(full, 0.0) {
            0
        } else if near(own, 0.0) && near(full, 1.0) {
            1
        } else if near(own, -1.0) && near(full, 1.0) {
            2
        } else {
            3
        };
        // Custom stays selected after clicking it even while the weights still equal a preset;
        // any non-preset weight combination is Custom regardless of the flag.
        let source = if preset_source == 3 || self.sidechain_custom[i] { 3 } else { preset_source };
        let mut new_source = source;
        ui.horizontal(|ui| {
            label_cell(ui, "Source");
            for (idx, label, tip) in [
                (0, "Band", "Detect from the band's own signal"),
                (1, "Full", "Detect from the fullband input"),
                (2, "Rel", "Level-relative: fullband minus band"),
                (3, "Custom", "Set the own-band and fullband weights manually"),
            ] {
                if toggle_button(ui, source == idx, label).on_hover_text(tip).clicked() && source != idx {
                    new_source = idx;
                    match idx {
                        0 => {
                            set_f32(setter, &b.dyn_src_own, 1.0);
                            set_f32(setter, &b.dyn_src_full, 0.0);
                        }
                        1 => {
                            set_f32(setter, &b.dyn_src_own, 0.0);
                            set_f32(setter, &b.dyn_src_full, 1.0);
                        }
                        2 => {
                            set_f32(setter, &b.dyn_src_own, -1.0);
                            set_f32(setter, &b.dyn_src_full, 1.0);
                        }
                        _ => {}
                    }
                }
            }
        });
        if new_source != source {
            self.sidechain_custom[i] = new_source == 3;
        }
        if source == 3 {
            slider_row(
                ui,
                "Own band ×",
                "",
                Precision::General,
                "dB-level weight of the band's own signal in the sidechain sum.",
                setter,
                &b.dyn_src_own,
            );
            slider_row(
                ui,
                "Fullband in ×",
                "",
                Precision::General,
                "dB-level weight of the fullband input in the sidechain sum.",
                setter,
                &b.dyn_src_full,
            );
            ui.small("Sidechain level = own·L(own) + full·L(full) + offset.");
        }
        slider_row(
            ui,
            "Offset",
            " dB",
            Precision::General,
            "Offset added to the sidechain level sum, in dB.",
            setter,
            &b.dyn_offset,
        );
    }

    fn draw_phase_popup(&mut self, ctx: &egui::Context) {
        if !self.phase_popup {
            return;
        }
        let Some(i) = self.selected else {
            self.phase_popup = false;
            return;
        };
        let b = &self.params.bands[i];
        let mut open = self.phase_popup;
        // Open aligned to the top-right corner of the graph (closest to the Phase button in the
        // side panel). `default_pos` only applies until the user drags the window.
        let (pos, pivot) = match self.graph_rect {
            Some(rect) => (rect.right_top() + Vec2::new(-10.0, 10.0), Align2::RIGHT_TOP),
            None => (ctx.content_rect().right_top() + Vec2::new(-10.0, 10.0), Align2::RIGHT_TOP),
        };
        egui::Window::new("Phase engine")
            .open(&mut open)
            .resizable(false)
            .collapsible(false)
            .default_width(360.0)
            .pivot(pivot)
            .default_pos(pos)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(format!("Band {} — {}", i + 1, b.kind.value().label())).strong());
                ui.add_space(4.0);

                let phase = b.phase();
                let phase_options = choices(PhaseModeParam::ALL, PhaseModeParam::short_label, PhaseModeParam::label);
                if let Some(p) = choice_row(ui, "Phase", phase, &phase_options) {
                    b.set_phase(p);
                }

                let kernel_options = choices(KernelPresetParam::ALL, KernelPresetParam::short_label, KernelPresetParam::label);
                ui.add_enabled_ui(phase == PhaseModeParam::Linear, |ui| {
                    if let Some(k) = choice_row(ui, "Quality", b.kernel(), &kernel_options) {
                        b.set_kernel(k);
                    }
                });
                ui.small("Fast / Balanced / High / Higher / Highest trade latency for a more accurate, sharper zero-phase FIR. The active linear-phase bands share the longest kernel length.");

                ui.add_space(6.0);
                ui.separator();
                let latency = self.latency_samples();
                let ms = latency as f64 * 1000.0 / self.sample_rate();
                ui.label(egui::RichText::new(format!("Total reported latency: {latency} samples ({ms:.2} ms)")).strong());
                ui.small("Linear-phase bands are processed after the minimum-phase chain by zero-phase FFT convolution. Static linear bands share one kernel; each dynamic linear band adds one kernel latency.");

                if matches!(b.kind.value().to_core(), BandKind::LowPass | BandKind::HighPass) && phase == PhaseModeParam::Minimum {
                    ui.add_space(4.0);
                    ui.small("Low-pass/high-pass depth dynamics need Linear phase.");
                }
            });
        self.phase_popup = open;
    }

    // -----------------------------------------------------------------------------------------
    // Active band list
    // -----------------------------------------------------------------------------------------

    fn draw_band_list(&mut self, ui: &mut egui::Ui, setter: &ParamSetter) {
        let active_count = self.active_band_count();
        // Enabled bands plus configured bands that are switched off (shown greyed out).
        let listed: Vec<usize> = (0..NUM_BANDS)
            .filter(|&i| self.params.bands[i].enabled.value() || self.disabled_band_visible(i))
            .collect();
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Active bands").strong());
            ui.label(egui::RichText::new(format!("{}/{}", active_count, NUM_BANDS)).color(COL_TEXT));
        });
        if listed.is_empty() {
            ui.small("No active bands. Double-click the graph to add one.");
            return;
        }
        // The side panel has its own outer scroll area, so the list simply flows inside it.
        // Switched-off and Solo-bypassed bands are greyed out (they stay selectable so they
        // become the focus).
        let solo_target = if self.solo_on { self.focused_enabled_band() } else { None };
        let row_h = ui.spacing().interact_size.y;
        let font = FontId::proportional(13.0);
        for i in listed {
            let b = &self.params.bands[i];
            let core = b.to_core();
            let value = match core.kind {
                BandKind::LowPass | BandKind::HighPass => format!("{:.0} dB/oct", core.slope_db_oct),
                BandKind::Tilt => format!("{:+.1} dB", core.gain_db),
                _ => format!("{:+.1} dB", core.gain_db),
            };
            let selected = self.selected == Some(i);
            let enabled = b.enabled.value();
            let silenced = enabled && solo_target.is_some_and(|s| s != i);
            let color = if !enabled || silenced { COL_TEXT } else { band_color(i) };
            // Full-width row with tabular columns: number | type | frequency (right) | value (right).
            let width = ui.available_width();
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, row_h), Sense::click());
            let hovered = resp.hovered();
            let visuals = ui.visuals().clone();
            let painter = ui.painter().clone();
            if selected {
                // Selected row uses the band's own colour instead of the global focus blue.
                painter.rect_filled(rect, 2.0, band_color(i));
            } else if hovered {
                painter.rect_filled(rect, 2.0, visuals.widgets.hovered.weak_bg_fill);
            }
            let text_color = if selected { Color32::from_rgb(18, 20, 24) } else { color };
            let y = rect.center().y;
            painter.text(Pos2::new(rect.left() + 4.0, y), Align2::LEFT_CENTER, format!("{}", i + 1), font.clone(), text_color);
            painter.text(Pos2::new(rect.left() + 26.0, y), Align2::LEFT_CENTER, core.kind.label(), font.clone(), text_color);
            painter.text(Pos2::new(rect.right() - 66.0, y), Align2::RIGHT_CENTER, fmt_freq(core.freq), font.clone(), text_color);
            painter.text(Pos2::new(rect.right() - 6.0, y), Align2::RIGHT_CENTER, value, font.clone(), text_color);
            let resp = resp.on_hover_text("Click to edit · right-click to remove");
            if resp.clicked() {
                self.selected = Some(i);
            }
            resp.context_menu(|ui| {
                if ui.button("Remove band").clicked() {
                    self.remove_band(setter, i);
                    ui.close();
                }
            });
        }
    }

    // -----------------------------------------------------------------------------------------
    // Graph
    // -----------------------------------------------------------------------------------------

    fn draw_graph(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
        let setter = gui_context.param_setter();
        let fs = self.sample_rate();
        let range = self.db_range;

        let avail = ui.available_rect_before_wrap();
        let (response, painter) = ui.allocate_painter(avail.size(), Sense::click_and_drag());
        let rect = response.rect;
        self.graph_rect = Some(rect);
        let painter = painter.with_clip_rect(rect);

        // Background.
        painter.rect_filled(rect, 0.0, COL_BG);
        self.draw_grid(&painter, rect, range);
        if self.analyzer_on {
            self.draw_analyzer(&painter, rect, fs);
        }

        // Frequency sample grid (about one point every 2 px).
        let n = ((rect.width() / 2.0).round() as usize).max(64);
        let freqs: Vec<f64> = (0..=n)
            .map(|i| F_MIN * (F_MAX / F_MIN).powf(i as f64 / n as f64))
            .collect();

        let solo_target = if self.solo_on { self.focused_enabled_band() } else { None };
        let audition_core: Option<CoreBandParams> = if self.audition_on {
            self.focused_enabled_band()
                .map(|i| self.params.bands[i].to_core())
                .filter(|c| c.kind != BandKind::Tilt)
        } else {
            None
        };

        // Audition: dim the graph where the audition filter silences the signal (relative to its
        // loudest point), so the isolated band region stays bright and the output analyzer shows
        // the audition output on top of that.
        if let Some(core) = audition_core {
            if let Some(design) = audition_design(&core, fs) {
                let mags: Vec<f32> = freqs.iter().map(|&f| design.response(f, fs).norm() as f32).collect();
                let peak = mags.iter().copied().fold(0.0f32, f32::max).max(1e-9);
                for k in 0..n {
                    let m = 0.5 * (mags[k] + mags[k + 1]);
                    let silence = (1.0 - m / peak).clamp(0.0, 1.0);
                    let alpha = (silence * 150.0) as u8;
                    if alpha > 0 {
                        let x0 = rect.left() + rect.width() * k as f32 / n as f32;
                        let x1 = rect.left() + rect.width() * (k + 1) as f32 / n as f32;
                        painter.rect_filled(
                            Rect::from_min_max(Pos2::new(x0, rect.top()), Pos2::new(x1 + 0.5, rect.bottom())),
                            0.0,
                            Color32::from_black_alpha(alpha),
                        );
                    }
                }
            }
        }

        // Enabled bands -> views with curves. Bands with dynamics use the live reduction R
        // published by the audio thread, so curves move in real time while audio is playing.
        // Solo-silenced bands are greyed out and excluded from the combined curve; audition mode
        // disables dynamics in the visualisation so the curves stop moving.
        let mut views: Vec<BandView> = Vec::new();
        let mut overall = vec![0.0f32; freqs.len()];
        for i in 0..NUM_BANDS {
            let b = &self.params.bands[i];
            let enabled = b.enabled.value();
            // Configured bands stay visible (greyed, draggable) while switched off; untouched
            // disabled slots are not drawn.
            if !enabled && !self.disabled_band_visible(i) {
                continue;
            }
            let core = b.to_core();
            let solo_silenced = enabled && solo_target.is_some_and(|s| s != i);
            let inactive = !enabled || solo_silenced;
            let dyn_active = !self.audition_on
                && !inactive
                && b.dyn_on.value()
                && match core.kind {
                    BandKind::LowPass | BandKind::HighPass => b.phase() == PhaseModeParam::Linear,
                    _ => true,
                };
            let (curve, dyn_label): (Vec<f32>, Option<String>) = if dyn_active {
                let r = self.live_reduction(i);
                match core.kind {
                    BandKind::LowPass | BandKind::HighPass => {
                        let depth = depth_from_reduction(r, b.dyn_range.value() as f64);
                        let design = design_band(&core, fs);
                        let curve = freqs
                            .iter()
                            .map(|&f| {
                                let h = design.response(f, fs).norm();
                                // Linear-phase depth mix: 1 − d + d·H (never above flat for d∈[0,1)).
                                let eff = (1.0 - depth) + depth * h;
                                (20.0 * eff.max(1e-12).log10()) as f32
                            })
                            .collect();
                        // Show the dB attenuation at the filter floor (H → 0 gives 1 − d).
                        let floor_db = 20.0 * (1.0 - depth).max(1e-12).log10();
                        let label = if floor_db.abs() >= 0.05 { Some(format!("Δ {floor_db:+.1} dB")) } else { None };
                        (curve, label)
                    }
                    _ => {
                        let eff_value = if core.kind == BandKind::Tilt {
                            effective_tilt_db_oct(core.gain_db, r)
                        } else {
                            effective_value_db(core.gain_db, r, GAIN_MAX_DB)
                        };
                        let live_core = CoreBandParams {
                            gain_db: eff_value,
                            ..core
                        }
                        .clamped();
                        let design = design_band(&live_core, fs);
                        let curve: Vec<f32> = freqs.iter().map(|&f| design.response_db(f, fs) as f32).collect();
                        let delta = eff_value - core.gain_db;
                        let label = if delta.abs() >= 0.05 { Some(format!("Δ {:+.1} dB", delta)) } else { None };
                        (curve, label)
                    }
                }
            } else {
                let design = design_band(&core, fs);
                (freqs.iter().map(|&f| design.response_db(f, fs) as f32).collect(), None)
            };
            if !inactive {
                for (sum, v) in overall.iter_mut().zip(curve.iter()) {
                    *sum += *v;
                }
            }
            views.push(BandView {
                index: i,
                handle: handle_position(&core, rect, range),
                color: band_color(i),
                curve,
                dyn_label,
                inactive,
            });
        }

        // --- Interaction --------------------------------------------------------------------
        let hit = |pos: Pos2| -> Option<usize> {
            views
                .iter()
                .filter(|v| v.handle.distance(pos) <= HANDLE_HIT_RADIUS)
                .min_by(|a, b| a.handle.distance(pos).total_cmp(&b.handle.distance(pos)))
                .map(|v| v.index)
        };

        if response.drag_started() {
            if let Some(pos) = response.interact_pointer_pos() {
                if let Some(i) = hit(pos) {
                    self.drag = Some(i);
                    self.selected = Some(i);
                    self.drag_origin = Some((pos.y, self.params.bands[i].q.value() as f64));
                } else {
                    self.drag = None;
                    self.drag_origin = None;
                }
            }
        }
        if response.clicked() {
            if let Some(i) = response.interact_pointer_pos().and_then(hit) {
                self.selected = Some(i);
            }
        }
        if response.drag_stopped() {
            self.drag = None;
            self.drag_origin = None;
        }

        // Handle dragging: x -> frequency, y -> gain (bell/shelves/tilt) or Q (LP/HP). Disabled
        // bands can still be dragged (they stay out of the combined curve until switched on).
        if response.dragged() {
            if let (Some(i), Some(pos)) = (self.drag, response.interact_pointer_pos()) {
                let b = &self.params.bands[i];
                let kind = b.kind.value().to_core();
                let freq = x_to_freq(pos.x, rect).clamp(F_MIN, F_MAX);
                set_f32(&setter, &b.freq, freq as f32);
                if kind.uses_gain() || kind.uses_tilt() {
                    let max = if kind.uses_tilt() { TILT_MAX_GAIN_DB as f32 } else { GAIN_MAX_DB as f32 };
                    let gain = y_to_db(pos.y, rect, range).clamp(-max, max);
                    set_f32(&setter, &b.gain, gain);
                } else if matches!(kind, BandKind::LowPass | BandKind::HighPass) {
                    // LP/HP handles stay on the 0 dB line and spread vertically: drag up for
                    // more resonance, down for less. Relative to the drag start.
                    if let Some((y0, q0)) = self.drag_origin {
                        let q = (q0 * (((y0 - pos.y) as f64) * 0.012).exp()).clamp(Q_MIN, Q_MAX);
                        set_f32(&setter, &b.q, q as f32);
                    }
                }
            }
        }

        // Double-click on an empty spot creates a band from the zone ghost.
        let mut created_here = false;
        if response.double_clicked() && self.drag.is_none() {
            if let Some(pos) = response.interact_pointer_pos() {
                if hit(pos).is_none() && rect.contains(pos) {
                    let zone = zone_at(pos, rect);
                    let core = zone.params(x_to_freq(pos.x, rect), y_to_db(pos.y, rect, range) as f64);
                    if self.create_band(zone, &core, &setter) {
                        created_here = true;
                    }
                }
            }
        }

        // Right-click on a handle focuses that band and opens its context menu.
        if response.secondary_clicked() {
            self.menu_band = response.interact_pointer_pos().and_then(hit);
            if let Some(i) = self.menu_band {
                self.selected = Some(i);
            }
        }
        if let Some(i) = self.menu_band {
            // Right-click focuses the band, and Solo is locked to the focus, so an active solo is
            // always on this band here.
            let soloed = self.solo_on;
            // Solo needs an enabled band and at least one other active band.
            let band_enabled = self.params.bands[i].enabled.value();
            let show_solo = band_enabled && self.active_band_count() > 1;
            let solo_enabled = !self.audition_on;
            let _ = response.context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Band {}", i + 1)).strong());
                if show_solo && solo_enabled && ui.button(if soloed { "Stop solo" } else { "Solo" }).clicked() {
                    self.solo_on = !soloed;
                    ui.close();
                }
                if ui.button("Remove band").clicked() {
                    self.remove_band(&setter, i);
                    ui.close();
                }
            });
            if !response.context_menu_opened() {
                self.menu_band = None;
            }
        }

        // Hover: handle or ghost zone.
        let hover_pos = if response.dragged() { None } else { response.hover_pos().filter(|p| rect.contains(*p)) };
        let hover_handle = hover_pos.and_then(hit);
        let ghost = match (hover_pos, hover_handle) {
            (Some(pos), None) if !created_here => {
                let zone = zone_at(pos, rect);
                Some((pos, zone, zone.params(x_to_freq(pos.x, rect), y_to_db(pos.y, rect, range) as f64)))
            }
            _ => None,
        };
        if let Some(i) = self.drag {
            let kind = self.params.bands[i].kind.value().to_core();
            let icon = if matches!(kind, BandKind::LowPass | BandKind::HighPass) {
                CursorIcon::ResizeVertical
            } else {
                CursorIcon::Grabbing
            };
            ui.ctx().set_cursor_icon(icon);
        } else if hover_handle.is_some() {
            ui.ctx().set_cursor_icon(CursorIcon::Grab);
        } else if ghost.is_some() {
            ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
        }

        // --- Drawing ------------------------------------------------------------------------
        // Per-band curves (switched-off and Solo-bypassed bands are greyed out).
        for v in &views {
            let selected = self.selected == Some(v.index);
            let color = if v.inactive {
                if selected {
                    COL_TEXT
                } else {
                    COL_TEXT.gamma_multiply(0.7)
                }
            } else if selected {
                v.color
            } else {
                v.color.gamma_multiply(0.72)
            };
            let width = if v.inactive {
                1.2
            } else if selected {
                2.2
            } else {
                1.3
            };
            let pts: Vec<Pos2> = v
                .curve
                .iter()
                .enumerate()
                .map(|(k, &db)| Pos2::new(rect.left() + rect.width() * k as f32 / n as f32, db_to_y(db, rect, range)))
                .collect();
            painter.add(Shape::line(pts, Stroke::new(width, color)));
        }

        // Overall curve.
        let pts: Vec<Pos2> = overall
            .iter()
            .enumerate()
            .map(|(k, &db)| Pos2::new(rect.left() + rect.width() * k as f32 / n as f32, db_to_y(db, rect, range)))
            .collect();
        painter.add(Shape::line(pts, Stroke::new(2.4, COL_OVERALL)));

        // Ghost curve + handle for the hovered hot zone.
        if let Some((pos, zone, core)) = ghost {
            let design = design_band(&core, fs);
            let ghost_color = Color32::from_rgba_unmultiplied(150, 195, 255, 120);
            let pts: Vec<Pos2> = freqs
                .iter()
                .enumerate()
                .map(|(k, &f)| Pos2::new(rect.left() + rect.width() * k as f32 / n as f32, db_to_y(design.response_db(f, fs) as f32, rect, range)))
                .collect();
            painter.add(Shape::line(pts, Stroke::new(1.6, ghost_color)));
            let hp = handle_position(&core, rect, range);
            painter.circle_stroke(hp, 7.0, Stroke::new(1.6, ghost_color));
            painter.text(hp + Vec2::new(11.0, -11.0), Align2::LEFT_BOTTOM, format!("Double-click: {}", zone.label()), FontId::proportional(11.0), ghost_color);
            let _ = pos;
        }

        // Handles: larger circles with the band number drawn inside. Switched-off / Solo-bypassed
        // bands get a transparent (graph-coloured) background, a dim band-coloured outline and a
        // grey number. Non-focused handles are dimmed (30 % transparency) relative to the focus.
        for v in &views {
            let selected = self.selected == Some(v.index);
            let hovered = hover_handle == Some(v.index);
            let r = if selected || hovered { HANDLE_RADIUS_ACTIVE } else { HANDLE_RADIUS };
            if v.inactive {
                painter.circle_filled(v.handle, r, Color32::from_rgba_unmultiplied(22, 24, 28, 190));
                painter.circle_stroke(v.handle, r, Stroke::new(1.6, v.color.gamma_multiply(0.5)));
                painter.text(
                    v.handle,
                    Align2::CENTER_CENTER,
                    format!("{}", v.index + 1),
                    FontId::proportional(10.0),
                    COL_TEXT,
                );
            } else {
                let fill = if selected {
                    v.color
                } else {
                    // 50 % transparent fill for handles that are not currently focused.
                    Color32::from_rgba_unmultiplied(v.color.r(), v.color.g(), v.color.b(), 128)
                };
                painter.circle_filled(v.handle, r, fill);
                painter.circle_stroke(v.handle, r, Stroke::new(1.4, if selected { COL_OVERALL } else { Color32::from_black_alpha(160) }));
                painter.text(
                    v.handle,
                    Align2::CENTER_CENTER,
                    format!("{}", v.index + 1),
                    FontId::proportional(10.0),
                    Color32::from_rgb(18, 20, 24),
                );
            }
        }

        // Live dynamics adjustment near each handle that has dynamics enabled (above the handle
        // when there is room, otherwise below), clamped horizontally inside the graph. Zero
        // adjustments are hidden.
        for v in &views {
            let Some(label) = &v.dyn_label else {
                continue;
            };
            let selected = self.selected == Some(v.index);
            let hovered = hover_handle == Some(v.index);
            let r = if selected || hovered { HANDLE_RADIUS_ACTIVE } else { HANDLE_RADIUS };
            let x = v.handle.x.clamp(rect.left() + 42.0, rect.right() - 42.0);
            let (pos, align) = if v.handle.y - (r + 18.0) > rect.top() + 10.0 {
                (Pos2::new(x, v.handle.y - r - 5.0), Align2::CENTER_BOTTOM)
            } else {
                (Pos2::new(x, v.handle.y + r + 5.0), Align2::CENTER_TOP)
            };
            painter.text(pos, align, label, FontId::proportional(10.0), v.color);
        }

        // Border.
        painter.rect_stroke(rect, 0.0, Stroke::new(1.0, COL_GRID_STRONG), egui::StrokeKind::Inside);

        // Graph dB-range dropdown in the top-left corner of the graph: a compact transparent
        // control with a slightly lighter border that doubles as the top axis label. Options omit
        // the "dB" unit.
        let mut new_range = self.db_range;
        egui::Area::new(egui::Id::unique("graph_range_dropdown"))
            .order(egui::Order::Foreground)
            .fixed_pos(rect.left_top() + Vec2::new(4.0, 4.0))
            .constrain_to(rect)
            .show(ui.ctx(), |ui| {
                let w = &mut ui.style_mut().visuals.widgets;
                w.inactive.weak_bg_fill = Color32::TRANSPARENT;
                w.inactive.bg_fill = Color32::TRANSPARENT;
                w.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(86, 94, 108));
                w.inactive.fg_stroke = Stroke::new(1.0, COL_TEXT);
                w.hovered.weak_bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 16);
                w.hovered.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 16);
                w.hovered.bg_stroke = Stroke::new(1.0, Color32::from_rgb(120, 128, 142));
                w.open.weak_bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 16);
                w.open.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 16);
                ui.spacing_mut().button_padding = Vec2::new(4.0, 1.0);
                egui::ComboBox::from_id_salt("db_range")
                    .selected_text(format!("±{:.0}", new_range))
                    .width(46.0)
                    .show_ui(ui, |ui| {
                        for r in DB_RANGES {
                            ui.selectable_value(&mut new_range, r, format!("±{r:.0}"));
                        }
                    });
            });
        self.db_range = new_range;
    }

    /// Overlay the input and output FFT spectra on the graph. Vertical scale is dBFS from
    /// −96 dB (bottom) to 0 dB (top), independent of the EQ's ±dB axis.
    fn draw_analyzer(&mut self, painter: &egui::Painter, rect: Rect, fs: f64) {
        const FLOOR_DB: f32 = -96.0;
        let n = ANALYZER_FFT_SIZE;
        let bins = n / 2 + 1;
        self.analyzer.input.latest_into(&mut self.an_raw_in);
        self.analyzer.output.latest_into(&mut self.an_raw_out);
        spectrum_db(&self.an_raw_in, &mut self.an_fft, &mut self.an_db_in);
        spectrum_db(&self.an_raw_out, &mut self.an_fft, &mut self.an_db_out);
        for k in 0..bins {
            let raw_in = self.an_db_in[k].clamp(FLOOR_DB, 6.0);
            let raw_out = self.an_db_out[k].clamp(FLOOR_DB, 6.0);
            let si = &mut self.an_smooth_in[k];
            if raw_in >= *si {
                *si = raw_in;
            } else {
                *si += (raw_in - *si) * 0.25;
            }
            let so = &mut self.an_smooth_out[k];
            if raw_out >= *so {
                *so = raw_out;
            } else {
                *so += (raw_out - *so) * 0.25;
            }
        }
        let k_start = ((F_MIN * n as f64 / fs).ceil() as usize).clamp(1, bins - 1);
        let k_end = (((F_MAX * n as f64 / fs).floor() as usize).clamp(k_start, bins - 1)).min(bins - 1);
        let to_y = |db: f32| -> f32 {
            let t = ((db - FLOOR_DB) / (0.0 - FLOOR_DB)).clamp(0.0, 1.0);
            rect.bottom() - t * rect.height()
        };
        let make_pts = |db: &[f32]| -> Vec<Pos2> {
            (k_start..=k_end)
                .map(|k| {
                    let f = k as f64 * fs / n as f64;
                    Pos2::new(freq_to_x(f, rect), to_y(db[k]))
                })
                .collect()
        };
        let in_pts = make_pts(&self.an_smooth_in);
        let out_pts = make_pts(&self.an_smooth_out);
        if in_pts.len() >= 2 {
            painter.add(Shape::line(in_pts, Stroke::new(1.0, Color32::from_rgba_unmultiplied(130, 145, 170, 120))));
            painter.add(Shape::line(out_pts, Stroke::new(1.4, Color32::from_rgba_unmultiplied(110, 210, 255, 180))));
        }
        // Top-right: the top-left corner is occupied by the range dropdown.
        painter.text(
            Pos2::new(rect.right() - 6.0, rect.top() + 5.0),
            Align2::RIGHT_TOP,
            "FFT  in (dim) / out (bright)  ·  −96 dBFS…0 dBFS",
            FontId::proportional(9.0),
            COL_TEXT,
        );
    }

    fn draw_grid(&self, painter: &egui::Painter, rect: Rect, range: f32) {
        let font = FontId::proportional(10.0);
        // Frequency lines and labels.
        for &f in &[20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0] {
            let x = freq_to_x(f, rect);
            painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, COL_GRID));
            let label = if f >= 1000.0 { format!("{:.0}k", f / 1000.0) } else { format!("{f:.0}") };
            painter.text(Pos2::new(x + 3.0, rect.bottom() - 3.0), Align2::LEFT_BOTTOM, label, font.clone(), COL_TEXT);
        }
        // dB lines: 3 dB steps for the ±12 and ±18 ranges (twice the lines), 6 dB otherwise;
        // 0 dB is emphasised.
        let step = if range <= 18.0 { 3.0f32 } else { 6.0f32 };
        let mut db = -range.floor();
        while db <= range {
            let y = db_to_y(db, rect, range);
            let strong = db.abs() < 0.01;
            painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(if strong { 1.4 } else { 1.0 }, if strong { COL_GRID_STRONG } else { COL_GRID }));
            // Skip the extreme lines: the bottom-left corner is where the first frequency label
            // ("20") sits, and the top-left corner holds the range dropdown (which also labels
            // the top of the axis). This keeps the X and Y axis labels from overlapping.
            let extreme = db <= -range + 0.01 || db >= range - 0.01;
            if !extreme {
                painter.text(Pos2::new(rect.left() + 4.0, y - 1.0), Align2::LEFT_BOTTOM, format!("{db:+.0}"), font.clone(), COL_TEXT);
            }
            db += step;
        }
    }

    /// Create a band from a zone ghost in the first inactive slot.
    fn create_band(&mut self, _zone: Zone, core: &CoreBandParams, setter: &ParamSetter) -> bool {
        // Prefer an untouched inactive slot so a configured (greyed-out) disabled band is not
        // overwritten by a double-click on empty graph space.
        let idx = (0..NUM_BANDS)
            .find(|&i| !self.params.bands[i].enabled.value() && !self.disabled_band_visible(i))
            .or_else(|| (0..NUM_BANDS).find(|&i| !self.params.bands[i].enabled.value()));
        let Some(idx) = idx else {
            return false;
        };
        let b = &self.params.bands[idx];
        apply_core(setter, b, core);
        set_bool(setter, &b.enabled, true);
        b.set_used(true);
        self.selected = Some(idx);
        true
    }
}

fn order_of(b: &BandParamSet) -> i32 {
    b.order.value()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph_rect() -> Rect {
        Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(700.0, 400.0))
    }

    fn at(rect: Rect, fx: f32, fy: f32) -> Pos2 {
        Pos2::new(rect.left() + fx * rect.width(), rect.top() + fy * rect.height())
    }

    #[test]
    fn frequency_axis_is_log_and_round_trips() {
        let r = graph_rect();
        assert!((x_to_freq(r.left(), r) - F_MIN).abs() < 1e-9);
        assert!((x_to_freq(r.right(), r) - F_MAX).abs() < 1e-6);
        // The geometric centre of the graph is the geometric mean of the range limits.
        assert!((x_to_freq(r.center().x, r) - 632.4555).abs() < 0.01);
        for f in [20.0, 100.0, 1000.0, 7321.0, 20000.0] {
            let x = freq_to_x(f, r);
            assert!((x_to_freq(x, r) - f).abs() / f < 1e-4);
        }
    }

    #[test]
    fn db_axis_maps_zero_to_the_centre_line() {
        let r = graph_rect();
        assert!((db_to_y(0.0, r, 18.0) - r.center().y).abs() < 1e-4);
        assert!((db_to_y(18.0, r, 18.0) - r.top()).abs() < 1e-4);
        assert!((db_to_y(-18.0, r, 18.0) - r.bottom()).abs() < 1e-4);
        for db in [-18.0f32, -6.0, 3.5, 18.0] {
            let y = db_to_y(db, r, 18.0);
            assert!((y_to_db(y, r, 18.0) - db).abs() < 1e-4);
        }
        // Out-of-range values are clamped by the inverse mapping.
        assert_eq!(y_to_db(r.top() - 50.0, r, 18.0), 18.0);
    }

    #[test]
    fn hot_zones_follow_the_double_click_layout() {
        let r = graph_rect();
        // Bottom strip in the first/last third: HP on the left, LP on the right. Bottom middle
        // stays a bell.
        assert_eq!(zone_at(at(r, 0.10, 0.95), r), Zone::HighPass);
        assert_eq!(zone_at(at(r, 0.90, 0.95), r), Zone::LowPass);
        assert_eq!(zone_at(at(r, 0.50, 0.95), r), Zone::Bell);
        // Sides: shelves; middle: bell.
        assert_eq!(zone_at(at(r, 0.10, 0.50), r), Zone::LowShelf);
        assert_eq!(zone_at(at(r, 0.90, 0.50), r), Zone::HighShelf);
        assert_eq!(zone_at(at(r, 0.50, 0.50), r), Zone::Bell);
        assert_eq!(zone_at(at(r, 0.30, 0.50), r), Zone::Bell);
        assert_eq!(zone_at(at(r, 0.75, 0.50), r), Zone::HighShelf);
        // Just above the bottom strip on the side is still the shelf zone.
        assert_eq!(zone_at(at(r, 0.10, 0.70), r), Zone::LowShelf);
    }

    #[test]
    fn hover_ghost_uses_type_defaults_and_follows_the_cursor_gain() {
        // Hover defaults: Q 2, 6 dB/oct for LP/HP, bell and tilt, 12 dB/oct for shelves; ghost
        // gain follows the cursor's y position (0 dB on the centre line).
        let bell = Zone::Bell.params(1234.0, 5.0);
        assert_eq!(bell.kind, BandKind::Bell);
        assert_eq!(bell.slope_db_oct, 6.0);
        assert_eq!(bell.gain_db, 5.0);
        assert_eq!(bell.q, NEUTRAL_Q);
        assert_eq!(Zone::Bell.params(1234.0, 0.0).gain_db, 0.0);

        let ls = Zone::LowShelf.params(500.0, -7.5);
        assert_eq!(ls.kind, BandKind::LowShelf);
        assert_eq!(ls.slope_db_oct, 12.0);
        assert_eq!(ls.gain_db, -7.5);
        let hs = Zone::HighShelf.params(6000.0, 9.0);
        assert_eq!(hs.kind, BandKind::HighShelf);
        assert_eq!(hs.slope_db_oct, 12.0);

        for zone in [Zone::LowPass, Zone::HighPass] {
            let p = zone.params(300.0, 12.0);
            assert_eq!(p.kind, zone.kind());
            assert_eq!(p.slope_db_oct, 6.0);
            assert_eq!(p.gain_db, 0.0); // LP/HP have no gain
            assert_eq!(p.q, NEUTRAL_Q);
            assert_eq!(p.freq, 300.0);
        }
        // Gain is clamped to the core range.
        assert_eq!(Zone::Bell.params(1000.0, 100.0).gain_db, GAIN_MAX_DB);
    }

    #[test]
    fn handle_positions_put_lp_hp_on_the_zero_line() {
        let r = graph_rect();
        let bell = Zone::Bell.params(1000.0, 6.0);
        let hp = handle_position(&bell, r, 18.0);
        assert!((hp.x - freq_to_x(1000.0, r)).abs() < 1e-3);
        assert!(hp.y < r.center().y); // +6 dB is above the centre line

        let lp = Zone::LowPass.params(1000.0, 0.0);
        let hlp = handle_position(&lp, r, 18.0);
        assert!((hlp.y - r.center().y).abs() < 1e-4);
    }

    #[test]
    fn removing_a_band_resets_every_parameter_to_its_slot_default() {
        use std::collections::HashMap;
        use std::sync::Mutex;

        use nice_plug::context::gui::GuiContextInner;
        use nice_plug::prelude::ParamPtr;

        struct MockCtx {
            writes: Mutex<HashMap<ParamPtr, f32>>,
        }
        impl GuiContextInner for MockCtx {
            fn plugin_api(&self) -> PluginApi {
                PluginApi::Clap
            }
            unsafe fn raw_begin_set_parameter(&self, _param: ParamPtr) {}
            unsafe fn raw_set_parameter_normalized(&self, param: ParamPtr, normalized: f32) {
                self.writes.lock().unwrap().insert(param, normalized);
            }
            unsafe fn raw_end_set_parameter(&self, _param: ParamPtr) {}
            fn get_state(&self) -> PluginState {
                unimplemented!("not needed for parameter reset")
            }
            fn set_state(&self, _state: PluginState) {}
            fn request_restart(&self) {}
        }

        let idx = 3;
        let defaults = BandParamSet::new(idx);
        // A band with non-default values everywhere it matters, simulating a configured band.
        let mut b = BandParamSet::new(idx);
        b.enabled = BoolParam::new("On", true);
        b.kind = EnumParam::new("Type", BandKindParam::HighShelf);
        b.freq = FloatParam::new("Frequency", 4321.0, defaults.freq.range());
        b.gain = FloatParam::new("Gain", 7.5, defaults.gain.range());
        b.q = FloatParam::new("Q", 2.5, defaults.q.range());
        b.order = IntParam::new("Order", 8, defaults.order.range());
        b.set_phase(PhaseModeParam::Linear);
        b.set_kernel(KernelPresetParam::Long);
        b.dyn_on = BoolParam::new("Dynamics on", true);
        b.dyn_mode = EnumParam::new("Mode", DynamicsModeParam::UpwardCompression);
        b.dyn_detector = EnumParam::new("Detector", DetectorParam::Peak);
        b.dyn_weighting = EnumParam::new("Detector weighting", WeightingParam::K);
        b.dyn_attack = FloatParam::new("Attack", 42.0, defaults.dyn_attack.range());
        b.dyn_range = FloatParam::new("Max range", 30.0, defaults.dyn_range.range());
        b.set_sat_pre_type(SaturationKindParam::Tape);
        b.sat_pre_drive = FloatParam::new("Pre drive", 12.0, defaults.sat_pre_drive.range());
        b.set_sat_post_type(SaturationKindParam::Tube);
        b.set_sat_os(OversampleParam::X8);
        b.set_used(true);

        let ctx = MockCtx {
            writes: Mutex::new(HashMap::new()),
        };
        let setter = ParamSetter::new(&ctx);
        reset_band(&setter, &b, idx);

        macro_rules! check {
            ($($field:ident),* $(,)?) => {$(
                let ptr = b.$field.as_ptr();
                let want = defaults.$field.preview_normalized(defaults.$field.value());
                let got = ctx.writes.lock().unwrap().get(&ptr).copied();
                let got = got.unwrap_or_else(|| panic!("field {} was not reset", stringify!($field)));
                assert!(
                    (got - want).abs() < 1e-6,
                    "field {} reset to normalized {got}, expected {want}",
                    stringify!($field)
                );
            )*};
        }
        check!(
            enabled, kind, freq, gain, q, order,
            dyn_on, dyn_mode, dyn_detector, dyn_rms_ms, dyn_weighting, dyn_threshold, dyn_ratio, dyn_knee,
            dyn_attack, dyn_release, dyn_shape, dyn_range, dyn_src_own, dyn_src_full, dyn_offset,
            sat_pre_drive, sat_pre_mix, sat_pre_trim,
            sat_post_drive, sat_post_mix, sat_post_trim,
        );
        assert_eq!(ctx.writes.lock().unwrap().len(), 27, "every host parameter must be written");
        // Persisted (non-parameter) mode settings are reset directly too.
        assert_eq!(b.phase(), PhaseModeParam::Minimum);
        assert_eq!(b.kernel(), KernelPresetParam::Balanced);
        assert_eq!(b.sat_pre_type(), SaturationKindParam::Off);
        assert_eq!(b.sat_post_type(), SaturationKindParam::Off);
        assert_eq!(b.sat_os(), OversampleParam::X2);
        assert!(!b.is_used(), "removing a band clears its used flag");
    }

    #[test]
    fn q_slider_is_hidden_where_it_has_no_effect() {
        // Order-1 LP/HP and shelves are single real poles: no Q control.
        assert!(!q_control_visible(BandKind::LowPass, 1));
        assert!(!q_control_visible(BandKind::HighPass, 1));
        assert!(!q_control_visible(BandKind::LowShelf, 1));
        assert!(!q_control_visible(BandKind::HighShelf, 1));
        // Higher orders and bells at every order do have Q.
        assert!(q_control_visible(BandKind::LowPass, 2));
        assert!(q_control_visible(BandKind::HighShelf, 3));
        assert!(q_control_visible(BandKind::Bell, 1));
        assert!(q_control_visible(BandKind::Bell, 16));
        // Tilt has no Q control at any slope.
        assert!(!q_control_visible(BandKind::Tilt, 1));
        assert!(!q_control_visible(BandKind::Tilt, 2));
    }

    #[test]
    fn slope_step_arrows_wrap_around_both_ends() {
        let ladder: Vec<f64> = BandKind::Bell.slope_options();
        assert_eq!(ladder.first(), Some(&6.0));
        assert_eq!(ladder.last(), Some(&96.0));
        assert_eq!(step_slope(&ladder, 6.0, -1), 96.0, "previous on the first step wraps to the last");
        assert_eq!(step_slope(&ladder, 96.0, 1), 6.0, "next on the last step wraps to the first");
        assert_eq!(step_slope(&ladder, 12.0, 1), 18.0);
        assert_eq!(step_slope(&ladder, 12.0, -1), 6.0);
        // An off-ladder value starts from the first step.
        assert_eq!(step_slope(&ladder, 17.0, 1), 12.0);
        assert_eq!(step_slope(&[], 12.0, 1), 12.0);
    }

    #[test]
    fn slider_double_click_resets_to_default_over_any_click_jump() {
        // Double-click (even when the click-position jump also reported a change) -> default.
        assert_eq!(slider_commit(true, true, 5.0, -24.0), Some(-24.0));
        assert_eq!(slider_commit(true, false, 5.0, -24.0), Some(-24.0));
        // Normal drag or click -> edited value.
        assert_eq!(slider_commit(false, true, 5.0, -24.0), Some(5.0));
        // Untouched slider -> nothing written.
        assert_eq!(slider_commit(false, false, 5.0, -24.0), None);
    }

    #[test]
    fn slider_display_precision_follows_magnitude() {
        // Frequency / dB / timing: 0.01 below 100, 0.1 for 100..1000, 1 above.
        for (v, want) in [(0.0, 2), (50.0, 2), (99.99, 2), (100.0, 1), (511.6, 1), (999.0, 1), (1000.0, 0), (12345.0, 0)] {
            assert_eq!(display_decimals(Precision::General, v), want, "general {v}");
            assert_eq!(display_decimals(Precision::General, -v), want, "general {v}");
        }
        // Q: 0.001 below 1, 0.01 above.
        for (v, want) in [(0.1, 3), (0.707, 3), (0.999, 3), (1.0, 2), (2.5, 2), (30.0, 2)] {
            assert_eq!(display_decimals(Precision::Q, v), want, "Q {v}");
        }
    }

    #[test]
    fn slider_rows_share_label_rail_and_value_columns() {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 600.0))),
            ..Default::default()
        };
        // (label, slider left, slider right, value field right)
        let mut rows: Vec<(&str, f32, f32, f32)> = vec![];
        let _ = ctx.run_ui(input, |ui| {
            ui.set_max_width(300.0);
            for (label, val, suffix) in [
                ("Gain", 4.0f32, " dB"),
                ("RMS window", 10.0, " ms"),
                ("Own band ×", 1.0, ""),
                ("Fullband in ×", 0.0, ""),
            ] {
                let row_width = ui.available_width();
                let spacing = ui.spacing().item_spacing.x;
                let rail = (row_width - LABEL_COL_WIDTH - VALUE_COL_WIDTH - 2.0 * spacing).max(40.0);
                ui.horizontal(|ui| {
                    label_cell(ui, label);
                    ui.spacing_mut().slider_width = rail;
                    let mut v = val;
                    let slider = ui.add(egui::Slider::new(&mut v, -80.0..=100.0).show_value(false));
                    let (value_rect, _) = ui.allocate_exact_size(
                        Vec2::new(VALUE_COL_WIDTH, ui.spacing().interact_size.y),
                        Sense::hover(),
                    );
                    let r = ui.scope_builder(
                        egui::UiBuilder::new()
                            .max_rect(value_rect)
                            .layout(egui::Layout::right_to_left(egui::Align::Center)),
                        |ui| ui.add(egui::DragValue::new(&mut v).suffix(suffix).fixed_decimals(1)),
                    );
                    rows.push((label, slider.rect.left(), slider.rect.right(), r.inner.rect.right()));
                });
            }
        });
        assert_eq!(rows.len(), 4);
        let (_, left0, right0, value0) = rows[0];
        for (label, left, right, value_right) in &rows {
            assert!((left - left0).abs() < 0.01, "{label}: rail left {left} != {left0}");
            assert!((right - right0).abs() < 0.01, "{label}: rail right {right} != {right0}");
            assert!(
                (value_right - value0).abs() < 0.01,
                "{label}: value right {value_right} != {value0}"
            );
        }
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
    fn listening_modes_are_locked_to_focus_and_mutually_exclusive() {
        let make_ui = |enabled: [bool; 3]| -> (EqUi, Arc<EqParams>, Arc<AuditionState>) {
            let mut params = EqParams::default();
            for (i, kind) in [BandKindParam::Bell, BandKindParam::Bell, BandKindParam::Tilt].into_iter().enumerate() {
                params.bands[i].enabled = BoolParam::new("On", enabled[i]);
                params.bands[i].kind = EnumParam::new("Type", kind);
            }
            let params = Arc::new(params);
            let audition = Arc::new(AuditionState::new());
            let ui = EqUi::new(
                params.clone(),
                Arc::new(AtomicU32::new(48_000.0f32.to_bits())),
                Arc::new(AtomicU32::new(0)),
                Arc::new((0..NUM_BANDS).map(|_| AtomicU32::new(0)).collect()),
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
    fn keyboard_focus_is_surrendered_unless_a_text_field_is_editing() {
        let ctx = egui::Context::default();
        // A clicked non-text widget (button, slider, ...) must not keep keyboard focus, otherwise
        // the editor claims all keys and host shortcuts stop working.
        let widget_id = egui::Id::unique("some_clicked_widget");
        ctx.memory_mut(|m| m.request_focus(widget_id));
        assert!(ctx.egui_wants_keyboard_input());
        release_transient_focus(&ctx);
        assert!(!ctx.egui_wants_keyboard_input(), "focus on a non-text widget must be released");

        // An active text field (editing a slider's number) keeps focus so typing still works.
        let mut text = String::new();
        let mut edit_id = None;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0))),
            ..Default::default()
        };
        let _ = ctx.run_ui(input, |ui| {
            let r = ui.text_edit_singleline(&mut text);
            r.request_focus();
            edit_id = Some(r.id);
        });
        let edit_id = edit_id.expect("text edit was built");
        assert_eq!(ctx.memory(|m| m.focused()), Some(edit_id));
        assert!(ctx.text_edit_focused());
        release_transient_focus(&ctx);
        assert_eq!(ctx.memory(|m| m.focused()), Some(edit_id), "text editing must keep the keyboard");
        assert!(ctx.egui_wants_keyboard_input());

        // Clicking a slider's number part to type a value must also keep focus (the DragValue
        // stores its edit state on the click frame).
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0));
        let input = |events: Vec<egui::Event>| egui::RawInput {
            screen_rect: Some(screen),
            events,
            ..Default::default()
        };
        let mut number = 0.0f32;
        let mut run = |ctx: &egui::Context, events: Vec<egui::Event>| -> Pos2 {
            let mut pos = Pos2::ZERO;
            let _ = ctx.run_ui(input(events), |ui| {
                let r = ui.add(egui::DragValue::new(&mut number));
                pos = r.rect.center();
            });
            pos
        };
        let pos = run(&ctx, vec![]);
        run(
            &ctx,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        );
        run(
            &ctx,
            vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        );
        assert!(ctx.text_edit_focused(), "clicking the number field must enter text editing");
        release_transient_focus(&ctx);
        assert!(ctx.egui_wants_keyboard_input(), "number editing must keep the keyboard");
    }

    #[test]
    fn band_colors_are_distinct_and_opaque() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..NUM_BANDS {
            let c = band_color(i);
            assert_eq!(c.a(), 255);
            seen.insert((c.r(), c.g(), c.b()));
        }
        // Golden-angle hues: the first 24 bands should all differ (no exact RGB collisions).
        assert!(seen.len() >= NUM_BANDS - 1, "band colours collide: {}", seen.len());
    }
}
