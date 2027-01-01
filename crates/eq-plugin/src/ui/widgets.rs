//! Shared editor widgets and parameter helpers: toggle buttons, aligned slider rows, choice
//! rows, vector icons, value formatting, keyboard-focus release and the host-parameter setters
//! (including the full-band reset).

use egui::{Align2, Color32, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use eq_core::BandParams as CoreBandParams;
use eq_core::params::slope_to_order;
use nice_plug::context::gui::ParamSetter;
use nice_plug::params::InternalParamMut;
use nice_plug::prelude::*;

use super::theme::{COL_BG, COL_DANGER, COL_TEXT, lighten, with_alpha};
use crate::params::{BandKindParam, BandParamSet, DynamicsParamSet, ShapeParam};
/// Fixed-width label column shared by the control rows so the controls line up even for long
/// labels.
const LABEL_COL_WIDTH: f32 = 64.0;
/// Fixed-width, right-aligned value column for slider rows.
const VALUE_COL_WIDTH: f32 = 64.0;

/// Display precision class for slider values.
#[derive(Clone, Copy)]
pub(super) enum Precision {
    /// Frequency / dB / timing / ratio / mix: 0.01 below 100, 0.1 for 100..1000, 1 above.
    General,
    /// Q: 0.001 below 1, 0.01 above.
    Q,
    /// Whole percentages (relative Amount).
    Percent,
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
        Precision::Percent => 0,
    }
}

fn label_cell_styled(ui: &mut egui::Ui, label: &str, font_id: egui::FontId) {
    // Allocate the full column width and paint the label directly: child-UI helpers shrink the
    // allocated space to the text width, which would shift the slider rail left for short labels.
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(LABEL_COL_WIDTH, ui.spacing().interact_size.y),
        Sense::hover(),
    );
    let color = if ui.is_enabled() {
        ui.visuals().text_color()
    } else {
        ui.visuals().text_color().gamma_multiply(0.5)
    };
    ui.painter().text(
        Pos2::new(rect.left(), rect.center().y),
        Align2::LEFT_CENTER,
        label,
        font_id,
        color,
    );
}

pub(super) static FONT_SIZE_MID: f32 = 11.0;
pub(super) static BODY_MID: egui::FontId = egui::FontId::proportional(FONT_SIZE_MID);

pub(super) fn label_cell(ui: &mut egui::Ui, label: &str) {
    label_cell_styled(ui, label, BODY_MID.clone());
}

/// Compact inline label using the same small font as [`label_cell`], without reserving the fixed
/// label column width. Used by controls that pack several parameters into one row.
pub(super) fn compact_label(ui: &mut egui::Ui, label: &str) {
    ui.label(
        egui::RichText::new(label)
            .font(BODY_MID.clone())
            .color(COL_TEXT),
    );
}

/// One option of a [`choice_row`]: value, abbreviated button label, full tooltip text.
pub(super) type Choice<T> = (T, &'static str, &'static str);

/// Build the option list for [`choice_row`] from an enum's values: abbreviated button labels,
/// with the original full labels in tooltips.
pub(super) fn choices<T: Copy>(
    values: impl IntoIterator<Item = T>,
    short: fn(T) -> &'static str,
    full: fn(T) -> &'static str,
) -> Vec<Choice<T>> {
    values.into_iter().map(|v| (v, short(v), full(v))).collect()
}

/// Halve the horizontal gap between the buttons that follow in a multi-button row. Call it
/// right after the row's label cell: egui inserts `item_spacing` after each widget as it is
/// added, so the label-to-first-button gap keeps its normal width while the button-to-button
/// gaps are halved.
pub(super) fn compact_button_spacing(ui: &mut egui::Ui) {
    ui.spacing_mut().item_spacing.x *= 0.5;
}

/// Row of side-by-side selectable text buttons for an enum-like control. Returns the newly picked
/// value when the user selects a different option than `current`; each button's tooltip is the
/// full label of the replaced dropdown. Buttons sit at half the normal horizontal spacing.
pub(super) fn choice_row<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    label: &str,
    current: T,
    options: &[Choice<T>],
) -> Option<T> {
    let mut picked = None;
    ui.horizontal(|ui| {
        label_cell(ui, label);
        compact_button_spacing(ui);
        for &(value, short, tip) in options {
            let selected = value == current;
            let resp = toggle_button(ui, selected, short);
            let resp = if tip != short {
                resp.on_hover_text(tip)
            } else {
                resp
            };
            if resp.clicked() && !selected {
                picked = Some(value);
            }
        }
    });
    picked
}

/// Row of band-type icon buttons in [`BandKindParam::ALL`] order. Returns the newly picked
/// kind when the user selects a different option than `current`.
pub(super) fn band_kind_row(ui: &mut egui::Ui, current: BandKindParam) -> Option<BandKindParam> {
    let mut picked = None;
    ui.horizontal(|ui| {
        label_cell(ui, "Type");
        compact_button_spacing(ui);
        for kind in BandKindParam::ALL {
            let selected = kind == current;
            let resp = band_kind_button(ui, selected, kind).on_hover_text(kind.label());
            if resp.clicked() && !selected {
                picked = Some(kind);
            }
        }
    });
    picked
}

/// Selectable button showing only a curve preview for a band type.
fn band_kind_button(ui: &mut egui::Ui, selected: bool, kind: BandKindParam) -> egui::Response {
    icon_toggle_button(ui, selected, 32.0, |painter, rect, fg| {
        draw_band_kind_icon(painter, rect, kind, fg);
    })
}

/// Row of ballistics mode icon buttons. Returns the newly picked shape when the user selects a
/// different option than `current`.
pub(super) fn ballistics_shape_buttons(
    ui: &mut egui::Ui,
    current: ShapeParam,
) -> Option<ShapeParam> {
    let mut picked = None;
    for (value, tip) in [
        (
            ShapeParam::Exponential,
            "Quick initial movement that settles smoothly into the target level",
        ),
        (
            ShapeParam::Opto,
            "Rounded, slow-start response that glides into the target level",
        ),
        (
            ShapeParam::Vca,
            "Fast, springy response with a slight overshoot before settling",
        ),
    ] {
        let selected = value == current;
        let resp = icon_toggle_button(ui, selected, 48.0, |painter, rect, fg| {
            draw_ballistics_icon(painter, rect, value, fg);
        })
        .on_hover_text(tip);
        if resp.clicked() && !selected {
            picked = Some(value);
        }
    }
    picked
}

/// Selectable icon-only button with the shared toggle frame. `paint` receives the foreground
/// colour to draw the icon with.
fn icon_toggle_button(
    ui: &mut egui::Ui,
    selected: bool,
    width: f32,
    paint: impl FnOnce(&egui::Painter, Rect, Color32),
) -> egui::Response {
    let height = ui.spacing().interact_size.y;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, selected, None);
    paint(ui.painter(), rect, fg);
    response
}

/// Sample a normalized curve `y(x)` into a polyline inside `plot` (`y = 0` top, `1` bottom).
/// Curves may extend outside the plot; the painter clips them to `plot`.
fn sample_curve(plot: Rect, curve: impl Fn(f32) -> f32) -> Vec<Pos2> {
    const STEPS: usize = 48;
    (0..=STEPS)
        .map(|i| {
            let x = i as f32 / STEPS as f32;
            Pos2::new(
                plot.left() + x * plot.width(),
                plot.top() + curve(x) * plot.height(),
            )
        })
        .collect()
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Draw a small curve preview for a band type inside a button.
fn draw_band_kind_icon(painter: &egui::Painter, rect: Rect, kind: BandKindParam, color: Color32) {
    // Normalized vertical positions: boost plateau near the top, baseline/floor near the bottom.
    const TOP: f32 = 0.15;
    const BOTTOM: f32 = 0.85;
    let plot = rect.shrink2(Vec2::new(4.0, 3.0));
    let stroke = Stroke::new(1.5, color);
    // Shelf boost hides the baseline in the boosted region; keep a dimmed ghost line underneath.
    if matches!(kind, BandKindParam::LowShelf | BandKindParam::HighShelf) {
        let y = plot.top() + BOTTOM * plot.height();
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(1.5, color.gamma_multiply(0.35)),
        );
    }
    // LP/HP: plateau with a rounded knee into a 60° straight line that runs off the bottom.
    let hp_lp_slope = 60.0_f32.to_radians().tan() * plot.width() / plot.height();
    let hp_lp_curve = |x: f32| {
        const KNEE: f32 = 0.45;
        const SOFTNESS: f32 = 0.06;
        let t = (x - KNEE) / SOFTNESS;
        TOP + hp_lp_slope * SOFTNESS * (1.0 + t.exp()).ln()
    };
    let curve = |x: f32| match kind {
        BandKindParam::HighPass => hp_lp_curve(1.0 - x),
        BandKindParam::LowPass => hp_lp_curve(x),
        BandKindParam::LowShelf => {
            let s = smoothstep((x - 0.30) / 0.40);
            TOP + (BOTTOM - TOP) * s
        }
        BandKindParam::HighShelf => {
            let s = smoothstep((1.0 - x - 0.30) / 0.40);
            TOP + (BOTTOM - TOP) * s
        }
        BandKindParam::Bell => {
            let d = (x - 0.5) / 0.19;
            BOTTOM - (BOTTOM - TOP) * (-d * d).exp()
        }
        BandKindParam::Tilt => BOTTOM + (TOP - BOTTOM) * smoothstep(x),
    };
    painter
        .with_clip_rect(plot)
        .add(Shape::line(sample_curve(plot, curve), stroke));
}

/// Normalized attack (`attack = true`, rising 0 → 1) or release (falling 1 → 0) envelope level
/// for a ballistics mode at normalized phase time `t`.
fn ballistics_level(shape: ShapeParam, attack: bool, t: f32) -> f32 {
    match shape {
        ShapeParam::Exponential => {
            const RATE: f32 = 4.0;
            let end = (-RATE).exp();
            if attack {
                (1.0 - (-RATE * t).exp()) / (1.0 - end)
            } else {
                ((-RATE * t).exp() - end) / (1.0 - end)
            }
        }
        ShapeParam::Opto => {
            const RATE: f32 = 4.5;
            let end = (1.0 + RATE) * (-RATE).exp();
            if attack {
                (1.0 - (1.0 + RATE * t) * (-RATE * t).exp()) / (1.0 - end)
            } else {
                let h = (1.0 + RATE * t) * (-RATE * t).exp();
                (h - end) / (1.0 - end)
            }
        }
        ShapeParam::Vca => {
            const ZETA: f32 = 0.45;
            const OMEGA: f32 = 8.0;
            let a = ZETA * OMEGA;
            let wd = OMEGA * (1.0 - ZETA * ZETA).sqrt();
            let homog = |t: f32| (-a * t).exp() * ((wd * t).cos() + (a / wd) * (wd * t).sin());
            let end = homog(1.0);
            if attack {
                (1.0 - homog(t)) / (1.0 - end)
            } else {
                (homog(t) - end) / (1.0 - end)
            }
        }
    }
}

/// Draw a small envelope preview for a ballistics mode: attack over the first quarter, release
/// over the remaining three quarters.
fn draw_ballistics_icon(painter: &egui::Painter, rect: Rect, shape: ShapeParam, color: Color32) {
    const TARGET: f32 = 0.2;
    const BASELINE: f32 = 0.82;
    const ATTACK_SPLIT: f32 = 0.25;
    let plot = rect.shrink2(Vec2::new(4.0, 3.0));
    let curve = |x: f32| {
        let level = if x < ATTACK_SPLIT {
            ballistics_level(shape, true, x / ATTACK_SPLIT)
        } else {
            ballistics_level(shape, false, (x - ATTACK_SPLIT) / (1.0 - ATTACK_SPLIT))
        };
        BASELINE + (TARGET - BASELINE) * level
    };
    painter.with_clip_rect(plot).add(Shape::line(
        sample_curve(plot, curve),
        Stroke::new(1.5, color),
    ));
}

/// Frequency readout shared by the band list, band labels and the sidechain EQ editor.
pub(super) fn fmt_freq(f: f64) -> String {
    if f < 1000.0 {
        format!("{f:.0} Hz")
    } else {
        format!("{:.2} kHz", f / 1000.0)
    }
}

/// Slope ladder row: previous arrow, dropdown and next arrow. Returns the newly chosen slope when
/// it differs from `current`.
pub(super) fn slope_row(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    options: &[f64],
    current: f64,
) -> Option<f64> {
    let mut chosen = current;
    ui.horizontal(|ui| {
        label_cell(ui, "Slope");
        if step_arrow(ui, "⏴", "Previous slope") {
            chosen = step_slope(options, current, -1);
        }
        egui::ComboBox::from_id_salt(id_salt)
            .selected_text(format!("{:.0} dB/oct", current))
            .width(100.0)
            .show_ui(ui, |ui| {
                for s in options {
                    ui.selectable_value(&mut chosen, *s, format!("{s:.0} dB/oct"));
                }
            });
        if step_arrow(ui, "⏵", "Next slope") {
            chosen = step_slope(options, current, 1);
        }
    });
    ((chosen - current).abs() > 1e-6).then_some(chosen)
}

/// One step along the slope ladder with wraparound (`dir` = −1 previous, +1 next). Unknown
/// `current` values start from the first ladder step.
pub(super) fn step_slope(options: &[f64], current: f64, dir: i32) -> f64 {
    if options.is_empty() {
        return current;
    }
    let n = options.len() as i32;
    let idx = options
        .iter()
        .position(|s| (s - current).abs() < 1e-6)
        .unwrap_or(0) as i32;
    options[(idx + dir).rem_euclid(n) as usize]
}

/// Compact step-arrow button for cycling a dropdown: square corners, tight left/right padding
/// and tighter spacing to the neighbours placed after it (so the arrow hugs its dropdown).
pub(super) fn step_arrow(ui: &mut egui::Ui, glyph: &str, tip: &str) -> bool {
    ui.spacing_mut().button_padding.x = 2.0;
    ui.spacing_mut().item_spacing.x = 4.0;
    let side = ui.spacing().interact_size.y;
    ui.add(
        egui::Button::new(glyph)
            .small()
            .min_size(Vec2::new(side, side)),
    )
    .on_hover_text(tip)
    .clicked()
}

/// Paint the frame of a selectable button-like widget: selected buttons are blue and get a
/// slightly lighter background on hover; unselected buttons use the normal hover fill/border.
/// An optional foreground tint marks destructive actions and also tints their hover frame.
/// Returns the foreground colour for the content.
fn paint_toggle_frame(
    ui: &egui::Ui,
    rect: Rect,
    response: &egui::Response,
    selected: bool,
    tint: Option<Color32>,
) -> Color32 {
    let enabled = ui.is_enabled();
    let visuals = ui.style().interact_selectable(response, selected);
    let hovered = response.hovered() && enabled;
    let bg = if selected {
        if hovered {
            lighten(ui.visuals().selection.bg_fill, 0.14)
        } else {
            ui.visuals().selection.bg_fill
        }
    } else if hovered {
        match tint {
            Some(c) => with_alpha(c, 45),
            None => visuals.weak_bg_fill,
        }
    } else {
        visuals.weak_bg_fill
    };
    let stroke = match tint {
        Some(c) if hovered => Stroke::new(visuals.bg_stroke.width.max(1.0), c.gamma_multiply(0.8)),
        _ => visuals.bg_stroke,
    };
    let base_fg = tint.unwrap_or(visuals.fg_stroke.color);
    let fg = if enabled {
        base_fg
    } else {
        base_fg.gamma_multiply(0.5)
    };
    let painter = ui.painter();
    painter.rect_filled(rect, visuals.corner_radius, bg);
    if stroke.width > 0.0 {
        painter.rect_stroke(
            rect,
            visuals.corner_radius,
            stroke,
            egui::StrokeKind::Inside,
        );
    }
    fg
}

/// Selectable text button matching egui's selectable label look, with the selected+hover
/// background lightening that egui's built-in button does not provide.
pub(super) fn toggle_button(ui: &mut egui::Ui, selected: bool, text: &str) -> egui::Response {
    let font = egui::TextStyle::Button.resolve(ui.style());
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font, Color32::PLACEHOLDER);
    let padding = ui.spacing().button_padding;
    let min_height = ui.spacing().interact_size.y;
    let size = Vec2::new(
        (galley.size().x + 2.0 * padding.x).max(min_height),
        (galley.size().y + 2.0 * padding.y).max(min_height),
    );
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, selected, None);
    ui.painter().galley(
        Pos2::new(
            rect.center().x - galley.size().x / 2.0,
            rect.center().y - galley.size().y / 2.0,
        ),
        galley,
        fg,
    );
    response
}

/// Simplified vector trash-can icon button (replaces the busy emoji glyph), tinted as a
/// destructive action.
pub(super) fn trash_button(ui: &mut egui::Ui) -> egui::Response {
    let height = ui.spacing().interact_size.y;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(26.0, height), Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, false, Some(COL_DANGER));
    let painter = ui.painter();
    let c = rect.center();
    let stroke = Stroke::new(1.5, fg);
    // Lid with a small handle.
    painter.line_segment(
        [
            Pos2::new(c.x - 4.5, c.y - 2.8),
            Pos2::new(c.x + 4.5, c.y - 2.8),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(c.x - 1.8, c.y - 2.8),
            Pos2::new(c.x - 1.8, c.y - 4.6),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(c.x + 1.8, c.y - 2.8),
            Pos2::new(c.x + 1.8, c.y - 4.6),
        ],
        stroke,
    );
    painter.line_segment(
        [
            Pos2::new(c.x - 1.8, c.y - 4.6),
            Pos2::new(c.x + 1.8, c.y - 4.6),
        ],
        stroke,
    );
    // Body.
    let body = Rect::from_min_max(
        Pos2::new(c.x - 3.4, c.y - 1.6),
        Pos2::new(c.x + 3.4, c.y + 5.2),
    );
    painter.rect_stroke(body, 1.0, stroke, egui::StrokeKind::Middle);
    response
}

/// Vector chevron button for the dynamics instance order controls. Uses the same frame and
/// line weight as [`trash_button`] so the card header controls match.
pub(super) fn chevron_button(ui: &mut egui::Ui, up: bool) -> egui::Response {
    let height = ui.spacing().interact_size.y;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(26.0, height), Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, false, None);
    let c = rect.center();
    let half_w = 4.0;
    let half_h = 2.5;
    let (tip, left, right) = if up {
        (
            Pos2::new(c.x, c.y - half_h),
            Pos2::new(c.x - half_w, c.y + half_h),
            Pos2::new(c.x + half_w, c.y + half_h),
        )
    } else {
        (
            Pos2::new(c.x, c.y + half_h),
            Pos2::new(c.x - half_w, c.y - half_h),
            Pos2::new(c.x + half_w, c.y - half_h),
        )
    };
    ui.painter()
        .add(Shape::line(vec![left, tip, right], Stroke::new(1.5, fg)));
    response
}

/// Compact vector headphones icon button (the emoji glyph is too busy at small sizes). Draws a
/// headband arc and two ear cups with egui shapes and paints the same frame as a selectable
/// label (including hover/selected border and background).
pub(super) fn headphones_button(ui: &mut egui::Ui, selected: bool) -> egui::Response {
    let height = ui.spacing().interact_size.y;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(26.0, height), Sense::click());
    let fg = paint_toggle_frame(ui, rect, &response, selected, None);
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

/// Fill the area between a screen-space polyline and a horizontal line `floor_y` with a flat
/// colour using a triangle strip (the curve is generally concave, so convex-polygon shapes are
/// unsuitable).
pub(super) fn fill_between(painter: &egui::Painter, pts: &[Pos2], floor_y: f32, color: Color32) {
    if pts.len() < 2 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    for p in pts {
        mesh.colored_vertex(*p, color);
        mesh.colored_vertex(Pos2::new(p.x, floor_y), color);
    }
    for i in 0..pts.len() - 1 {
        let a = (2 * i) as u32;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        mesh.add_triangle(a, b, c);
        mesh.add_triangle(b, d, c);
    }
    painter.add(Shape::mesh(mesh));
}

/// Drag sensitivity for a numeric field. Linear ranges use a constant speed. Skewed ranges whose
/// values are all positive use a value-proportional (logarithmic) speed, so one pixel changes the
/// same percentage at every point instead of jumping wildly at the low end (e.g. Release 1 ms).
/// Ranges crossing zero use the linear speed because a logarithmic feel is not meaningful there.
fn drag_value_speed(value: f32, min: f32, max: f32, logarithmic: bool) -> f64 {
    let span = (max - min).abs().max(1e-6) as f64;
    if logarithmic && min > 0.0 && max > min {
        let ln_ratio = (max as f64 / min as f64).ln();
        (value.abs() as f64 * ln_ratio / 300.0).max(1e-12)
    } else {
        (span / 300.0).max(1e-6)
    }
}

/// Draggable numeric field with skew-aware drag speed and fixed decimals. `min_width` widens the
/// field to a fixed column width when set (used to align compact fields with the slider rows).
#[allow(clippy::too_many_arguments)]
fn drag_value_field(
    ui: &mut egui::Ui,
    value: &mut f32,
    suffix: &str,
    min: f32,
    max: f32,
    logarithmic: bool,
    decimals: usize,
    min_width: Option<f32>,
) -> egui::Response {
    let speed = drag_value_speed(*value, min, max, logarithmic);
    let mut drag = egui::DragValue::new(value)
        .range(min..=max)
        .speed(speed)
        .suffix(suffix)
        .fixed_decimals(decimals);
    if let Some(width) = min_width {
        drag = drag.min_size(Vec2::new(width, ui.spacing().interact_size.y));
    }
    ui.add(drag)
}

/// Compact parameter field: a plain label followed by a draggable numeric text field (no
/// slider), for rows that pack several controls side by side. Uses the same skew-aware drag speed
/// and formatting as the slider rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn compact_param_field(
    ui: &mut egui::Ui,
    setter: &ParamSetter,
    label: &str,
    param: &FloatParam,
    suffix: &str,
    precision: Precision,
    tip: &str,
    width: f32,
) {
    let (min, max) = range_bounds(param.range());
    let logarithmic = range_is_logarithmic(param.range());
    let mut value = param.value().clamp(min, max);
    let decimals = display_decimals(precision, value);
    compact_label(ui, label);
    let response = drag_value_field(
        ui,
        &mut value,
        suffix,
        min,
        max,
        logarithmic,
        decimals,
        Some(width),
    );
    let response = if tip.is_empty() {
        response
    } else {
        response.on_hover_text(tip)
    };
    if response.changed() {
        set_f32(setter, param, value);
    }
    attach_value_context_menu(
        &response,
        value,
        param.default_plain_value(),
        min,
        max,
        |v| set_f32(setter, param, v),
    );
}

/// One "label + slider" row bound to a float parameter; writes the parameter when changed.
/// Double-clicking the slider resets it to the parameter's default value; `tip` is an optional
/// hover explanation (empty = none).
///
/// The slider bounds and logarithmic dragging are derived from the parameter's own range
/// (`FloatParam::range`), so the editor can never drift from what the host parameter accepts.
pub(super) fn slider_row(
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
pub(super) fn slider_row_with_range(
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
    slider_row_impl(
        ui,
        label,
        suffix,
        precision,
        tip,
        param.value(),
        min,
        max,
        range_is_logarithmic(param.range()),
        param.default_plain_value(),
        None,
        |v| set_f32(setter, param, v),
    );
}

/// [`slider_row`] with a live level fill drawn on the rail up to `level` in the parameter's own
/// units. The fill is visual only and does not affect the slider value or interaction.
#[allow(clippy::too_many_arguments)]
pub(super) fn slider_row_with_level(
    ui: &mut egui::Ui,
    label: &str,
    suffix: &str,
    precision: Precision,
    tip: &str,
    setter: &ParamSetter,
    param: &FloatParam,
    level: f32,
) {
    let (min, max) = range_bounds(param.range());
    slider_row_impl(
        ui,
        label,
        suffix,
        precision,
        tip,
        param.value(),
        min,
        max,
        range_is_logarithmic(param.range()),
        param.default_plain_value(),
        Some(level),
        |v| set_f32(setter, param, v),
    );
}

/// One "label + slider" row for a value that is not a host parameter (e.g. persisted sidechain
/// EQ settings). Mirrors [`slider_row_with_range`] including double-click reset, the value field
/// and the reset/copy/paste context menu.
#[allow(clippy::too_many_arguments)]
pub(super) fn value_slider_row(
    ui: &mut egui::Ui,
    label: &str,
    suffix: &str,
    precision: Precision,
    tip: &str,
    value: f32,
    min: f32,
    max: f32,
    logarithmic: bool,
    default: f32,
    set: impl FnMut(f32),
) {
    slider_row_impl(
        ui,
        label,
        suffix,
        precision,
        tip,
        value,
        min,
        max,
        logarithmic,
        default,
        None,
        set,
    );
}

/// Shared body of the "label + slider + value field" rows. Three fixed columns: label | expanding
/// slider rail | right-aligned value field. The rail width is derived from the available row
/// width minus the two fixed columns, so the row always fits exactly (no panel-widening feedback
/// loop) and values line up on the right.
#[allow(clippy::too_many_arguments)]
fn slider_row_impl(
    ui: &mut egui::Ui,
    label: &str,
    suffix: &str,
    precision: Precision,
    tip: &str,
    value: f32,
    min: f32,
    max: f32,
    logarithmic: bool,
    default: f32,
    fill_level: Option<f32>,
    mut set: impl FnMut(f32),
) {
    let rail = slider_rail_width(ui);
    ui.horizontal(|ui| {
        label_cell(ui, label);
        ui.spacing_mut().slider_width = rail;
        let mut v = value.clamp(min, max);
        let mut r = fine_slider(ui, &mut v, min, max, logarithmic, default, fill_level);
        if !tip.is_empty() {
            r = r.on_hover_text(tip);
        }
        // The rail only senses drags, so `Response::double_clicked` never fires on it; detect a
        // primary double-click whose pointer is inside the rail rect instead. Double-clicking the
        // value field keeps its normal click-to-edit behaviour.
        let double_clicked = r.double_clicked()
            || ui.input(|i| {
                i.pointer
                    .button_double_clicked(egui::PointerButton::Primary)
                    && i.pointer.interact_pos().is_some_and(|p| r.rect.contains(p))
            });
        if let Some(new_value) = slider_commit(double_clicked, r.changed(), v, default) {
            set(new_value);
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
                let mut dv = v;
                let dr =
                    drag_value_field(ui, &mut dv, suffix, min, max, logarithmic, decimals, None);
                if dr.changed() {
                    set(dv);
                }
                attach_value_context_menu(&dr, dv, default, min, max, &mut set);
            },
        );
    });
}

fn slider_norm(value: f32, min: f32, max: f32, logarithmic: bool) -> f32 {
    if max <= min {
        return 0.0;
    }
    let value = value.clamp(min, max);
    if logarithmic && min > 0.0 {
        (value.ln() - min.ln()) / (max.ln() - min.ln())
    } else {
        (value - min) / (max - min)
    }
}

fn slider_denorm(t: f32, min: f32, max: f32, logarithmic: bool) -> f32 {
    if max <= min {
        return min;
    }
    let t = t.clamp(0.0, 1.0);
    if logarithmic && min > 0.0 {
        (min.ln() + t * (max.ln() - min.ln())).exp()
    } else {
        min + t * (max - min)
    }
}

/// Horizontal slider rail whose drag is 10x finer while Shift is held.
fn fine_slider(
    ui: &mut egui::Ui,
    value: &mut f32,
    min: f32,
    max: f32,
    logarithmic: bool,
    default: f32,
    fill_level: Option<f32>,
) -> egui::Response {
    let height = ui
        .text_style_height(&egui::TextStyle::Body)
        .max(ui.spacing().interact_size.y);
    let width = ui.spacing().slider_width;
    let (rect, mut response) =
        ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());

    let handle_radius = rect.height() / 2.5;
    let handle_shape = ui.style().visuals.handle_shape;
    let handle_half_width = match handle_shape {
        egui::style::HandleShape::Circle => handle_radius,
        egui::style::HandleShape::Rect { aspect_ratio } => handle_radius * aspect_ratio,
    };
    let track_left = rect.left() + handle_half_width;
    let track_span = (rect.width() - 2.0 * handle_half_width).max(1.0);

    let shift = super::modifiers::UiMods::from_ui(ui).shift();
    let old = *value;
    if shift && response.dragged() {
        const FINE_DRAG_SCALE: f32 = 0.1;
        let delta = response.drag_delta().x / track_span * FINE_DRAG_SCALE;
        *value = slider_denorm(
            slider_norm(*value, min, max, logarithmic) + delta,
            min,
            max,
            logarithmic,
        );
    } else if !shift && let Some(pos) = response.interact_pointer_pos() {
        let t = (pos.x - track_left) / track_span;
        *value = slider_denorm(t, min, max, logarithmic);
    }
    if *value != old {
        response.mark_changed();
    }

    let visuals = &ui.visuals().widgets;
    let rail_radius = (ui.spacing().slider_rail_height / 2.0).max(0.0);
    let rail_rect = Rect::from_min_max(
        Pos2::new(rect.left(), rect.center().y - rail_radius),
        Pos2::new(rect.right(), rect.center().y + rail_radius),
    );
    let painter = ui.painter();
    painter.rect_filled(
        rail_rect,
        visuals.inactive.corner_radius,
        visuals.inactive.bg_fill,
    );
    let t = slider_norm(*value, min, max, logarithmic);
    if let Some(level) = fill_level {
        let fill_t = slider_norm(level, min, max, logarithmic);
        if fill_t > 0.0 {
            let fill_right = track_left + fill_t * track_span;
            let fill_rect =
                Rect::from_min_max(rail_rect.min, Pos2::new(fill_right, rail_rect.max.y));
            painter.rect_filled(
                fill_rect,
                visuals.inactive.corner_radius,
                lighten(visuals.inactive.bg_fill, 0.25),
            );
        }
    }
    let default_x = track_left + slider_norm(default, min, max, logarithmic) * track_span;
    let tick_half_height = rail_rect.height() * 0.4;
    painter.line_segment(
        [
            Pos2::new(default_x, rail_rect.center().y - tick_half_height),
            Pos2::new(default_x, rail_rect.center().y + tick_half_height),
        ],
        Stroke::new(1.0, with_alpha(COL_BG, 128)),
    );
    let center = Pos2::new(track_left + t * track_span, rect.center().y);
    let interaction = ui.style().interact(&response);
    let handle_fill = interaction.bg_fill.gamma_multiply(0.5);
    match handle_shape {
        egui::style::HandleShape::Circle => {
            painter.circle(
                center,
                handle_radius + interaction.expansion,
                handle_fill,
                interaction.fg_stroke,
            );
        }
        egui::style::HandleShape::Rect { aspect_ratio } => {
            let half = Vec2::new(handle_radius * aspect_ratio, handle_radius);
            let handle_rect =
                Rect::from_center_size(center, 2.0 * half).expand(interaction.expansion);
            painter.rect(
                handle_rect,
                interaction.corner_radius,
                handle_fill,
                interaction.fg_stroke,
                egui::StrokeKind::Inside,
            );
        }
    }
    response
}

/// Width available to the slider rail in a label + slider + value-field row.
fn slider_rail_width(ui: &egui::Ui) -> f32 {
    let spacing = ui.spacing().item_spacing.x;
    (ui.available_width() - LABEL_COL_WIDTH - VALUE_COL_WIDTH - 2.0 * spacing).max(40.0)
}

/// Read text from the system clipboard for the parameter context menu's Paste action.
fn read_clipboard_text() -> Option<String> {
    use copypasta::ClipboardProvider;
    let mut clipboard = copypasta::ClipboardContext::new().ok()?;
    clipboard.get_contents().ok()
}

/// Parse a pasted number, tolerating a trailing unit or percentage (e.g. "-24.0 dB", "50 %").
pub(super) fn parse_numeric_text(text: &str) -> Option<f32> {
    let trimmed = text.trim();
    if let Ok(v) = trimmed.parse::<f32>() {
        return Some(v);
    }
    let numeric: String = trimmed
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '.' | 'e' | 'E'))
        .collect();
    numeric.parse::<f32>().ok()
}

/// Attach the shared parameter-field context menu: reset to default, copy value, paste value.
pub(super) fn attach_value_context_menu(
    response: &egui::Response,
    value: f32,
    default: f32,
    min: f32,
    max: f32,
    mut set: impl FnMut(f32),
) {
    response.context_menu(|ui| {
        if ui.button("Reset to default").clicked() {
            set(default.clamp(min, max));
            ui.close();
        }
        if ui.button("Copy value").clicked() {
            ui.ctx().copy_text(format!("{value}"));
            ui.close();
        }
        if ui.button("Paste value").clicked() {
            if let Some(text) = read_clipboard_text()
                && let Some(v) = parse_numeric_text(&text)
            {
                set(v.clamp(min, max));
            }
            ui.close();
        }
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
pub(super) fn release_transient_focus(ctx: &egui::Context) {
    if ctx.memory(|m| m.focused()).is_some() && !ctx.text_edit_focused() {
        ctx.memory_mut(|m| m.stop_text_input());
    }
}

// Parameter helpers
// ---------------------------------------------------------------------------------------------

/// Cubase (and maybe others) workaround: some hosts expect an updated controller value before
/// `performEdit`, and `nice-plug` doesn't do this. That works fine if the host echoes the value
/// back, but Cubase doesn't, so the parameter gets stuck. This workaround helps set both even
/// though `nice-plug` doesn't fully expose the needed operations. Ideally this would be handled by
/// `nice-plug` itself in the future.
fn update_local_value<P: InternalParamMut>(p: &P, v: P::Plain) {
    // SAFETY: parameter storage is atomic and this is the same write the wrappers perform.
    unsafe { p._internal_set_plain_value(v) };
}

pub(super) fn set_f32(setter: &ParamSetter, p: &FloatParam, v: f32) {
    update_local_value(p, v);
    setter.begin_set_parameter(p);
    setter.set_parameter(p, v);
    setter.end_set_parameter(p);
}

pub(super) fn set_bool(setter: &ParamSetter, p: &BoolParam, v: bool) {
    update_local_value(p, v);
    setter.begin_set_parameter(p);
    setter.set_parameter(p, v);
    setter.end_set_parameter(p);
}

pub(super) fn set_enum<T: Enum + PartialEq + Copy>(setter: &ParamSetter, p: &EnumParam<T>, v: T) {
    update_local_value(p, v);
    setter.begin_set_parameter(p);
    setter.set_parameter(p, v);
    setter.end_set_parameter(p);
}

/// Write a full core band description into a band's plugin parameters.
pub(super) fn apply_core(setter: &ParamSetter, b: &BandParamSet, core: &CoreBandParams) {
    let p = core.clamped();
    b.set_kind(BandKindParam::from_core(p.kind));
    set_f32(setter, &b.freq, p.freq as f32);
    set_f32(setter, &b.gain, p.gain_db as f32);
    set_f32(setter, &b.q, p.q as f32);
    b.set_order(slope_to_order(p.slope_db_oct) as i32);
}

/// Write every host parameter in one field list (grouped by setter kind) from `$d` into `$b`.
/// Keeping the list in one macro invocation means `reset_band` cannot silently skip a parameter
/// added to `BandParamSet`; the "every host parameter must be written" test guards the count.
macro_rules! reset_host_params {
    ($setter:expr, $b:expr, $d:expr;
        bool [$($b_field:ident),* $(,)?];
        f32 [$($f_field:ident),* $(,)?];
        enum [$($e_field:ident),* $(,)?]
    ) => {{
        $( set_bool($setter, &$b.$b_field, $d.$b_field.value()); )*
        $( set_f32($setter, &$b.$f_field, $d.$f_field.value()); )*
        $( set_enum($setter, &$b.$e_field, $d.$e_field.value()); )*
    }};
}

/// Reset every host parameter of one dynamics instance to its slot default and clear its
/// persisted presence/matrix.
pub(super) fn reset_dynamics_instance(
    setter: &ParamSetter,
    d: &DynamicsParamSet,
    band: usize,
    slot: usize,
) {
    let defaults = DynamicsParamSet::new(band, slot);
    reset_host_params!(
        setter, d, defaults;
        bool [on, feedback];
        f32 [threshold, ratio, knee, attack, release, range, amount, offset, skew];
        enum [mode, shape]
    );
    d.reset_sc_matrix();
    d.set_present(false);
}

/// Reset every parameter of band `index` to its slot default (including turning it off), so a
/// later band created in this slot never inherits stale filter/dynamics/saturation settings.
pub(super) fn reset_band(setter: &ParamSetter, b: &BandParamSet, index: usize) {
    let d = BandParamSet::new(index);
    reset_host_params!(
        setter, b, d;
        bool [];
        f32 [
            freq, gain, q, mix,
            sat_pre_drive, sat_pre_bias, sat_pre_fold, sat_pre_soften, sat_pre_hysteresis,
            sat_pre_memory, sat_pre_mix, sat_pre_trim,
            sat_post_drive, sat_post_bias, sat_post_fold, sat_post_soften, sat_post_hysteresis,
            sat_post_memory, sat_post_mix, sat_post_trim,
        ];
        enum []
    );
    // Persisted (non-parameter) mode settings live outside the host parameter list.
    b.set_enabled(false);
    b.set_kind(d.kind());
    b.set_order(d.order());
    b.set_phase(d.phase());
    b.set_kernel(d.kernel());
    b.set_sat_pre_type(d.sat_pre_type());
    b.set_sat_post_type(d.sat_post_type());
    b.set_sat_pre_os(d.sat_pre_os());
    b.set_sat_post_os(d.sat_post_os());
    b.set_used(false);
    for (slot, instance) in b.dynamics.iter().enumerate() {
        reset_dynamics_instance(setter, instance, index, slot);
    }
    b.set_dynamics_order(d.dynamics_order());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{
        DynamicsModeParam, KernelPresetParam, MAX_DYN_INSTANCES, OversampleParam, PhaseModeParam,
        SaturationKindParam,
    };
    use eq_core::BandKind;

    /// Run one egui frame, discarding texture deltas like a real renderer would consume them.
    fn run_ui(ctx: &egui::Context, input: egui::RawInput, ui: impl FnMut(&mut egui::Ui)) {
        let mut output = ctx.run_ui(input, ui);
        output.textures_delta.clear();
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
        b.set_enabled(true);
        b.set_kind(BandKindParam::HighShelf);
        b.freq = FloatParam::new("Frequency", 4321.0, defaults.freq.range());
        b.gain = FloatParam::new("Gain", 7.5, defaults.gain.range());
        b.q = FloatParam::new("Q", 2.5, defaults.q.range());
        b.set_order(8);
        b.mix = FloatParam::new("Mix", 50.0, defaults.mix.range());
        b.set_phase(PhaseModeParam::Linear);
        b.set_kernel(KernelPresetParam::Long);
        b.dynamics[0].on = BoolParam::new("Dynamics on", true);
        b.dynamics[0].mode = EnumParam::new("Mode", DynamicsModeParam::UpwardCompression);
        b.dynamics[0].attack = FloatParam::new("Attack", 42.0, defaults.dynamics[0].attack.range());
        b.dynamics[0].range =
            FloatParam::new("Max range", 30.0, defaults.dynamics[0].range.range());
        b.dynamics[2].set_present(true);
        b.set_sat_pre_type(SaturationKindParam::Tape);
        b.sat_pre_drive = FloatParam::new("Pre drive", 12.0, defaults.sat_pre_drive.range());
        b.set_sat_post_type(SaturationKindParam::Tube);
        b.set_sat_pre_os(OversampleParam::X8);
        b.set_sat_post_os(OversampleParam::Off);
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
            freq,
            gain,
            q,
            mix,
            sat_pre_drive,
            sat_pre_bias,
            sat_pre_fold,
            sat_pre_soften,
            sat_pre_hysteresis,
            sat_pre_memory,
            sat_pre_mix,
            sat_pre_trim,
            sat_post_drive,
            sat_post_bias,
            sat_post_fold,
            sat_post_soften,
            sat_post_hysteresis,
            sat_post_memory,
            sat_post_mix,
            sat_post_trim,
        );
        macro_rules! check_dyn {
            ($slot:expr; $($field:ident),* $(,)?) => {$(
                let ptr = b.dynamics[$slot].$field.as_ptr();
                let want = defaults.dynamics[$slot]
                    .$field
                    .preview_normalized(defaults.dynamics[$slot].$field.value());
                let got = ctx.writes.lock().unwrap().get(&ptr).copied();
                let got = got.unwrap_or_else(|| {
                    panic!("dynamics field {} was not reset", stringify!($field))
                });
                assert!(
                    (got - want).abs() < 1e-6,
                    "dynamics field {} reset to normalized {got}, expected {want}",
                    stringify!($field)
                );
            )*};
        }
        for slot in 0..MAX_DYN_INSTANCES {
            check_dyn!(
                slot;
                on,
                mode,
                feedback,
                threshold,
                ratio,
                knee,
                attack,
                release,
                shape,
                skew,
                range,
                amount,
                offset,
            );
        }
        assert_eq!(
            ctx.writes.lock().unwrap().len(),
            20 + MAX_DYN_INSTANCES * 13,
            "every host parameter must be written"
        );
        for instance in &b.dynamics {
            assert!(!instance.is_present());
        }
        // Persisted (non-parameter) mode settings are reset directly too.
        assert!(!b.is_enabled());
        assert_eq!(b.kind(), BandKindParam::Bell);
        assert_eq!(b.order(), 1);
        assert_eq!(b.phase(), PhaseModeParam::Minimum);
        assert_eq!(b.kernel(), KernelPresetParam::Balanced);
        assert_eq!(b.sat_pre_type(), SaturationKindParam::Off);
        assert_eq!(b.sat_post_type(), SaturationKindParam::Off);
        assert_eq!(b.sat_pre_os(), OversampleParam::X2);
        assert_eq!(b.sat_post_os(), OversampleParam::X2);
        assert!(!b.is_used(), "removing a band clears its used flag");
    }

    #[test]
    fn compact_button_spacing_halves_only_the_gaps_between_buttons() {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 100.0))),
            ..Default::default()
        };
        let mut rects = [Rect::ZERO; 3];
        run_ui(&ctx, input, |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.horizontal(|ui| {
                let (label, _) = ui.allocate_exact_size(Vec2::new(40.0, 18.0), Sense::hover());
                compact_button_spacing(ui);
                let (first, _) = ui.allocate_exact_size(Vec2::new(20.0, 18.0), Sense::hover());
                let (second, _) = ui.allocate_exact_size(Vec2::new(20.0, 18.0), Sense::hover());
                rects = [label, first, second];
            });
        });
        let label_to_first = rects[1].left() - rects[0].right();
        let first_to_second = rects[2].left() - rects[1].right();
        assert!(
            (label_to_first - 8.0).abs() < 1e-3,
            "label-to-button gap must not change: {label_to_first}"
        );
        assert!(
            (first_to_second - 4.0).abs() < 1e-3,
            "button-to-button gap must be halved: {first_to_second}"
        );
    }

    #[test]
    fn slope_step_arrows_wrap_around_both_ends() {
        let ladder: Vec<f64> = BandKind::Bell.slope_options();
        assert_eq!(ladder.first(), Some(&6.0));
        assert_eq!(ladder.last(), Some(&96.0));
        assert_eq!(
            step_slope(&ladder, 6.0, -1),
            96.0,
            "previous on the first step wraps to the last"
        );
        assert_eq!(
            step_slope(&ladder, 96.0, 1),
            6.0,
            "next on the last step wraps to the first"
        );
        assert_eq!(step_slope(&ladder, 12.0, 1), 18.0);
        assert_eq!(step_slope(&ladder, 12.0, -1), 6.0);
        // An off-ladder value starts from the first step.
        assert_eq!(step_slope(&ladder, 17.0, 1), 12.0);
        assert_eq!(step_slope(&[], 12.0, 1), 12.0);
    }

    #[test]
    fn pasted_numeric_text_accepts_plain_and_unit_suffixed_values() {
        assert_eq!(parse_numeric_text("-24.5"), Some(-24.5));
        assert_eq!(parse_numeric_text(" 120 "), Some(120.0));
        assert_eq!(parse_numeric_text("-6.0 dB"), Some(-6.0));
        assert_eq!(parse_numeric_text("50 %"), Some(50.0));
        assert_eq!(parse_numeric_text("not a number"), None);
    }

    #[test]
    fn drag_speed_is_value_proportional_for_skewed_positive_ranges() {
        let low = drag_value_speed(1.0, 1.0, 5000.0, true);
        let ten = drag_value_speed(10.0, 1.0, 5000.0, true);
        let high = drag_value_speed(1000.0, 1.0, 5000.0, true);
        assert!(low > 0.0 && low < 0.1, "low speed {low}");
        assert!((ten - low * 10.0).abs() < 1e-12);
        assert!(high > ten * 50.0);
        // Linear ranges and ranges crossing zero keep the constant linear speed.
        assert_eq!(drag_value_speed(5.0, 0.0, 10.0, false), 10.0 / 300.0);
        assert_eq!(drag_value_speed(-40.0, -80.0, 0.0, true), 80.0 / 300.0);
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
        for (v, want) in [
            (0.0, 2),
            (50.0, 2),
            (99.99, 2),
            (100.0, 1),
            (511.6, 1),
            (999.0, 1),
            (1000.0, 0),
            (12345.0, 0),
        ] {
            assert_eq!(display_decimals(Precision::General, v), want, "general {v}");
            assert_eq!(
                display_decimals(Precision::General, -v),
                want,
                "general {v}"
            );
        }
        // Q: 0.001 below 1, 0.01 above.
        for (v, want) in [
            (0.1, 3),
            (0.707, 3),
            (0.999, 3),
            (1.0, 2),
            (2.5, 2),
            (30.0, 2),
        ] {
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
        run_ui(&ctx, input, |ui| {
            ui.set_max_width(300.0);
            for (label, val, suffix) in [
                ("Gain", 4.0f32, " dB"),
                ("RMS window", 10.0, " ms"),
                ("Own band ×", 1.0, ""),
                ("Fullband in ×", 0.0, ""),
            ] {
                let rail = slider_rail_width(ui);
                ui.horizontal(|ui| {
                    label_cell(ui, label);
                    ui.spacing_mut().slider_width = rail;
                    let mut v = val;
                    let slider = fine_slider(ui, &mut v, -80.0, 100.0, false, 0.0, None);
                    let (value_rect, _) = ui.allocate_exact_size(
                        Vec2::new(VALUE_COL_WIDTH, ui.spacing().interact_size.y),
                        Sense::hover(),
                    );
                    let r = ui.scope_builder(
                        egui::UiBuilder::new()
                            .max_rect(value_rect)
                            .layout(egui::Layout::right_to_left(egui::Align::Center)),
                        |ui| {
                            ui.add(
                                egui::DragValue::new(&mut v)
                                    .suffix(suffix)
                                    .fixed_decimals(1),
                            )
                        },
                    );
                    rows.push((
                        label,
                        slider.rect.left(),
                        slider.rect.right(),
                        r.inner.rect.right(),
                    ));
                });
            }
        });
        assert_eq!(rows.len(), 4);
        let (_, left0, right0, value0) = rows[0];
        for (label, left, right, value_right) in &rows {
            assert!(
                (left - left0).abs() < 0.01,
                "{label}: rail left {left} != {left0}"
            );
            assert!(
                (right - right0).abs() < 0.01,
                "{label}: rail right {right} != {right0}"
            );
            assert!(
                (value_right - value0).abs() < 0.01,
                "{label}: value right {value_right} != {value0}"
            );
        }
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
        assert!(
            !ctx.egui_wants_keyboard_input(),
            "focus on a non-text widget must be released"
        );

        // An active text field (editing a slider's number) keeps focus so typing still works.
        let mut text = String::new();
        let mut edit_id = None;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0))),
            ..Default::default()
        };
        run_ui(&ctx, input, |ui| {
            let r = ui.text_edit_singleline(&mut text);
            r.request_focus();
            edit_id = Some(r.id);
        });
        let edit_id = edit_id.expect("text edit was built");
        assert_eq!(ctx.memory(|m| m.focused()), Some(edit_id));
        assert!(ctx.text_edit_focused());
        release_transient_focus(&ctx);
        assert_eq!(
            ctx.memory(|m| m.focused()),
            Some(edit_id),
            "text editing must keep the keyboard"
        );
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
            run_ui(ctx, input(events), |ui| {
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
        assert!(
            ctx.text_edit_focused(),
            "clicking the number field must enter text editing"
        );
        release_transient_focus(&ctx);
        assert!(
            ctx.egui_wants_keyboard_input(),
            "number editing must keep the keyboard"
        );
    }
}
