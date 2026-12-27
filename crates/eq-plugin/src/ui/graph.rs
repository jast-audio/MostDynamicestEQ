//! Graph coordinate mapping, hit zones, drawing and interaction (handles, drag, context menu,
//! hover ghost, dB-range dropdown).

use egui::{Align2, Color32, CursorIcon, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use eq_core::params::{F_MAX, F_MIN, GAIN_MAX_DB, Q_MAX, Q_MIN, TILT_MAX_GAIN_DB};
use eq_core::{
    audition_design, design_band, effective_tilt_db_oct, effective_value_db, BandDesign, BandKind,
    BandParams as CoreBandParams, NEUTRAL_Q,
};
use nice_plug::context::gui::GuiContext;

use super::theme::{
    band_color, COL_BG, COL_GRID, COL_GRID_STRONG, COL_OVERALL, COL_PHASE, COL_TEXT,
};
use super::widgets::set_f32;
use super::{EqUi, SidechainEqTarget};
use crate::params::{PhaseModeParam, NUM_BANDS};
/// Fraction of the graph height (from the bottom) that acts as the HP/LP hot strip.
const BOTTOM_STRIP: f32 = 0.22;
/// Fraction of the graph width on each side that acts as the shelf zone.
const SIDE_ZONE: f32 = 0.3;

/// Handle hit radius in pixels.
const HANDLE_HIT_RADIUS: f32 = 14.0;
/// Drawn handle radius (normal / selected or hovered).
const HANDLE_RADIUS: f32 = 8.0;
const HANDLE_RADIUS_ACTIVE: f32 = 9.5;

/// Hover/click hot zone (which band kind a double-click in this region creates).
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

    /// Hover-ghost / freshly created band parameters for this zone at the cursor position.
    fn params(self, freq: f64, gain_db: f64) -> CoreBandParams {
        let kind = self.kind();
        CoreBandParams {
            kind,
            freq,
            gain_db: match kind {
                BandKind::Bell | BandKind::LowShelf | BandKind::HighShelf => {
                    gain_db.clamp(-GAIN_MAX_DB, GAIN_MAX_DB)
                }
                _ => 0.0,
            },
            q: NEUTRAL_Q,
            slope_db_oct: kind.default_slope_db_oct(),
        }
        .clamped()
    }
}

/// Selectable graph dB ranges (symmetric around 0 dB).
const DB_RANGES: [f32; 5] = [6.0, 12.0, 18.0, 24.0, 36.0];

/// Phase overlay is wrapped to ±180°. Adjacent samples that jump by more than this are branch
/// cuts: the line is broken there instead of drawing a misleading vertical stroke.
const PHASE_BREAK_DEG: f32 = 180.0;

// Graph coordinate mapping
// ---------------------------------------------------------------------------------------------

fn x_to_freq(x: f32, rect: Rect) -> f64 {
    let t = ((x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
    F_MIN * (F_MAX / F_MIN).powf(t)
}

pub(super) fn freq_to_x(f: f64, rect: Rect) -> f32 {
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

/// Map a phase in degrees into the lower-half phase overlay rectangle.
fn phase_to_y(deg: f32, rect: Rect) -> f32 {
    rect.top() + rect.height() * (0.5 - 0.5 * deg / PHASE_BREAK_DEG)
}

/// Wrap an angle in degrees to the principal range `(-180, 180]`.
fn wrap_phase_deg(deg: f32) -> f32 {
    let wrapped = (deg + PHASE_BREAK_DEG).rem_euclid(2.0 * PHASE_BREAK_DEG) - PHASE_BREAK_DEG;
    if wrapped <= -PHASE_BREAK_DEG {
        PHASE_BREAK_DEG
    } else {
        wrapped
    }
}

/// Lower-half overlay rectangle for the phase graph. The magnitude graph keeps the full
/// rectangle, so enabling phase displaces nothing.
fn phase_overlay_rect(rect: Rect, show_phase: bool) -> Option<Rect> {
    show_phase.then(|| Rect::from_min_max(Pos2::new(rect.left(), rect.center().y), rect.max))
}

/// Split a combined wrapped phase curve into polylines, breaking wherever adjacent samples jump
/// by more than 180° (a branch cut). `n` is the number of frequency intervals (samples − 1).
fn phase_curve_segments(phases: &[f32], rect: Rect, n: usize) -> Vec<Vec<Pos2>> {
    let mut segments: Vec<Vec<Pos2>> = Vec::new();
    let mut current: Vec<Pos2> = Vec::new();
    let mut previous: Option<f32> = None;
    let denom = n.max(1) as f32;
    for (k, &raw_deg) in phases.iter().enumerate() {
        let deg = wrap_phase_deg(raw_deg);
        if let Some(prev) = previous {
            if (deg - prev).abs() > PHASE_BREAK_DEG && !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
        }
        let x = rect.left() + rect.width() * k as f32 / denom;
        current.push(Pos2::new(x, phase_to_y(deg, rect)));
        previous = Some(deg);
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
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

// View data
// ---------------------------------------------------------------------------------------------

/// Inputs a cached band curve was computed from. Exact equality is intended: any change to the
/// band parameters, sample rate, point count or live reduction invalidates the entry.
#[derive(Clone, Copy, PartialEq)]
struct CurveKey {
    core: CoreBandParams,
    fs_bits: u64,
    points: usize,
    /// Live reduction bits when the live dynamics curve is drawn (`None` for static curves).
    live_r_bits: Option<u64>,
    /// Linear-phase bands have the same magnitude target but zero residual phase, so a phase-mode
    /// switch must invalidate the cached curves.
    linear_phase: bool,
}

/// One cached curve: the key it was computed for, the dB samples, the wrapped phase samples
/// (degrees, zero for linear-phase bands) and the live dynamics label.
#[derive(Clone)]
struct CachedCurve {
    key: CurveKey,
    curve: Vec<f32>,
    phase: Vec<f32>,
    dyn_label: Option<String>,
}

/// Per-band curve cache stored on `EqUi`: a band's curve is re-derived (`design_band` at every
/// frequency point) only when its key changes, not on every repaint.
#[derive(Default)]
pub(super) struct CurveCache {
    entries: [Option<CachedCurve>; NUM_BANDS],
}

impl CurveCache {
    fn get(&self, band: usize, key: CurveKey) -> Option<&CachedCurve> {
        self.entries[band].as_ref().filter(|entry| entry.key == key)
    }

    fn insert(
        &mut self,
        band: usize,
        key: CurveKey,
        curve: Vec<f32>,
        phase: Vec<f32>,
        dyn_label: Option<String>,
    ) {
        self.entries[band] = Some(CachedCurve {
            key,
            curve,
            phase,
            dyn_label,
        });
    }
}

/// Magnitude (dB) and wrapped residual phase (degrees) of a band design at every frequency in
/// `freqs`. Linear-phase bands are represented by their zero-phase target design, so their
/// residual phase is zero; only their fixed latency is omitted.
fn response_curves(
    design: &BandDesign,
    fs: f64,
    freqs: &[f64],
    linear_phase: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut curve = Vec::with_capacity(freqs.len());
    let mut phase = Vec::with_capacity(freqs.len());
    for &f in freqs {
        let h = design.response(f, fs);
        curve.push(h.db() as f32);
        phase.push(if linear_phase {
            0.0
        } else {
            h.arg().to_degrees() as f32
        });
    }
    (curve, phase)
}

/// Curve samples (dB magnitude and wrapped phase in degrees at each frequency in `freqs`) and
/// the live dynamics label for one band. `dyn_active` selects the live-dynamics rendering
/// (signed reduction `r_db` dB) instead of the static response; LP/HP are always static.
/// `linear_phase` forces zero residual phase while keeping the same magnitude target.
fn band_curve(
    core: &CoreBandParams,
    fs: f64,
    freqs: &[f64],
    dyn_active: bool,
    r_db: f64,
    linear_phase: bool,
) -> (Vec<f32>, Vec<f32>, Option<String>) {
    if !dyn_active || !core.kind.supports_dynamics() {
        let design = design_band(core, fs);
        let (curve, phase) = response_curves(&design, fs, freqs, linear_phase);
        return (curve, phase, None);
    }
    let eff_value = if core.kind == BandKind::Tilt {
        effective_tilt_db_oct(core.gain_db, r_db)
    } else {
        effective_value_db(core.gain_db, r_db, GAIN_MAX_DB)
    };
    let live_core = CoreBandParams {
        gain_db: eff_value,
        ..*core
    }
    .clamped();
    let design = design_band(&live_core, fs);
    let (curve, phase) = response_curves(&design, fs, freqs, linear_phase);
    let delta = eff_value - core.gain_db;
    let label = if delta.abs() >= 0.05 {
        Some(format!("Δ {:+.1} dB", delta))
    } else {
        None
    };
    (curve, phase, label)
}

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

/// Fill a response curve down to the 0 dB line with a translucent band colour.
fn fill_curve_to_zero(
    painter: &egui::Painter,
    rect: Rect,
    curve: &[f32],
    range: f32,
    color: Color32,
) {
    if curve.len() < 2 {
        return;
    }
    let n = (curve.len() - 1) as f32;
    let zero_y = db_to_y(0.0, rect, range);
    let mut mesh = egui::Mesh::default();
    for (k, &db) in curve.iter().enumerate() {
        let x = rect.left() + rect.width() * k as f32 / n;
        mesh.colored_vertex(Pos2::new(x, db_to_y(db, rect, range)), color);
        mesh.colored_vertex(Pos2::new(x, zero_y), color);
    }
    for k in 0..(curve.len() - 1) {
        let top0 = (2 * k) as u32;
        let bottom0 = top0 + 1;
        let top1 = top0 + 2;
        let bottom1 = top0 + 3;
        mesh.add_triangle(top0, bottom0, top1);
        mesh.add_triangle(top1, bottom0, bottom1);
    }
    painter.add(Shape::mesh(mesh));
}

/// Draw the hover cursor readout as a small dark pill, clamped inside the graph.
fn draw_cursor_readout(painter: &egui::Painter, rect: Rect, pointer: Pos2, text: &str) {
    let color = Color32::from_rgb(230, 232, 236);
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::proportional(10.0), color);
    let size = galley.size();
    let mut pos = Pos2::new(pointer.x + 10.0, pointer.y - 10.0 - size.y);
    if pos.x + size.x > rect.right() - 4.0 {
        pos.x = pointer.x - 10.0 - size.x;
    }
    if pos.y < rect.top() + 4.0 {
        pos.y = pointer.y + 10.0;
    }
    pos.x = pos
        .x
        .min(rect.right() - size.x - 4.0)
        .max(rect.left() + 4.0);
    pos.y = pos
        .y
        .min(rect.bottom() - size.y - 4.0)
        .max(rect.top() + 4.0);
    let bg = Rect::from_min_size(pos, size).expand(3.0);
    painter.rect_filled(bg, 2.0, Color32::from_black_alpha(150));
    painter.galley(pos, galley, color);
}

impl EqUi {
    /// Trimmed graph for the sidechain EQ editor: chain response curves over the analyzer
    /// pre/post spectra. Interaction remains in the sidebar; no band handles are drawn.
    fn draw_sidechain_eq_graph(&mut self, ui: &mut egui::Ui, target: SidechainEqTarget) {
        let params = self.params.clone();
        let fs = self.sample_rate();
        let range = self.db_range;
        let avail = ui.available_rect_before_wrap();
        let (response, painter) = ui.allocate_painter(avail.size(), Sense::hover());
        let rect = response.rect;
        let painter = painter.with_clip_rect(rect);
        painter.rect_filled(rect, 0.0, COL_BG);
        self.draw_grid(&painter, rect, range);
        if self.analyzer_on {
            self.draw_analyzer(&painter, rect, fs);
        }

        let chain = params.bands[target.band].dynamics[target.instance]
            .sc_eq(target.section, target.source);
        let n = ((rect.width() / 2.0).round() as usize).max(64);
        let freqs: Vec<f64> = (0..=n)
            .map(|i| F_MIN * (F_MAX / F_MIN).powf(i as f64 / n as f64))
            .collect();
        let mut overall = vec![0.0f32; freqs.len()];
        let mut curves: Vec<(usize, Vec<f32>)> = Vec::new();
        for (idx, band) in chain.bands().iter().enumerate() {
            let design = design_band(&band.to_band_params(), fs);
            let curve: Vec<f32> = freqs
                .iter()
                .map(|&f| design.response_db(f, fs) as f32)
                .collect();
            if chain.enabled {
                for (sum, &v) in overall.iter_mut().zip(curve.iter()) {
                    *sum += v;
                }
            }
            curves.push((idx, curve));
        }
        let color = band_color(target.band);
        let draw_curve = |painter: &egui::Painter, curve: &[f32], stroke: Stroke| {
            let mut pts = Vec::with_capacity(curve.len());
            for (k, &db) in curve.iter().enumerate() {
                let x = rect.left() + rect.width() * k as f32 / n as f32;
                pts.push(Pos2::new(x, db_to_y(db, rect, range)));
            }
            if pts.len() >= 2 {
                painter.add(Shape::line(pts, stroke));
            }
        };
        for (idx, curve) in &curves {
            let selected = *idx == self.sidechain_eq_selected;
            if selected && chain.enabled {
                let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 45);
                fill_curve_to_zero(&painter, rect, curve, range, fill);
            }
            let c = if selected {
                color
            } else {
                color.gamma_multiply(0.55)
            };
            draw_curve(
                &painter,
                curve,
                Stroke::new(if selected { 1.8 } else { 1.0 }, c),
            );
        }
        if chain.enabled {
            draw_curve(&painter, &overall, Stroke::new(2.2, COL_OVERALL));
        }
        let label = if chain.is_empty() {
            "Sidechain EQ: no bands (raw source)".to_owned()
        } else if chain.enabled {
            format!("Sidechain EQ chain ({} bands)", chain.len)
        } else {
            format!("Sidechain EQ chain bypassed ({} bands)", chain.len)
        };
        painter.text(
            Pos2::new(rect.left() + 6.0, rect.top() + 4.0),
            Align2::LEFT_TOP,
            label,
            FontId::proportional(11.0),
            COL_TEXT,
        );
    }

    pub(super) fn draw_graph(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
        if let Some(target) = self.sidechain_eq_editor {
            self.draw_sidechain_eq_graph(ui, target);
            return;
        }
        let setter = gui_context.param_setter();
        let fs = self.sample_rate();
        let range = self.db_range;

        let avail = ui.available_rect_before_wrap();
        let (response, painter) = ui.allocate_painter(avail.size(), Sense::click_and_drag());
        let rect = response.rect;
        self.graph_rect = Some(rect);
        let painter = painter.with_clip_rect(rect);
        let phase_rect = phase_overlay_rect(rect, self.phase_view);

        // Background and the existing full-height magnitude/FX graph.
        painter.rect_filled(rect, 0.0, COL_BG);
        self.draw_grid(&painter, rect, range);
        if self.analyzer_on {
            self.draw_analyzer(&painter, rect, fs);
        }
        // Phase guides sit above the analyzer; the phase curve is drawn below before the EQ
        // curves, which keep the highest data-layer priority.
        if let Some(pr) = phase_rect {
            self.draw_phase_grid(&painter, pr);
        }

        // Frequency sample grid (about one point every 2 px).
        let n = ((rect.width() / 2.0).round() as usize).max(64);
        let freqs: Vec<f64> = (0..=n)
            .map(|i| F_MIN * (F_MAX / F_MIN).powf(i as f64 / n as f64))
            .collect();

        let solo_target = if self.solo_on {
            self.focused_enabled_band()
        } else {
            None
        };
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
                let mags: Vec<f32> = freqs
                    .iter()
                    .map(|&f| design.response(f, fs).norm() as f32)
                    .collect();
                let peak = mags.iter().copied().fold(0.0f32, f32::max).max(1e-9);
                for k in 0..n {
                    let m = 0.5 * (mags[k] + mags[k + 1]);
                    let silence = (1.0 - m / peak).clamp(0.0, 1.0);
                    let alpha = (silence * 150.0) as u8;
                    if alpha > 0 {
                        let x0 = rect.left() + rect.width() * k as f32 / n as f32;
                        let x1 = rect.left() + rect.width() * (k + 1) as f32 / n as f32;
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(x0, rect.top()),
                                Pos2::new(x1 + 0.5, rect.bottom()),
                            ),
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
        // Sum of the active bands' wrapped phase samples. Wrapped once more at draw time, which
        // gives the phase of the serial product H = Π H_i.
        let mut overall_phase = vec![0.0f32; freqs.len()];
        for i in 0..NUM_BANDS {
            let b = &self.params.bands[i];
            let enabled = b.is_enabled();
            // Configured bands stay visible (greyed, draggable) while switched off; untouched
            // disabled slots are not drawn.
            if !enabled && !self.disabled_band_visible(i) {
                continue;
            }
            let core = b.to_core();
            let solo_silenced = enabled && solo_target.is_some_and(|s| s != i);
            let inactive = !enabled || solo_silenced;
            let dyn_active = !self.audition_on && !inactive && b.any_dynamics_on();
            // Curves are cached per band and recomputed only when the band parameters, phase mode,
            // sample rate, graph resolution or live reduction change (not on every repaint).
            let linear_phase = b.phase() == PhaseModeParam::Linear;
            let key = CurveKey {
                core,
                fs_bits: fs.to_bits(),
                points: freqs.len(),
                live_r_bits: dyn_active.then(|| self.live_reduction(i).to_bits()),
                linear_phase,
            };
            let (curve, phase, dyn_label) = match self.curves.get(i, key) {
                Some(cached) => (
                    cached.curve.clone(),
                    cached.phase.clone(),
                    cached.dyn_label.clone(),
                ),
                None => {
                    let (curve, phase, dyn_label) = band_curve(
                        &core,
                        fs,
                        &freqs,
                        dyn_active,
                        self.live_reduction(i),
                        linear_phase,
                    );
                    self.curves
                        .insert(i, key, curve.clone(), phase.clone(), dyn_label.clone());
                    (curve, phase, dyn_label)
                }
            };
            if !inactive {
                for k in 0..overall.len() {
                    overall[k] += curve[k];
                    overall_phase[k] += phase[k];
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
                let kind = b.kind().to_core();
                let freq = x_to_freq(pos.x, rect).clamp(F_MIN, F_MAX);
                set_f32(&setter, &b.freq, freq as f32);
                if kind.uses_gain() || kind.uses_tilt() {
                    let max = if kind.uses_tilt() {
                        TILT_MAX_GAIN_DB as f32
                    } else {
                        GAIN_MAX_DB as f32
                    };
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
                    let core =
                        zone.params(x_to_freq(pos.x, rect), y_to_db(pos.y, rect, range) as f64);
                    if self.create_band(&core, &setter) {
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
            let band_enabled = self.params.bands[i].is_enabled();
            let show_solo = band_enabled && self.active_band_count() > 1;
            let solo_enabled = !self.audition_on;
            let _ = response.context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Band {}", i + 1)).strong());
                if show_solo
                    && solo_enabled
                    && ui
                        .button(if soloed { "Stop solo" } else { "Solo" })
                        .clicked()
                {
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
        let cursor_pos = response.hover_pos().filter(|p| rect.contains(*p));
        let hover_pos = if response.dragged() { None } else { cursor_pos };
        let hover_handle = hover_pos.and_then(hit);
        let ghost = match (hover_pos, hover_handle) {
            (Some(pos), None) if !created_here => {
                let zone = zone_at(pos, rect);
                Some((
                    pos,
                    zone,
                    zone.params(x_to_freq(pos.x, rect), y_to_db(pos.y, rect, range) as f64),
                ))
            }
            _ => None,
        };
        if let Some(i) = self.drag {
            let kind = self.params.bands[i].kind().to_core();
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
        // Combined wrapped phase curve overlaid on the lower half. It sits above the analyzer
        // (drawn earlier) but below every EQ curve. Branch-cut jumps break the polyline so wraps
        // do not draw misleading vertical strokes.
        if let Some(pr) = phase_rect {
            let stroke = Stroke::new(2.0, COL_PHASE);
            for segment in phase_curve_segments(&overall_phase, pr, n) {
                if segment.len() >= 2 {
                    painter.add(Shape::line(segment, stroke));
                }
            }
        }

        // Per-band curves (switched-off and Solo-bypassed bands are greyed out). These and the
        // overall curve are drawn after the phase overlay so EQ curves stay on top. The focused
        // or hovered band gets a transparent fill down to the 0 dB line to strengthen the visual
        // link between its handle, fill and curve while keeping the overall curve on top.
        for v in &views {
            if v.inactive {
                continue;
            }
            let emphasized = self.selected == Some(v.index) || hover_handle == Some(v.index);
            if !emphasized {
                continue;
            }
            let fill = Color32::from_rgba_unmultiplied(v.color.r(), v.color.g(), v.color.b(), 51);
            fill_curve_to_zero(&painter, rect, &v.curve, range, fill);
        }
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
                .map(|(k, &db)| {
                    Pos2::new(
                        rect.left() + rect.width() * k as f32 / n as f32,
                        db_to_y(db, rect, range),
                    )
                })
                .collect();
            painter.add(Shape::line(pts, Stroke::new(width, color)));
        }

        // Overall magnitude curve.
        let pts: Vec<Pos2> = overall
            .iter()
            .enumerate()
            .map(|(k, &db)| {
                Pos2::new(
                    rect.left() + rect.width() * k as f32 / n as f32,
                    db_to_y(db, rect, range),
                )
            })
            .collect();
        painter.add(Shape::line(pts, Stroke::new(2.4, COL_OVERALL)));

        // Ghost curve + handle for the hovered hot zone. The curve shape previews what a
        // double-click would create; no text hint is drawn (it collided with the cursor readout).
        if let Some((_, _, core)) = ghost {
            let design = design_band(&core, fs);
            let ghost_color = Color32::from_rgba_unmultiplied(150, 195, 255, 120);
            let pts: Vec<Pos2> = freqs
                .iter()
                .enumerate()
                .map(|(k, &f)| {
                    Pos2::new(
                        rect.left() + rect.width() * k as f32 / n as f32,
                        db_to_y(design.response_db(f, fs) as f32, rect, range),
                    )
                })
                .collect();
            painter.add(Shape::line(pts, Stroke::new(1.6, ghost_color)));
            let hp = handle_position(&core, rect, range);
            painter.circle_stroke(hp, 7.0, Stroke::new(1.6, ghost_color));
        }

        // Handles: larger circles with the band number drawn inside. Switched-off / Solo-bypassed
        // bands get a transparent (graph-coloured) background, a dim band-coloured outline and a
        // grey number. Non-focused handles are dimmed (30 % transparency) relative to the focus.
        for v in &views {
            let selected = self.selected == Some(v.index);
            let hovered = hover_handle == Some(v.index);
            let r = if selected || hovered {
                HANDLE_RADIUS_ACTIVE
            } else {
                HANDLE_RADIUS
            };
            if v.inactive {
                painter.circle_filled(
                    v.handle,
                    r,
                    Color32::from_rgba_unmultiplied(22, 24, 28, 190),
                );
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
                painter.circle_stroke(
                    v.handle,
                    r,
                    Stroke::new(
                        1.4,
                        if selected {
                            COL_OVERALL
                        } else {
                            Color32::from_black_alpha(160)
                        },
                    ),
                );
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
        // adjustments are hidden. The label offset uses the resting handle radius so hovering
        // (and growing the handle) never moves it.
        for v in &views {
            let Some(label) = &v.dyn_label else {
                continue;
            };
            let r = HANDLE_RADIUS;
            let x = v.handle.x.clamp(rect.left() + 42.0, rect.right() - 42.0);
            let (pos, align) = if v.handle.y - (r + 18.0) > rect.top() + 10.0 {
                (Pos2::new(x, v.handle.y - r - 5.0), Align2::CENTER_BOTTOM)
            } else {
                (Pos2::new(x, v.handle.y + r + 5.0), Align2::CENTER_TOP)
            };
            painter.text(pos, align, label, FontId::proportional(10.0), v.color);
        }

        // Cursor readout: show the pointer's frequency and gain position so the ranges stay
        // discoverable even without axis labels at the edges.
        if let Some(pointer) = cursor_pos {
            let freq = x_to_freq(pointer.x, rect);
            let db = y_to_db(pointer.y, rect, range);
            let text = if freq >= 1000.0 {
                format!("{:.2} kHz  {:+.1} dB", freq / 1000.0, db)
            } else {
                format!("{freq:.0} Hz  {db:+.1} dB")
            };
            draw_cursor_readout(&painter, rect, pointer, &text);
        }

        // Outer graph border.
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0, COL_GRID_STRONG),
            egui::StrokeKind::Inside,
        );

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
                    .width(48.0)
                    .show_ui(ui, |ui| {
                        for r in DB_RANGES {
                            ui.selectable_value(&mut new_range, r, format!("±{r:.0}"));
                        }
                    });
            });
        self.db_range = new_range;
    }

    /// Full-height magnitude graph grid: frequency and dB lines, with labels.
    fn draw_grid(&self, painter: &egui::Painter, rect: Rect, range: f32) {
        let font = FontId::proportional(10.0);
        // Frequency lines and labels. 20 kHz is omitted: it sits on the right border and never
        // displays cleanly; the hover readout shows the exact pointer frequency instead.
        for &f in &[
            20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0,
        ] {
            let x = freq_to_x(f, rect);
            painter.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                Stroke::new(1.0, COL_GRID),
            );
            let label = if f >= 1000.0 {
                format!("{:.0}k", f / 1000.0)
            } else {
                format!("{f:.0}")
            };
            painter.text(
                Pos2::new(x + 3.0, rect.bottom() - 3.0),
                Align2::LEFT_BOTTOM,
                label,
                font.clone(),
                COL_TEXT,
            );
        }
        // dB lines: steps depending on scale. 0 dB is emphasised.
        let step = match range {
            0.0..12.0 => 2.0f32,
            12.0..24.00 => 3.0f32,
            _ => 6.0f32,
        };
        let mut db = -range.floor();
        while db <= range {
            let y = db_to_y(db, rect, range);
            let strong = db.abs() < 0.01;
            painter.line_segment(
                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                Stroke::new(
                    if strong { 1.4 } else { 1.0 },
                    if strong { COL_GRID_STRONG } else { COL_GRID },
                ),
            );
            // Skip the extreme lines: the bottom-left corner is where the first frequency label
            // ("20") sits, and the top-left corner holds the range dropdown (which also labels
            // the top of the axis). This keeps the X and Y axis labels from overlapping.
            let extreme = db <= -range + 0.01 || db >= range - 0.01;
            if !extreme {
                painter.text(
                    Pos2::new(rect.left() + 4.0, y - 1.0),
                    Align2::LEFT_BOTTOM,
                    format!("{db:+.0}"),
                    font.clone(),
                    COL_TEXT,
                );
            }
            db += step;
        }
    }

    /// Phase overlay guides: only horizontal ±180° / ±90° / 0° lines over the lower half; the
    /// existing magnitude grid already supplies the frequency lines and labels. Degree labels are
    /// centered horizontally at the graph midpoint, clear of the dB labels on the left.
    fn draw_phase_grid(&self, painter: &egui::Painter, rect: Rect) {
        let font = FontId::proportional(10.0);
        for deg in [-180.0f32, -90.0, 0.0, 90.0, 180.0] {
            let y = phase_to_y(deg, rect);
            let strong = deg == 0.0;
            painter.line_segment(
                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                Stroke::new(
                    if strong { 1.4 } else { 1.0 },
                    if strong { COL_GRID_STRONG } else { COL_GRID },
                ),
            );
            if deg.abs() < PHASE_BREAK_DEG {
                let label = if strong {
                    "0°".to_owned()
                } else {
                    format!("{deg:+.0}°")
                };
                painter.text(
                    Pos2::new(rect.center().x, y - 1.0),
                    Align2::CENTER_BOTTOM,
                    label,
                    font.clone(),
                    COL_TEXT,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn graph_rect() -> Rect {
        Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(700.0, 400.0))
    }

    fn at(rect: Rect, fx: f32, fy: f32) -> Pos2 {
        Pos2::new(
            rect.left() + fx * rect.width(),
            rect.top() + fy * rect.height(),
        )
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
    fn phase_overlay_covers_the_lower_half_without_moving_the_magnitude_axis() {
        let r = graph_rect();
        assert_eq!(phase_overlay_rect(r, false), None);
        let phase = phase_overlay_rect(r, true).expect("phase overlay");
        // The overlay occupies the lower half of the existing graph, full width.
        assert!((phase.height() - 200.0).abs() < 1e-4);
        assert!((phase.top() - r.center().y).abs() < 1e-4);
        assert_eq!(phase.left(), r.left());
        assert_eq!(phase.right(), r.right());
        assert_eq!(phase.bottom(), r.bottom());
        // The magnitude dB axis still spans the whole graph.
        assert!((db_to_y(0.0, r, 18.0) - r.center().y).abs() < 1e-4);
        assert!((db_to_y(18.0, r, 18.0) - r.top()).abs() < 1e-4);
        assert!((db_to_y(-18.0, r, 18.0) - r.bottom()).abs() < 1e-4);
        // Phase maps +180° to the graph centre, 0° to the overlay centre (75% height), and
        // -180° to the graph bottom.
        assert!((phase_to_y(180.0, phase) - phase.top()).abs() < 1e-4);
        assert!((phase_to_y(0.0, phase) - phase.center().y).abs() < 1e-4);
        assert!((phase_to_y(-180.0, phase) - phase.bottom()).abs() < 1e-4);
    }

    #[test]
    fn wrapped_phase_is_principal_and_breaks_at_branch_cuts() {
        for (input, expected) in [
            (0.0f32, 0.0),
            (180.0, 180.0),
            (-180.0, 180.0),
            (181.0, -179.0),
            (-181.0, 179.0),
            (540.0, 180.0),
            (-540.0, 180.0),
            (720.0, 0.0),
        ] {
            assert!(
                (wrap_phase_deg(input) - expected).abs() < 1e-3,
                "wrap({input}) = {}, expected {expected}",
                wrap_phase_deg(input)
            );
        }
        let r = graph_rect();
        let phase = phase_overlay_rect(r, true).unwrap();
        // A continuous stretch stays one polyline.
        let continuous = phase_curve_segments(&[-60.0, -20.0, 30.0, 80.0], phase, 3);
        assert_eq!(continuous.len(), 1);
        assert_eq!(continuous[0].len(), 4);
        // Crossing +180° → −180° breaks the line instead of drawing a vertical stroke.
        let wrapped = phase_curve_segments(&[170.0, 175.0, -175.0, -170.0], phase, 3);
        assert_eq!(wrapped.len(), 2);
        assert_eq!(wrapped[0].len(), 2);
        assert_eq!(wrapped[1].len(), 2);
        assert!(wrapped[0].last().unwrap().y < phase.center().y);
        assert!(wrapped[1].first().unwrap().y > phase.center().y);
    }

    #[test]
    fn combined_phase_equals_the_product_response_and_skips_linear_phase() {
        let fs = 48_000.0;
        let freqs = [50.0, 200.0, 1000.0, 4000.0, 12000.0];
        let a = CoreBandParams {
            kind: BandKind::Bell,
            freq: 1000.0,
            gain_db: 12.0,
            q: 2.0,
            slope_db_oct: 6.0,
        };
        let b = CoreBandParams {
            kind: BandKind::LowShelf,
            freq: 120.0,
            gain_db: -9.0,
            q: 0.707,
            slope_db_oct: 12.0,
        };
        let da = design_band(&a, fs);
        let db = design_band(&b, fs);
        let (_, pa, _) = band_curve(&a, fs, &freqs, false, 0.0, false);
        let (_, pb, _) = band_curve(&b, fs, &freqs, false, 0.0, false);
        for (k, &f) in freqs.iter().enumerate() {
            let expected = (da.response(f, fs) * db.response(f, fs)).arg().to_degrees() as f32;
            let got = wrap_phase_deg(pa[k] + pb[k]);
            let diff = (got - expected + 180.0).rem_euclid(360.0) - 180.0;
            assert!(
                diff.abs() < 1e-2,
                "phase mismatch at {f} Hz: {got} vs {expected}"
            );
        }
        // A linear-phase band has the same magnitude target but zero residual phase.
        let (mag_min, phase_min, _) = band_curve(&a, fs, &freqs, false, 0.0, false);
        let (mag_lin, phase_lin, _) = band_curve(&a, fs, &freqs, false, 0.0, true);
        assert!(phase_min.iter().any(|&p| p.abs() > 1.0));
        assert!(phase_lin.iter().all(|&p| p == 0.0));
        for k in 0..freqs.len() {
            assert!((mag_min[k] - mag_lin[k]).abs() < 1e-3);
        }
    }

    #[test]
    fn live_phase_follows_frozen_dynamics_for_minimum_phase_only() {
        let fs = 48_000.0;
        let freqs = [50.0, 500.0, 1000.0, 2000.0, 8000.0];
        let bell = CoreBandParams {
            kind: BandKind::Bell,
            freq: 1000.0,
            gain_db: 18.0,
            q: 2.0,
            slope_db_oct: 6.0,
        };
        let (_, static_phase, _) = band_curve(&bell, fs, &freqs, false, 0.0, false);
        // Frozen live reduction of 8 dB lowers the effective gain from 18 to 10 dB.
        let (_, live_phase, label) = band_curve(&bell, fs, &freqs, true, 8.0, false);
        assert!(live_phase
            .iter()
            .zip(static_phase.iter())
            .any(|(live, stat)| (live - stat).abs() > 0.1));
        assert!(label.is_some());
        // Linear-phase dynamics still render zero residual phase.
        let (_, live_lin_phase, _) = band_curve(&bell, fs, &freqs, true, 8.0, true);
        assert!(live_lin_phase.iter().all(|&p| p == 0.0));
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
}
