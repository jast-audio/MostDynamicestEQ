//! Header toolbar and focused-band editor: filter, dynamics and saturation sections plus the
//! phase engine popout.

use std::sync::atomic::Ordering;

use egui::{Align2, Color32, Vec2};
use eq_core::params::TILT_MAX_GAIN_DB;
use eq_core::BandKind;
use nice_plug::context::gui::{GuiContext, ParamSetter};

use super::theme::{band_color, COL_TEXT};
use super::widgets::{
    choice_row, choices, compact_button_spacing, headphones_button, label_cell, set_bool, set_enum, set_f32, set_i32,
    slider_row, slider_row_with_range, step_arrow, step_slope, toggle_button, trash_button, Precision,
};
use super::EqUi;
use crate::params::{
    BandKindParam, BandParamSet, DetectorParam, DynamicsModeParam, KernelPresetParam, OversampleParam, PhaseModeParam,
    SaturationKindParam, ShapeParam, WeightingParam,
};
/// Whether the Filter tab shows the Q slider: order-1 LP/HP and shelves are a single real pole
/// with no resonance control, and tilt has no Q. Bell keeps Q at every order.
fn q_control_visible(kind: BandKind, order: i32) -> bool {
    kind.uses_q() && !(order == 1 && kind != BandKind::Bell)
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

impl EqUi {    pub(super) fn draw_toolbar(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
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

    pub(super) fn draw_side_panel(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
        // Denser sidebar: buttons and text edit boxes (including the sliders' click-to-type value
        // fields) use half the normal horizontal inner padding. The slope step arrows set their
        // own 2 px padding, so they keep their already compact width; vertical padding is
        // unchanged.
        ui.spacing_mut().button_padding.x *= 0.5;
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
            compact_button_spacing(ui);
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
            compact_button_spacing(ui);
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

    pub(super) fn draw_phase_popup(&mut self, ctx: &egui::Context) {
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
}

fn order_of(b: &BandParamSet) -> i32 {
    b.order.value()
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
