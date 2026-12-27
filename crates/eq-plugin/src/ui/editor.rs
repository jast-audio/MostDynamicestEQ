//! Header toolbar and focused-band editor: filter, dynamics and saturation sections plus the
//! phase engine popout.

use std::sync::atomic::Ordering;

use egui::Color32;
use eq_core::params::TILT_MAX_GAIN_DB;
use eq_core::BandKind;
use nice_plug::context::gui::{GuiContext, ParamSetter};

use super::theme::{band_color, COL_TEXT};
use super::widgets::{
    choice_row, choices, compact_button_spacing, headphones_button, label_cell,
    reset_dynamics_instance, set_bool, set_enum, set_f32, slider_row, slider_row_with_range,
    step_arrow, step_slope, toggle_button, trash_button, Precision,
};
use super::EqUi;
use crate::params::{
    sc_band_source, BandKindParam, BandParamSet, DetectorParam, DynamicsModeParam,
    DynamicsParamSet, KernelPresetParam, OversampleParam, PhaseModeParam, SaturationKindParam,
    ScEntry, ScSection, ScSourcePreset, ShapeParam, WeightingParam, MAX_DYN_INSTANCES, NUM_BANDS,
    NUM_SC_SOURCES, SC_SRC_EXT, SC_SRC_FULL, SC_SRC_FULL_EQ, SC_SRC_OWN,
};

fn fmt_freq(f: f64) -> String {
    if f < 1000.0 {
        format!("{f:.0} Hz")
    } else {
        format!("{:.2} kHz", f / 1000.0)
    }
}

fn sat_summary(b: &BandParamSet, pre: bool) -> String {
    let (kind, drive, os) = if pre {
        (b.sat_pre_type(), b.sat_pre_drive.value(), b.sat_pre_os())
    } else {
        (b.sat_post_type(), b.sat_post_drive.value(), b.sat_post_os())
    };
    if kind == SaturationKindParam::Off {
        "Off".to_owned()
    } else {
        format!(
            "{} · {:+.1} dB · {}",
            kind.short_label(),
            drive,
            os.short_label()
        )
    }
}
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
            "Post-saturation on a minimum-phase LP/HP can sag or notch where phase wraps around 180°. Use with caution, switch to linear phase for more predictable behaviour.",
        ),
        BandKind::LowShelf | BandKind::HighShelf => {
            let risky = core.order() >= 3 || core.q > 1.0 || core.gain_db.abs() >= 6.0;
            if risky {
                Some(
                    "Post-saturation on a steep, high-Q or large-gain minimum-phase shelf can sag or notch where phase wraps around 180°. Use with caution, switch to linear phase for more predictable behaviour.",
                )
            } else {
                None
            }
        }
        BandKind::Tilt => Some(
            "Post-saturation on a minimum-phase tilt can interact with its phase rotation around the pivot. Use with caution, switch to linear phase for more predictable behaviour.",
        ),
    }
}

impl EqUi {
    pub(super) fn draw_toolbar(&mut self, ui: &mut egui::Ui, gui_context: &GuiContext) {
        let setter = gui_context.param_setter();
        let focused = self.focused_enabled_band();
        let active = self.active_band_count();
        let focused_is_tilt =
            focused.is_some_and(|i| self.params.bands[i].kind().to_core() == BandKind::Tilt);

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("MostDynamicestEQ").strong().size(16.0));
            ui.separator();
            let bypass = self.params.bypass.value();
            if toggle_button(ui, bypass, "Bypass")
                .on_hover_text("Bypass everything, for quick comparisons to the original signal")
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
                            "Solo: bypass all other bands (combine with Δ to hear only this band's changes)",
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
                            "Audition: listen to only the band's active region, without any gain, dynamics or saturation",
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
                    "Δ (with Solo): listen only to the focused band's changes"
                } else {
                    "Δ: only the changes; combine with S for one band's changes"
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
            let visualizer_on = self.analyzer_on || self.phase_view;
            let visualizer = toggle_button(ui, visualizer_on, "Visualizer")
                .on_hover_text("Visualization options");
            egui::Popup::menu(&visualizer)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(300.0);
                    ui.label(egui::RichText::new("Visualizer").strong());
                    let analyzer_changed = ui
                        .checkbox(&mut self.analyzer_on, "Analyzer")
                        .on_hover_text("Show the input/output spectrum analyzer")
                        .changed();
                    if analyzer_changed {
                        self.analyzer
                            .enabled
                            .store(self.analyzer_on, Ordering::Relaxed);
                    }
                    // Sidebar-style button row instead of a ComboBox: a nested popup would close
                    // this one on the first click. Range is shown in dB below 0 dBFS.
                    let range = choice_row(
                        ui,
                        "Range",
                        self.analyzer_range_db,
                        &[
                            (40.0, "40", "0 dBFS to −40 dBFS"),
                            (60.0, "60", "0 dBFS to −60 dBFS"),
                            (80.0, "80", "0 dBFS to −80 dBFS"),
                            (100.0, "100", "0 dBFS to −100 dBFS"),
                            (120.0, "120", "0 dBFS to −120 dBFS"),
                        ],
                    );
                    if let Some(range) = range {
                        self.analyzer_range_db = range;
                    }
                    ui.checkbox(&mut self.phase_view, "Phase response")
                        .on_hover_text("Show the combined phase response of all filters in the bottom half of the graph");
                });
        });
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
            return;
        };
        let b = &self.params.bands[i];

        let mut remove = false;
        // A band bypassed by Solo (not the soloed focused band) or switched off is greyed out.
        let soloed_out = self.solo_on && self.focused_enabled_band().is_some_and(|s| s != i);
        ui.horizontal(|ui| {
            let mut on = b.is_enabled();
            if ui.checkbox(&mut on, "").changed() {
                b.set_enabled(on);
                if !on && self.drag == Some(i) {
                    self.drag = None;
                }
            }
            let title_color = if soloed_out || !b.is_enabled() {
                COL_TEXT
            } else {
                band_color(i)
            };
            ui.label(
                egui::RichText::new(format!("Band {}", i + 1))
                    .strong()
                    .color(title_color),
            );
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

        // Collapsible sections in signal-flow order; open/closed state is remembered by egui.
        // Pre/post-saturation default to collapsed unless already enabled.
        let (pre_on, post_on, pre_header, post_header, pre_warning) = {
            let b = &self.params.bands[i];
            (
                b.sat_pre_type() != SaturationKindParam::Off,
                b.sat_post_type() != SaturationKindParam::Off,
                format!("Pre-saturation · {}", sat_summary(b, true)),
                format!("Post-saturation · {}", sat_summary(b, false)),
                post_sat_warning(b),
            )
        };
        ui.spacing_mut().item_spacing.y = 2.0;
        egui::CollapsingHeader::new(egui::RichText::new(pre_header).strong())
            .id_salt(("pre_sat", i))
            .default_open(pre_on)
            .show_unindented(ui, |ui| {
                let b = &self.params.bands[i];
                Self::draw_sat_slot(ui, setter, b, true);
            });
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        egui::CollapsingHeader::new(egui::RichText::new("Filter").strong())
            .id_salt(("filter", i))
            .default_open(true)
            .show_unindented(ui, |ui| self.draw_filter_tab(ui, setter, i));
        // LP/HP are static bands: no dynamics section at all.
        if self.params.bands[i].to_core().kind.supports_dynamics() {
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(6.0);
            self.draw_dynamics_tab(ui, setter, i);
        }
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        egui::CollapsingHeader::new(egui::RichText::new(post_header).strong())
            .id_salt(("post_sat", i))
            .default_open(post_on)
            .show_unindented(ui, |ui| {
                let b = &self.params.bands[i];
                Self::draw_sat_slot(ui, setter, b, false);
                if let Some(msg) = pre_warning {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("⚠ Post-saturation warning")
                            .color(Color32::from_rgb(255, 184, 92))
                            .strong(),
                    );
                    ui.small(msg);
                }
            });
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        slider_row(
            ui,
            "Mix",
            "",
            Precision::General,
            "Blend between the dry band (0) and the processed band (1)",
            setter,
            &self.params.bands[i].mix,
        );
    }

    fn draw_sat_slot(ui: &mut egui::Ui, setter: &ParamSetter, b: &BandParamSet, pre: bool) {
        let (kind_of, drive_p, mix_p, trim_p) = if pre {
            (
                b.sat_pre_type(),
                &b.sat_pre_drive,
                &b.sat_pre_mix,
                &b.sat_pre_trim,
            )
        } else {
            (
                b.sat_post_type(),
                &b.sat_post_drive,
                &b.sat_post_mix,
                &b.sat_post_trim,
            )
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
            "Input drive into the nonlinearity, in dB",
            setter,
            drive_p,
        );
        slider_row(
            ui,
            "Mix",
            "",
            Precision::General,
            "Blend between clean (0) and saturated (1)",
            setter,
            mix_p,
        );
        slider_row(
            ui,
            "Trim",
            " dB",
            Precision::General,
            "Output trim after saturation, in dB",
            setter,
            trim_p,
        );
        let os_options = choices(
            OversampleParam::ALL,
            OversampleParam::short_label,
            OversampleParam::label,
        );
        let (os, set_os): (OversampleParam, fn(&BandParamSet, OversampleParam)) = if pre {
            (b.sat_pre_os(), BandParamSet::set_sat_pre_os)
        } else {
            (b.sat_post_os(), BandParamSet::set_sat_post_os)
        };
        if let Some(picked) = choice_row(ui, "Oversample", os, &os_options) {
            set_os(b, picked);
        }
    }

    /// Filter tab: type, frequency, gain/tilt, Q, slope ladder, phase.
    fn draw_filter_tab(&mut self, ui: &mut egui::Ui, setter: &ParamSetter, i: usize) {
        let b = &self.params.bands[i];

        // --- Type ---------------------------------------------------------------------------
        let kind_options = choices(
            BandKindParam::ALL,
            BandKindParam::short_label,
            BandKindParam::label,
        );
        if let Some(kind) = choice_row(ui, "Type", b.kind(), &kind_options) {
            b.set_kind(kind);
            // Tilt uses the gain control as the maximum tilt gain in dB.
            if kind == BandKindParam::Tilt {
                let g = b.gain.value();
                if g.abs() > TILT_MAX_GAIN_DB as f32 {
                    set_f32(
                        setter,
                        &b.gain,
                        g.clamp(-(TILT_MAX_GAIN_DB as f32), TILT_MAX_GAIN_DB as f32),
                    );
                }
            }
        }
        let kind = b.kind();
        let core_kind = kind.to_core();

        // --- Frequency ----------------------------------------------------------------------
        slider_row(
            ui,
            "Frequency",
            " Hz",
            Precision::General,
            "",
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
                "",
                setter,
                &b.gain,
                -(TILT_MAX_GAIN_DB as f32),
                TILT_MAX_GAIN_DB as f32,
            );
        } else if core_kind.uses_gain() {
            slider_row(ui, "Gain", " dB", Precision::General, "", setter, &b.gain);
        }

        // --- Q ------------------------------------------------------------------------------
        if q_control_visible(core_kind, order_of(b)) {
            slider_row(
                ui,
                "Q",
                "",
                Precision::Q,
                "Q / resonance. 0.707 is neutral for LP/HP and shelves; controls width/resonance for bell and tilt",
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
                b.set_order((chosen / 6.0).round() as i32);
            }
        }

        // --- Phase --------------------------------------------------------------------------
        ui.add_space(4.0);
        let phase = b.phase();
        let phase_options = choices(
            PhaseModeParam::ALL,
            PhaseModeParam::short_label,
            PhaseModeParam::label,
        );
        if let Some(p) = choice_row(ui, "Phase", phase, &phase_options) {
            b.set_phase(p);
        }
        if phase == PhaseModeParam::Linear {
            let kernel_options = choices(
                KernelPresetParam::ALL,
                KernelPresetParam::short_label,
                KernelPresetParam::label,
            );
            if let Some(k) = choice_row(ui, "Quality", b.kernel(), &kernel_options) {
                b.set_kernel(k);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn entry_slider(
        ui: &mut egui::Ui,
        label: &str,
        suffix: &str,
        min: f32,
        max: f32,
        logarithmic: bool,
        value: f32,
        tip: &str,
    ) -> Option<f32> {
        let mut out = None;
        ui.horizontal(|ui| {
            label_cell(ui, label);
            let mut v = value.clamp(min, max);
            let r = ui.add(
                egui::Slider::new(&mut v, min..=max)
                    .logarithmic(logarithmic)
                    .suffix(suffix)
                    .fixed_decimals(2),
            );
            let r = if tip.is_empty() {
                r
            } else {
                r.on_hover_text(tip)
            };
            if r.changed() {
                out = Some(v);
            }
        });
        out
    }

    /// Detector (Peak/RMS + window), weighting and (in Custom) weight controls of one contributor.
    fn draw_contributor_settings(
        ui: &mut egui::Ui,
        b: &DynamicsParamSet,
        section: ScSection,
        source: usize,
        show_weight: bool,
    ) {
        let mut e = b.sc_entry(section, source);
        if show_weight {
            if let Some(w) = Self::entry_slider(
                ui,
                "Weight",
                "",
                0.1,
                5.0,
                false,
                e.weight,
                "Increase to give this source a higher percentage, decrease to give it a lower percentage",
            ) {
                e.weight = w;
                b.set_sc_entry(section, source, e);
            }
        }
        let det_options = choices(
            DetectorParam::ALL,
            DetectorParam::short_label,
            DetectorParam::label,
        );
        if let Some(det) = choice_row(ui, "Detector", e.detector, &det_options) {
            e.detector = det;
            b.set_sc_entry(section, source, e);
        }
        if e.detector == DetectorParam::Rms {
            if let Some(ms) =
                Self::entry_slider(ui, "RMS size", " ms", 1.0, 100.0, true, e.rms_ms, "")
            {
                e.rms_ms = ms;
                b.set_sc_entry(section, source, e);
            }
        }
        let w_options = choices(
            WeightingParam::ALL,
            WeightingParam::short_label,
            WeightingParam::label,
        );
        if let Some(w) = choice_row(ui, "Weighting", e.weighting, &w_options) {
            e.weighting = w;
            b.set_sc_entry(section, source, e);
        }
    }

    fn add_sc_source(b: &DynamicsParamSet, section: ScSection, source: usize) {
        let old = b.sc_entry(section, source);
        b.set_sc_entry(
            section,
            source,
            ScEntry {
                present: true,
                enabled: true,
                weight: 1.0,
                ..old
            },
        );
    }

    fn draw_add_source_menu(
        ui: &mut egui::Ui,
        b: &DynamicsParamSet,
        section: ScSection,
        available_bands: &[(usize, String)],
    ) {
        ui.menu_button("+ Add source", |ui| {
            ui.set_min_width(190.0);
            for (label, source) in [
                ("This band", SC_SRC_OWN),
                ("Fullband", SC_SRC_FULL),
                ("Sum of bands", SC_SRC_FULL_EQ),
                ("External sidechain", SC_SRC_EXT),
            ] {
                let taken = b.sc_entry(section, source).present;
                if ui
                    .add_enabled(!taken, egui::Button::new(label))
                    .on_disabled_hover_text("Already in this section")
                    .clicked()
                {
                    Self::add_sc_source(b, section, source);
                    ui.close();
                }
            }
            ui.menu_button("Other bands", |ui| {
                ui.set_min_width(280.0);
                if available_bands.is_empty() {
                    ui.add_enabled(false, egui::Button::new("No other used bands"));
                }
                for (k, label) in available_bands {
                    let source = sc_band_source(*k);
                    let taken = b.sc_entry(section, source).present;
                    if ui
                        .add_enabled(!taken, egui::Button::new(label))
                        .on_disabled_hover_text("Already in this section")
                        .clicked()
                    {
                        Self::add_sc_source(b, section, source);
                        ui.close();
                    }
                }
            });
        });
    }

    fn draw_sc_section(
        ui: &mut egui::Ui,
        b: &DynamicsParamSet,
        section: ScSection,
        title: &str,
        band_labels: &[String],
        available_bands: &[(usize, String)],
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(title).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                Self::draw_add_source_menu(ui, b, section, available_bands);
            });
        });
        let sources: Vec<usize> = (0..NUM_SC_SOURCES)
            .filter(|&s| b.sc_entry(section, s).present)
            .collect();
        if sources.is_empty() {
            ui.small("No sources.");
            return;
        }
        let sum: f32 = sources
            .iter()
            .map(|&s| {
                let e = b.sc_entry(section, s);
                if e.is_active() {
                    e.weight.max(0.0)
                } else {
                    0.0
                }
            })
            .sum();
        let show_weight = sources.len() > 1;
        for s in sources {
            let mut e = b.sc_entry(section, s);
            let label = if s < 4 {
                [
                    "This band",
                    "Fullband",
                    "Sum of bands",
                    "External sidechain",
                ][s]
                    .to_owned()
            } else {
                band_labels[s - 4].clone()
            };
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut e.enabled, "")
                    .on_hover_text("Bypass / enable this contributor")
                    .changed()
                {
                    b.set_sc_entry(section, s, e);
                }
                ui.label(label);
                if e.is_active() && sum > 0.0 {
                    ui.small(format!("{:.0}%", 100.0 * e.weight / sum));
                } else {
                    ui.small("off");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if trash_button(ui)
                        .on_hover_text("Remove contributor")
                        .clicked()
                    {
                        let mut removed = b.sc_entry(section, s);
                        removed.present = false;
                        removed.enabled = false;
                        b.set_sc_entry(section, s, removed);
                    }
                    let resp = ui.button(format!(
                        "{} · {}",
                        e.detector.short_label(),
                        e.weighting.short_label()
                    ));
                    egui::Popup::menu(&resp)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            ui.set_min_width(200.0);
                            Self::draw_contributor_settings(ui, b, section, s, show_weight);
                        });
                });
            });
        }
    }

    /// Dynamics section: fixed-slot instance cards in the band's persisted order.
    fn draw_dynamics_tab(&mut self, ui: &mut egui::Ui, setter: &ParamSetter, i: usize) {
        let band_labels: Vec<String> = (0..NUM_BANDS)
            .map(|k| {
                let kb = &self.params.bands[k];
                let core = kb.to_core();
                format!(
                    "B{} · {} · {} · Q {:.2} · {:+.1} dB",
                    k + 1,
                    kb.kind().short_label(),
                    fmt_freq(core.freq),
                    core.q,
                    core.gain_db
                )
            })
            .collect();
        let available_bands: Vec<(usize, String)> = (0..NUM_BANDS)
            .filter(|&k| k != i && self.params.bands[k].is_used())
            .map(|k| (k, band_labels[k].clone()))
            .collect();

        let present_count = (0..MAX_DYN_INSTANCES)
            .filter(|&slot| self.params.bands[i].dynamics[slot].is_present())
            .count();
        let mut add_slot = None;
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Dynamics")
                    .strong()
                    .color(Color32::WHITE),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        present_count < MAX_DYN_INSTANCES,
                        egui::Button::new("+ Add"),
                    )
                    .on_hover_text("Add a dynamics instance")
                    .clicked()
                {
                    add_slot = (0..MAX_DYN_INSTANCES)
                        .find(|&slot| !self.params.bands[i].dynamics[slot].is_present());
                }
            });
        });
        if let Some(slot) = add_slot {
            let b = &self.params.bands[i];
            b.dynamics[slot].set_present(true);
            set_bool(setter, &b.dynamics[slot].on, true);
            let mut order = b.dynamics_order();
            append_dyn_order(&mut order, slot);
            b.set_dynamics_order(order);
        }

        let order = self.params.bands[i].dynamics_order();
        let present_order: Vec<usize> = order
            .iter()
            .map(|&slot| slot as usize)
            .filter(|&slot| self.params.bands[i].dynamics[slot].is_present())
            .collect();
        if present_order.is_empty() {
            ui.small("No dynamics instances. Click Add to create one.");
            return;
        }
        let total = present_order.len();
        ui.add_space(4.0);

        for (position, slot) in present_order.into_iter().enumerate() {
            let mut action = DynCardAction::None;
            let id = ui.make_persistent_id(("dyn_card", i, slot));
            let header = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                true,
            )
            .show_header(ui, |ui| {
                ui.spacing_mut().item_spacing.x *= 0.5;
                let d = &self.params.bands[i].dynamics[slot];
                let mut on = d.on.value();
                if ui
                    .checkbox(&mut on, "")
                    .on_hover_text("Bypass / enable this dynamics instance")
                    .changed()
                {
                    set_bool(setter, &d.on, on);
                }
                let live_r = self.live_instance_reduction(i, slot);
                ui.label(
                    egui::RichText::new(format!("D{} {}", slot + 1, dynamics_summary(d, live_r)))
                        .small(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if trash_button(ui)
                        .on_hover_text("Remove dynamics instance")
                        .clicked()
                    {
                        action = DynCardAction::Remove;
                    }
                    if ui
                        .add_enabled(position + 1 < total, egui::Button::new("v").small())
                        .on_hover_text("Move down")
                        .clicked()
                    {
                        action = DynCardAction::Down;
                    }
                    if ui
                        .add_enabled(position > 0, egui::Button::new("^").small())
                        .on_hover_text("Move up")
                        .clicked()
                    {
                        action = DynCardAction::Up;
                    }
                });
            });
            header.body(|ui| {
                if action != DynCardAction::Remove {
                    self.draw_dynamics_tab_inner(
                        ui,
                        setter,
                        i,
                        slot,
                        &band_labels,
                        &available_bands,
                    );
                }
            });
            match action {
                DynCardAction::Up => {
                    move_dynamics_instance(&self.params.bands[i], slot, -1);
                }
                DynCardAction::Down => {
                    move_dynamics_instance(&self.params.bands[i], slot, 1);
                }
                DynCardAction::Remove => {
                    let d = &self.params.bands[i].dynamics[slot];
                    reset_dynamics_instance(setter, d, i, slot);
                    self.sidechain_custom[i][slot] = false;
                }
                DynCardAction::None => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_dynamics_tab_inner(
        &mut self,
        ui: &mut egui::Ui,
        setter: &ParamSetter,
        band_idx: usize,
        slot: usize,
        band_labels: &[String],
        available_bands: &[(usize, String)],
    ) {
        let b = &self.params.bands[band_idx].dynamics[slot];
        if !b.on.value() {
            ui.small("Instance bypassed.");
            return;
        }

        // Mode: Compress / Expand plus an Upwards toggle.
        let mode = b.mode.value();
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
                set_enum(setter, &b.mode, DynamicsModeParam::from_parts(false, upward));
            }
            if toggle_button(ui, expand, "Expand")
                .on_hover_text("Expansion: reduce gain below the threshold (or boost above it when Upwards is on)")
                .clicked()
                && !expand
            {
                set_enum(setter, &b.mode, DynamicsModeParam::from_parts(true, upward));
            }
            if toggle_button(ui, upward, "Upwards")
                .on_hover_text("Upwards: boost quiet signals (upward compression) or loud signals (upward expansion)")
                .clicked()
            {
                set_enum(setter, &b.mode, DynamicsModeParam::from_parts(expand, !upward));
            }
            if b.has_own_band() {
                let feedback = b.feedback.value();
                if toggle_button(ui, feedback, "FB")
                    .on_hover_text("Feedback: detect this band after the instance's gain reduction instead of before it")
                    .clicked()
                {
                    set_bool(setter, &b.feedback, !feedback);
                }
            }
        });

        ui.add_space(4.0);
        slider_row(
            ui,
            "Threshold",
            " dB",
            Precision::General,
            "",
            setter,
            &b.threshold,
        );
        slider_row(ui, "Ratio", ":1", Precision::General, "", setter, &b.ratio);
        slider_row(
            ui,
            "Soft knee",
            " dB",
            Precision::General,
            "",
            setter,
            &b.knee,
        );
        slider_row(
            ui,
            "Max range",
            " dB",
            Precision::General,
            "Maximum gain change in dB.",
            setter,
            &b.range,
        );

        ui.add_space(4.0);
        slider_row(
            ui,
            "Attack",
            " ms",
            Precision::General,
            "Attack time (10-90 %) in ms.",
            setter,
            &b.attack,
        );
        slider_row(
            ui,
            "Release",
            " ms",
            Precision::General,
            "Release time (10-90 %) in ms.",
            setter,
            &b.release,
        );

        // Ballistics shape.
        let shape_options = choices(ShapeParam::ALL, ShapeParam::short_label, ShapeParam::label);
        let shape = b.shape.value();
        if let Some(new_shape) = choice_row(ui, "Ballistics", shape, &shape_options) {
            set_enum(setter, &b.shape, new_shape);
        }
        if shape != ShapeParam::Exponential {
            let tip = match shape {
                ShapeParam::Opto => {
                    "Ballistics curve: negative values even out the two stages for a rounder onset; positive values quicken the onset with a longer tail"
                }
                ShapeParam::Vca => {
                    "Ballistics curve: negative values make the response springier with more overshoot; positive values damp it for a smoother response"
                }
                ShapeParam::Exponential => "",
            };
            slider_row(ui, "Skew", "", Precision::General, tip, setter, &b.skew);
        }

        // Sidechain source preset and contributor settings.
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Sidechain").strong());
        let derived = derive_sc_preset(b);
        let source = if derived == ScSourcePreset::Custom || self.sidechain_custom[band_idx][slot] {
            ScSourcePreset::Custom
        } else {
            derived
        };
        let mut new_source = source;
        ui.horizontal(|ui| {
            label_cell(ui, "Source");
            compact_button_spacing(ui);
            for (value, label, tip) in [
                (
                    ScSourcePreset::Band,
                    "Band",
                    "Detect from this band's own signal",
                ),
                (
                    ScSourcePreset::Full,
                    "Full",
                    "Detect from the original fullband input",
                ),
                (
                    ScSourcePreset::Ext,
                    "Ext",
                    "Detect from the external sidechain input",
                ),
                (
                    ScSourcePreset::Rel,
                    "Rel",
                    "Relative: band level relative to the wideband input",
                ),
                (
                    ScSourcePreset::RelExt,
                    "RelExt",
                    "Relative: band level relative to the external sidechain input",
                ),
                (
                    ScSourcePreset::Custom,
                    "Custom",
                    "Build a custom additive / relative sidechain",
                ),
            ] {
                if toggle_button(ui, source == value, label)
                    .on_hover_text(tip)
                    .clicked()
                    && source != value
                {
                    new_source = value;
                }
            }
        });
        if new_source != source {
            self.sidechain_custom[band_idx][slot] = new_source == ScSourcePreset::Custom;
            b.set_sc_preset(new_source);
        }
        let source = if new_source != source {
            new_source
        } else {
            source
        };
        let amount_tip = "How strongly the relative sources influence detection";

        match source {
            ScSourcePreset::Band | ScSourcePreset::Full | ScSourcePreset::Ext => {
                let (section, src, label) = match source {
                    ScSourcePreset::Band => (ScSection::Additive, SC_SRC_OWN, "Band (additive)"),
                    ScSourcePreset::Full => {
                        (ScSection::Additive, SC_SRC_FULL, "Fullband (additive)")
                    }
                    _ => (
                        ScSection::Additive,
                        SC_SRC_EXT,
                        "External sidechain (additive)",
                    ),
                };
                ui.add_space(3.0);
                ui.label(egui::RichText::new(label).color(COL_TEXT));
                Self::draw_contributor_settings(ui, b, section, src, false);
            }
            ScSourcePreset::Rel | ScSourcePreset::RelExt => {
                let (rel_src, rel_label) = if source == ScSourcePreset::Rel {
                    (SC_SRC_FULL, "Wideband (relative to)")
                } else {
                    (SC_SRC_EXT, "External sidechain (relative to)")
                };
                ui.add_space(3.0);
                ui.label(egui::RichText::new("Band (additive)").color(COL_TEXT));
                Self::draw_contributor_settings(ui, b, ScSection::Additive, SC_SRC_OWN, false);
                ui.add_space(3.0);
                ui.label(egui::RichText::new(rel_label).color(COL_TEXT));
                Self::draw_contributor_settings(ui, b, ScSection::Relative, rel_src, false);
            }
            ScSourcePreset::Custom => {
                ui.add_space(4.0);
                Self::draw_sc_section(
                    ui,
                    b,
                    ScSection::Additive,
                    "Additive",
                    band_labels,
                    available_bands,
                );
                ui.add_space(4.0);
                Self::draw_sc_section(
                    ui,
                    b,
                    ScSection::Relative,
                    "Relative to",
                    band_labels,
                    available_bands,
                );
            }
        }
        if b.has_active_relative() {
            ui.add_space(4.0);
            slider_row(
                ui,
                "Amount",
                " %",
                Precision::Percent,
                amount_tip,
                setter,
                &b.amount,
            );
            slider_row(
                ui,
                "Offset",
                " dB",
                Precision::General,
                "Centre of the relative difference in dB; where the detector level ends up if both are the same level",
                setter,
                &b.offset,
            );
        }
    }

    // -----------------------------------------------------------------------------------------
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DynCardAction {
    None,
    Up,
    Down,
    Remove,
}

fn derive_sc_preset(b: &DynamicsParamSet) -> ScSourcePreset {
    let add: Vec<usize> = (0..NUM_SC_SOURCES)
        .filter(|&s| b.sc_entry(ScSection::Additive, s).is_active())
        .collect();
    let rel: Vec<usize> = (0..NUM_SC_SOURCES)
        .filter(|&s| b.sc_entry(ScSection::Relative, s).is_active())
        .collect();
    match (add.as_slice(), rel.as_slice()) {
        ([SC_SRC_OWN], []) => ScSourcePreset::Band,
        ([SC_SRC_FULL], []) => ScSourcePreset::Full,
        ([SC_SRC_EXT], []) => ScSourcePreset::Ext,
        ([SC_SRC_OWN], [SC_SRC_FULL]) => ScSourcePreset::Rel,
        ([SC_SRC_OWN], [SC_SRC_EXT]) => ScSourcePreset::RelExt,
        _ => ScSourcePreset::Custom,
    }
}

fn dynamics_summary(d: &DynamicsParamSet, live_r: f64) -> String {
    let symbol = match d.mode.value() {
        DynamicsModeParam::DownwardCompression => "C-",
        DynamicsModeParam::UpwardCompression => "C+",
        DynamicsModeParam::DownwardExpansion => "E-",
        DynamicsModeParam::UpwardExpansion => "E+",
    };
    let preset = match derive_sc_preset(d) {
        ScSourcePreset::Band => "Band",
        ScSourcePreset::Full => "Full",
        ScSourcePreset::Ext => "Ext",
        ScSourcePreset::Rel => "Rel",
        ScSourcePreset::RelExt => "RelExt",
        ScSourcePreset::Custom => "Custom",
    };
    let mut out = format!(
        "{} {:.1} {:.1}:1 {:.0}/{:.0}ms {}",
        symbol,
        d.threshold.value(),
        d.ratio.value(),
        d.attack.value(),
        d.release.value(),
        preset
    );
    if live_r.abs() >= 0.05 {
        out.push_str(&format!(" {:+.1} dB", -live_r));
    }
    out
}

/// Move `slot` to the end of the persisted instance order.
fn append_dyn_order(order: &mut [u8; MAX_DYN_INSTANCES], slot: usize) {
    let mut moved = [0u8; MAX_DYN_INSTANCES];
    let mut len = 0;
    for &s in order.iter() {
        if s as usize != slot {
            moved[len] = s;
            len += 1;
        }
    }
    moved[len] = slot as u8;
    *order = moved;
}

/// Move a present instance one step up (`dir = -1`) or down (`dir = 1`) in the order.
fn move_dynamics_instance(b: &BandParamSet, slot: usize, dir: isize) {
    let order = b.dynamics_order();
    let mut present: Vec<u8> = order
        .iter()
        .copied()
        .filter(|&s| b.dynamics[s as usize].is_present())
        .collect();
    let Some(position) = present.iter().position(|&s| s as usize == slot) else {
        return;
    };
    let target = position as isize + dir;
    if target < 0 || target as usize >= present.len() {
        return;
    }
    present.swap(position, target as usize);
    let mut new_order = [0u8; MAX_DYN_INSTANCES];
    let mut len = 0;
    for s in present {
        new_order[len] = s;
        len += 1;
    }
    for &s in order.iter() {
        if !b.dynamics[s as usize].is_present() {
            new_order[len] = s;
            len += 1;
        }
    }
    b.set_dynamics_order(new_order);
}

fn order_of(b: &BandParamSet) -> i32 {
    b.order()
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
        // Tilt Q works from order 2 upward (order 1 is first-order per shelf).
        assert!(!q_control_visible(BandKind::Tilt, 1));
        assert!(q_control_visible(BandKind::Tilt, 2));
        assert!(q_control_visible(BandKind::Tilt, 8));
    }

    #[test]
    fn dynamics_summary_shows_signed_gain_change() {
        let d = DynamicsParamSet::new(0, 0);
        // A downward compressor's positive reduction is a negative gain change.
        assert!(dynamics_summary(&d, 6.0).contains("-6.0 dB"));
        // Upward/boost reduction is negative, so the displayed gain change is positive.
        assert!(dynamics_summary(&d, -3.0).contains("+3.0 dB"));
    }
}
