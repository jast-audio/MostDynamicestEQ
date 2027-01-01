//! Header toolbar and focused-band editor: filter, dynamics and saturation sections plus the
//! phase engine popout.

use egui::Color32;
use eq_core::BandKind;
use eq_core::dynamics::{SC_EQ_MAX_BANDS, SidechainEqBand, SidechainEqChain};
use eq_core::params::{
    F_MAX, F_MIN, GAIN_MAX_DB, NEUTRAL_Q, Q_MAX, Q_MIN, SLOPE_STEP_DB_OCT, TILT_MAX_GAIN_DB,
    slope_to_order,
};
use nice_plug::context::gui::{GuiContext, ParamSetter};

use super::theme::{COL_TEXT, band_color};
use super::widgets::{
    FONT_SIZE_MID, Precision, attach_value_context_menu, ballistics_shape_buttons, band_kind_row,
    chevron_button, choice_row, choices, compact_button_spacing, compact_param_field, fmt_freq,
    headphones_button, label_cell, reset_dynamics_instance, set_bool, set_enum, set_f32,
    slider_row, slider_row_with_level, slider_row_with_range, slope_row, toggle_button,
    trash_button, value_slider_row,
};
use super::{EqUi, SettingsTab, SidechainEqTarget};
use crate::params::{
    AnalyzerResolutionParam, AnalyzerTiltParam, BandKindParam, BandParamSet, ChannelModeParam,
    DetectorParam, DynamicsModeParam, DynamicsParamSet, KernelPresetParam, MAX_DYN_INSTANCES,
    NUM_BANDS, NUM_SC_SOURCES, OversampleParam, PhaseModeParam, SC_BAND_BASE, SC_SRC_EXT,
    SC_SRC_FULL, SC_SRC_OWN, SaturationKindParam, ScEntry, ScSection, ScSourcePreset, ShapeParam,
    WeightingParam, sc_band_source, sc_eq_supported,
};

fn sat_summary(b: &BandParamSet, pre: bool) -> String {
    let kind = b.sat_kind(pre);
    let drive = b.sat_drive(pre).value();
    let os = b.sat_os(pre);
    if kind == SaturationKindParam::Off {
        "Off".to_owned()
    } else {
        let mut s = format!("{} · {:+.1} dB", kind.short_label(), drive);
        if os != OversampleParam::Off {
            s.push_str(" · ");
            s.push_str(os.short_label());
        }
        s
    }
}
/// Whether the Filter tab shows the Q slider: order-1 LP/HP and shelves are a single real pole
/// with no resonance control, and tilt has no Q. Bell keeps Q at every order.
fn q_control_visible(kind: BandKind, order: i32) -> bool {
    !(order == 1 && kind != BandKind::Bell)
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
            let settings_active =
                self.analyzer_visible() || self.phase_view || self.band_list_fixed;
            let settings = toggle_button(ui, settings_active, "Settings")
                .on_hover_text("Visualizer and appearance options");
            egui::Popup::menu(&settings)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(300.0);
                    ui.horizontal(|ui| {
                        compact_button_spacing(ui);
                        if toggle_button(
                            ui,
                            self.settings_tab == SettingsTab::Visualizer,
                            "Visualizer",
                        )
                        .clicked()
                        {
                            self.settings_tab = SettingsTab::Visualizer;
                        }
                        if toggle_button(
                            ui,
                            self.settings_tab == SettingsTab::Appearance,
                            "Appearance",
                        )
                        .clicked()
                        {
                            self.settings_tab = SettingsTab::Appearance;
                        }
                    });
                    ui.separator();
                    match self.settings_tab {
                        SettingsTab::Visualizer => {
                            let mut io = self.analyzer_on;
                            if ui
                                .checkbox(&mut io, "Input/output spectrum")
                                .on_hover_text("Show the input and output spectrum analyzer")
                                .changed()
                            {
                                self.analyzer_on = io;
                                self.params.set_analyzer_io(io);
                                self.sync_analyzer_enabled();
                            }
                            let mut ext = self.analyzer_ext_on;
                            if ui
                                .checkbox(&mut ext, "External sidechain spectrum")
                                .on_hover_text("Show the external sidechain input spectrum")
                                .changed()
                            {
                                self.analyzer_ext_on = ext;
                                self.params.set_analyzer_ext(ext);
                                self.sync_analyzer_enabled();
                            }
                            ui.checkbox(&mut self.phase_view, "Phase response")
                                .on_hover_text("Show the combined phase response of all filters in the bottom half of the graph");
                            // Sidebar-style button row instead of a ComboBox: a nested popup would
                            // close this one on the first click. Range is shown in dB below 0 dBFS.
                            let range = choice_row(
                                ui,
                                "Range",
                                self.analyzer_range_db,
                                &[
                                    (40.0, "40", "0 dBFS to -40 dBFS"),
                                    (60.0, "60", "0 dBFS to -60 dBFS"),
                                    (80.0, "80", "0 dBFS to -80 dBFS"),
                                    (100.0, "100", "0 dBFS to -100 dBFS"),
                                    (120.0, "120", "0 dBFS to -120 dBFS"),
                                    (140.0, "140", "0 dBFS to -140 dBFS"),
                                ],
                            );
                            if let Some(range) = range {
                                self.analyzer_range_db = range;
                                self.params.set_analyzer_range_db(range);
                            }
                            let res_options = choices(
                                AnalyzerResolutionParam::ALL,
                                AnalyzerResolutionParam::short_label,
                                AnalyzerResolutionParam::label,
                            );
                            if let Some(res) = choice_row(
                                ui,
                                "Resolution",
                                self.params.analyzer_resolution(),
                                &res_options,
                            ) {
                                self.params.set_analyzer_resolution(res);
                            }
                            let tilt_options = choices(
                                AnalyzerTiltParam::ALL,
                                AnalyzerTiltParam::short_label,
                                AnalyzerTiltParam::label,
                            );
                            if let Some(tilt) = choice_row(
                                ui,
                                "Tilt",
                                self.params.analyzer_tilt(),
                                &tilt_options,
                            ) {
                                self.params.set_analyzer_tilt(tilt);
                            }
                            ui.label(egui::RichText::new("Speed").strong());
                            let mut attack = self.params.analyzer_attack_ms();
                            let attack_changed = ui
                                .horizontal(|ui| {
                                    label_cell(ui, "Attack");
                                    ui.add(
                                        egui::Slider::new(&mut attack, 15.0..=100.0)
                                            .suffix(" ms")
                                            .fixed_decimals(0),
                                    )
                                    .changed()
                                })
                                .inner;
                            if attack_changed {
                                self.params.set_analyzer_attack_ms(attack);
                            }
                            let mut release = self.params.analyzer_release_ms();
                            let release_changed = ui
                                .horizontal(|ui| {
                                    label_cell(ui, "Release");
                                    ui.add(
                                        egui::Slider::new(&mut release, 25.0..=1000.0)
                                            .suffix(" ms")
                                            .fixed_decimals(0),
                                    )
                                    .changed()
                                })
                                .inner;
                            if release_changed {
                                self.params.set_analyzer_release_ms(release);
                            }
                        }
                        SettingsTab::Appearance => {
                            let current_scale = ui.ctx().zoom_factor();
                            if let Some(scale) = choice_row(
                                ui,
                                "Scale",
                                current_scale,
                                &super::SCALE_OPTIONS,
                            ) {
                                ui.ctx().set_zoom_factor(scale);
                            }
                            ui.checkbox(&mut self.band_list_fixed, "Pin band list")
                                .on_hover_text("Keep the band list always visible at the bottom of the sidebar");
                            ui.small(if self.band_list_fixed {
                                "The band list stays visible while the band editor scrolls."
                            } else {
                                "The band list scrolls together with the band editor."
                            });
                        }
                    }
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
        if let Some(target) = self.sidechain_eq_editor
            && !target.hovering
        {
            egui::ScrollArea::vertical()
                .id_salt("sidechain_eq_editor_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    self.draw_sidechain_eq_editor(ui, target);
                });
            return;
        }
        let removed = self.draw_band_header(ui, &setter);
        if self.band_list_fixed {
            let max_height = (ui.available_height() * 0.6).max(140.0);
            egui::Panel::bottom("band_list_fixed_panel")
                .resizable(true)
                .default_size(140.0)
                .size_range(80.0..=max_height)
                .frame(egui::Frame::new().inner_margin(egui::Margin {
                    left: 0,
                    right: 0,
                    top: 4,
                    bottom: 0,
                }))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("band_list_fixed_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            self.draw_band_list(ui, &setter);
                        });
                });
        }
        egui::ScrollArea::vertical()
            .id_salt("band_editor_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                if !removed {
                    self.draw_band_editor_body(ui, &setter);
                }
                if !self.band_list_fixed {
                    ui.add_space(6.0);
                    ui.separator();
                    self.draw_band_list(ui, &setter);
                }
            });
    }

    // -----------------------------------------------------------------------------------------
    // Focused-band editor (Filter tab)
    // -----------------------------------------------------------------------------------------

    /// Fixed band title row: enable checkbox, band name and remove button.
    fn draw_band_header(&mut self, ui: &mut egui::Ui, setter: &ParamSetter) -> bool {
        let Some(i) = self.selected else {
            ui.label("No band selected.");
            return false;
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
        ui.add_space(4.0);
        if remove {
            self.remove_band(setter, i);
            return true;
        }
        false
    }

    fn draw_band_editor_body(&mut self, ui: &mut egui::Ui, setter: &ParamSetter) {
        let Some(i) = self.selected else {
            return;
        };
        let post_warning = post_sat_warning(&self.params.bands[i]);
        ui.spacing_mut().item_spacing.y = 2.0;

        let pre_sat_db = self.smoothed_sat_input_db(i, true);
        let post_sat_db = self.smoothed_sat_input_db(i, false);
        Self::draw_sat_section(ui, setter, &self.params.bands[i], i, true, None, pre_sat_db);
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
        Self::draw_sat_section(
            ui,
            setter,
            &self.params.bands[i],
            i,
            false,
            post_warning,
            post_sat_db,
        );
        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Output").strong());
        ui.add_space(4.0);
        slider_row(
            ui,
            "Mix",
            " %",
            Precision::Percent,
            "Blend between the dry band (0 %) and the processed band (100 %)",
            setter,
            &self.params.bands[i].mix,
        );
    }

    /// Saturation section. While the slot is Off, the type buttons sit directly in the header so
    /// enabling it is one click; once enabled it becomes the normal collapsible section and
    /// selecting Off collapses it again on the next frame.
    fn draw_sat_section(
        ui: &mut egui::Ui,
        setter: &ParamSetter,
        b: &BandParamSet,
        band: usize,
        pre: bool,
        post_warning: Option<&'static str>,
        sat_input_db: f32,
    ) {
        let kind = b.sat_kind(pre);
        let label = BandParamSet::sat_label(pre);
        let id_salt = BandParamSet::sat_id_salt(band, pre);
        if kind == SaturationKindParam::Off {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(label).strong());
                compact_button_spacing(ui);
                for option in SaturationKindParam::ALL {
                    let selected = option == SaturationKindParam::Off;
                    if toggle_button(ui, selected, option.short_label())
                        .on_hover_text(option.label())
                        .clicked()
                        && !selected
                    {
                        let id = ui.make_persistent_id(id_salt);
                        let mut state =
                            egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                id,
                                true,
                            );
                        state.set_open(true);
                        state.store(ui.ctx());
                        b.set_sat_kind(pre, option);
                    }
                }
            });
            return;
        }
        let header = format!("{} \u{b7} {}", label, sat_summary(b, pre));
        egui::CollapsingHeader::new(egui::RichText::new(header).strong())
            .id_salt(id_salt)
            .default_open(true)
            .show_unindented(ui, |ui| {
                Self::draw_sat_slot(ui, setter, b, pre, sat_input_db);
                if let Some(msg) = post_warning {
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("\u{26a0} Post-saturation warning")
                            .color(Color32::from_rgb(255, 184, 92))
                            .strong(),
                    );
                    ui.small(msg);
                }
            });
    }

    fn draw_sat_slot(
        ui: &mut egui::Ui,
        setter: &ParamSetter,
        b: &BandParamSet,
        pre: bool,
        sat_input_db: f32,
    ) {
        let kind_of = b.sat_kind(pre);
        let options = choices(
            SaturationKindParam::ALL,
            SaturationKindParam::short_label,
            SaturationKindParam::label,
        );
        if let Some(kind) = choice_row(ui, "Type", kind_of, &options) {
            b.set_sat_kind(pre, kind);
        }
        // Hide drive/mix/trim while the slot is Off.
        if kind_of == SaturationKindParam::Off {
            return;
        }
        let drive = b.sat_drive(pre);
        slider_row_with_level(
            ui,
            "Drive",
            " dB",
            Precision::General,
            "Input drive into the nonlinearity, in dB",
            setter,
            drive,
            sat_input_db + drive.value(),
        );
        match kind_of {
            SaturationKindParam::Tube => {
                slider_row(
                    ui,
                    "Bias",
                    "",
                    Precision::General,
                    "Tube bias: lower values sound cleaner and more symmetrical; higher values add warm, thick even harmonics",
                    setter,
                    b.sat_bias(pre),
                );
            }
            SaturationKindParam::DiodeFold => {
                slider_row(
                    ui,
                    "Fold",
                    " %",
                    Precision::General,
                    "From smooth, creamy diode clipping at 0 % to bright, metallic wavefolded tones at 100 %",
                    setter,
                    b.sat_fold(pre),
                );
                slider_row(
                    ui,
                    "Soften",
                    " %",
                    Precision::General,
                    "Higher values take the edge off the fold for a rounder, less harsh tone",
                    setter,
                    b.sat_soften(pre),
                );
            }
            SaturationKindParam::Tape => {
                slider_row(
                    ui,
                    "Hysteresis",
                    " %",
                    Precision::General,
                    "Higher values add low-end weight and softer, more tape-like compression; lower values stay tighter and cleaner",
                    setter,
                    b.sat_hysteresis(pre),
                );
                slider_row(
                    ui,
                    "Memory time",
                    " ms",
                    Precision::General,
                    "Longer memory times give a slower, thicker low end; shorter times keep the tape response tight and quick",
                    setter,
                    b.sat_memory(pre),
                );
            }
            SaturationKindParam::Off | SaturationKindParam::SoftClip => {}
        }
        slider_row(
            ui,
            "Mix",
            " %",
            Precision::General,
            "Blend between clean (0 %) and saturated (100 %)",
            setter,
            b.sat_mix(pre),
        );
        slider_row(
            ui,
            "Trim",
            " dB",
            Precision::General,
            "Output trim after saturation, in dB",
            setter,
            b.sat_trim(pre),
        );
        let os_options = choices(
            OversampleParam::ALL,
            OversampleParam::short_label,
            OversampleParam::label,
        );
        if let Some(picked) = choice_row(ui, "Oversample", b.sat_os(pre), &os_options) {
            b.set_sat_os(pre, picked);
        }
    }

    /// Filter tab: type, frequency, gain/tilt, Q, slope ladder, phase.
    fn draw_filter_tab(&mut self, ui: &mut egui::Ui, setter: &ParamSetter, i: usize) {
        let b = &self.params.bands[i];

        // --- Type ---------------------------------------------------------------------------
        if let Some(kind) = band_kind_row(ui, b.kind()) {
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
        if q_control_visible(core_kind, b.order()) {
            slider_row(ui, "Q", "", Precision::Q, "", setter, &b.q);
        }

        // --- Slope (fixed ladder): dropdown plus previous/next arrows with wraparound ---------
        let options = core_kind.slope_options();
        if let Some(chosen) = slope_row(ui, "band_slope", &options, b.to_core().slope_db_oct) {
            b.set_order(slope_to_order(chosen) as i32);
        }

        // --- Channel ------------------------------------------------------------------------
        let channel_options = choices(
            ChannelModeParam::ALL,
            ChannelModeParam::short_label,
            ChannelModeParam::label,
        );
        if let Some(mode) = choice_row(ui, "Channel", b.channel(), &channel_options) {
            b.set_channel(mode);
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
        default: f32,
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
            attach_value_context_menu(&r, v, default, min, max, |new_value| {
                out = Some(new_value);
            });
        });
        out
    }

    /// Detector (Peak/RMS + window), weighting and (in Custom) weight controls of one contributor.
    /// An optional `caption` is drawn on the same row as the own-band Feedback toggle.
    #[allow(clippy::too_many_arguments)]
    fn draw_contributor_settings(
        ui: &mut egui::Ui,
        setter: &ParamSetter,
        b: &DynamicsParamSet,
        section: ScSection,
        source: usize,
        show_weight: bool,
        caption: Option<&str>,
        band_idx: usize,
        slot: usize,
        open_target: &mut Option<SidechainEqTarget>,
    ) {
        let mut e = b.sc_entry(section, source);
        let feedback_toggle = |ui: &mut egui::Ui| {
            let feedback = b.feedback.value();
            if toggle_button(ui, feedback, "Feedback")
                .on_hover_text("Activate feedback mode. Results in smoother action with a more variable effective threshold")
                .clicked()
            {
                set_bool(setter, &b.feedback, !feedback);
            }
        };
        if let Some(caption) = caption {
            ui.label(egui::RichText::new(caption).strong());
        }
        if show_weight
            && let Some(w) = Self::entry_slider(
                ui,
                "Weight",
                "",
                0.1,
                5.0,
                false,
                e.weight,
                1.0,
                "Increase to give this source a higher percentage, decrease to give it a lower percentage",
            )
        {
            e.weight = w;
            b.set_sc_entry(section, source, e);
        }
        ui.horizontal(|ui| {
            label_cell(ui, "Detector");
            compact_button_spacing(ui);
            for (value, label, tip) in [
                (
                    DetectorParam::Peak,
                    "Peak",
                    "Respond to instantaneous peaks",
                ),
                (
                    DetectorParam::Rms,
                    "RMS",
                    "Respond to the average level over the RMS window",
                ),
            ] {
                if toggle_button(ui, e.detector == value, label)
                    .on_hover_text(tip)
                    .clicked()
                    && e.detector != value
                {
                    e.detector = value;
                    b.set_sc_entry(section, source, e);
                }
            }
            if e.detector == DetectorParam::Rms {
                let mut rms = e.rms_ms.clamp(1.0, 100.0);
                let speed = (rms as f64 * 100.0f64.ln() / 300.0).max(0.005);
                let response = ui
                    .add(
                        egui::DragValue::new(&mut rms)
                            .range(1.0..=100.0)
                            .speed(speed)
                            .suffix(" ms")
                            .fixed_decimals(2)
                            .min_size(egui::Vec2::new(64.0, ui.spacing().interact_size.y)),
                    )
                    .on_hover_text("RMS averaging window");
                if response.changed() {
                    e.rms_ms = rms;
                    b.set_sc_entry(section, source, e);
                }
                attach_value_context_menu(&response, rms, 5.0, 1.0, 100.0, |v| {
                    e.rms_ms = v;
                    b.set_sc_entry(section, source, e);
                });
            }
            if source == SC_SRC_OWN {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    feedback_toggle(ui)
                });
            }
        });
        let w_options = choices(
            WeightingParam::ALL,
            WeightingParam::short_label,
            WeightingParam::label,
        );
        if let Some(w) = choice_row(ui, "Weighting", e.weighting, &w_options) {
            e.weighting = w;
            b.set_sc_entry(section, source, e);
        }
        if sc_eq_supported(source) {
            let chain = b.sc_eq(section, source);
            ui.horizontal(|ui| {
                let mut set_sc_target = |hovering| {
                    *open_target = Some(SidechainEqTarget {
                        band: band_idx,
                        instance: slot,
                        section,
                        source,
                        hovering,
                    });
                };
                let seq_button = ui.button("Sidechain EQ...").on_hover_text(
                    "Edit the filters applied to this source before weighting and detection",
                );
                if seq_button.clicked() {
                    set_sc_target(false);
                } else if seq_button.hovered() {
                    set_sc_target(true);
                }
                if !chain.is_empty() {
                    let bands = chain.len as usize;
                    ui.small(format!("{bands} band{}", if bands == 1 { "" } else { "s" }));
                    if trash_button(ui)
                        .on_hover_text("Delete sidechain EQ filters")
                        .clicked()
                    {
                        b.set_sc_eq(section, source, &SidechainEqChain::default());
                    }
                }
            });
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

    #[allow(clippy::too_many_arguments)]
    fn draw_sc_section(
        ui: &mut egui::Ui,
        setter: &ParamSetter,
        b: &DynamicsParamSet,
        section: ScSection,
        title: &str,
        tooltip: &str,
        band_labels: &[String],
        available_bands: &[(usize, String)],
        band_idx: usize,
        slot: usize,
        open_target: &mut Option<SidechainEqTarget>,
    ) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(title).strong())
                .on_hover_text(tooltip);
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
            let label = if s < SC_BAND_BASE {
                ["This band", "Fullband", "External sidechain"][s].to_owned()
            } else {
                band_labels[s - SC_BAND_BASE].clone()
            };
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut e.enabled, "")
                    .on_hover_text("Enable / bypass this contributor")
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
                    let resp = if e.weighting == WeightingParam::None {
                        ui.button(e.detector.short_label())
                    } else {
                        ui.button(format!(
                            "{} · {}",
                            e.detector.short_label(),
                            e.weighting.short_label()
                        ))
                    };
                    egui::Popup::menu(&resp)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            ui.set_min_width(200.0);
                            ui.set_max_width(300.0);
                            Self::draw_contributor_settings(
                                ui,
                                setter,
                                b,
                                section,
                                s,
                                show_weight,
                                None,
                                band_idx,
                                slot,
                                open_target,
                            );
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
                egui::RichText::new(format!("Dynamics {}/{}", present_count, MAX_DYN_INSTANCES))
                    .strong()
                    .color(Color32::WHITE),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let add = ui.add_enabled(
                    present_count < MAX_DYN_INSTANCES,
                    egui::Button::new("+ Add"),
                );
                let add = if present_count < MAX_DYN_INSTANCES {
                    add.on_hover_text("Add a dynamics instance")
                } else {
                    add.on_disabled_hover_text("Maximum of 4 dynamics instances")
                };
                if add.clicked() {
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
            let id = ui.make_persistent_id(("dyn_card", i, slot));
            let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
                ui.ctx(),
                id,
                true,
            );
            state.set_open(true);
            state.store(ui.ctx());
        }

        let order = self.params.bands[i].dynamics_order();
        let present_order: Vec<usize> = order
            .iter()
            .map(|&slot| slot as usize)
            .filter(|&slot| self.params.bands[i].dynamics[slot].is_present())
            .collect();
        if present_order.is_empty() {
            return;
        }
        let total = present_order.len();
        ui.add_space(4.0);

        let show_order = total > 1;
        for (position, slot) in present_order.into_iter().enumerate() {
            let mut action = DynCardAction::None;
            let id = ui.make_persistent_id(("dyn_card", i, slot));
            egui::Frame::new()
                .fill(Color32::from_rgb(27, 30, 35))
                .corner_radius(3.0)
                .inner_margin(egui::Margin::symmetric(6, 4))
                .show(ui, |ui| {
                    let header = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        id,
                        position == 0,
                    )
                    .show_header(ui, |ui| {
                        ui.spacing_mut().item_spacing.x *= 0.5;
                        let d = &self.params.bands[i].dynamics[slot];
                        let mut on = d.on.value();
                        if ui
                            .checkbox(&mut on, "")
                            .on_hover_text("Enable / bypass this dynamics instance")
                            .changed()
                        {
                            set_bool(setter, &d.on, on);
                        }
                        let live = live_gain_label(self.live_instance_reduction(i, slot));
                        let controls_width = 26.0
                            + if show_order { 2.0 * 26.0 } else { 0.0 }
                            + live
                                .as_ref()
                                .map_or(0.0, |s| s.chars().count() as f32 * 6.0 + 6.0);
                        let summary_width = (ui.available_width() - controls_width).max(40.0);
                        let summary = format!("D{} {}", slot + 1, dynamics_summary(d));
                        ui.allocate_ui_with_layout(
                            egui::Vec2::new(summary_width, ui.spacing().interact_size.y),
                            egui::Layout::left_to_right(egui::Align::Center),
                            |ui| {
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(summary).size(FONT_SIZE_MID),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(
                                    "Mode, threshold, ratio, attack/release and sidechain preset",
                                );
                            },
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if trash_button(ui)
                                .on_hover_text("Remove dynamics instance")
                                .clicked()
                            {
                                action = DynCardAction::Remove;
                            }
                            if show_order {
                                let can_down = position + 1 < total;
                                let down = ui
                                    .add_enabled_ui(can_down, |ui| chevron_button(ui, false))
                                    .inner;
                                let down = if can_down {
                                    down.on_hover_text("Move down")
                                } else {
                                    down.on_disabled_hover_text("Already last")
                                };
                                if down.clicked() {
                                    action = DynCardAction::Down;
                                }
                                let can_up = position > 0;
                                let up = ui
                                    .add_enabled_ui(can_up, |ui| chevron_button(ui, true))
                                    .inner;
                                let up = if can_up {
                                    up.on_hover_text("Move up")
                                } else {
                                    up.on_disabled_hover_text("Already first")
                                };
                                if up.clicked() {
                                    action = DynCardAction::Up;
                                }
                            }
                            if let Some(live) = live {
                                let color = if on { band_color(i) } else { COL_TEXT };
                                ui.label(
                                    egui::RichText::new(live).size(FONT_SIZE_MID).color(color),
                                );
                            }
                        });
                    });
                    header.body_unindented(|ui| {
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
                    if self
                        .sidechain_eq_editor
                        .is_some_and(|target| target.band == i && target.instance == slot)
                    {
                        self.sidechain_eq_editor = None;
                    }
                }
                DynCardAction::None => {}
            }
            ui.add_space(4.0);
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
        let params = self.params.clone();
        let b = &params.bands[band_idx].dynamics[slot];
        if !b.on.value() {
            return;
        }
        let mut open_target: Option<SidechainEqTarget> = None;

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
        });

        // Primary controls stay as full-width sliders.
        ui.add_space(4.0);
        slider_row_with_level(
            ui,
            "Threshold",
            " dB",
            Precision::General,
            "",
            setter,
            &b.threshold,
            self.smoothed_instance_detector_db(band_idx, slot),
        );
        slider_row(ui, "Ratio", ":1", Precision::General, "", setter, &b.ratio);
        ui.add_space(2.0);
        slider_row(
            ui,
            "Attack",
            " ms",
            Precision::General,
            "Attack time (10-90 %) in ms",
            setter,
            &b.attack,
        );
        slider_row(
            ui,
            "Release",
            " ms",
            Precision::General,
            "Release time (10-90 %) in ms",
            setter,
            &b.release,
        );

        // Secondary controls: compact label + draggable fields, always visible.
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Advanced").strong());
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            compact_param_field(
                ui,
                setter,
                "Knee",
                &b.knee,
                " dB",
                Precision::General,
                "",
                56.0,
            );
            ui.add_space(6.0);
            compact_param_field(
                ui,
                setter,
                "Range",
                &b.range,
                " dB",
                Precision::General,
                "Maximum gain change in dB",
                56.0,
            );
        });
        ui.horizontal_wrapped(|ui| {
            label_cell(ui, "Ballistics");
            compact_button_spacing(ui);
            let shape = b.shape.value();
            if let Some(picked) = ballistics_shape_buttons(ui, shape) {
                set_enum(setter, &b.shape, picked);
            }
            if shape != ShapeParam::Exponential {
                ui.add_space(4.0);
                let tip = match shape {
                    ShapeParam::Opto => {
                        "Ballistics curve: negative values even out the two stages for a rounder onset; positive values quicken the onset with a longer tail"
                    }
                    ShapeParam::Vca => {
                        "Ballistics curve: negative values make the response springier with more overshoot; positive values damp it for a smoother response"
                    }
                    ShapeParam::Exponential => "",
                };
                compact_param_field(
                    ui,
                    setter,
                    "Skew",
                    &b.skew,
                    "",
                    Precision::General,
                    tip,
                    48.0,
                );
            }
        });

        // Sidechain settings.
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
                    "Build a custom sidechain. You can subtract a baseline level from the sidechain signal",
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

        match source {
            ScSourcePreset::Band | ScSourcePreset::Full | ScSourcePreset::Ext => {
                let (section, src) = match source {
                    ScSourcePreset::Band => (ScSection::Additive, SC_SRC_OWN),
                    ScSourcePreset::Full => (ScSection::Additive, SC_SRC_FULL),
                    _ => (ScSection::Additive, SC_SRC_EXT),
                };
                ui.add_space(3.0);
                Self::draw_contributor_settings(
                    ui,
                    setter,
                    b,
                    section,
                    src,
                    false,
                    None,
                    band_idx,
                    slot,
                    &mut open_target,
                );
            }
            ScSourcePreset::Rel | ScSourcePreset::RelExt => {
                let (rel_src, rel_label) = if source == ScSourcePreset::Rel {
                    (SC_SRC_FULL, "Fullband (baseline)")
                } else {
                    (SC_SRC_EXT, "External sidechain (baseline)")
                };
                ui.add_space(3.0);
                Self::draw_contributor_settings(
                    ui,
                    setter,
                    b,
                    ScSection::Additive,
                    SC_SRC_OWN,
                    false,
                    None,
                    band_idx,
                    slot,
                    &mut open_target,
                );
                ui.add_space(3.0);
                Self::draw_contributor_settings(
                    ui,
                    setter,
                    b,
                    ScSection::Relative,
                    rel_src,
                    false,
                    Some(rel_label),
                    band_idx,
                    slot,
                    &mut open_target,
                );
            }
            ScSourcePreset::Custom => {
                ui.add_space(4.0);
                Self::draw_sc_section(
                    ui,
                    setter,
                    b,
                    ScSection::Additive,
                    "Sidechain mix",
                    "The signal used as input to the detector. You can add sources to the section below to have them subtracted from this",
                    band_labels,
                    available_bands,
                    band_idx,
                    slot,
                    &mut open_target,
                );
                ui.add_space(4.0);
                Self::draw_sc_section(
                    ui,
                    setter,
                    b,
                    ScSection::Relative,
                    "Baseline mix (subtracted)",
                    "If any sources are active here, they will be subtracted from the sources above, giving you a relative signal level",
                    band_labels,
                    available_bands,
                    band_idx,
                    slot,
                    &mut open_target,
                );
            }
        }
        if b.has_active_relative() {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                compact_param_field(
                    ui,
                    setter,
                    "Baseline amount",
                    &b.amount,
                    " %",
                    Precision::Percent,
                    "How strongly the baseline sources influence the final level, e.g. if set to 50%, only half of the baseline's difference will be subtracted",
                    48.0,
                );
                ui.add_space(6.0);
                compact_param_field(
                    ui,
                    setter,
                    "Offset",
                    &b.offset,
                    " dB",
                    Precision::General,
                    "Centre of the relative difference in dB; where the detector level ends up if signal and baseline are the same level",
                    60.0,
                );
            });
        }
        // Remove hover preview if nobody is hovering right now
        if let Some(target) = self.sidechain_eq_editor
            && open_target.is_none()
            && target.hovering
        {
            self.sidechain_eq_editor = None;
        }
        if let Some(target) = open_target {
            self.sidechain_eq_editor = Some(target);
            self.sidechain_eq_selected = 0;
        }
    }

    /// Trimmed editor for one contributor's persisted minimum-phase sidechain EQ chain.
    fn draw_sidechain_eq_editor(&mut self, ui: &mut egui::Ui, target: SidechainEqTarget) {
        let params = self.params.clone();
        let dyn_params = &params.bands[target.band].dynamics[target.instance];
        let mut chain = dyn_params.sc_eq(target.section, target.source);
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Sidechain EQ")
                    .strong()
                    .size(16.0)
                    .color(band_color(target.band)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Close").clicked() {
                    self.sidechain_eq_editor = None;
                }
            });
        });
        let source_label = if target.source == SC_SRC_FULL {
            "Fullband (wideband)"
        } else {
            "External sidechain"
        };
        let section_label = match target.section {
            ScSection::Additive => "Additive",
            ScSection::Relative => "Relative to",
        };
        ui.small(format!(
            "B{} D{} · {source_label} · {section_label}",
            target.band + 1,
            target.instance + 1
        ));
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            if toggle_button(ui, chain.enabled, "Enabled")
                .on_hover_text("Enable or bypass this sidechain EQ")
                .clicked()
            {
                chain.enabled = !chain.enabled;
                changed = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let can_add = (chain.len as usize) < SC_EQ_MAX_BANDS;
                let add = ui.add_enabled(can_add, egui::Button::new("+ Add band"));
                let add = if can_add {
                    add.on_hover_text("Add a band to the sidechain EQ")
                } else {
                    add.on_disabled_hover_text(format!(
                        "Maximum of {SC_EQ_MAX_BANDS} sidechain EQ bands"
                    ))
                };
                if add.clicked() {
                    let idx = chain.len as usize;
                    chain.bands[idx] = SidechainEqBand::new(BandKind::Bell, 1000.0);
                    chain.len += 1;
                    self.sidechain_eq_selected = idx;
                    changed = true;
                }
            });
        });

        if chain.is_empty() {
            if changed {
                dyn_params.set_sc_eq(target.section, target.source, &chain);
            }
            return;
        }

        let band_count = chain.len as usize;
        if self.sidechain_eq_selected >= band_count {
            self.sidechain_eq_selected = band_count - 1;
        }

        // Chain list: select a band, remove individual bands with the shared red trash button.
        let mut remove_idx: Option<usize> = None;
        for (idx, &b) in chain.bands.iter().enumerate().take(band_count) {
            let core = b.to_band_params();
            let summary = format!(
                "{} {} · {} · {:+.2} dB",
                idx + 1,
                BandKindParam::from_core(b.kind).short_label(),
                fmt_freq(core.freq),
                core.gain_db
            );
            ui.horizontal(|ui| {
                if toggle_button(ui, self.sidechain_eq_selected == idx, &summary).clicked() {
                    self.sidechain_eq_selected = idx;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if trash_button(ui)
                        .on_hover_text("Remove sidechain EQ band")
                        .clicked()
                    {
                        remove_idx = Some(idx);
                    }
                });
            });
        }
        if let Some(idx) = remove_idx {
            for j in idx..band_count - 1 {
                chain.bands[j] = chain.bands[j + 1];
            }
            chain.bands[band_count - 1] = SidechainEqBand::default();
            chain.len = (band_count - 1) as u8;
            self.sidechain_eq_selected = self
                .sidechain_eq_selected
                .min(chain.len.saturating_sub(1) as usize);
            changed = true;
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);

        if chain.len > 0 {
            let sel = self.sidechain_eq_selected.min(chain.len as usize - 1);
            let mut band = chain.bands[sel];

            if let Some(kind) = band_kind_row(ui, BandKindParam::from_core(band.kind)) {
                band.kind = kind.to_core();
                band = band.clamped();
            }
            let kind = band.kind;

            value_slider_row(
                ui,
                "Frequency",
                " Hz",
                Precision::General,
                "",
                band.freq,
                F_MIN as f32,
                F_MAX as f32,
                true,
                1000.0,
                |v| band.freq = v,
            );

            if kind.uses_tilt() {
                value_slider_row(
                    ui,
                    "Tilt",
                    " dB",
                    Precision::General,
                    "",
                    band.gain_db,
                    -(TILT_MAX_GAIN_DB as f32),
                    TILT_MAX_GAIN_DB as f32,
                    false,
                    0.0,
                    |v| band.gain_db = v,
                );
            } else if kind.uses_gain() {
                value_slider_row(
                    ui,
                    "Gain",
                    " dB",
                    Precision::General,
                    "",
                    band.gain_db,
                    -(GAIN_MAX_DB as f32),
                    GAIN_MAX_DB as f32,
                    false,
                    0.0,
                    |v| band.gain_db = v,
                );
            }

            if q_control_visible(kind, band.order as i32) {
                value_slider_row(
                    ui,
                    "Q",
                    "",
                    Precision::Q,
                    "",
                    band.q,
                    Q_MIN as f32,
                    Q_MAX as f32,
                    true,
                    NEUTRAL_Q as f32,
                    |v| band.q = v,
                );
            }

            let options = kind.slope_options();
            let current = band.order as f64 * SLOPE_STEP_DB_OCT;
            if let Some(chosen) = slope_row(
                ui,
                (
                    "sc_eq_slope",
                    target.band,
                    target.instance,
                    target.section,
                    target.source,
                    sel,
                ),
                &options,
                current,
            ) {
                band.order = slope_to_order(chosen) as u8;
            }

            let band = band.clamped();
            if band != chain.bands[sel] {
                chain.bands[sel] = band;
                changed = true;
            }
        }

        if changed {
            dyn_params.set_sc_eq(target.section, target.source, &chain);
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

fn dynamics_summary(d: &DynamicsParamSet) -> String {
    let symbol = match d.mode.value() {
        DynamicsModeParam::DownwardCompression => "C",
        DynamicsModeParam::UpwardCompression => "C+",
        DynamicsModeParam::DownwardExpansion => "E",
        DynamicsModeParam::UpwardExpansion => "E+",
    };
    let preset = match derive_sc_preset(d) {
        ScSourcePreset::Band => "",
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
    if d.feedback.value() && d.has_own_band() {
        out.push_str(" FB");
    }
    out
}

/// Right-aligned live gain-change label for an instance card. `reduction_db` follows the core
/// sign convention (positive = cut), while the UI shows the resulting gain change.
fn live_gain_label(reduction_db: f64) -> Option<String> {
    (reduction_db.abs() >= 0.05).then(|| format!("{:+.1} dB", -reduction_db))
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
    fn live_gain_label_shows_signed_gain_change() {
        // A downward compressor's positive reduction is a negative gain change.
        assert_eq!(live_gain_label(6.0).as_deref(), Some("-6.0 dB"));
        // Upward/boost reduction is negative, so the displayed gain change is positive.
        assert_eq!(live_gain_label(-3.0).as_deref(), Some("+3.0 dB"));
        assert_eq!(live_gain_label(0.01), None);
    }
}
