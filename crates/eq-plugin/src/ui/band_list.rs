//! Active / configured band list in the side panel.

use egui::{Align2, Color32, FontId, Pos2, Sense, Vec2};
use eq_core::BandKind;
use nice_plug::context::gui::ParamSetter;

use super::EqUi;
use super::theme::{COL_TEXT, band_color};
use super::widgets::fmt_freq;
use crate::params::{ChannelModeParam, NUM_BANDS};

impl EqUi {
    pub(super) fn draw_band_list(&mut self, ui: &mut egui::Ui, setter: &ParamSetter) {
        let active_count = self.active_band_count();
        // Enabled bands plus configured bands that are switched off (shown greyed out).
        let listed: Vec<usize> = (0..NUM_BANDS)
            .filter(|&i| self.params.bands[i].is_enabled() || self.disabled_band_visible(i))
            .collect();
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Bands").strong());
            ui.label(
                egui::RichText::new(format!("{}/{}", active_count, NUM_BANDS)).color(COL_TEXT),
            );
        });
        if listed.is_empty() {
            ui.small("Empty. Double-click the graph to add a band.");
            return;
        }
        // The list flows inside its parent scroll area (or the fixed panel's own ScrollArea).
        // Switched-off and Solo-bypassed bands are greyed out (they stay selectable so they
        // become the focus).
        let solo_target = if self.solo_on {
            self.focused_enabled_band()
        } else {
            None
        };
        let row_h = ui.spacing().interact_size.y;
        let font = FontId::proportional(13.0);
        for i in listed {
            let b = &self.params.bands[i];
            let core = b.to_core();
            let value = match core.kind {
                BandKind::LowPass | BandKind::HighPass => {
                    format!("{:.0} dB/oct", core.slope_db_oct)
                }
                BandKind::Tilt => format!("{:+.1} dB", core.gain_db),
                _ => format!("{:+.1} dB", core.gain_db),
            };
            let selected = self.selected == Some(i);
            let enabled = b.is_enabled();
            let silenced = enabled && solo_target.is_some_and(|s| s != i);
            let color = if !enabled || silenced {
                COL_TEXT
            } else {
                band_color(i)
            };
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
            let text_color = if selected {
                Color32::from_rgb(18, 20, 24)
            } else {
                color
            };
            let y = rect.center().y;
            painter.text(
                Pos2::new(rect.left() + 4.0, y),
                Align2::LEFT_CENTER,
                format!("{}", i + 1),
                font.clone(),
                text_color,
            );
            let mode = b.channel();
            let kind_label = if mode == ChannelModeParam::Stereo {
                core.kind.label().to_owned()
            } else {
                format!("{} ({})", core.kind.label(), mode.short_label())
            };
            painter.text(
                Pos2::new(rect.left() + 26.0, y),
                Align2::LEFT_CENTER,
                kind_label,
                font.clone(),
                text_color,
            );
            painter.text(
                Pos2::new(rect.right() - 66.0, y),
                Align2::RIGHT_CENTER,
                fmt_freq(core.freq),
                font.clone(),
                text_color,
            );
            painter.text(
                Pos2::new(rect.right() - 6.0, y),
                Align2::RIGHT_CENTER,
                value,
                font.clone(),
                text_color,
            );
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
}
