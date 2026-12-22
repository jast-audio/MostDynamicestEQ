//! FFT analyzer overlay drawn on top of the graph.

use egui::{Align2, Color32, FontId, Pos2, Rect, Shape, Stroke};
use eq_core::params::{F_MAX, F_MIN};

use super::graph::freq_to_x;
use super::theme::COL_TEXT;
use super::EqUi;
use crate::analyzer::{spectrum_db, ANALYZER_FFT_SIZE};

impl EqUi {    /// Overlay the input and output FFT spectra on the graph. Vertical scale is dBFS from
    /// −96 dB (bottom) to 0 dB (top), independent of the EQ's ±dB axis.
    pub(super) fn draw_analyzer(&mut self, painter: &egui::Painter, rect: Rect, fs: f64) {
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
}
