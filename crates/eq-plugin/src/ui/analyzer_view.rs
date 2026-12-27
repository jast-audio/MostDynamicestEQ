//! FFT analyzer overlay drawn on top of the graph.

use egui::{Align2, Color32, FontId, Mesh, Pos2, Rect, Shape, Stroke};
use eq_core::params::{F_MAX, F_MIN};
use eq_core::{design_band, BandDesign};

use super::graph::freq_to_x;
use super::theme::COL_TEXT;
use super::EqUi;
use crate::analyzer::{spectrum_db, ANALYZER_FFT_SIZE};
use crate::params::SC_SRC_FULL;

/// Spatial pre-smoothing radius in graph pixels. At low frequencies FFT bins are much wider
/// than this so their values pass through untouched; the dense high-frequency bins are
/// averaged over ~2 px to suppress bin-to-bin flicker before cubic interpolation.
const ANALYSIS_SMOOTH_RADIUS_PX: f32 = 2.0;
/// Subdivision length for cubic interpolation along the pixel x axis.
const CUBIC_SAMPLE_STEP_PX: f32 = 1.5;
/// Selectable analyzer vertical ranges in dB below 0 dBFS (the floor is minus the value).
pub(super) const ANALYZER_RANGE_OPTIONS_DB: [f32; 6] = [40.0, 60.0, 80.0, 100.0, 120.0, 140.0];
/// Default analyzer range/floor: 0 dBFS down to −80 dBFS.
pub(super) const ANALYZER_DEFAULT_RANGE_DB: f32 = 80.0;
/// Tick step of the analyzer's right-hand dB axis.
const ANALYZER_TICK_STEP_DB: f32 = 20.0;

/// Clamp an analyzer range setting to the selectable options and return the configured floor in
/// dB below 0 dBFS.
fn clamped_range_db(range_db: f32) -> f32 {
    range_db.clamp(
        ANALYZER_RANGE_OPTIONS_DB[0],
        ANALYZER_RANGE_OPTIONS_DB[ANALYZER_RANGE_OPTIONS_DB.len() - 1],
    )
}

/// Analyzer axis ticks from 0 dBFS down to the configured floor, inclusive.
fn analyzer_ticks_db(range_db: f32) -> Vec<f32> {
    let floor_db = -clamped_range_db(range_db);
    let mut ticks = Vec::new();
    let mut db = 0.0f32;
    while db >= floor_db - 0.01 {
        ticks.push(db);
        db -= ANALYZER_TICK_STEP_DB;
    }
    ticks
}

/// Peak follower for the analyzer display: jumps up immediately, decays smoothly.
fn peak_follow(raw: f32, state: &mut f32) {
    if raw >= *state {
        *state = raw;
    } else {
        *state += (raw - *state) * 0.25;
    }
}

/// Box-average `values` over nearby points in pixel x (inclusive radius) into `out`.
/// `xs` must be sorted ascending and have the same length as `values`/`out`. The window slides
/// monotonically, so this is O(n).
fn presmooth_px(xs: &[f32], values: &[f32], radius: f32, out: &mut [f32]) {
    let n = xs.len().min(values.len()).min(out.len());
    if n == 0 {
        return;
    }
    let mut left = 0usize;
    let mut right = 0usize;
    let mut sum = 0.0f32;
    for i in 0..n {
        let lo = xs[i] - radius;
        let hi = xs[i] + radius;
        while right < n && xs[right] <= hi {
            sum += values[right];
            right += 1;
        }
        while left < right && xs[left] < lo {
            sum -= values[left];
            left += 1;
        }
        out[i] = if right > left {
            sum / (right - left) as f32
        } else {
            values[i]
        };
    }
}

/// Append a cubic Hermite/Catmull-Rom polyline through `(xs, yvals)` to `out`, subdividing
/// segments longer than [`CUBIC_SAMPLE_STEP_PX`] and clamping screen y to `[y_min, y_max]`.
fn append_cubic_curve(xs: &[f32], yvals: &[f32], y_min: f32, y_max: f32, out: &mut Vec<Pos2>) {
    let n = xs.len().min(yvals.len());
    if n == 0 {
        return;
    }
    let y = |i: usize| yvals[i].clamp(y_min, y_max);
    if n == 1 {
        out.push(Pos2::new(xs[0], y(0)));
        return;
    }
    let slope = |i: usize| -> f32 {
        if i == 0 {
            (y(1) - y(0)) / (xs[1] - xs[0])
        } else if i + 1 == n {
            (y(n - 1) - y(n - 2)) / (xs[n - 1] - xs[n - 2])
        } else {
            (y(i + 1) - y(i - 1)) / (xs[i + 1] - xs[i - 1])
        }
    };
    out.push(Pos2::new(xs[0], y(0)));
    for i in 0..n - 1 {
        let dx = xs[i + 1] - xs[i];
        if dx <= 0.0 {
            continue;
        }
        let y0 = y(i);
        let y1 = y(i + 1);
        let steps = (dx / CUBIC_SAMPLE_STEP_PX).ceil().max(1.0) as usize;
        if steps == 1 {
            out.push(Pos2::new(xs[i + 1], y1));
            continue;
        }
        let m0 = slope(i);
        let m1 = slope(i + 1);
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            let yy = h00 * y0 + h10 * dx * m0 + h01 * y1 + h11 * dx * m1;
            out.push(Pos2::new(xs[i] + t * dx, yy.clamp(y_min, y_max)));
        }
    }
}

/// Fill the area between a screen-space polyline and a horizontal floor line using a triangle
/// strip (the spectrum curve is generally concave, so convex-polygon shapes are unsuitable).
fn fill_to_floor(painter: &egui::Painter, pts: &[Pos2], floor_y: f32, color: Color32) {
    if pts.len() < 2 {
        return;
    }
    let mut mesh = Mesh::default();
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

impl EqUi {
    /// Overlay the input and output FFT spectra on the graph. Vertical scale is dBFS from the
    /// configured floor (`-analyzer_range_db`) to 0 dBFS, independent of the EQ's ±dB axis.
    /// When shown, a dBFS axis is drawn inside the right edge of the graph.
    pub(super) fn draw_analyzer(&mut self, painter: &egui::Painter, rect: Rect, fs: f64) {
        let floor_db = -clamped_range_db(self.analyzer_range_db);
        let n = ANALYZER_FFT_SIZE;
        let bins = n / 2 + 1;
        if let Some(target) = self.sidechain_eq_editor {
            // Sidechain EQ view: pre-chain source spectrum and the chain-filtered post spectrum
            // (magnitude response added in dB), both from the same mono-mixdown capture.
            let params = self.params.clone();
            let ring = if target.source == SC_SRC_FULL {
                &self.analyzer.input
            } else {
                &self.analyzer.ext_input
            };
            ring.latest_into(&mut self.an_raw_in);
            spectrum_db(&self.an_raw_in, &mut self.an_fft, &mut self.an_db_in);
            let chain = params.bands[target.band].dynamics[target.instance]
                .sc_eq(target.section, target.source);
            if chain.enabled && !chain.is_empty() {
                let designs: Vec<BandDesign> = chain
                    .bands()
                    .iter()
                    .map(|b| design_band(&b.to_band_params(), fs))
                    .collect();
                for k in 0..bins {
                    let freq = k as f64 * fs / n as f64;
                    let gain_db: f64 = designs.iter().map(|d| d.response_db(freq, fs)).sum();
                    self.an_db_out[k] = self.an_db_in[k] + gain_db as f32;
                }
            } else {
                self.an_db_out.copy_from_slice(&self.an_db_in);
            }
        } else {
            self.analyzer.input.latest_into(&mut self.an_raw_in);
            self.analyzer.output.latest_into(&mut self.an_raw_out);
            spectrum_db(&self.an_raw_in, &mut self.an_fft, &mut self.an_db_in);
            spectrum_db(&self.an_raw_out, &mut self.an_fft, &mut self.an_db_out);
        }
        for k in 0..bins {
            let raw_in = self.an_db_in[k].clamp(floor_db, 6.0);
            let raw_out = self.an_db_out[k].clamp(floor_db, 6.0);
            peak_follow(raw_in, &mut self.an_smooth_in[k]);
            peak_follow(raw_out, &mut self.an_smooth_out[k]);
        }
        let k_start = ((F_MIN * n as f64 / fs).ceil() as usize).clamp(1, bins - 1);
        let k_end =
            (((F_MAX * n as f64 / fs).floor() as usize).clamp(k_start, bins - 1)).min(bins - 1);
        let to_y = |db: f32| -> f32 {
            let t = ((db - floor_db) / (0.0 - floor_db)).clamp(0.0, 1.0);
            rect.bottom() - t * rect.height()
        };
        for (k, x) in self
            .an_x
            .iter_mut()
            .enumerate()
            .take(k_end + 1)
            .skip(k_start)
        {
            *x = freq_to_x(k as f64 * fs / n as f64, rect);
        }
        let xs = &self.an_x[k_start..=k_end];
        presmooth_px(
            xs,
            &self.an_smooth_in[k_start..=k_end],
            ANALYSIS_SMOOTH_RADIUS_PX,
            &mut self.an_px_in[k_start..=k_end],
        );
        presmooth_px(
            xs,
            &self.an_smooth_out[k_start..=k_end],
            ANALYSIS_SMOOTH_RADIUS_PX,
            &mut self.an_px_out[k_start..=k_end],
        );
        let y_min = rect.top();
        let y_max = rect.bottom();
        let mut in_pts = Vec::with_capacity((k_end - k_start + 1).max(1));
        let mut out_pts = Vec::with_capacity((k_end - k_start + 1).max(1));
        // Convert to screen-y before Hermite interpolation so the spline is defined in pixel
        // space (y decreases as dB increases).
        let in_y: Vec<f32> = self.an_px_in[k_start..=k_end]
            .iter()
            .map(|&v| to_y(v))
            .collect();
        let out_y: Vec<f32> = self.an_px_out[k_start..=k_end]
            .iter()
            .map(|&v| to_y(v))
            .collect();
        append_cubic_curve(xs, &in_y, y_min, y_max, &mut in_pts);
        append_cubic_curve(xs, &out_y, y_min, y_max, &mut out_pts);
        if out_pts.len() >= 2 {
            // 25% opacity floor fill under the output curve, drawn before the curves themselves.
            fill_to_floor(
                painter,
                &out_pts,
                rect.bottom(),
                Color32::from_rgba_unmultiplied(110, 210, 255, 64),
            );
        }
        if in_pts.len() >= 2 {
            painter.add(Shape::line(
                in_pts,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(130, 145, 170, 120)),
            ));
            painter.add(Shape::line(
                out_pts,
                Stroke::new(1.4, Color32::from_rgba_unmultiplied(110, 210, 255, 128)),
            ));
        }
        // Right-hand analyzer axis: 0 dBFS at the top down to the configured floor in 20 dB steps.
        let axis_font = FontId::proportional(10.0);
        for db in analyzer_ticks_db(self.analyzer_range_db) {
            let top_tick = db.abs() < 0.01;
            let (pos, align) = if top_tick {
                // Keep the top label inside the graph rather than above the top edge.
                (
                    Pos2::new(rect.right() - 4.0, rect.top() + 2.0),
                    Align2::RIGHT_TOP,
                )
            } else {
                (
                    Pos2::new(rect.right() - 4.0, to_y(db) - 1.0),
                    Align2::RIGHT_BOTTOM,
                )
            };
            let label = if top_tick {
                "0 dBFS".to_owned()
            } else {
                format!("{db:.0}")
            };
            painter.text(pos, align, label, axis_font.clone(), COL_TEXT);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presmooth_px_only_affects_dense_pixel_regions() {
        // Sparse bins (10 px apart) are unchanged by a 2 px radius...
        let xs = [0.0, 10.0, 20.0];
        let vals = [1.0, 4.0, 9.0];
        let mut out = [0.0; 3];
        presmooth_px(&xs, &vals, 2.0, &mut out);
        assert_eq!(out, vals);
        // ...while a dense cluster within ±2 px is averaged.
        let xs = [100.0, 100.5, 101.0, 101.5, 102.0, 200.0];
        let vals = [0.0, 10.0, 30.0, 10.0, 0.0, 7.0];
        let mut out = [0.0; 6];
        presmooth_px(&xs, &vals, 2.0, &mut out);
        assert!((out[2] - 10.0).abs() < 1e-5, "dense window avg {}", out[2]);
        assert_eq!(out[5], 7.0);
    }

    #[test]
    fn analyzer_axis_ticks_cover_the_configured_floor_in_20_db_steps() {
        assert_eq!(
            analyzer_ticks_db(ANALYZER_DEFAULT_RANGE_DB),
            vec![0.0, -20.0, -40.0, -60.0, -80.0]
        );
        assert_eq!(analyzer_ticks_db(40.0), vec![0.0, -20.0, -40.0]);
        let full = analyzer_ticks_db(140.0);
        assert_eq!(full.len(), 8);
        assert_eq!(full.last().copied(), Some(-140.0));
        // Values outside the option list clamp to the nearest supported floor.
        assert_eq!(analyzer_ticks_db(10.0), analyzer_ticks_db(40.0));
        assert_eq!(analyzer_ticks_db(999.0), analyzer_ticks_db(140.0));
    }

    #[test]
    fn cubic_curve_hits_endpoints_and_is_linear_for_linear_data() {
        let xs = [0.0, 10.0, 20.0];
        let y = [5.0, 15.0, 25.0];
        let mut pts = Vec::new();
        append_cubic_curve(&xs, &y, 0.0, 100.0, &mut pts);
        assert!(pts.len() > 3);
        assert_eq!(pts.first().copied(), Some(Pos2::new(0.0, 5.0)));
        assert_eq!(pts.last().copied(), Some(Pos2::new(20.0, 25.0)));
        for p in &pts {
            assert!(
                (p.y - (p.x + 5.0)).abs() < 1e-4,
                "unexpected off-line spline point {p:?}"
            );
        }
    }
}
