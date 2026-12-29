//! FFT analyzer overlay drawn on top of the graph.

use egui::{Align2, Color32, FontId, Pos2, Rect, Shape, Stroke};
use eq_core::dynamics::{Weighting, WeightingFilter};
use eq_core::params::{F_MAX, F_MIN};
use eq_core::{design_band, BandDesign};

use super::graph::freq_to_x;
use super::theme::{with_alpha, COL_ANALYZER_EXT, COL_ANALYZER_INPUT, COL_ANALYZER_OUTPUT};
use super::widgets::fill_between;
use super::EqUi;
use crate::analyzer::{spectrum_db, StereoCaptureRing, ANALYZER_FFT_SIZE, SPECTRUM_DB_FLOOR};
use crate::params::{AnalyzerTiltParam, SC_SRC_FULL};

/// Spatial pre-smoothing radius in graph pixels for the `Max` resolution mode. At low
/// frequencies FFT bins are much wider than this so their values pass through untouched; the
/// dense high-frequency bins are averaged over ~2 px to suppress bin-to-bin flicker before cubic
/// interpolation.
const ANALYSIS_SMOOTH_RADIUS_PX: f32 = 2.0;
/// Subdivision length for cubic interpolation along the pixel x axis.
const CUBIC_SAMPLE_STEP_PX: f32 = 1.5;
/// Selectable analyzer vertical ranges in dB below 0 dBFS (the floor is minus the value).
pub(super) const ANALYZER_RANGE_OPTIONS_DB: [f32; 6] = [40.0, 60.0, 80.0, 100.0, 120.0, 140.0];
/// Default analyzer range/floor: 0 dBFS down to −80 dBFS.
#[cfg(test)]
pub(super) const ANALYZER_DEFAULT_RANGE_DB: f32 = 80.0;
/// Tick step of the analyzer's right-hand dB axis.
const ANALYZER_TICK_STEP_DB: f32 = 20.0;
/// Fill/line opacities shared by the main output and external analyzer curves.
const ANALYZER_FILL_ALPHA: u8 = 64;
const ANALYZER_LINE_ALPHA: u8 = 128;
const ANALYZER_INPUT_ALPHA: u8 = 120;

/// Standard frequencies (Hz) and the normalized 80-phon equal-loudness contour (dB relative to
/// 1 kHz) from ISO 226:2003.
const ISO226_FREQS: [f64; 29] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
    500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0,
    8000.0, 10000.0, 12500.0,
];
const ISO226_80_PHON_DB: [f32; 29] = [
    39.121404, 34.378548, 29.798756, 25.492694, 21.877624, 18.515877, 15.32285, 12.623352,
    10.224856, 7.939669, 6.027813, 4.404054, 2.972111, 1.73661, 0.903396, 0.193041, -0.331755, 0.0,
    2.469291, 3.751099, 0.591274, -2.108726, -2.908726, -1.669046, 1.630954, 6.810436, 11.423443,
    11.799488, 5.504054,
];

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

/// Smooth `db` (FFT bins `k_start..=k_end`) over fractional-octave bands centered at `freqs`,
/// writing the smoothed dB values into `out`.
///
/// Bands wider than one FFT bin integrate the piecewise-constant bin powers weighted by each
/// bin's fractional overlap with the band, so narrow bands do not jump as integer bin boundaries
/// enter and leave. Bands narrower than a bin fall back to linear interpolation between adjacent
/// bin powers at the centre frequency (no pretence of extra resolution, and no staircase).
/// Flooring uses [`SPECTRUM_DB_FLOOR`] rather than the visible graph floor so later tilt/weighting
/// cannot lift silence into view.
#[allow(clippy::too_many_arguments)]
fn smooth_fractional_octave(
    db: &[f32],
    k_start: usize,
    k_end: usize,
    fs: f64,
    freqs: &[f64],
    octaves: f32,
    prefix: &mut [f32],
    out: &mut [f32],
) {
    let n_fft = ANALYZER_FFT_SIZE as f64;
    let bin_width = fs / n_fft;
    let power_at = |k: usize| 10f32.powf(db[k].max(SPECTRUM_DB_FLOOR) * 0.1);
    let db_from_power = |p: f32| (10.0 * p.max(1e-30).log10()).max(SPECTRUM_DB_FLOOR);
    let interpolated = |f: f64| -> f32 {
        let pos = (f * n_fft / fs).clamp(k_start as f64, k_end as f64);
        let k0 = pos.floor() as usize;
        let frac = (pos - k0 as f64) as f32;
        let k1 = (k0 + 1).min(k_end);
        let p0 = power_at(k0);
        let p1 = power_at(k1);
        db_from_power(p0 + (p1 - p0) * frac)
    };

    prefix[k_start] = 0.0;
    for k in k_start..=k_end {
        prefix[k + 1] = prefix[k] + power_at(k);
    }
    let half_oct = 0.5 * octaves as f64;
    let ratio = 2f64.powf(half_oct);
    for (i, &f) in freqs.iter().enumerate() {
        let low = f / ratio;
        let high = f * ratio;
        if high - low <= bin_width {
            out[i] = interpolated(f);
            continue;
        }
        let lo_bin = low / bin_width;
        let hi_bin = high / bin_width;
        let k_first =
            ((lo_bin + 0.5).floor() as isize).clamp(k_start as isize, k_end as isize) as usize;
        let k_last =
            (((hi_bin + 0.5).ceil() as isize) - 1).clamp(k_first as isize, k_end as isize) as usize;
        let cell_lo = |k: usize| (k as f64 - 0.5) * bin_width;
        let cell_hi = |k: usize| (k as f64 + 0.5) * bin_width;
        let overlap = |k: usize| -> f64 { (high.min(cell_hi(k)) - low.max(cell_lo(k))).max(0.0) };
        let k_full_first = ((lo_bin + 0.5).ceil() as isize).max(k_start as isize);
        let k_full_last = ((hi_bin - 0.5).floor() as isize).min(k_end as isize);

        let mut sum = 0.0f32;
        let mut weight_sum = 0.0f64;
        if k_full_first <= k_full_last {
            let a = k_full_first as usize;
            let b = k_full_last as usize;
            sum += bin_width as f32 * (prefix[b + 1] - prefix[a]);
            weight_sum += bin_width * (b - a + 1) as f64;
            for k in k_first..a {
                let w = overlap(k);
                sum += w as f32 * power_at(k);
                weight_sum += w;
            }
            for k in (b + 1)..=k_last {
                let w = overlap(k);
                sum += w as f32 * power_at(k);
                weight_sum += w;
            }
        } else {
            for k in k_first..=k_last {
                let w = overlap(k);
                sum += w as f32 * power_at(k);
                weight_sum += w;
            }
        }
        out[i] = if weight_sum > 0.0 {
            db_from_power(sum / weight_sum as f32)
        } else {
            interpolated(f)
        };
    }
}

/// Normalized ISO 226 80-phon contour in dB at `freq`, interpolated over log frequency.
fn iso226_80_phon_db(freq: f64) -> f32 {
    if freq <= ISO226_FREQS[0] {
        return ISO226_80_PHON_DB[0];
    }
    if freq >= ISO226_FREQS[ISO226_FREQS.len() - 1] {
        return ISO226_80_PHON_DB[ISO226_80_PHON_DB.len() - 1];
    }
    let hi = ISO226_FREQS.partition_point(|&f| f < freq).clamp(1, 28);
    let lo = hi - 1;
    let t = ((freq / ISO226_FREQS[lo]).ln() / (ISO226_FREQS[hi] / ISO226_FREQS[lo]).ln()) as f32;
    ISO226_80_PHON_DB[lo] + t * (ISO226_80_PHON_DB[hi] - ISO226_80_PHON_DB[lo])
}

fn analyzer_weighting_db(
    tilt: AnalyzerTiltParam,
    freq: f64,
    fs: f64,
    k_filter: Option<&WeightingFilter>,
) -> f32 {
    if let Some(tilt_db_oct) = tilt.tilt_db_oct() {
        return (tilt_db_oct * (freq / 1000.0).log2()) as f32;
    }
    match tilt {
        AnalyzerTiltParam::KWeighting => k_filter
            .map(|f| f.response_db(freq, fs) as f32)
            .unwrap_or(0.0),
        AnalyzerTiltParam::Iso226_80Phon => -iso226_80_phon_db(freq),
        _ => 0.0,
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

fn stereo_spectrum_max_db(
    ring: &StereoCaptureRing,
    raw_l: &mut [f32],
    raw_r: &mut [f32],
    fft: &mut [eq_core::C],
    tmp_l: &mut [f32],
    tmp_r: &mut [f32],
    out: &mut [f32],
) {
    ring.latest_into(raw_l, raw_r);
    spectrum_db(raw_l, fft, tmp_l);
    spectrum_db(raw_r, fft, tmp_r);
    for k in 0..out.len() {
        out[k] = tmp_l[k].max(tmp_r[k]);
    }
}

fn smooth_db_curve(vals: &[f32], state: &mut [f32], attack: f32, release: f32) {
    for (target, s) in vals.iter().zip(state.iter_mut()) {
        let a = if *target > *s { attack } else { release };
        *s += (*target - *s) * a;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_spectrum(
    painter: &egui::Painter,
    xs: &[f32],
    yvals: &[f32],
    y_min: f32,
    y_max: f32,
    fill: Option<Color32>,
    line: Color32,
    line_width: f32,
) {
    let mut pts = Vec::new();
    append_cubic_curve(xs, yvals, y_min, y_max, &mut pts);
    if let Some(fill) = fill {
        if pts.len() >= 2 {
            fill_between(painter, &pts, y_max, fill);
        }
    }
    if pts.len() >= 2 {
        painter.add(Shape::line(pts, Stroke::new(line_width, line)));
    }
}

impl EqUi {
    /// Capture the pre/post dB spectra into `an_db_in`/`an_db_out`: the input/output rings
    /// normally, or the sidechain source with the chain response added while editing a sidechain
    /// EQ.
    fn capture_spectra(&mut self, fs: f64) {
        if let Some(target) = self.sidechain_eq_editor {
            let ring = if target.source == SC_SRC_FULL {
                &self.analyzer.input
            } else {
                &self.analyzer.ext_input
            };
            stereo_spectrum_max_db(
                ring,
                &mut self.an_raw_l,
                &mut self.an_raw_r,
                &mut self.an_fft,
                &mut self.an_tmp_l,
                &mut self.an_tmp_r,
                &mut self.an_db_in,
            );
            let params = self.params.clone();
            let chain = params.bands[target.band].dynamics[target.instance]
                .sc_eq(target.section, target.source);
            if chain.enabled && !chain.is_empty() {
                let n = ANALYZER_FFT_SIZE;
                let bins = n / 2 + 1;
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
            if self.analyzer_on {
                let analyzer = &self.analyzer;
                stereo_spectrum_max_db(
                    &analyzer.input,
                    &mut self.an_raw_l,
                    &mut self.an_raw_r,
                    &mut self.an_fft,
                    &mut self.an_tmp_l,
                    &mut self.an_tmp_r,
                    &mut self.an_db_in,
                );
                stereo_spectrum_max_db(
                    &analyzer.output,
                    &mut self.an_raw_l,
                    &mut self.an_raw_r,
                    &mut self.an_fft,
                    &mut self.an_tmp_l,
                    &mut self.an_tmp_r,
                    &mut self.an_db_out,
                );
            }
            if self.analyzer_ext_on {
                let analyzer = &self.analyzer;
                stereo_spectrum_max_db(
                    &analyzer.ext_input,
                    &mut self.an_raw_l,
                    &mut self.an_raw_r,
                    &mut self.an_fft,
                    &mut self.an_tmp_l,
                    &mut self.an_tmp_r,
                    &mut self.an_db_ext,
                );
            }
        }
    }

    /// Overlay the enabled FFT spectra on the graph. Vertical scale is dBFS from the configured
    /// floor (`-analyzer_range_db`) to 0 dBFS, independent of the EQ's ±dB axis.
    pub(super) fn draw_analyzer(&mut self, painter: &egui::Painter, rect: Rect, fs: f64) {
        let range_db = self.analyzer_range_db;
        let floor_db = -clamped_range_db(range_db);
        let bins = ANALYZER_FFT_SIZE / 2 + 1;
        self.capture_spectra(fs);

        let resolution = self.params.analyzer_resolution();
        let tilt = self.params.analyzer_tilt();
        let attack_ms = self.params.analyzer_attack_ms();
        let release_ms = self.params.analyzer_release_ms();
        let now = std::time::Instant::now();
        let dt_ms = match self.an_last_time {
            Some(t) => (now - t).as_secs_f32() * 1000.0,
            None => 1000.0 / 60.0,
        };
        self.an_last_time = Some(now);
        let dt_ms = dt_ms.clamp(0.1, 200.0);
        let attack_a = 1.0 - (-dt_ms / attack_ms).exp();
        let release_a = 1.0 - (-dt_ms / release_ms).exp();

        let sidechain_source = self.sidechain_eq_editor.map(|t| t.source);
        let in_sidechain = sidechain_source.is_some();
        let show_io = !in_sidechain && self.analyzer_on;
        let show_ext = !in_sidechain && self.analyzer_ext_on;
        let show_in = in_sidechain || show_io;
        let show_out = in_sidechain || show_io;

        let k_start = ((F_MIN * ANALYZER_FFT_SIZE as f64 / fs).ceil() as usize).clamp(1, bins - 1);
        let k_end =
            ((F_MAX * ANALYZER_FFT_SIZE as f64 / fs).floor() as usize).clamp(k_start, bins - 1);
        let max_points = k_end - k_start + 1;

        let npoints = if let Some(octaves) = resolution.smoothing_octaves() {
            let step = 2f64.powf(octaves as f64);
            let mut n = 0usize;
            let mut f = F_MIN;
            while f < F_MAX && n < max_points {
                self.an_freqs[n] = f;
                self.an_x[n] = freq_to_x(f, rect);
                n += 1;
                f *= step;
            }
            if n == 0 || (self.an_freqs[n - 1] - F_MAX).abs() > 0.5 {
                if n < max_points {
                    self.an_freqs[n] = F_MAX;
                    self.an_x[n] = freq_to_x(F_MAX, rect);
                    n += 1;
                } else {
                    self.an_freqs[n - 1] = F_MAX;
                    self.an_x[n - 1] = freq_to_x(F_MAX, rect);
                }
            }
            let freqs = &self.an_freqs[..n];
            if show_in {
                smooth_fractional_octave(
                    &self.an_db_in,
                    1,
                    bins - 1,
                    fs,
                    freqs,
                    octaves,
                    &mut self.an_prefix,
                    &mut self.an_vals_in[..n],
                );
            }
            if show_out {
                smooth_fractional_octave(
                    &self.an_db_out,
                    1,
                    bins - 1,
                    fs,
                    freqs,
                    octaves,
                    &mut self.an_prefix,
                    &mut self.an_vals_out[..n],
                );
            }
            if show_ext {
                smooth_fractional_octave(
                    &self.an_db_ext,
                    1,
                    bins - 1,
                    fs,
                    freqs,
                    octaves,
                    &mut self.an_prefix,
                    &mut self.an_vals_ext[..n],
                );
            }
            n
        } else {
            let n = max_points;
            for p in 0..n {
                let k = k_start + p;
                let f = k as f64 * fs / ANALYZER_FFT_SIZE as f64;
                self.an_freqs[p] = f;
                self.an_x[p] = freq_to_x(f, rect);
            }
            let xs = &self.an_x[..n];
            if show_in {
                presmooth_px(
                    xs,
                    &self.an_db_in[k_start..=k_end],
                    ANALYSIS_SMOOTH_RADIUS_PX,
                    &mut self.an_vals_in[..n],
                );
            }
            if show_out {
                presmooth_px(
                    xs,
                    &self.an_db_out[k_start..=k_end],
                    ANALYSIS_SMOOTH_RADIUS_PX,
                    &mut self.an_vals_out[..n],
                );
            }
            if show_ext {
                presmooth_px(
                    xs,
                    &self.an_db_ext[k_start..=k_end],
                    ANALYSIS_SMOOTH_RADIUS_PX,
                    &mut self.an_vals_ext[..n],
                );
            }
            n
        };

        let k_filter =
            (tilt == AnalyzerTiltParam::KWeighting).then(|| WeightingFilter::new(Weighting::K, fs));
        for p in 0..npoints {
            self.an_weight_db[p] =
                analyzer_weighting_db(tilt, self.an_freqs[p], fs, k_filter.as_ref());
        }

        let mut key = 0xcbf2_9ce4_8422_2325u64;
        let mix = |key: &mut u64, v: u64| {
            *key = (*key ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut key, resolution as u32 as u64);
        mix(&mut key, tilt as u32 as u64);
        mix(&mut key, fs.to_bits());
        mix(&mut key, npoints as u64);
        mix(&mut key, show_in as u64);
        mix(&mut key, show_out as u64);
        mix(&mut key, show_ext as u64);
        mix(&mut key, sidechain_source.unwrap_or(usize::MAX) as u64);
        let reset_smoothing = self.an_smooth_key != Some(key);
        if reset_smoothing {
            self.an_smooth_key = Some(key);
        }

        // Apply tilt/weighting, then time-based attack/release smoothing, per active curve.
        macro_rules! prepare_curve {
            ($vals:ident, $smooth:ident, $active:expr) => {
                if $active {
                    for p in 0..npoints {
                        self.$vals[p] =
                            (self.$vals[p] + self.an_weight_db[p]).clamp(floor_db, 12.0);
                    }
                    if reset_smoothing {
                        self.$smooth[..npoints].copy_from_slice(&self.$vals[..npoints]);
                    } else {
                        smooth_db_curve(
                            &self.$vals[..npoints],
                            &mut self.$smooth[..npoints],
                            attack_a,
                            release_a,
                        );
                    }
                }
            };
        }
        prepare_curve!(an_vals_in, an_smooth_in, show_in);
        prepare_curve!(an_vals_out, an_smooth_out, show_out);
        prepare_curve!(an_vals_ext, an_smooth_ext, show_ext);

        let to_y = |db: f32| -> f32 {
            let t = ((db - floor_db) / (0.0 - floor_db)).clamp(0.0, 1.0);
            rect.bottom() - t * rect.height()
        };
        let xs = &self.an_x[..npoints];
        let y_min = rect.top();
        let y_max = rect.bottom();
        let y_values =
            |vals: &[f32]| -> Vec<f32> { vals[..npoints].iter().map(|&v| to_y(v)).collect() };

        let out_fill = with_alpha(COL_ANALYZER_OUTPUT, ANALYZER_FILL_ALPHA);
        let out_line = with_alpha(COL_ANALYZER_OUTPUT, ANALYZER_LINE_ALPHA);
        let in_line = with_alpha(COL_ANALYZER_INPUT, ANALYZER_INPUT_ALPHA);
        let ext_fill = with_alpha(COL_ANALYZER_EXT, ANALYZER_FILL_ALPHA);
        let ext_line = with_alpha(COL_ANALYZER_EXT, ANALYZER_LINE_ALPHA);

        let external_source = matches!(sidechain_source, Some(source) if source != SC_SRC_FULL);
        if in_sidechain {
            if external_source {
                let out_y = y_values(&self.an_smooth_out);
                draw_spectrum(
                    painter,
                    xs,
                    &out_y,
                    y_min,
                    y_max,
                    Some(ext_fill),
                    ext_line,
                    1.4,
                );
                let in_y = y_values(&self.an_smooth_in);
                draw_spectrum(
                    painter,
                    xs,
                    &in_y,
                    y_min,
                    y_max,
                    None,
                    with_alpha(COL_ANALYZER_EXT, ANALYZER_INPUT_ALPHA),
                    1.0,
                );
            } else {
                let out_y = y_values(&self.an_smooth_out);
                draw_spectrum(
                    painter,
                    xs,
                    &out_y,
                    y_min,
                    y_max,
                    Some(out_fill),
                    out_line,
                    1.4,
                );
                let in_y = y_values(&self.an_smooth_in);
                draw_spectrum(painter, xs, &in_y, y_min, y_max, None, in_line, 1.0);
            }
        } else {
            // External first so it stays in the background of the main spectra.
            if show_ext {
                let ext_y = y_values(&self.an_smooth_ext);
                draw_spectrum(
                    painter,
                    xs,
                    &ext_y,
                    y_min,
                    y_max,
                    Some(ext_fill),
                    ext_line,
                    1.4,
                );
            }
            if show_io {
                let out_y = y_values(&self.an_smooth_out);
                draw_spectrum(
                    painter,
                    xs,
                    &out_y,
                    y_min,
                    y_max,
                    Some(out_fill),
                    out_line,
                    1.4,
                );
                let in_y = y_values(&self.an_smooth_in);
                draw_spectrum(painter, xs, &in_y, y_min, y_max, None, in_line, 1.0);
            }
        }

        // Right-hand analyzer axis: 0 dBFS at the top down to the configured floor in 20 dB steps.
        let axis_font = FontId::proportional(10.0);
        let axis_color = with_alpha(COL_ANALYZER_OUTPUT, ANALYZER_LINE_ALPHA);
        for db in analyzer_ticks_db(range_db) {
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
            painter.text(pos, align, label, axis_font.clone(), axis_color);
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

    #[test]
    fn iso226_80_phon_is_normalized_at_1khz() {
        assert!(iso226_80_phon_db(1000.0).abs() < 1e-4);
        assert!(iso226_80_phon_db(20.0) > 30.0);
        assert!(iso226_80_phon_db(3000.0) < 0.0);
        let fs = 48_000.0;
        assert!(
            analyzer_weighting_db(AnalyzerTiltParam::Iso226_80Phon, 1000.0, fs, None).abs() < 1e-4
        );
        assert!(analyzer_weighting_db(AnalyzerTiltParam::Iso226_80Phon, 20.0, fs, None) < -30.0);
    }

    #[test]
    fn fractional_octave_smoothing_averages_bins_and_interpolates_narrow_bands() {
        // 48 kHz, 4096 FFT: bin width 11.72 Hz.
        let fs = 48_000.0;
        let bins = ANALYZER_FFT_SIZE / 2 + 1;
        let mut db = vec![0.0f32; bins];
        let mut prefix = vec![0.0f32; bins + 1];
        let mut out = vec![0.0f32; 1];
        // Flat 0 dB spectrum stays flat after smoothing.
        smooth_fractional_octave(
            &db,
            1,
            bins - 1,
            fs,
            &[1000.0],
            1.0 / 3.0,
            &mut prefix,
            &mut out,
        );
        assert!(out[0].abs() < 1e-3, "flat spectrum changed to {}", out[0]);
        // One quieter bin lowers the band average slightly but stays close to 0 dB.
        let k_center = ((1000.0 * ANALYZER_FFT_SIZE as f64 / fs).round() as usize).min(bins - 1);
        db[k_center] = -10.0;
        smooth_fractional_octave(
            &db,
            1,
            bins - 1,
            fs,
            &[1000.0],
            1.0 / 3.0,
            &mut prefix,
            &mut out,
        );
        assert!(
            out[0] < -0.01 && out[0] > -1.0,
            "single quiet bin should only slightly lower the band average: {}",
            out[0]
        );
        // At 20 Hz, 1/24 octave is far narrower than a bin: continuous interpolation between
        // adjacent bin powers must be smooth (no staircase).
        let mut db = vec![-90.0f32; bins];
        for (k, slot) in db.iter_mut().enumerate() {
            *slot = -30.0 - (k % 7) as f32;
        }
        let freqs: Vec<f64> = (0..10).map(|i| 20.0 * 2f64.powf(i as f64 / 24.0)).collect();
        let mut out = vec![0.0f32; freqs.len()];
        smooth_fractional_octave(
            &db,
            1,
            bins - 1,
            fs,
            &freqs,
            1.0 / 24.0,
            &mut prefix,
            &mut out,
        );
        for pair in out.windows(2) {
            assert!((pair[1] - pair[0]).abs() < 2.0);
        }
    }
}
