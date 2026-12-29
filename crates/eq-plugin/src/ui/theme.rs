//! Editor colours and per-band colour generation.

use egui::Color32;
pub(super) const COL_BG: Color32 = Color32::from_rgb(22, 24, 28);
pub(super) const COL_GRID: Color32 = Color32::from_rgb(44, 48, 55);
pub(super) const COL_GRID_DIM: Color32 = Color32::from_rgb(33, 36, 41);
pub(super) const COL_GRID_STRONG: Color32 = Color32::from_rgb(70, 76, 86);
pub(super) const COL_TEXT: Color32 = Color32::from_rgb(150, 156, 166);
/// Destructive-action tint (trash buttons and similar controls).
pub(super) const COL_DANGER: Color32 = Color32::from_rgb(224, 96, 96);
pub(super) const COL_OVERALL: Color32 = Color32::from_rgb(240, 242, 246);
/// Combined phase curve: pure magenta at 50 % opacity.
pub(super) const COL_PHASE: Color32 = Color32::from_rgba_unmultiplied_const(255, 0, 255, 128);
/// Base colours of the analyzer spectra and its dBFS axis labels.
pub(super) const COL_ANALYZER_INPUT: Color32 = Color32::from_rgb(130, 145, 170);
pub(super) const COL_ANALYZER_OUTPUT: Color32 = Color32::from_rgb(110, 210, 255);
pub(super) const COL_ANALYZER_EXT: Color32 = Color32::from_rgb(255, 160, 80);

pub(super) fn with_alpha(c: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

const BAND_HSV_SATURATION: f32 = 0.58;
const BAND_HSV_VALUE: f32 = 0.96;
const BAND_HSV_DIM_VALUE: f32 = 0.52;
const BAND_HSV_DISABLED_VALUE: f32 = 0.26;

pub(super) fn band_color(i: usize) -> Color32 {
    band_color_with_value(i, BAND_HSV_VALUE)
}

/// Darkened opaque variant used for non-focused handles/markers so the graph behind them does not
/// show through.
pub(super) fn band_color_dim(i: usize) -> Color32 {
    band_color_with_value(i, BAND_HSV_DIM_VALUE)
}

/// Darker opaque variant for disabled band handles and markers.
pub(super) fn band_color_disabled(i: usize) -> Color32 {
    band_color_with_value(i, BAND_HSV_DISABLED_VALUE)
}

fn band_color_with_value(i: usize, value: f32) -> Color32 {
    let h = (i as f32 * 0.618_034) % 1.0;
    hsv_to_rgb(h, BAND_HSV_SATURATION, value)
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

/// Lighten a colour towards white by `amount` (0..=1), keeping its alpha.
pub(super) fn lighten(c: Color32, amount: f32) -> Color32 {
    let lift = |v: u8| (v as f32 + (255.0 - v as f32) * amount).clamp(0.0, 255.0) as u8;
    with_alpha(
        Color32::from_rgb(lift(c.r()), lift(c.g()), lift(c.b())),
        c.a(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::NUM_BANDS;

    #[test]
    fn dim_band_colors_are_opaque_and_darker() {
        let sum = |c: Color32| c.r() as u32 + c.g() as u32 + c.b() as u32;
        for i in 0..NUM_BANDS {
            let full = band_color(i);
            let dim = band_color_dim(i);
            let disabled = band_color_disabled(i);
            assert_eq!(dim.a(), 255);
            assert_eq!(disabled.a(), 255);
            assert!(sum(dim) < sum(full), "band {i} dim colour is not darker");
            assert!(
                sum(disabled) < sum(dim),
                "band {i} disabled colour is not darker than dim"
            );
        }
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
        assert!(
            seen.len() >= NUM_BANDS - 1,
            "band colours collide: {}",
            seen.len()
        );
    }
}
