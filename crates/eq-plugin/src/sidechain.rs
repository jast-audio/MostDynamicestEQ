//! Canonical pre-dynamics sidechain source bank and per-sample source histories.
//!
//! Other-band and wideband sidechain sources are always derived from the plugin input on a
//! common timeline, never from another band's dynamics output or post-saturation:
//! * fullband input: plugin input;
//! * other-band source: audition-style normalized isolated static contribution of that band;
//! * fullband EQ output: static, dynamics/saturation-free cascade of all enabled band filters;
//! * external sidechain: auxiliary input.
//!
//! Each source is written into a fixed history ring so any consumer can read it delayed to its
//! own stage timeline. Own-band sources stay local to the consuming dynamics section.

use eq_core::{
    audition_design, design_band, BandDesign, BandParams as CoreBandParams, BandProcessor,
};

use crate::linear_phase::BandInput;
use crate::params::{
    NUM_BANDS, NUM_SC_SOURCES, SC_BAND_BASE, SC_SRC_EXT, SC_SRC_FULL, SC_SRC_FULL_EQ, SC_SRC_OWN,
};

/// Per-channel source history ring length. Covers worst-case upstream saturation latency.
pub const SOURCE_HIST_LEN: usize = 4096;

struct Tap {
    key: CoreBandParams,
    procs: [BandProcessor; 2],
}

fn make_procs(design: &BandDesign) -> [BandProcessor; 2] {
    [
        BandProcessor::new(design.clone()),
        BandProcessor::new(design.clone()),
    ]
}

fn update_tap(tap: &mut Option<Tap>, key: CoreBandParams, design: BandDesign) {
    match tap {
        Some(t) if t.key == key => {}
        Some(t) => {
            t.procs[0].set_design_preserving_state(design.clone());
            t.procs[1].set_design_preserving_state(design);
            t.key = key;
        }
        None => {
            *tap = Some(Tap {
                key,
                procs: make_procs(&design),
            });
        }
    }
}

/// Static isolated-band design used for cross-band detector taps. Mirrors the audition design;
/// tilt has no isolated audition design, so it falls back to a fixed non-zero reference shape.
fn band_source_design(core: &CoreBandParams, fs: f64) -> BandDesign {
    if let Some(design) = audition_design(core, fs) {
        return design;
    }
    let ref_core = CoreBandParams {
        gain_db: if core.gain_db.abs() < 0.1 {
            6.0
        } else {
            core.gain_db
        },
        ..*core
    }
    .clamped();
    design_band(&ref_core, fs)
}

pub struct SidechainSourceBank {
    pos: [usize; 2],
    full_hist: Vec<f64>,
    ext_hist: Vec<f64>,
    full_eq_hist: Vec<f64>,
    /// `(channel * NUM_BANDS + band) * SOURCE_HIST_LEN + pos`
    band_hist: Vec<f64>,
    band_taps: Vec<Option<Tap>>,
    band_needed: [bool; NUM_BANDS],
    band_enabled: [bool; NUM_BANDS],
    full_eq_taps: Vec<Option<Tap>>,
    full_eq_needed: bool,
    any_band_needed: bool,
}

impl SidechainSourceBank {
    pub fn new() -> Self {
        Self {
            pos: [0; 2],
            full_hist: vec![0.0; 2 * SOURCE_HIST_LEN],
            ext_hist: vec![0.0; 2 * SOURCE_HIST_LEN],
            full_eq_hist: vec![0.0; 2 * SOURCE_HIST_LEN],
            band_hist: vec![0.0; 2 * NUM_BANDS * SOURCE_HIST_LEN],
            band_taps: (0..NUM_BANDS).map(|_| None).collect(),
            band_needed: [false; NUM_BANDS],
            band_enabled: [false; NUM_BANDS],
            full_eq_taps: (0..NUM_BANDS).map(|_| None).collect(),
            full_eq_needed: false,
            any_band_needed: false,
        }
    }

    pub fn reset(&mut self) {
        self.pos = [0; 2];
        self.full_hist.fill(0.0);
        self.ext_hist.fill(0.0);
        self.full_eq_hist.fill(0.0);
        self.band_hist.fill(0.0);
        self.band_taps.iter_mut().for_each(|t| *t = None);
        self.full_eq_taps.iter_mut().for_each(|t| *t = None);
        self.band_needed = [false; NUM_BANDS];
        self.band_enabled = [false; NUM_BANDS];
        self.full_eq_needed = false;
        self.any_band_needed = false;
    }

    /// Update referenced sources and their static designs for this block.
    pub fn sync(&mut self, inputs: &[BandInput; NUM_BANDS], fs: f64) {
        let mut band_needed = [false; NUM_BANDS];
        let mut full_eq_needed = false;
        for input in inputs {
            if !(input.enabled && input.dyn_on) {
                continue;
            }
            for instance in &input.snap.instances {
                if !instance.on {
                    continue;
                }
                for entries in [&instance.add, &instance.rel] {
                    for (source, e) in entries.iter().enumerate() {
                        if !e.is_active() {
                            continue;
                        }
                        match source {
                            SC_SRC_FULL_EQ => full_eq_needed = true,
                            SC_SRC_OWN | SC_SRC_FULL | SC_SRC_EXT => {}
                            s if (SC_BAND_BASE..SC_BAND_BASE + NUM_BANDS).contains(&s) => {
                                band_needed[s - SC_BAND_BASE] = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        for b in 0..NUM_BANDS {
            if band_needed[b] && !self.band_needed[b] {
                // History wasn't updated while this source was unused: start clean instead of
                // exposing stale samples once it becomes active.
                // band_hist layout is (channel * NUM_BANDS + band).
                for ch in 0..2 {
                    let base = (ch * NUM_BANDS + b) * SOURCE_HIST_LEN;
                    self.band_hist[base..base + SOURCE_HIST_LEN].fill(0.0);
                }
            }
        }
        self.band_needed = band_needed;
        for b in 0..NUM_BANDS {
            self.band_enabled[b] = inputs[b].enabled;
        }
        self.full_eq_needed = full_eq_needed;
        self.any_band_needed = band_needed.iter().any(|&n| n);

        for b in 0..NUM_BANDS {
            let tap = &mut self.band_taps[b];
            if band_needed[b] && inputs[b].enabled {
                let core = inputs[b].core;
                let design = band_source_design(&core, fs);
                update_tap(tap, core, design);
            } else {
                *tap = None;
            }
        }

        for b in 0..NUM_BANDS {
            let tap = &mut self.full_eq_taps[b];
            if full_eq_needed && inputs[b].enabled {
                let core = inputs[b].core;
                let design = design_band(&core, fs);
                update_tap(tap, core, design);
            } else {
                *tap = None;
            }
        }
    }

    /// Write the current canonical sample for channel `ch` into the history rings.
    pub fn push_sample(&mut self, ch: usize, full: f64, ext: f64) {
        let ch = ch & 1;
        let p = self.pos[ch];
        self.full_hist[ch * SOURCE_HIST_LEN + p] = full;
        self.ext_hist[ch * SOURCE_HIST_LEN + p] = ext;
        let eq = if self.full_eq_needed {
            let mut v = full;
            for tap in self.full_eq_taps.iter_mut().flatten() {
                v = tap.procs[ch].process(ch, v);
            }
            v
        } else {
            0.0
        };
        self.full_eq_hist[ch * SOURCE_HIST_LEN + p] = eq;
        if self.any_band_needed {
            for b in 0..NUM_BANDS {
                if !self.band_needed[b] {
                    // Needed bands only; unneeded slots are never read until re-synced.
                    continue;
                }
                let out = if self.band_enabled[b] {
                    match self.band_taps[b].as_mut() {
                        Some(tap) => tap.procs[ch].process(ch, full),
                        None => 0.0,
                    }
                } else {
                    0.0
                };
                self.band_hist[(ch * NUM_BANDS + b) * SOURCE_HIST_LEN + p] = out;
            }
        }
    }

    #[inline]
    pub fn advance(&mut self, ch: usize) {
        let ch = ch & 1;
        self.pos[ch] += 1;
        if self.pos[ch] == SOURCE_HIST_LEN {
            self.pos[ch] = 0;
        }
    }

    #[inline]
    fn read(buf: &[f64], ch: usize, pos: usize, delay: usize) -> f64 {
        let d = delay.min(SOURCE_HIST_LEN - 1);
        let i = (pos + SOURCE_HIST_LEN - d) % SOURCE_HIST_LEN;
        buf[ch * SOURCE_HIST_LEN + i]
    }

    /// Read the canonical source samples for a consumer at `delay` samples behind the current
    /// push position. Source 0 (own band) is left untouched for the caller to fill.
    pub fn fill_sources(&self, ch: usize, delay: usize, out: &mut [f64; NUM_SC_SOURCES]) {
        let ch = ch & 1;
        let pos = self.pos[ch];
        out.fill(0.0);
        out[SC_SRC_FULL] = Self::read(&self.full_hist, ch, pos, delay);
        out[SC_SRC_FULL_EQ] = Self::read(&self.full_eq_hist, ch, pos, delay);
        out[SC_SRC_EXT] = Self::read(&self.ext_hist, ch, pos, delay);
        if self.any_band_needed {
            let d = delay.min(SOURCE_HIST_LEN - 1);
            let i = (pos + SOURCE_HIST_LEN - d) % SOURCE_HIST_LEN;
            for b in 0..NUM_BANDS {
                if self.band_enabled[b] && self.band_needed[b] {
                    out[SC_BAND_BASE + b] =
                        self.band_hist[(ch * NUM_BANDS + b) * SOURCE_HIST_LEN + i];
                }
            }
        }
    }

    #[inline]
    pub fn full_sample(&self, ch: usize, delay: usize) -> f64 {
        let ch = ch & 1;
        Self::read(&self.full_hist, ch, self.pos[ch], delay)
    }
}

impl Default for SidechainSourceBank {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_phase::SatBandSnap;
    use crate::params::{BandDynSnap, DetectorParam, ScEntry, WeightingParam, SC_BAND_BASE};
    use eq_core::params::{BandKind, KernelPreset, PhaseMode};

    fn bell(freq: f64, gain: f64) -> CoreBandParams {
        CoreBandParams {
            kind: BandKind::Bell,
            freq,
            gain_db: gain,
            q: 0.707,
            slope_db_oct: 12.0,
        }
        .clamped()
    }

    fn base_input(core: CoreBandParams) -> BandInput {
        BandInput {
            enabled: true,
            phase: PhaseMode::Minimum,
            kernel: KernelPreset::Balanced,
            core,
            dyn_on: false,
            snap: BandDynSnap::default(),
            sat: SatBandSnap::default(),
            mix: 1.0,
        }
    }

    #[test]
    fn canonical_sources_are_available_and_disabled_band_sources_are_silent() {
        let mut inputs = std::array::from_fn(|_| BandInput::default());
        inputs[0] = base_input(bell(1000.0, 0.0));
        let mut consumer = base_input(bell(2000.0, 0.0));
        consumer.dyn_on = true;
        consumer.snap.present[0] = true;
        consumer.snap.instances[0].on = true;
        consumer.snap.instances[0].rel[SC_BAND_BASE] =
            ScEntry::new(DetectorParam::Rms, 10.0, WeightingParam::None);
        consumer.snap.instances[0].add[SC_SRC_FULL_EQ] =
            ScEntry::new(DetectorParam::Rms, 10.0, WeightingParam::None);
        inputs[1] = consumer;
        let mut bank = SidechainSourceBank::new();
        bank.sync(&inputs, 48_000.0);
        let mut out = [0.0; NUM_SC_SOURCES];
        for i in 0..256 {
            let x = (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 48_000.0).sin();
            bank.push_sample(0, x, 0.0);
            bank.fill_sources(0, 0, &mut out);
            assert_eq!(out[SC_SRC_FULL], x);
            if i > 0 {
                assert!(out[SC_SRC_FULL_EQ].abs() > 0.0);
                assert!(out[SC_BAND_BASE].abs() > 0.0);
            }
            bank.advance(0);
        }

        // Disabling the source band contributes silence.
        inputs[0].enabled = false;
        bank.sync(&inputs, 48_000.0);
        bank.push_sample(0, 1.0, 0.0);
        bank.fill_sources(0, 0, &mut out);
        assert_eq!(out[SC_BAND_BASE], 0.0);
        // With no enabled bands the static EQ-only wideband path is flat (passes the input).
        assert!(
            (out[SC_SRC_FULL_EQ] - 1.0).abs() < 1e-12,
            "{}",
            out[SC_SRC_FULL_EQ]
        );
    }
}
