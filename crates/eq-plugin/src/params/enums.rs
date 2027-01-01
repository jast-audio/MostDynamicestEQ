//! Host-visible parameter enums and their mappings to `eq_core` types.

use eq_core::BandKind;
use eq_core::dynamics::{BallisticsShape, DynamicsMode, Weighting};
use eq_core::params::{KernelPreset, PhaseMode};
use eq_core::saturate::OversampleFactor;
use nice_plug::prelude::*;

/// Generate the `to_core` conversion for a parameter enum whose variants match an `eq_core`
/// enum by name.
macro_rules! map_to_core {
    ($param:ident => $core:ty { $($variant:ident),+ $(,)? }) => {
        impl $param {
            pub fn to_core(self) -> $core {
                match self {
                    $( $param::$variant => <$core>::$variant, )+
                }
            }
        }
    };
}

/// Same as [`map_to_core`], plus the reverse `from_core` conversion.
macro_rules! map_both_ways {
    ($param:ident <=> $core:ty { $($variant:ident),+ $(,)? }) => {
        map_to_core!($param => $core { $($variant),+ });
        impl $param {
            pub fn from_core(value: $core) -> Self {
                match value {
                    $( <$core>::$variant => $param::$variant, )+
                }
            }
        }
    };
}

#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BandKindParam {
    LowPass,
    HighPass,
    LowShelf,
    HighShelf,
    Bell,
    Tilt,
}

map_both_ways!(BandKindParam <=> BandKind {
    LowPass,
    HighPass,
    LowShelf,
    HighShelf,
    Bell,
    Tilt,
});

impl BandKindParam {
    pub const ALL: [BandKindParam; 6] = [
        BandKindParam::HighPass,
        BandKindParam::LowShelf,
        BandKindParam::Bell,
        BandKindParam::HighShelf,
        BandKindParam::LowPass,
        BandKindParam::Tilt,
    ];

    pub fn label(self) -> &'static str {
        self.to_core().label()
    }

    /// Compact button label for the editor; `label()` is the tooltip / full name.
    pub fn short_label(self) -> &'static str {
        match self {
            BandKindParam::LowPass => "LP",
            BandKindParam::HighPass => "HP",
            BandKindParam::LowShelf => "LS",
            BandKindParam::HighShelf => "HS",
            BandKindParam::Bell => "Bell",
            BandKindParam::Tilt => "Tilt",
        }
    }
}

#[repr(u32)]
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseModeParam {
    Minimum,
    Linear,
}

map_to_core!(PhaseModeParam => PhaseMode { Minimum, Linear });

impl PhaseModeParam {
    pub const ALL: [PhaseModeParam; 2] = [PhaseModeParam::Minimum, PhaseModeParam::Linear];

    /// Decode a persisted discriminant. Out-of-range values fall back to `Minimum`.
    pub fn from_u32(v: u32) -> Self {
        Self::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(PhaseModeParam::Minimum)
    }

    pub fn label(self) -> &'static str {
        self.to_core().label()
    }

    /// Button label for the editor (there is room for the full names); `label()` is the tooltip.
    pub fn short_label(self) -> &'static str {
        match self {
            PhaseModeParam::Minimum => "Minimum",
            PhaseModeParam::Linear => "Linear",
        }
    }
}

#[repr(u32)]
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelModeParam {
    Stereo,
    Left,
    Right,
    Mid,
    Side,
}

impl ChannelModeParam {
    pub const ALL: [ChannelModeParam; 5] = [
        ChannelModeParam::Stereo,
        ChannelModeParam::Left,
        ChannelModeParam::Right,
        ChannelModeParam::Mid,
        ChannelModeParam::Side,
    ];

    pub fn from_u32(v: u32) -> Self {
        Self::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(ChannelModeParam::Stereo)
    }

    pub fn label(self) -> &'static str {
        match self {
            ChannelModeParam::Stereo => "Stereo (L/R)",
            ChannelModeParam::Left => "Left",
            ChannelModeParam::Right => "Right",
            ChannelModeParam::Mid => "Mid",
            ChannelModeParam::Side => "Side",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            ChannelModeParam::Stereo => "LR",
            ChannelModeParam::Left => "L",
            ChannelModeParam::Right => "R",
            ChannelModeParam::Mid => "M",
            ChannelModeParam::Side => "S",
        }
    }

    pub fn is_mid_side(self) -> bool {
        matches!(self, ChannelModeParam::Mid | ChannelModeParam::Side)
    }

    /// Which working-domain channels are processed (index 0/1: L/R or M/S).
    pub fn active_channels(self) -> [bool; 2] {
        match self {
            ChannelModeParam::Stereo => [true, true],
            ChannelModeParam::Left | ChannelModeParam::Mid => [true, false],
            ChannelModeParam::Right | ChannelModeParam::Side => [false, true],
        }
    }

    /// Transform a stereo pair into the mode's working domain.
    pub fn to_working(self, l: f64, r: f64) -> (f64, f64) {
        if self.is_mid_side() {
            (0.5 * (l + r), 0.5 * (l - r))
        } else {
            (l, r)
        }
    }

    /// Transform a working-domain pair back to stereo L/R.
    pub fn from_working(self, a: f64, b: f64) -> (f64, f64) {
        if self.is_mid_side() {
            (a + b, a - b)
        } else {
            (a, b)
        }
    }
}

#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyzerResolutionParam {
    Max,
    Bpo24,
    Bpo12,
    Bpo6,
    Bpo3,
    Bpo1,
    BpoHalf,
}

impl AnalyzerResolutionParam {
    pub const ALL: [AnalyzerResolutionParam; 7] = [
        AnalyzerResolutionParam::Max,
        AnalyzerResolutionParam::Bpo24,
        AnalyzerResolutionParam::Bpo12,
        AnalyzerResolutionParam::Bpo6,
        AnalyzerResolutionParam::Bpo3,
        AnalyzerResolutionParam::Bpo1,
        AnalyzerResolutionParam::BpoHalf,
    ];

    pub fn from_u32(v: u32) -> Self {
        Self::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(AnalyzerResolutionParam::Max)
    }

    pub fn label(self) -> &'static str {
        match self {
            AnalyzerResolutionParam::Max => "Max (current smoothing)",
            AnalyzerResolutionParam::Bpo24 => "24 bands/octave",
            AnalyzerResolutionParam::Bpo12 => "12 bands/octave",
            AnalyzerResolutionParam::Bpo6 => "6 bands/octave",
            AnalyzerResolutionParam::Bpo3 => "3 bands/octave",
            AnalyzerResolutionParam::Bpo1 => "1 band/octave",
            AnalyzerResolutionParam::BpoHalf => "1/2 band/octave",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            AnalyzerResolutionParam::Max => "Max",
            AnalyzerResolutionParam::Bpo24 => "24",
            AnalyzerResolutionParam::Bpo12 => "12",
            AnalyzerResolutionParam::Bpo6 => "6",
            AnalyzerResolutionParam::Bpo3 => "3",
            AnalyzerResolutionParam::Bpo1 => "1",
            AnalyzerResolutionParam::BpoHalf => "1/2",
        }
    }

    /// Fractional-octave smoothing bandwidth in octaves (`None` for the existing Max mode).
    pub fn smoothing_octaves(self) -> Option<f32> {
        match self {
            AnalyzerResolutionParam::Max => None,
            AnalyzerResolutionParam::Bpo24 => Some(1.0 / 24.0),
            AnalyzerResolutionParam::Bpo12 => Some(1.0 / 12.0),
            AnalyzerResolutionParam::Bpo6 => Some(1.0 / 6.0),
            AnalyzerResolutionParam::Bpo3 => Some(1.0 / 3.0),
            AnalyzerResolutionParam::Bpo1 => Some(1.0),
            AnalyzerResolutionParam::BpoHalf => Some(2.0),
        }
    }
}

#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyzerTiltParam {
    Zero,
    DbOct1_5,
    DbOct3,
    DbOct4_5,
    DbOct6,
    KWeighting,
    Iso226_80Phon,
}

impl AnalyzerTiltParam {
    pub const ALL: [AnalyzerTiltParam; 7] = [
        AnalyzerTiltParam::Zero,
        AnalyzerTiltParam::DbOct1_5,
        AnalyzerTiltParam::DbOct3,
        AnalyzerTiltParam::DbOct4_5,
        AnalyzerTiltParam::DbOct6,
        AnalyzerTiltParam::KWeighting,
        AnalyzerTiltParam::Iso226_80Phon,
    ];

    pub fn from_u32(v: u32) -> Self {
        Self::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(AnalyzerTiltParam::DbOct3)
    }

    pub fn label(self) -> &'static str {
        match self {
            AnalyzerTiltParam::Zero => "0 dB/oct",
            AnalyzerTiltParam::DbOct1_5 => "1.5 dB/oct",
            AnalyzerTiltParam::DbOct3 => "3 dB/oct",
            AnalyzerTiltParam::DbOct4_5 => "4.5 dB/oct",
            AnalyzerTiltParam::DbOct6 => "6 dB/oct",
            AnalyzerTiltParam::KWeighting => "K-weighting",
            AnalyzerTiltParam::Iso226_80Phon => "ISO 226 (80 phon)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            AnalyzerTiltParam::Zero => "0",
            AnalyzerTiltParam::DbOct1_5 => "1.5",
            AnalyzerTiltParam::DbOct3 => "3",
            AnalyzerTiltParam::DbOct4_5 => "4.5",
            AnalyzerTiltParam::DbOct6 => "6",
            AnalyzerTiltParam::KWeighting => "K",
            AnalyzerTiltParam::Iso226_80Phon => "ISO80",
        }
    }

    pub fn tilt_db_oct(self) -> Option<f64> {
        match self {
            AnalyzerTiltParam::Zero => Some(0.0),
            AnalyzerTiltParam::DbOct1_5 => Some(1.5),
            AnalyzerTiltParam::DbOct3 => Some(3.0),
            AnalyzerTiltParam::DbOct4_5 => Some(4.5),
            AnalyzerTiltParam::DbOct6 => Some(6.0),
            AnalyzerTiltParam::KWeighting | AnalyzerTiltParam::Iso226_80Phon => None,
        }
    }
}

#[repr(u32)]
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelPresetParam {
    Short,
    Balanced,
    Long,
    Higher,
    Highest,
}

map_to_core!(KernelPresetParam => KernelPreset {
    Short,
    Balanced,
    Long,
    Higher,
    Highest,
});

impl KernelPresetParam {
    pub const ALL: [KernelPresetParam; 5] = [
        KernelPresetParam::Short,
        KernelPresetParam::Balanced,
        KernelPresetParam::Long,
        KernelPresetParam::Higher,
        KernelPresetParam::Highest,
    ];

    /// Decode a persisted discriminant. Out-of-range values fall back to `Balanced`.
    pub fn from_u32(v: u32) -> Self {
        Self::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(KernelPresetParam::Balanced)
    }

    pub fn label(self) -> &'static str {
        self.to_core().label()
    }

    /// Button label for the editor; the quality presets have room for their full names.
    pub fn short_label(self) -> &'static str {
        self.label()
    }
}

#[repr(u32)]
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaturationKindParam {
    Off,
    SoftClip,
    Tube,
    DiodeFold,
    Tape,
}

impl SaturationKindParam {
    pub const ALL: [SaturationKindParam; 5] = [
        SaturationKindParam::Off,
        SaturationKindParam::SoftClip,
        SaturationKindParam::Tube,
        SaturationKindParam::DiodeFold,
        SaturationKindParam::Tape,
    ];

    /// Decode a persisted discriminant. Out-of-range values fall back to `Off`.
    pub fn from_u32(v: u32) -> Self {
        Self::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(SaturationKindParam::Off)
    }

    pub fn label(self) -> &'static str {
        match self {
            SaturationKindParam::Off => "Off",
            SaturationKindParam::SoftClip => "Soft clip",
            SaturationKindParam::Tube => "Tube (asymmetric)",
            SaturationKindParam::DiodeFold => "Diode / fold",
            SaturationKindParam::Tape => "Tape",
        }
    }

    /// Compact button label for the editor; `label()` is the tooltip / full name.
    pub fn short_label(self) -> &'static str {
        match self {
            SaturationKindParam::Off => "Off",
            SaturationKindParam::SoftClip => "Soft",
            SaturationKindParam::Tube => "Tube",
            SaturationKindParam::DiodeFold => "Diode",
            SaturationKindParam::Tape => "Tape",
        }
    }
}

#[repr(u32)]
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum OversampleParam {
    Off,
    X2,
    X4,
    X8,
}

impl OversampleParam {
    pub const ALL: [OversampleParam; 4] = [
        OversampleParam::Off,
        OversampleParam::X2,
        OversampleParam::X4,
        OversampleParam::X8,
    ];

    /// Decode a persisted discriminant. Out-of-range values fall back to `X2`.
    pub fn from_u32(v: u32) -> Self {
        Self::ALL
            .get(v as usize)
            .copied()
            .unwrap_or(OversampleParam::X2)
    }

    pub fn to_core(self) -> OversampleFactor {
        match self {
            OversampleParam::Off => OversampleFactor::X1,
            OversampleParam::X2 => OversampleFactor::X2,
            OversampleParam::X4 => OversampleFactor::X4,
            OversampleParam::X8 => OversampleFactor::X8,
        }
    }

    pub fn label(self) -> &'static str {
        self.to_core().label()
    }

    /// Compact button label for the editor; `label()` is the tooltip / full name.
    pub fn short_label(self) -> &'static str {
        match self {
            OversampleParam::Off => "Off",
            OversampleParam::X2 => "2×",
            OversampleParam::X4 => "4×",
            OversampleParam::X8 => "8×",
        }
    }
}

#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicsModeParam {
    DownwardCompression,
    UpwardCompression,
    DownwardExpansion,
    UpwardExpansion,
}

map_to_core!(DynamicsModeParam => DynamicsMode {
    DownwardCompression,
    UpwardCompression,
    DownwardExpansion,
    UpwardExpansion,
});

impl DynamicsModeParam {
    pub const ALL: [DynamicsModeParam; 4] = [
        DynamicsModeParam::DownwardCompression,
        DynamicsModeParam::UpwardCompression,
        DynamicsModeParam::DownwardExpansion,
        DynamicsModeParam::UpwardExpansion,
    ];

    pub fn label(self) -> &'static str {
        self.to_core().label()
    }

    /// True for the expansion modes (Expand), false for compression (Compress).
    pub fn is_expansion(self) -> bool {
        matches!(
            self,
            DynamicsModeParam::DownwardExpansion | DynamicsModeParam::UpwardExpansion
        )
    }

    /// True for the upward variants (Upwards toggle).
    pub fn is_upward(self) -> bool {
        matches!(
            self,
            DynamicsModeParam::UpwardCompression | DynamicsModeParam::UpwardExpansion
        )
    }

    /// Build a mode from the redesigned Compress/Expand + Upwards controls.
    pub fn from_parts(expand: bool, upward: bool) -> Self {
        match (expand, upward) {
            (false, false) => DynamicsModeParam::DownwardCompression,
            (false, true) => DynamicsModeParam::UpwardCompression,
            (true, false) => DynamicsModeParam::DownwardExpansion,
            (true, true) => DynamicsModeParam::UpwardExpansion,
        }
    }
}

#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DetectorParam {
    Peak,
    Rms,
}

impl DetectorParam {
    pub const ALL: [DetectorParam; 2] = [DetectorParam::Peak, DetectorParam::Rms];

    pub fn label(self) -> &'static str {
        match self {
            DetectorParam::Peak => "Peak",
            DetectorParam::Rms => "RMS",
        }
    }

    /// Compact button label for the editor; `label()` is the tooltip / full name.
    pub fn short_label(self) -> &'static str {
        self.label()
    }
}

#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WeightingParam {
    None,
    K,
    A,
    C,
}

map_to_core!(WeightingParam => Weighting { None, K, A, C });

impl WeightingParam {
    pub const ALL: [WeightingParam; 4] = [
        WeightingParam::None,
        WeightingParam::K,
        WeightingParam::A,
        WeightingParam::C,
    ];

    pub fn label(self) -> &'static str {
        match self {
            WeightingParam::None => "None",
            WeightingParam::K => "K-weighting",
            WeightingParam::A => "A-weighting",
            WeightingParam::C => "C-weighting",
        }
    }

    /// Compact button label for the editor; `label()` is the tooltip / full name.
    pub fn short_label(self) -> &'static str {
        match self {
            WeightingParam::None => "None",
            WeightingParam::K => "K",
            WeightingParam::A => "A",
            WeightingParam::C => "C",
        }
    }
}

#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeParam {
    Exponential,
    Opto,
    Vca,
}

map_to_core!(ShapeParam => BallisticsShape { Exponential, Opto, Vca });

impl ShapeParam {
    pub const ALL: [ShapeParam; 3] = [ShapeParam::Exponential, ShapeParam::Opto, ShapeParam::Vca];

    pub fn label(self) -> &'static str {
        self.to_core().label()
    }

    /// Compact button label for the editor; `label()` is the tooltip / full name.
    pub fn short_label(self) -> &'static str {
        match self {
            ShapeParam::Exponential => "Exp",
            ShapeParam::Opto => "Opto",
            ShapeParam::Vca => "VCA",
        }
    }
}
