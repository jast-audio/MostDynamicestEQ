//! Host-visible parameter enums and their mappings to `eq_core` types.

use eq_core::dynamics::{BallisticsShape, DynamicsMode, Weighting};
use eq_core::params::{KernelPreset, PhaseMode};
use eq_core::saturate::{OversampleFactor, SaturationKind};
use eq_core::BandKind;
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
        BandKindParam::LowPass,
        BandKindParam::HighPass,
        BandKindParam::LowShelf,
        BandKindParam::HighShelf,
        BandKindParam::Bell,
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

map_to_core!(SaturationKindParam => SaturationKind { Off, SoftClip, Tube, DiodeFold, Tape });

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
        self.to_core().label()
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
