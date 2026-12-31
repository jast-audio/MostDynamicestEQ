//! Persisted non-parameter state and value encoding.
//!
//! Topology- and mode-changing settings live outside the host parameter list so hosts cannot
//! automate them; they serialize through nice-plug's `PersistentField`.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU32, Ordering};

use nice_plug::params::persist::PersistentField;

use super::{
    AnalyzerResolutionParam, AnalyzerTiltParam, BandKindParam, ChannelModeParam, KernelPresetParam,
    MAX_DYN_INSTANCES, OversampleParam, PhaseModeParam, SaturationKindParam,
};

/// Value type of a [`Persisted`] field: a small enum, bool or integer stored as an
/// `AtomicU32`.
pub trait PersistedValue: Copy + Send + Sync {
    fn decode(bits: u32) -> Self;
    fn encode(self) -> u32;
}

/// Persisted non-parameter setting stored as an `AtomicU32` discriminant.
///
/// Implements nice-plug's `PersistentField<u32>` (so `#[persist = "..."]` serializes it exactly
/// like the plain `AtomicU32` it replaces) and exposes typed `get`/`set`. Keeps the atomic
/// encoding/decoding in one place instead of one getter/setter pair per field.
pub struct Persisted<T: PersistedValue> {
    bits: AtomicU32,
    _value: PhantomData<T>,
}

impl<T: PersistedValue> Persisted<T> {
    pub fn new(value: T) -> Self {
        Self {
            bits: AtomicU32::new(value.encode()),
            _value: PhantomData,
        }
    }

    pub fn get(&self) -> T {
        T::decode(self.bits.load(Ordering::Relaxed))
    }

    pub fn set(&self, value: T) {
        self.bits.store(value.encode(), Ordering::Relaxed);
    }
}

impl<T: PersistedValue> PersistentField<'_, u32> for Persisted<T> {
    fn set(&self, new_value: u32) {
        self.bits.store(new_value, Ordering::Relaxed);
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&u32) -> R,
    {
        f(&self.bits.load(Ordering::Relaxed))
    }
}

macro_rules! impl_persisted_enum {
    ($ty:ty) => {
        impl PersistedValue for $ty {
            fn decode(bits: u32) -> Self {
                Self::from_u32(bits)
            }
            fn encode(self) -> u32 {
                <$ty>::ALL.iter().position(|&v| v == self).unwrap_or(0) as u32
            }
        }
    };
}

impl_persisted_enum!(PhaseModeParam);
impl_persisted_enum!(ChannelModeParam);
impl_persisted_enum!(AnalyzerResolutionParam);
impl_persisted_enum!(AnalyzerTiltParam);
impl_persisted_enum!(KernelPresetParam);
impl_persisted_enum!(SaturationKindParam);
impl_persisted_enum!(OversampleParam);

impl PersistedValue for f32 {
    fn decode(bits: u32) -> Self {
        f32::from_bits(bits)
    }
    fn encode(self) -> u32 {
        self.to_bits()
    }
}

impl PersistedValue for bool {
    fn decode(bits: u32) -> Self {
        bits != 0
    }
    fn encode(self) -> u32 {
        self as u32
    }
}

impl PersistedValue for u32 {
    fn decode(bits: u32) -> Self {
        bits
    }
    fn encode(self) -> u32 {
        self
    }
}

impl PersistedValue for BandKindParam {
    fn decode(bits: u32) -> Self {
        BandKindParam::ALL
            .get(bits as usize)
            .copied()
            .unwrap_or(BandKindParam::Bell)
    }
    fn encode(self) -> u32 {
        BandKindParam::ALL
            .iter()
            .position(|&kind| kind == self)
            .unwrap_or(0) as u32
    }
}

/// Persisted processing/display order of a band's fixed dynamics instance slots. The order is a
/// permutation of `0..MAX_DYN_INSTANCES`, packed four bits per slot into an `AtomicU32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynOrder([u8; MAX_DYN_INSTANCES]);

impl DynOrder {
    pub fn identity() -> Self {
        Self(std::array::from_fn(|i| i as u8))
    }

    pub fn from_slots(order: [u8; MAX_DYN_INSTANCES]) -> Self {
        if Self::is_permutation(order) {
            Self(order)
        } else {
            Self::identity()
        }
    }

    pub fn slots(self) -> [u8; MAX_DYN_INSTANCES] {
        self.0
    }

    fn is_permutation(order: [u8; MAX_DYN_INSTANCES]) -> bool {
        let mut seen = [false; MAX_DYN_INSTANCES];
        for &slot in &order {
            let index = slot as usize;
            if index >= MAX_DYN_INSTANCES || seen[index] {
                return false;
            }
            seen[index] = true;
        }
        true
    }
}

impl Default for DynOrder {
    fn default() -> Self {
        Self::identity()
    }
}

impl PersistedValue for DynOrder {
    fn decode(bits: u32) -> Self {
        let order: [u8; MAX_DYN_INSTANCES] =
            std::array::from_fn(|i| ((bits >> (4 * i)) & 0xf) as u8);
        Self::from_slots(order)
    }

    fn encode(self) -> u32 {
        self.0
            .iter()
            .enumerate()
            .fold(0, |bits, (i, &slot)| bits | ((slot as u32) << (4 * i)))
    }
}
