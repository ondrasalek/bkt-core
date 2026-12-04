//! # bkt-core
//!
//! Production core of **BKT v5.1** (bit compression market): an online predictor of the next
//! `u64` word of a stream, built as a micro-economy of 1024 bit agents that bet on their
//! predictions and compete for the lowest compression error `popcount(x ^ x_hat)`.
//!
//! * `#![no_std]` without `alloc`; the whole engine is one struct of
//!   [`BktEngine::footprint_bytes`] bytes (<= 64 KiB).
//! * Integer-only: no floating point anywhere in the crate, no multiply/divide in the hot loop.
//! * Deterministic: same seed + same stream = the same predictions, bit for bit, with or
//!   without the `simd` feature and on any target.
//!
//! ```
//! use core::mem::MaybeUninit;
//! use bkt_core::BktEngine;
//!
//! # let mut slot = Box::new(MaybeUninit::<BktEngine>::uninit()); // e.g. a `static` on a Pico
//! let engine = BktEngine::init_in_place(&mut slot, 42);
//! let report = engine.step(0xDEAD_BEEF, 0xBEEF_DEAD);
//! assert_eq!(report.error_mask, 0xBEEF_DEAD ^ report.prediction);
//! ```
#![cfg_attr(not(any(feature = "std", test)), no_std)]
// Hot loops index several SoA arrays in lockstep; iterators would obscure the layout.
#![allow(clippy::needless_range_loop)]

pub mod encoders;
mod engine;
mod lut;
mod market;
mod rng;
#[cfg(feature = "snapshot")]
mod snapshot;

pub use engine::{BktEngine, SleepState, StepReport, Telemetry, BKT_AGENTS, LUT_AGENTS};
#[cfg(feature = "snapshot")]
pub use snapshot::{crc32, SNAPSHOT_MAGIC, SNAPSHOT_VERSION};

/// Snapshot errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BktError {
    /// The output buffer (save) or the input data (load) is shorter than the snapshot.
    BufferTooSmall,
    /// The data does not start with `b"BKT5"`.
    InvalidMagic,
    /// Unknown format version or flags.
    UnsupportedVersion,
    /// CRC-32 of the data does not match: corrupted snapshot.
    ChecksumMismatch,
}

impl core::fmt::Display for BktError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            BktError::BufferTooSmall => "buffer too small for a BKT snapshot",
            BktError::InvalidMagic => "not a BKT snapshot (bad magic)",
            BktError::UnsupportedVersion => "unsupported BKT snapshot version",
            BktError::ChecksumMismatch => "BKT snapshot checksum mismatch",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for BktError {}

#[cfg(test)]
pub(crate) mod tests_support {
    use crate::rng::{seed_state, xs64};

    /// Zero-initialised heap value (test only: for structs whose all-zero pattern is valid).
    pub(crate) fn zeroed<T>() -> Box<T> {
        let mut b = Box::<T>::new_uninit();
        // SAFETY: only used for Market/LutMarket/BktEngine (integers, bools, arrays).
        unsafe {
            core::ptr::write_bytes(b.as_mut_ptr(), 0, 1);
            b.assume_init()
        }
    }

    /// Hidden non-linear bit logic (regime A or B) with a context-selected key, an AND term on
    /// 8 bits and 6 bits of pure noise (unpredictable floor ~3 bits).
    pub(crate) fn logic_rule(ctx: u64, regime_b: bool, seed: u64, noise: u64) -> u64 {
        let mut r = seed_state(seed);
        let (k0a, k1a, k0b, k1b) = (xs64(&mut r), xs64(&mut r), xs64(&mut r), xs64(&mut r));
        let (k, sel, k0, k1, a, b, nl) = if regime_b {
            (41, 17, k0b, k1b, 3, 50, 0x0000_00FF_0000_0000u64)
        } else {
            (13, 63, k0a, k1a, 7, 29, 0x00FF_0000_0000_0000u64)
        };
        let key = if (ctx >> sel) & 1 == 1 { k1 } else { k0 };
        let lin = ctx.rotate_left(k) ^ key;
        let nlt = (ctx.rotate_left(a) & ctx.rotate_left(b)) & nl;
        ((lin ^ nlt) & !0x3F) | (noise & 0x3F)
    }
}
