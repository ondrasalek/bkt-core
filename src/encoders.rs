//! Integer-only (`no_std`) encoders that turn measurements into `u64` words for the engine.
//!
//! * Thermometer code: `popcnt(a ^ b) == |level_a - level_b|` (an exact metric), so the
//!   engine's bit error is the error in quantisation levels.
//! * Signed thermometer (delta coding): a change `Δ` centred in the word, decoded as
//!   `popcount - centre`.
//! * SDR (a sliding block of `w` ones): `popcnt(a ^ b) == 2 * min(|Δ|, w)` (a local metric).
//! * Gray code: neighbouring levels differ in exactly 1 bit.
//! * Bit fields: pack several small values into one context word.

/// Levels of the 64-bit thermometer (0..=64).
pub const THERM_LEVELS: u32 = 64;

/// `level` ones from bit 0 (64-bit thermometer, saturating at 64).
#[inline]
pub const fn therm_from_level(level: u32) -> u64 {
    if level >= 64 {
        !0
    } else {
        (1u64 << level) - 1
    }
}

/// 32-bit thermometer in the low half of the word (level saturates at 32).
#[inline]
pub const fn therm32_from_level(level: u32) -> u64 {
    if level >= 32 {
        0xFFFF_FFFF
    } else {
        (1u64 << level) - 1
    }
}

/// Decoder: number of ones = level. Robust for "dirty" words from a vote.
#[inline]
pub const fn therm_to_level(code: u64) -> u32 {
    code.count_ones()
}

/// Map `value` in `0..=max` to `0..=levels` with rounding (integer only).
#[inline]
pub const fn quantize(value: u32, max: u32, levels: u32) -> u32 {
    if max == 0 {
        return 0;
    }
    let v = if value > max { max } else { value };
    ((v as u64 * levels as u64 + max as u64 / 2) / max as u64) as u32
}

/// Signed change in 64-bit thermometer centred at 32 (Δ clamped to -32..=32).
#[inline]
pub const fn signed_therm64(delta: i32) -> u64 {
    let d = if delta < -32 {
        -32
    } else if delta > 32 {
        32
    } else {
        delta
    };
    therm_from_level((d + 32) as u32)
}

/// Decoder of [`signed_therm64`]: `popcount - 32`.
#[inline]
pub const fn signed_therm64_to_delta(code: u64) -> i32 {
    code.count_ones() as i32 - 32
}

/// Signed change in a 32-bit thermometer centred at 16 (low half; Δ clamped to -16..=16).
#[inline]
pub const fn signed_therm32(delta: i32) -> u64 {
    let d = if delta < -16 {
        -16
    } else if delta > 16 {
        16
    } else {
        delta
    };
    therm32_from_level((d + 16) as u32)
}

/// Decoder of [`signed_therm32`]: `popcount - 16` (low half only).
#[inline]
pub const fn signed_therm32_to_delta(code: u64) -> i32 {
    (code & 0xFFFF_FFFF).count_ones() as i32 - 16
}

/// SDR: a block of `w` ones starting at bit `pos` (`0 < w < 64`, `pos + w <= 64`).
#[inline]
pub const fn sdr(pos: u32, w: u32) -> u64 {
    debug_assert!(w > 0 && w < 64 && pos + w <= 64);
    ((1u64 << w) - 1) << pos
}

/// SDR decoder: position of the lowest set bit (0 for an empty word).
#[inline]
pub const fn sdr_to_pos(code: u64) -> u32 {
    if code == 0 {
        0
    } else {
        code.trailing_zeros()
    }
}

#[inline]
pub const fn gray(n: u64) -> u64 {
    n ^ (n >> 1)
}

#[inline]
pub const fn gray_inv(mut g: u64) -> u64 {
    g ^= g >> 1;
    g ^= g >> 2;
    g ^= g >> 4;
    g ^= g >> 8;
    g ^= g >> 16;
    g ^= g >> 32;
    g
}

/// Mask of the low `width` bits (`width` 0..=64).
#[inline]
pub const fn field_mask(width: u32) -> u64 {
    if width >= 64 {
        !0
    } else {
        (1u64 << width) - 1
    }
}

/// Write `value` (truncated to `width` bits) into `word` at bit `offset`.
#[inline]
pub const fn pack(word: u64, value: u64, offset: u32, width: u32) -> u64 {
    let m = field_mask(width) << offset;
    (word & !m) | ((value << offset) & m)
}

/// Read `width` bits of `word` from bit `offset`.
#[inline]
pub const fn unpack(word: u64, offset: u32, width: u32) -> u64 {
    (word >> offset) & field_mask(width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermometer_is_exact_metric() {
        for a in 0..=64u32 {
            for b in 0..=64u32 {
                assert_eq!(
                    (therm_from_level(a) ^ therm_from_level(b)).count_ones(),
                    a.abs_diff(b)
                );
            }
            assert_eq!(therm_to_level(therm_from_level(a)), a);
        }
    }

    #[test]
    fn signed_thermometers_roundtrip() {
        for d in -40..=40 {
            assert_eq!(signed_therm64_to_delta(signed_therm64(d)), d.clamp(-32, 32));
            assert_eq!(signed_therm32_to_delta(signed_therm32(d)), d.clamp(-16, 16));
            assert_eq!(signed_therm32(d) >> 32, 0);
        }
    }

    #[test]
    fn quantize_rounds() {
        assert_eq!(quantize(0, 1000, 64), 0);
        assert_eq!(quantize(1000, 1000, 64), 64);
        assert_eq!(quantize(5000, 1000, 64), 64);
        assert_eq!(quantize(500, 1000, 64), 32);
        assert_eq!(quantize(7, 0, 64), 0);
    }

    #[test]
    fn sdr_is_local_metric() {
        let w = 16;
        for a in 0..=48u32 {
            for b in 0..=48u32 {
                assert_eq!(
                    (sdr(a, w) ^ sdr(b, w)).count_ones(),
                    2 * a.abs_diff(b).min(w)
                );
            }
            assert_eq!(sdr_to_pos(sdr(a, w)), a);
        }
    }

    #[test]
    fn gray_roundtrip_and_adjacency() {
        let mut s = 0x1234_5678u64;
        for _ in 0..10_000 {
            let n = crate::rng::xs64(&mut s);
            assert_eq!(gray_inv(gray(n)), n);
        }
        for n in 0..100_000u64 {
            assert_eq!((gray(n) ^ gray(n + 1)).count_ones(), 1);
        }
    }

    #[test]
    fn bit_fields_roundtrip() {
        let w = pack(pack(pack(0, 0x2A, 0, 6), 0xFFFF, 6, 12), 3, 62, 2);
        assert_eq!(unpack(w, 0, 6), 0x2A);
        assert_eq!(unpack(w, 6, 12), 0xFFF);
        assert_eq!(unpack(w, 62, 2), 3);
        assert_eq!(unpack(!0, 0, 64), !0);
    }
}
