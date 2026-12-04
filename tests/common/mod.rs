#![allow(dead_code)]
//! Shared test helpers: engine on the heap via `init_in_place` (works without the `std`
//! feature) and integer-only stream generators.

use bkt_core::encoders::{signed_therm32, signed_therm64, therm32_from_level};
use bkt_core::BktEngine;
use std::mem::MaybeUninit;

pub fn engine(seed: u64) -> Box<BktEngine> {
    let mut b = Box::<BktEngine>::new_uninit();
    BktEngine::init_in_place(&mut b, seed);
    // SAFETY: init_in_place fully initialised the value.
    unsafe { b.assume_init() }
}

pub fn slot() -> Box<MaybeUninit<BktEngine>> {
    Box::new_uninit()
}

pub fn xs64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// (context, actual) pairs.
pub type Stream = Vec<(u64, u64)>;

/// Hidden non-linear bit logic with concept drift A -> B -> A at 1/3 and 2/3 of the stream:
/// context-selected key, an AND term on 8 bits and 6 bits of pure noise.
pub fn logic_drift(n: usize, seed: u64) -> Stream {
    let mut r = seed | 1;
    for _ in 0..4 {
        xs64(&mut r);
    }
    let keys = [xs64(&mut r), xs64(&mut r), xs64(&mut r), xs64(&mut r)];
    let mut ctx = xs64(&mut r);
    let mut s = Vec::with_capacity(n);
    for t in 0..n {
        let b = t >= n / 3 && t < 2 * n / 3;
        let (k, sel, k0, k1, a, bb, nl) = if b {
            (41, 17, keys[2], keys[3], 3, 50, 0x0000_00FF_0000_0000u64)
        } else {
            (13, 63, keys[0], keys[1], 7, 29, 0x00FF_0000_0000_0000u64)
        };
        let key = if (ctx >> sel) & 1 == 1 { k1 } else { k0 };
        let lin = ctx.rotate_left(k) ^ key;
        let nlt = (ctx.rotate_left(a) & ctx.rotate_left(bb)) & nl;
        let x = ((lin ^ nlt) & !0x3F) | (xs64(&mut r) & 0x3F);
        s.push((ctx, x));
        ctx = x;
    }
    s
}

/// Integer triangle wave (period `p`, levels 0..=64) with +-1 level noise, delta-coded:
/// context = (level, last delta), actual = next delta in a signed thermometer.
pub fn wave_delta(n: usize, seed: u64, period: u32) -> Stream {
    let mut r = seed | 1;
    let lvl = |t: u32, r: &mut u64| -> i32 {
        let ph = t % period;
        let half = period / 2;
        let base = if ph < half {
            ph * 64 / half
        } else {
            (period - ph) * 64 / half
        } as i32;
        (base + (xs64(r) % 3) as i32 - 1).clamp(0, 64)
    };
    let mut l2 = lvl(0, &mut r);
    let mut l1 = lvl(1, &mut r);
    let mut s = Vec::with_capacity(n);
    for t in 0..n as u32 {
        let l0 = lvl(t + 2, &mut r);
        let ctx = therm32_from_level((l1 / 2) as u32) | (signed_therm32(l1 - l2) << 32);
        s.push((ctx, signed_therm64(l0 - l1)));
        (l2, l1) = (l1, l0);
    }
    s
}

/// Integer triangle wave (period 50, levels 0..=64, +-1 noise) in absolute thermometer code:
/// context = last two levels (32-bit thermometers), actual = level (64-bit thermometer).
/// On this stream the LUT population falls asleep.
pub fn wave_abs(n: usize, seed: u64) -> Stream {
    let mut r = seed | 1;
    let lvl = |t: usize, r: &mut u64| -> u32 {
        let ph = (t % 50) as u32;
        let base = if ph < 25 {
            ph * 64 / 25
        } else {
            (50 - ph) * 64 / 25
        };
        (base + (xs64(r) % 3) as u32).saturating_sub(1).min(64)
    };
    let (mut l2, mut l1) = (lvl(0, &mut r), lvl(1, &mut r));
    let mut s = Vec::with_capacity(n);
    for t in 2..n + 2 {
        let l0 = lvl(t, &mut r);
        s.push((
            therm32_from_level(l1 / 2) | (therm32_from_level(l2 / 2) << 32),
            bkt_core::encoders::therm_from_level(l0),
        ));
        (l2, l1) = (l1, l0);
    }
    s
}

/// Mean error in milli-bits over steps a..b.
pub fn mean_mbits(errs: &[u8], a: usize, b: usize) -> u64 {
    errs[a..b].iter().map(|&e| e as u64).sum::<u64>() * 1000 / (b - a) as u64
}

pub fn run(e: &mut BktEngine, s: &[(u64, u64)]) -> Vec<u8> {
    s.iter().map(|&(c, x)| e.step(c, x).error_bits).collect()
}
