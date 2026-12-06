//! LUT-Market (BKT v3 population): agents with 6-input truth tables.
//!
//! * Agent = 6 context positions -> idx in 0..63; 64 two-bit saturating counters in bit-sliced
//!   form (`hi`, `lo` as u64) plus a `seen` mask. One agent covers all 64 combinations of its
//!   inputs, i.e. any boolean function of 6 variables (XOR, AND, MUX, ...).
//! * Bit-sharded layout: slot i serves output bit i & 63 (N/64 agents per bit). Votes, bets and
//!   settlement are regular loops without scatter.
//! * Hot loop: bit ops, add/sub, shifts, popcount; no floats, no per-agent multiply/divide.
//!   Payout rate q8 by shift-subtract once per output bit, payout as a sum of <= 3 shifts.
//!   No allocation. Money is conserved (remainder -> treasury).
//! * LTM Vault (`vault_log2 > 0`): the lowest 1/2^vault_log2 slots of every bit are a vault.
//!   Proven agents are promoted into it; there the table is read-only and the slot is never
//!   overwritten, so knowledge survives an arbitrarily long foreign regime.

use crate::market::best_shift;
use crate::rng::{seed_state, xs64};

/// From this many changed counters a dense NEON write is cheaper than a ctz loop.
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
const WRITE_DENSE_MIN: u32 = 64;

#[derive(Clone, Copy, Debug)]
pub(crate) struct LutParams {
    pub bet_shift: u32,
    /// An agent may bet with >= conf_min hits out of its last 16 (chance = 8).
    pub conf_min: u32,
    pub init_cap: i32,
    pub repl_min: i32,
    pub repl_log2: u32,
    pub spawn_per_step: u32,
    /// An agent learns while young (updates < learn_age) or confident.
    pub learn_age: u16,
    /// Freeze old unconfident agents (table is not rewritten).
    pub freeze: bool,
    /// Proven agents (score >= 160) are protected in the slot tournament.
    pub protect_proven: bool,
    /// At birth take 3 inputs from the richest agent of the same bit.
    pub elite_inputs: bool,
    /// v7: the elite inputs are the elite's 3 most influential ones (boolean influence of the
    /// input on its learned table), not its first 3.
    pub infl_elite: bool,
    /// At birth add input (j - s) mod 64, s = rotation best explaining the last 2 steps.
    pub shift_hint: bool,
    pub newborn_hist: u16,
    /// Inputs: 0 = 6 arbitrary positions, 1 = 2 rotated 3-bit windows (ctx, previous ctx),
    /// 2 = 2 windows of the current ctx.
    pub win: u8,
    /// LTM Vault: 1/2^vault_log2 slots of every bit are protected (0 = off).
    pub vault_log2: u32,
    /// Event-driven settlement: money moves only on bits (error | low margin | round-robin).
    pub sparse: bool,
    /// Low margin: |sum of votes| < (sum of |votes|) >> margin_shift.
    pub margin_shift: u32,
    /// Full (dense) settlement every 2^full_log2-th step even in sparse mode (0 = never).
    pub full_log2: u32,
}

impl LutParams {
    pub const DEFAULT: Self = Self {
        bet_shift: 4,
        conf_min: 13,
        init_cap: 256,
        repl_min: 1024,
        repl_log2: 2,
        spawn_per_step: 2,
        learn_age: 512,
        freeze: true,
        protect_proven: true,
        elite_inputs: true,
        infl_elite: false,
        shift_hint: true,
        newborn_hist: 0x00FF,
        win: 0,
        vault_log2: 0,
        sparse: false,
        margin_shift: 1,
        full_log2: 0,
    };
}

/// All fields are integers, bools or arrays of them (all-zero is a valid value).
#[repr(C, align(128))]
pub(crate) struct LutMarket<const N: usize> {
    pub hi: [u64; N],
    pub lo: [u64; N],
    pub seen: [u64; N],
    pub cap: [i32; N],
    /// scratch: bet of this step (written by vote)
    pub bet: [i32; N],
    /// bet base (cap >> bet_shift) + 1, 0 for bankrupt agents
    pub bbase: [i32; N],
    pub hist: [u16; N],
    pub age: [u16; N],
    /// input positions: pos[k][i]
    pub pos: [[u8; N]; 6],
    /// table index of the last predict (the lazy write of `chg` lands here)
    pub idx: [u8; N],
    /// scratch from predict: h | l<<1 | seen<<2 | learning<<3
    pub st: [u8; N],
    /// pending table changes from update: dh | dl<<1 | dseen<<2
    pub chg: [u8; N],
    /// scratch: agent was right this step
    pub corr: [u8; N],
    /// flags: confident | learning<<1 | alive<<2
    pub fl: [u8; N],
    pub score: [u8; N],
    pub proven: [u8; N],
    pub cb: [u8; 64],
    pub cb2: [u8; 64],
    pub treasury: i64,
    pub rng: u64,
    pub ctx: u64,
    pub prev_ctx: u64,
    pub prev_x: u64,
    pub last_y: u64,
    pub t: u64,
    pub n_bet: u32,
    pub acc_bet: u64,
    pub births: u64,
    pub promotions: u64,
    pub low_margin: u64,
    pub acc_upd_bits: u64,
    pub params: LutParams,
    /// changed counters in the last update (dense vs sparse write choice)
    pub nchg: u32,
}

/// Three highest bits of the quotient n/d (n >= d > 0) as shift exponents; 3 shift-subtract steps.
#[inline(always)]
fn quot3(n: u64, d: u64) -> ([i32; 3], [i32; 3]) {
    let mut s = d.leading_zeros() as i32 - n.leading_zeros() as i32;
    if s < 0 || (d << s) > n {
        s -= 1;
    }
    let mut rem = n;
    let mut e = [0i32; 3];
    let mut m = [0i32; 3];
    for k in 0..3 {
        let b = s - k as i32;
        if b >= 0 && rem >= (d << b) {
            rem -= d << b;
            e[k] = b;
            m[k] = -1;
        }
    }
    (e, m)
}

/// bet * q >> 8 as a sum of <= 3 shifts. Wrapping like the NEON lanes: only agents that were
/// right keep the value, and for them it cannot overflow (bet * q <= bank << 8 < 2^31).
#[inline(always)]
fn pay3(b: i32, e: [i32; 3], m: [i32; 3]) -> i32 {
    ((b << e[0]) & m[0])
        .wrapping_add((b << e[1]) & m[1])
        .wrapping_add((b << e[2]) & m[2])
        >> 8
}

impl<const N: usize> LutMarket<N> {
    /// Initialise a zeroed market in place (no temporary copy of the struct).
    pub(crate) fn init(&mut self, seed: u64, params: LutParams) {
        assert!(N.is_power_of_two() && (128..=65536).contains(&N));
        self.params = params;
        self.rng = seed_state(seed ^ (1u64 << 40));
        for i in 0..N {
            let r = self.rnd();
            for k in 0..6 {
                self.pos[k][i] = ((r >> (6 * k)) & 63) as u8;
            }
            if params.win != 0 {
                for k in 2..6 {
                    self.pos[k][i] = 0;
                }
            }
            self.cap[i] = params.init_cap;
            self.hist[i] = params.newborn_hist;
        }
        self.treasury = (N as i64 * params.init_cap as i64) >> 2;
        for i in 0..N {
            self.refresh(i);
        }
    }

    #[inline(always)]
    fn rnd(&mut self) -> u64 {
        xs64(&mut self.rng)
    }

    /// Table index of agent i for context ctx.
    #[inline(always)]
    fn idx_of(&self, ctx: u64, i: usize) -> u8 {
        if self.params.win == 0 {
            let mut v = 0u8;
            for k in 0..6 {
                v |= (((ctx >> (self.pos[k][i] & 63)) & 1) as u8) << k;
            }
            v
        } else {
            let src2 = if self.params.win == 1 {
                self.prev_ctx
            } else {
                ctx
            };
            (((ctx.rotate_right(self.pos[0][i] as u32) & 7) << 3)
                | (src2.rotate_right(self.pos[1][i] as u32) & 7)) as u8
        }
    }

    /// Read-only inference: the same word `predict` would return, without touching state.
    /// Applies the pending (lazy) table changes on the fly.
    pub(crate) fn peek(&self, ctx: u64) -> u64 {
        let mut vb = [0i32; 64];
        let mut vp = [0i32; 64];
        let mut cnt = [0i32; 64];
        for i in 0..N {
            let c = self.chg[i] as u64;
            let o = self.idx[i] as u64;
            let sh = self.idx_of(ctx, i) as u64;
            let h = (((self.hi[i] ^ ((c & 1) << o)) >> sh) & 1) as i32;
            let l = (((self.lo[i] ^ (((c >> 1) & 1) << o)) >> sh) & 1) as i32;
            let sn = (((self.seen[i] | (((c >> 2) & 1) << o)) >> sh) & 1) as i32;
            let f = self.fl[i] as i32;
            let strong = 1 ^ h ^ l;
            let can = sn & f & (f >> 2) & 1;
            let b = self.bbase[i] & -can;
            let m = h - 1;
            let j = i & 63;
            vb[j] += ((b << strong) ^ m) - m;
            vp[j] += (((sn << strong) & !(-can)) ^ m) - m;
            cnt[j] += can;
        }
        let mut y = 0u64;
        for j in 0..64 {
            let v = if cnt[j] != 0 { vb[j] } else { vp[j] };
            y |= ((v > 0) as u64) << j;
        }
        y
    }

    #[inline]
    pub(crate) fn predict(&mut self, ctx: u64) -> u64 {
        self.ctx = ctx;
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if self.nchg >= WRITE_DENSE_MIN {
            self.write_dense();
        } else {
            self.write_pending();
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        self.write_pending();
        self.gather(ctx);
        self.read_bits();
        self.vote()
    }

    /// Lazy write of the last update's changes at the old idx.
    #[inline(always)]
    fn write_pending(&mut self) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        // SAFETY: g + 16 <= N (N is a multiple of 128); only agents with a nonzero chg are touched.
        unsafe {
            use core::arch::aarch64::*;
            // only changed agents: mask of nonzero chg per 16 -> nibble mask -> ctz
            let mut g = 0;
            while g < N {
                let c = vld1q_u8(self.chg.as_ptr().add(g));
                let nz = vtstq_u8(c, c);
                let mut m = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(
                    vreinterpretq_u16_u8(nz),
                )));
                while m != 0 {
                    let i = g + (m.trailing_zeros() >> 2) as usize;
                    m &= m - 1;
                    m &= !(0xFu64 << ((i - g) * 4));
                    self.apply_chg(i);
                }
                g += 16;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        for i in 0..N {
            if self.chg[i] != 0 {
                self.apply_chg(i);
            }
        }
    }

    #[inline(always)]
    fn apply_chg(&mut self, i: usize) {
        let c = self.chg[i] as u64;
        let o = self.idx[i] as u64;
        self.hi[i] ^= (c & 1) << o;
        self.lo[i] ^= ((c >> 1) & 1) << o;
        self.seen[i] |= ((c >> 2) & 1) << o;
        self.chg[i] = 0;
    }

    /// Dense NEON write: 2 agents per register (u64x2), branch-free changes via USHL.
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    #[inline(always)]
    fn write_dense(&mut self) {
        // SAFETY: every access is at g..g+16 with g + 16 <= N.
        unsafe {
            use core::arch::aarch64::*;
            let one = vdupq_n_u64(1);
            let mut g = 0;
            while g < N {
                let c8 = vld1q_u8(self.chg.as_ptr().add(g));
                let o8 = vld1q_u8(self.idx.as_ptr().add(g));
                let c16 = [vmovl_u8(vget_low_u8(c8)), vmovl_high_u8(c8)];
                let o16 = [vmovl_u8(vget_low_u8(o8)), vmovl_high_u8(o8)];
                for h in 0..2 {
                    let c32 = [vmovl_u16(vget_low_u16(c16[h])), vmovl_high_u16(c16[h])];
                    let o32 = [vmovl_u16(vget_low_u16(o16[h])), vmovl_high_u16(o16[h])];
                    for q in 0..2 {
                        let cs = [vmovl_u32(vget_low_u32(c32[q])), vmovl_high_u32(c32[q])];
                        let os = [vmovl_u32(vget_low_u32(o32[q])), vmovl_high_u32(o32[q])];
                        for r in 0..2 {
                            let i = g + h * 8 + q * 4 + r * 2;
                            let c = cs[r];
                            let o = vreinterpretq_s64_u64(os[r]);
                            let hp = self.hi.as_mut_ptr().add(i);
                            let lp = self.lo.as_mut_ptr().add(i);
                            let sp = self.seen.as_mut_ptr().add(i);
                            vst1q_u64(
                                hp,
                                veorq_u64(vld1q_u64(hp), vshlq_u64(vandq_u64(c, one), o)),
                            );
                            vst1q_u64(
                                lp,
                                veorq_u64(
                                    vld1q_u64(lp),
                                    vshlq_u64(vandq_u64(vshrq_n_u64::<1>(c), one), o),
                                ),
                            );
                            vst1q_u64(
                                sp,
                                vorrq_u64(
                                    vld1q_u64(sp),
                                    vshlq_u64(vandq_u64(vshrq_n_u64::<2>(c), one), o),
                                ),
                            );
                        }
                    }
                }
                vst1q_u8(self.chg.as_mut_ptr().add(g), vdupq_n_u8(0));
                g += 16;
            }
        }
    }

    /// idx[i] for the current context (NEON: TBL over a byte table of ctx, 16 agents at once).
    #[inline(always)]
    fn gather(&mut self, ctx: u64) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            let w = self.params.win != 0;
            if !w {
                for b in 0..64 {
                    self.cb[b] = ((ctx >> b) & 1) as u8;
                }
            } else {
                // windows: cb[r] = ((ctx >> r) & 7) << 3, cb2[r] = (src2 >> r) & 7 (rotating)
                let src2 = if self.params.win == 1 {
                    self.prev_ctx
                } else {
                    ctx
                };
                for r in 0..64 {
                    self.cb[r] = ((ctx.rotate_right(r as u32) & 7) << 3) as u8;
                    self.cb2[r] = (src2.rotate_right(r as u32) & 7) as u8;
                }
            }
            // SAFETY: i + 16 <= N; TBL returns 0 for out-of-range indices (pos is masked to 0..63).
            unsafe {
                use core::arch::aarch64::*;
                let t1 = vld1q_u8_x4(self.cb.as_ptr());
                let t2 = vld1q_u8_x4(self.cb2.as_ptr());
                let p = &self.pos;
                let mut i = 0;
                while i < N {
                    let ld = |k: usize| vld1q_u8(p[k].as_ptr().add(i));
                    let acc = if w {
                        vorrq_u8(vqtbl4q_u8(t1, ld(0)), vqtbl4q_u8(t2, ld(1)))
                    } else {
                        let mut a = vqtbl4q_u8(t1, ld(0));
                        a = vorrq_u8(a, vshlq_n_u8::<1>(vqtbl4q_u8(t1, ld(1))));
                        a = vorrq_u8(a, vshlq_n_u8::<2>(vqtbl4q_u8(t1, ld(2))));
                        a = vorrq_u8(a, vshlq_n_u8::<3>(vqtbl4q_u8(t1, ld(3))));
                        a = vorrq_u8(a, vshlq_n_u8::<4>(vqtbl4q_u8(t1, ld(4))));
                        vorrq_u8(a, vshlq_n_u8::<5>(vqtbl4q_u8(t1, ld(5))))
                    };
                    vst1q_u8(self.idx.as_mut_ptr().add(i), acc);
                    i += 16;
                }
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        for i in 0..N {
            self.idx[i] = self.idx_of(ctx, i);
        }
    }

    /// st[i] = bit idx[i] of hi | lo<<1 | seen<<2 | (fl&2)<<2.
    /// NEON: u64 tables of 16 agents = 128 B -> byte (8k + idx>>3) via TBL/TBX, bit via USHL.
    #[inline(always)]
    fn read_bits(&mut self) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        // SAFETY: each lane reads 16 agents' u64 tables (128 B) at i..i+16 with i + 16 <= N.
        unsafe {
            use core::arch::aarch64::*;
            const OFF: [u8; 16] = [
                0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120,
            ];
            let off = vld1q_u8(OFF.as_ptr());
            let seven = vdupq_n_u8(7);
            let one = vdupq_n_u8(1);
            let c64 = vdupq_n_u8(64);
            let mut i = 0;
            while i < N {
                let ix = vld1q_u8(self.idx.as_ptr().add(i));
                let bi = vaddq_u8(vshrq_n_u8::<3>(ix), off);
                let bj = vsubq_u8(bi, c64);
                let sh = vnegq_s8(vreinterpretq_s8_u8(vandq_u8(ix, seven)));
                let get = |a: *const u64| {
                    let p = a.add(i) as *const u8;
                    let t0 = vld1q_u8_x4(p);
                    let t1 = vld1q_u8_x4(p.add(64));
                    let b = vqtbx4q_u8(vqtbl4q_u8(t0, bi), t1, bj);
                    vandq_u8(vshlq_u8(b, sh), one)
                };
                let h = get(self.hi.as_ptr());
                let l = get(self.lo.as_ptr());
                let s = get(self.seen.as_ptr());
                let f = vshlq_n_u8::<2>(vandq_u8(vld1q_u8(self.fl.as_ptr().add(i)), vdupq_n_u8(2)));
                let v = vorrq_u8(
                    vorrq_u8(h, vshlq_n_u8::<1>(l)),
                    vorrq_u8(vshlq_n_u8::<2>(s), f),
                );
                vst1q_u8(self.st.as_mut_ptr().add(i), v);
                i += 16;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        for i in 0..N {
            let sh = (self.idx[i] & 63) as u64;
            self.st[i] = (((self.hi[i] >> sh) & 1)
                | ((self.lo[i] >> sh) & 1) << 1
                | ((self.seen[i] >> sh) & 1) << 2) as u8
                | (self.fl[i] & 2) << 2;
        }
    }

    /// Votes per bit: betting agents +-(bet << strong), the others a paper vote +-(1 << strong).
    /// Sign without multiply: (v ^ m) - m, m = h - 1 in {0, -1}.
    #[inline(always)]
    fn vote(&mut self) -> u64 {
        let mut vb = [0i32; 64];
        let mut tb = [0i32; 64];
        let mut vp = [0i32; 64];
        let mut cnt = [0i32; 64];
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        // SAFETY: all loads/stores are at i..i+16 (u8) or i+4q..i+4q+4 (i32) with i + 16 <= N.
        unsafe {
            use core::arch::aarch64::*;
            // lane of 16 output bits; accumulators stay in registers across all N/64 groups
            for g in 0..4 {
                let mut avb = [vdupq_n_s32(0); 4];
                let mut avt = [vdupq_n_s32(0); 4];
                let mut avp = vdupq_n_s8(0);
                let mut acn = vdupq_n_u8(0);
                for k in 0..N / 64 {
                    let i = k * 64 + g * 16;
                    let v = vld1q_u8(self.st.as_ptr().add(i));
                    let f = vld1q_u8(self.fl.as_ptr().add(i));
                    let one = vdupq_n_u8(1);
                    let h = vandq_u8(v, one);
                    let l = vandq_u8(vshrq_n_u8::<1>(v), one);
                    let sn = vandq_u8(vshrq_n_u8::<2>(v), one);
                    let strong = veorq_u8(veorq_u8(h, l), one);
                    let can = vandq_u8(vandq_u8(sn, f), vshrq_n_u8::<2>(f));
                    let can = vandq_u8(can, one);
                    let canm = vnegq_s8(vreinterpretq_s8_u8(can));
                    let m8 = vsubq_s8(vreinterpretq_s8_u8(h), vdupq_n_s8(1));
                    let pv = vbicq_s8(
                        vreinterpretq_s8_u8(vshlq_u8(sn, vreinterpretq_s8_u8(strong))),
                        canm,
                    );
                    avp = vaddq_s8(avp, vsubq_s8(veorq_s8(pv, m8), m8));
                    acn = vaddq_u8(acn, can);
                    let st8 = vreinterpretq_s8_u8(strong);
                    let w16 = [vmovl_s8(vget_low_s8(canm)), vmovl_high_s8(canm)];
                    let s16 = [vmovl_s8(vget_low_s8(st8)), vmovl_high_s8(st8)];
                    let m16 = [vmovl_s8(vget_low_s8(m8)), vmovl_high_s8(m8)];
                    for q in 0..4 {
                        let (hh, lo_) = (q >> 1, q & 1);
                        let pick = |x: int16x8_t| {
                            if lo_ == 0 {
                                vmovl_s16(vget_low_s16(x))
                            } else {
                                vmovl_high_s16(x)
                            }
                        };
                        let c32 = pick(w16[hh]);
                        let s32 = pick(s16[hh]);
                        let m32 = pick(m16[hh]);
                        let bp = self.bbase.as_ptr().add(i + 4 * q);
                        let b = vandq_s32(vld1q_s32(bp), c32);
                        vst1q_s32(self.bet.as_mut_ptr().add(i + 4 * q), b);
                        let w = vshlq_s32(b, s32);
                        avb[q] = vaddq_s32(avb[q], vsubq_s32(veorq_s32(w, m32), m32));
                        avt[q] = vaddq_s32(avt[q], w);
                    }
                }
                for q in 0..4 {
                    vst1q_s32(vb.as_mut_ptr().add(g * 16 + 4 * q), avb[q]);
                    vst1q_s32(tb.as_mut_ptr().add(g * 16 + 4 * q), avt[q]);
                }
                let p16 = [vmovl_s8(vget_low_s8(avp)), vmovl_high_s8(avp)];
                let c16 = [vmovl_u8(vget_low_u8(acn)), vmovl_high_u8(acn)];
                for hh in 0..2 {
                    vst1q_s32(
                        vp.as_mut_ptr().add(g * 16 + 8 * hh),
                        vmovl_s16(vget_low_s16(p16[hh])),
                    );
                    vst1q_s32(
                        vp.as_mut_ptr().add(g * 16 + 8 * hh + 4),
                        vmovl_high_s16(p16[hh]),
                    );
                    vst1q_s32(
                        cnt.as_mut_ptr().add(g * 16 + 8 * hh),
                        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c16[hh]))),
                    );
                    vst1q_s32(
                        cnt.as_mut_ptr().add(g * 16 + 8 * hh + 4),
                        vreinterpretq_s32_u32(vmovl_high_u16(c16[hh])),
                    );
                }
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        for i in 0..N {
            let v = self.st[i] as i32;
            let f = self.fl[i] as i32;
            let h = v & 1;
            let l = (v >> 1) & 1;
            let sn = (v >> 2) & 1;
            let strong = 1 ^ h ^ l;
            let can = sn & f & (f >> 2) & 1;
            let b = self.bbase[i] & -can;
            self.bet[i] = b;
            let m = h - 1;
            let j = i & 63;
            vb[j] += ((b << strong) ^ m) - m;
            tb[j] += b << strong;
            vp[j] += (((sn << strong) & !(-can)) ^ m) - m;
            cnt[j] += can;
        }
        let mut y = 0u64;
        let mut nb = 0u32;
        let mut low = 0u64;
        let ms = self.params.margin_shift;
        for j in 0..64 {
            let v = if cnt[j] != 0 { vb[j] } else { vp[j] };
            y |= ((v > 0) as u64) << j;
            nb += cnt[j] as u32;
            // low margin: no betting agent, or |sum| < sum|.| >> ms
            low |= ((cnt[j] == 0 || vb[j].abs() < (tb[j] >> ms)) as u64) << j;
        }
        self.low_margin = low;
        self.n_bet = nb;
        self.acc_bet += nb as u64;
        self.last_y = y;
        y
    }

    #[inline]
    pub(crate) fn update(&mut self, x: u64) {
        let p = self.params;

        // (1) u8 lane: correctness, score, counter changes
        let mut nchg = 0u32;
        for i in 0..N {
            let t = ((x >> (i & 63)) & 1) as u8;
            let v = self.st[i];
            let h = v & 1;
            let l = (v >> 1) & 1;
            let sn = (v >> 2) & 1;
            let e = (v >> 3) & 1;
            let c = !(h ^ t) & sn & 1;
            self.corr[i] = c;
            let cm = c.wrapping_neg();
            let sm = sn.wrapping_neg();
            let sc0 = self.score[i];
            let ns = (sc0.saturating_add(1) & cm) | (sc0.saturating_sub(4) & !cm);
            let sc = (ns & sm) | (sc0 & !sm);
            self.score[i] = sc;
            self.proven[i] |= (sc >= 160) as u8;
            // 2-bit saturating counter: t=1 -> +1, t=0 -> -1; new entry -> strongly t
            let tm = t.wrapping_neg();
            let nh0 = ((h | l) & tm) | (h & l & !tm);
            let nl0 = ((!l | h) & tm) | (h & !l & !tm);
            let nh = ((nh0 & sm) | (t & !sm)) & 1;
            let nl = ((nl0 & sm) | (!t & !sm)) & 1;
            let cj = ((nh ^ h) & e) | (((nl ^ l) & e) << 1) | ((e & (1 ^ sn)) << 2);
            self.chg[i] = cj;
            nchg += (cj != 0) as u32;
        }
        self.nchg = nchg;
        // (2) u16 lane: history, age; the vault (slots < vend) is read-only
        let vend = self.vault_end();
        let freeze_off = !p.freeze as u8;
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        // SAFETY: loads/stores at i..i+8 with i + 8 <= N.
        unsafe {
            use core::arch::aarch64::*;
            let one8 = vdup_n_u8(1);
            let cmin = vdupq_n_u16(p.conf_min as u16);
            let lage = vdupq_n_u16(p.learn_age);
            let fo = vdup_n_u8(freeze_off);
            let mut i = 0;
            while i < N {
                let v = vld1_u8(self.st.as_ptr().add(i));
                let sn = vmovl_u8(vand_u8(vshr_n_u8::<2>(v), one8));
                let ev = vmovl_u8(vand_u8(vshr_n_u8::<3>(v), one8));
                let c = vmovl_u8(vld1_u8(self.corr.as_ptr().add(i)));
                let h0 = vld1q_u16(self.hist.as_ptr().add(i));
                let hs = vorrq_u16(vshlq_n_u16::<1>(h0), c);
                let sm = vtstq_u16(sn, sn);
                let h = vbslq_u16(sm, hs, h0);
                vst1q_u16(self.hist.as_mut_ptr().add(i), h);
                let age = vqaddq_u16(vld1q_u16(self.age.as_ptr().add(i)), ev);
                vst1q_u16(self.age.as_mut_ptr().add(i), age);
                let pc = vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u16(h)));
                let conf = vmovn_u16(vandq_u16(vcgeq_u16(pc, cmin), vdupq_n_u16(1)));
                let young = vmovn_u16(vandq_u16(vcltq_u16(age, lage), vdupq_n_u16(1)));
                let wr = vdup_n_u8(((i >= vend) as u8).wrapping_neg());
                let e = vand_u8(vorr_u8(vorr_u8(young, conf), fo), wr);
                let f0 = vld1_u8(self.fl.as_ptr().add(i));
                let f = vorr_u8(vorr_u8(conf, vshl_n_u8::<1>(e)), vand_u8(f0, vdup_n_u8(4)));
                vst1_u8(self.fl.as_mut_ptr().add(i), f);
                i += 8;
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        for i in 0..N {
            let v = self.st[i];
            let sn = ((v >> 2) & 1) as u16;
            let hs = (self.hist[i] << 1) | self.corr[i] as u16;
            let sm = sn.wrapping_neg();
            self.hist[i] = (hs & sm) | (self.hist[i] & !sm);
            self.age[i] = self.age[i].saturating_add(((v >> 3) & 1) as u16);
            let conf = (self.hist[i].count_ones() >= p.conf_min) as u8;
            let e = ((self.age[i] < p.learn_age) as u8 | conf | freeze_off) & (i >= vend) as u8;
            self.fl[i] = conf | e << 1 | (self.fl[i] & 4);
        }
        if p.sparse && (p.full_log2 == 0 || (self.t & ((1u64 << p.full_log2) - 1)) != 0) {
            self.settle_sparse(x);
            self.evolve(x);
            return;
        }
        // (3) i32 lane: bets -> bank of each bit
        let mut bank = [0i32; 64];
        let mut wsum = [0i32; 64];
        for i in 0..N {
            let j = i & 63;
            let b = self.bet[i];
            self.cap[i] -= b;
            bank[j] += b;
            wsum[j] += b & -(self.corr[i] as i32);
        }
        // (4) table writes happen lazily in the next predict
        // payout rate per bit: q ~ bank/wsum in q8, truncated to the 3 highest ones
        let mut qe = [[0i32; 3]; 64];
        let mut qm = [[0i32; 3]; 64];
        for j in 0..64 {
            if bank[j] == 0 {
                continue;
            }
            if wsum[j] == 0 {
                self.treasury += bank[j] as i64;
                continue;
            }
            (qe[j], qm[j]) = quot3((bank[j] as u64) << 8, wsum[j] as u64);
        }
        // (5) payout: bet*q >> 8 as a sum of <= 3 shifts; new bet base
        let mut paid = [0i32; 64];
        let bs = p.bet_shift;
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        // SAFETY: i32 loads/stores at i..i+4 with i + 4 <= N.
        unsafe {
            use core::arch::aarch64::*;
            let mut qa = [0i32; 64];
            let mut qb = [0i32; 64];
            let mut qc = [0i32; 64];
            let mut ma = [0i32; 64];
            let mut mb = [0i32; 64];
            let mut mc = [0i32; 64];
            for j in 0..64 {
                [qa[j], qb[j], qc[j]] = qe[j];
                [ma[j], mb[j], mc[j]] = qm[j];
            }
            let zero = vdupq_n_s32(0);
            let one = vdupq_n_s32(1);
            let nbs = vdupq_n_s32(-(bs as i32));
            for g in 0..16 {
                // 4 output bits j = 4g..4g+3 over all N/64 groups
                let j = 4 * g;
                let a = vld1q_s32(qa.as_ptr().add(j));
                let bq = vld1q_s32(qb.as_ptr().add(j));
                let cq = vld1q_s32(qc.as_ptr().add(j));
                let am = vld1q_s32(ma.as_ptr().add(j));
                let bm = vld1q_s32(mb.as_ptr().add(j));
                let cm = vld1q_s32(mc.as_ptr().add(j));
                let mut acc = zero;
                for k in 0..N / 64 {
                    let i = k * 64 + j;
                    let b = vld1q_s32(self.bet.as_ptr().add(i));
                    let cr = &self.corr[i..i + 4];
                    let cm32 = vnegq_s32(vld1q_s32(
                        [cr[0] as i32, cr[1] as i32, cr[2] as i32, cr[3] as i32].as_ptr(),
                    ));
                    let s = vaddq_s32(
                        vaddq_s32(
                            vandq_s32(vshlq_s32(b, a), am),
                            vandq_s32(vshlq_s32(b, bq), bm),
                        ),
                        vandq_s32(vshlq_s32(b, cq), cm),
                    );
                    let pay = vandq_s32(vshrq_n_s32::<8>(s), cm32);
                    let c = vaddq_s32(vld1q_s32(self.cap.as_ptr().add(i)), pay);
                    vst1q_s32(self.cap.as_mut_ptr().add(i), c);
                    acc = vaddq_s32(acc, pay);
                    let alive = vcgtq_s32(c, zero);
                    let bbv = vandq_s32(
                        vaddq_s32(vshlq_s32(c, nbs), one),
                        vreinterpretq_s32_u32(alive),
                    );
                    vst1q_s32(self.bbase.as_mut_ptr().add(i), bbv);
                    let al: [u16; 4] = core::mem::transmute(vmovn_u32(alive));
                    let fl = &mut self.fl[i..i + 4];
                    for q in 0..4 {
                        fl[q] = (fl[q] & 3) | ((al[q] & 4) as u8);
                    }
                }
                vst1q_s32(paid.as_mut_ptr().add(j), acc);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        for i in 0..N {
            let j = i & 63;
            let pay = pay3(self.bet[i], qe[j], qm[j]) & -(self.corr[i] as i32);
            let c = self.cap[i] + pay;
            self.cap[i] = c;
            paid[j] += pay;
            self.bbase[i] = ((c >> bs) + 1) & -((c > 0) as i32);
            self.fl[i] = (self.fl[i] & 3) | ((c > 0) as u8) << 2;
        }
        for j in 0..64 {
            if wsum[j] != 0 {
                self.treasury += (bank[j] - paid[j]) as i64;
            }
        }

        self.evolve(x);
    }

    fn evolve(&mut self, x: u64) {
        let p = self.params;
        self.t += 1;
        let err = x ^ self.last_y;
        let shift = if p.shift_hint && p.spawn_per_step > 0 {
            best_shift(self.prev_ctx, self.prev_x, self.ctx, x)
        } else {
            0
        };
        for _ in 0..p.spawn_per_step {
            self.spawn(err, shift);
        }
        if (self.t & ((1 << p.repl_log2) - 1)) == 0 {
            // parent = richest in the group of bit j (cycling over bits): N/64 compares instead of N
            let j = ((self.t >> p.repl_log2) & 63) as usize;
            let mut par = j;
            for k in 1..N / 64 {
                let i = k * 64 + j;
                if self.cap[i] > self.cap[par] {
                    par = i;
                }
            }
            if self.cap[par] >= p.repl_min {
                self.replicate(par);
            }
        }
        if p.vault_log2 > 0 && (self.t & 3) == 2 {
            self.promote(((self.t >> 2) & 63) as usize);
        }
        self.prev_ctx = self.ctx;
        self.prev_x = x;
    }

    /// Event-driven settlement: money moves only on bits of the update mask
    /// (LUT error | low margin | 1 round-robin bit). History, score and tables are still
    /// updated densely, so agent confidence is not biased towards errors.
    fn settle_sparse(&mut self, x: u64) {
        let mut mask = (x ^ self.last_y) | self.low_margin | (1u64 << (self.t & 63));
        self.acc_upd_bits += mask.count_ones() as u64;
        let kn = N / 64;
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mut bank = 0i32;
            let mut wsum = 0i32;
            for k in 0..kn {
                let i = k * 64 + j;
                let b = self.bet[i];
                self.cap[i] -= b;
                bank += b;
                wsum += b & -(self.corr[i] as i32);
            }
            if bank == 0 {
                continue;
            }
            if wsum == 0 {
                self.treasury += bank as i64;
                for k in 0..kn {
                    self.refresh_bet(k * 64 + j);
                }
                continue;
            }
            let (e, m) = quot3((bank as u64) << 8, wsum as u64);
            let mut paid = 0i32;
            for k in 0..kn {
                let i = k * 64 + j;
                let pay = pay3(self.bet[i], e, m) & -(self.corr[i] as i32);
                self.cap[i] += pay;
                paid += pay;
                self.refresh_bet(i);
            }
            self.treasury += (bank - paid) as i64;
        }
    }

    #[inline(always)]
    fn refresh_bet(&mut self, i: usize) {
        let c = self.cap[i];
        self.bbase[i] = ((c >> self.params.bet_shift) + 1) & -((c > 0) as i32);
        self.fl[i] = (self.fl[i] & 3) | ((c > 0) as u8) << 2;
    }

    /// LTM Vault: the best proven agent of the working pool of bit j replaces an unproven
    /// vault slot. `proven` is permanent, so a proven vault agent is never evicted.
    fn promote(&mut self, j: usize) {
        let kn = N / 64;
        let vault = kn >> self.params.vault_log2;
        let mut cand = usize::MAX;
        for k in vault..kn {
            let i = k * 64 + j;
            if self.proven[i] != 0 && (cand == usize::MAX || self.score[i] > self.score[cand]) {
                cand = i;
            }
        }
        if cand == usize::MAX {
            return;
        }
        for k in 0..vault {
            let v = k * 64 + j;
            if self.proven[v] == 0 {
                self.swap_agents(v, cand);
                self.refresh(v);
                self.refresh(cand);
                self.promotions += 1;
                return;
            }
        }
    }

    /// End of the vault: slots i < vault_end are LTM (table locked, slot never overwritten).
    #[inline(always)]
    pub(crate) fn vault_end(&self) -> usize {
        if self.params.vault_log2 > 0 {
            ((N / 64) >> self.params.vault_log2) * 64
        } else {
            0
        }
    }

    /// Vault slots that hold a proven (locked) agent.
    pub(crate) fn vault_locked(&self) -> u32 {
        self.proven[..self.vault_end()]
            .iter()
            .filter(|&&p| p != 0)
            .count() as u32
    }

    fn swap_agents(&mut self, a: usize, b: usize) {
        self.hi.swap(a, b);
        self.lo.swap(a, b);
        self.seen.swap(a, b);
        self.cap.swap(a, b);
        self.bet.swap(a, b);
        self.bbase.swap(a, b);
        self.hist.swap(a, b);
        self.age.swap(a, b);
        for k in 0..6 {
            self.pos[k].swap(a, b);
        }
        self.idx.swap(a, b);
        self.st.swap(a, b);
        self.chg.swap(a, b);
        self.corr.swap(a, b);
        self.fl.swap(a, b);
        self.score.swap(a, b);
        self.proven.swap(a, b);
    }

    /// Slot tournament in the group of bit j: lowest key of 4 random slots.
    fn pick_victim(&mut self, j: usize, avoid: usize) -> usize {
        let p = self.params;
        let kn = N / 64;
        let vault = if p.vault_log2 > 0 {
            kn >> p.vault_log2
        } else {
            0
        };
        let mut best = usize::MAX;
        let mut bk = i32::MAX;
        for _ in 0..4 {
            let mut k = (self.rnd() as usize) & (kn - 1);
            if k < vault {
                k += vault; // the vault (low slots of a bit) is never overwritten
            }
            let i = k * 64 + j;
            if i == avoid {
                continue;
            }
            let idle = self.age[i] >= p.learn_age && self.hist[i].count_ones() < p.conf_min;
            let prot = if p.protect_proven && self.proven[i] != 0 {
                p.init_cap << 2
            } else {
                0
            };
            let key = self.cap[i] + prot
                - if idle && prot == 0 {
                    p.init_cap >> 1
                } else {
                    0
                };
            if key < bk {
                bk = key;
                best = i;
            }
        }
        best
    }

    /// Recompute derived flags of an agent after a change outside the main loops.
    fn refresh(&mut self, i: usize) {
        let p = self.params;
        let conf = (self.hist[i].count_ones() >= p.conf_min) as u8;
        let e = ((self.age[i] < p.learn_age) as u8 | conf | !p.freeze as u8)
            & (i >= self.vault_end()) as u8;
        self.fl[i] = conf | e << 1 | ((self.cap[i] > 0) as u8) << 2;
        let c = self.cap[i];
        self.bbase[i] = ((c >> p.bet_shift) + 1) & -((c > 0) as i32);
    }

    fn reset_agent(&mut self, v: usize, pos: [u8; 6], endow: i32) {
        self.treasury += self.cap[v].max(0) as i64 - endow as i64;
        for (k, &pk) in pos.iter().enumerate() {
            self.pos[k][v] = pk;
        }
        self.hi[v] = 0;
        self.lo[v] = 0;
        self.seen[v] = 0;
        self.age[v] = 0;
        self.hist[v] = self.params.newborn_hist;
        self.proven[v] = 0;
        self.score[v] = 0;
        self.cap[v] = endow;
        self.chg[v] = 0;
        self.births += 1;
        self.refresh(v);
    }

    fn spawn(&mut self, err: u64, shift: u32) {
        let p = self.params;
        let r = self.rnd();
        let j = if err != 0 {
            // random wrong bit without division: first one after a random rotation
            let rot = (r & 63) as u32;
            ((err.rotate_right(rot).trailing_zeros() + rot) & 63) as usize
        } else {
            (r & 63) as usize
        };
        let v = self.pick_victim(j, usize::MAX);
        if v == usize::MAX {
            return;
        }
        let endow = (self.treasury + self.cap[v].max(0) as i64).min(p.init_cap as i64);
        if endow < 8 {
            return;
        }
        let r2 = self.rnd();
        let mut pos = [0u8; 6];
        for (k, pk) in pos.iter_mut().enumerate() {
            *pk = ((r2 >> (6 * k)) & 63) as u8;
        }
        if p.win != 0 {
            pos[2..].fill(0);
        }
        if p.elite_inputs && (r >> 32) & 1 == 0 {
            let mut e = j;
            for kk in 1..N / 64 {
                let i = kk * 64 + j;
                if self.cap[i] > self.cap[e] {
                    e = i;
                }
            }
            if p.win != 0 {
                pos[1] = self.pos[1][e];
            } else {
                let o = if p.infl_elite { self.infl_order(e) } else { [0, 1, 2, 3, 4, 5] };
                for (k, pk) in pos.iter_mut().enumerate().take(3) {
                    *pk = self.pos[o[k]][e];
                }
            }
        }
        if p.shift_hint && (r >> 33) & 1 == 0 {
            if p.win != 0 {
                // window [j-s-1, j-s+1] of the current ctx; the other window stays random/elite
                pos[0] = ((j as u32 + 127 - shift) & 63) as u8;
            } else {
                pos[5] = ((j as u32 + 64 - shift) & 63) as u8;
            }
        }
        self.reset_agent(v, pos, endow as i32);
    }

    /// Boolean influence of input k on agent i's learned table: number of cell pairs that
    /// differ only in index bit k (both seen) and predict a different output.
    #[inline]
    fn influence(&self, i: usize) -> [u32; 6] {
        const M: [u64; 6] = [
            0x5555_5555_5555_5555,
            0x3333_3333_3333_3333,
            0x0F0F_0F0F_0F0F_0F0F,
            0x00FF_00FF_00FF_00FF,
            0x0000_FFFF_0000_FFFF,
            0x0000_0000_FFFF_FFFF,
        ];
        let (h, sn) = (self.hi[i], self.seen[i]);
        let mut r = [0u32; 6];
        for (k, rk) in r.iter_mut().enumerate() {
            let s = 1u32 << k;
            *rk = ((h ^ (h >> s)) & sn & (sn >> s) & M[k]).count_ones();
        }
        r
    }

    /// Agent i's inputs, most influential first (stable insertion sort, no allocation).
    #[inline]
    fn infl_order(&self, i: usize) -> [usize; 6] {
        let f = self.influence(i);
        let mut o = [0usize, 1, 2, 3, 4, 5];
        for a in 1..6 {
            let mut b = a;
            while b > 0 && f[o[b - 1]] < f[o[b]] {
                o.swap(b - 1, b);
                b -= 1;
            }
        }
        o
    }

    fn replicate(&mut self, par: usize) {
        let j = par & 63;
        let v = self.pick_victim(j, par);
        if v == usize::MAX || v == par {
            return;
        }
        let fee = self.cap[par] >> 2;
        self.cap[par] -= fee;
        self.refresh(par);
        self.treasury += fee as i64;
        let r = self.rnd();
        let mut pos = [0u8; 6];
        for (k, pk) in pos.iter_mut().enumerate() {
            *pk = self.pos[k][par];
        }
        if self.params.win != 0 {
            // window mutation: shift by +-1 or a new random rotation
            let k = (r & 1) as usize;
            pos[k] = match (r >> 1) & 3 {
                0 => pos[k].wrapping_add(1) & 63,
                1 => pos[k].wrapping_sub(1) & 63,
                _ => ((r >> 8) & 63) as u8,
            };
        } else {
            pos[[0, 1, 2, 3, 4, 5, 0, 5][(r & 7) as usize]] = ((r >> 8) & 63) as u8;
        }
        self.reset_agent(v, pos, fee);
    }

    #[cfg(test)]
    pub(crate) fn total_money(&self) -> i64 {
        self.cap.iter().map(|&c| c.max(0) as i64).sum::<i64>() + self.treasury
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::{logic_rule, zeroed};

    /// Table of agent i with the pending (lazy) change applied.
    fn eff(m: &LutMarket<512>, i: usize) -> (u64, u64, u64) {
        let (c, o) = (m.chg[i] as u64, m.idx[i] as u64);
        (
            m.hi[i] ^ ((c & 1) << o),
            m.lo[i] ^ (((c >> 1) & 1) << o),
            m.seen[i] | (((c >> 2) & 1) << o),
        )
    }

    #[test]
    fn lut_money_conserved_and_peek_matches() {
        let d = LutParams::DEFAULT;
        for p in [
            d,
            LutParams { sparse: true, ..d },
            LutParams {
                sparse: true,
                vault_log2: 2,
                ..d
            },
            LutParams { win: 2, ..d },
        ] {
            let mut m = zeroed::<LutMarket<512>>();
            m.init(1, p);
            let m0 = m.total_money();
            let mut r = seed_state(3);
            let mut ctx = xs64(&mut r);
            for _ in 0..3_000 {
                let x = ctx.rotate_left(7)
                    ^ (ctx.rotate_left(3) & ctx.rotate_left(9))
                    ^ (xs64(&mut r) & 0xF);
                let y0 = m.peek(ctx);
                assert_eq!(y0, m.predict(ctx));
                m.update(x);
                ctx = x;
                assert_eq!(m.total_money(), m0);
            }
        }
    }

    /// LTM Vault: locked agents keep their tables through a foreign regime, and the vault
    /// lowers the error right after returning to the first regime (anti-forgetting).
    #[test]
    fn ltm_vault_protects_against_forgetting() {
        let mut ret_err = [0u64; 2];
        for (vi, vault_log2) in [0u32, 2].into_iter().enumerate() {
            for seed in 1..=3u64 {
                let mut m = zeroed::<LutMarket<512>>();
                m.init(
                    seed,
                    LutParams {
                        vault_log2,
                        ..LutParams::DEFAULT
                    },
                );
                let mut r = seed_state(seed ^ 0xA11CE);
                let mut ctx = xs64(&mut r);
                let mut locked = [((0u64, 0u64, 0u64), 0usize); 128];
                let mut nlocked = 0;
                for t in 0..30_000usize {
                    let regime_b = (10_000..20_000).contains(&t);
                    let x = logic_rule(ctx, regime_b, seed, xs64(&mut r));
                    let y = m.predict(ctx);
                    m.update(x);
                    if (20_000..20_500).contains(&t) {
                        ret_err[vi] += (x ^ y).count_ones() as u64;
                    }
                    if vault_log2 > 0 && t == 9_999 {
                        // snapshot of locked agents at the end of regime A
                        for i in 0..m.vault_end() {
                            if m.proven[i] != 0 {
                                locked[nlocked] = (eff(&m, i), i);
                                nlocked += 1;
                            }
                        }
                        assert!(nlocked > 0, "vault empty after regime A");
                    }
                    ctx = x;
                }
                for &(tab, i) in &locked[..nlocked] {
                    // the locked slot still holds the same agent with the same (read-only) table
                    assert_eq!(m.proven[i], 1);
                    assert_eq!(eff(&m, i), tab, "slot {i}");
                }
                if vault_log2 > 0 {
                    assert!(m.vault_locked() as usize >= nlocked);
                }
            }
        }
        assert!(
            ret_err[1] < ret_err[0],
            "return error with vault {} vs without {}",
            ret_err[1],
            ret_err[0]
        );
    }
}
