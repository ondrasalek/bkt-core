//! BKT population (v2 rules): N agents in a struct-of-arrays layout.
//!
//! Agent rule: `x_hat = (rotl(ctx, shift) & rand) ^ rxor`, active when
//! `popcnt((ctx ^ trig) & mask) <= tol`. Agents bet capital on their prediction; the bank is
//! redistributed by whole-word compression error `popcnt(x ^ x_hat)`. Bankrupt agents are
//! replaced by "covering" agents born to explain the current observation, rich agents replicate
//! with 1-2 bit mutations.
//!
//! Hot loop: XOR/AND/OR/NOT, shifts/rotations, integer add/sub, compares and `count_ones`.
//! No floats, no multiply/divide, no allocation. The only multiply is inside the xorshift64*
//! PRNG, which only evolution calls.

use crate::rng::{seed_state, xs64};

/// Bit planes of the vertical (bit-sliced) vote counter.
pub(crate) const PLANES: usize = 32;
/// Ring capacity of bankrupt slots waiting for reuse.
pub(crate) const FREE_CAP: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    /// bet = (capital >> bet_shift) + 1
    pub bet_shift: u32,
    /// Paper trading: an agent bets only with >= conf_min hits in its last 8 activations.
    pub paper_trading: bool,
    pub conf_min: u32,
    /// Hit = err <= market_ema * (1 + 2^-hit_slack)
    pub hit_slack: u32,
    /// Absolute cap of a hit in bits.
    pub hit_cap: u32,
    pub init_cap: i32,
    /// Replication every 2^repl_log2 steps.
    pub repl_log2: u32,
    pub repl_min: i32,
    /// Covering: birth of an agent tailored to the current observation.
    pub covering: bool,
    pub cover_min_betters: u32,
    pub cover_explore_log2: u32,
    /// Cap of the vote weight (log2).
    pub max_level: u32,
    /// Hit history of a newborn (popcount = initial confidence).
    pub newborn_hist: u8,
    /// v1 settlement: payout rate rounded down to a power of two.
    pub payout_pow2: bool,
    /// Cap of active agents per step (0 = none); the scan starts at a rotating word.
    pub max_active: u32,
}

impl Params {
    pub const DEFAULT: Self = Self {
        bet_shift: 4,
        paper_trading: true,
        conf_min: 5,
        hit_slack: 1,
        hit_cap: 24,
        init_cap: 256,
        repl_log2: 2,
        repl_min: 1024,
        covering: true,
        cover_min_betters: 16,
        cover_explore_log2: 4,
        max_level: 20,
        newborn_hist: 0x0F,
        payout_pow2: false,
        max_active: 0,
    };
}

/// Whole market in one 128 B aligned container (Apple Silicon cache line). Widest fields first,
/// so every SoA array starts on a 128 B boundary for N a multiple of 128.
///
/// All fields are integers, bools or arrays of them: the all-zero bit pattern is a valid value,
/// which `BktEngine::init_in_place` relies on.
#[repr(C, align(128))]
pub(crate) struct Market<const N: usize> {
    // ---- agent state (SoA) ----
    pub mask: [u64; N],
    pub trig: [u64; N],
    pub rxor: [u64; N],
    pub rand: [u64; N],
    // ---- scratch for active agents (fixed size, no allocation; not part of the snapshot) ----
    pub act_pred: [u64; N],
    pub planes: [u64; PLANES],
    pub cap: [i32; N],
    pub act_bet: [u32; N],
    pub act_idx: [u16; N],
    pub free: [u16; FREE_CAP],
    pub shift: [u8; N],
    pub hist: [u8; N],
    pub tol: [u8; N],
    pub act_err: [u8; N],
    // ---- scalars ----
    pub treasury: i64,
    pub rng: u64,
    pub ctx: u64,
    pub prev_ctx: u64,
    pub prev_x: u64,
    pub last_y: u64,
    pub t: u64,
    pub ema_q8: i32,
    pub n_free: u32,
    pub n_act: u32,
    pub n_bet: u32,
    pub births_cover: u64,
    pub births_repl: u64,
    pub bankruptcies: u64,
    pub acc_act: u64,
    pub acc_bet: u64,
    pub params: Params,
}

#[inline(always)]
fn vote_add(planes: &mut [u64; PLANES], pred: u64, level: usize) {
    // ripple-carry add of 64 one-bit values at once into plane `level`
    let mut c = pred;
    let mut p = level;
    while c != 0 && p < PLANES {
        let t = planes[p] & c;
        planes[p] ^= c;
        c = t;
        p += 1;
    }
}

/// Bit-sliced comparator: for each of the 64 bits, 1 when the counter > k.
#[inline(always)]
pub(crate) fn majority(planes: &[u64; PLANES], k: u32) -> u64 {
    let mut gt = 0u64;
    let mut eq = !0u64;
    let mut p = PLANES;
    while p > 0 {
        p -= 1;
        let pl = planes[p];
        let kb = 0u64.wrapping_sub(((k >> p) & 1) as u64);
        gt |= eq & pl & !kb;
        eq &= !(pl ^ kb);
    }
    gt
}

impl<const N: usize> Market<N> {
    /// Initialise a zeroed market in place (no temporary copy of the struct).
    pub(crate) fn init(&mut self, seed: u64, params: Params) {
        assert!(N.is_power_of_two() && (128..=65536).contains(&N));
        self.params = params;
        self.rng = seed_state(seed);
        self.ema_q8 = 32 << 8;
        // random initial population: the market starts "dumb"
        for i in 0..N {
            let a = self.rnd();
            let b = self.rnd();
            let c = self.rnd();
            self.mask[i] = a & b & c; // density ~1/8
            self.trig[i] = self.rnd() & self.mask[i];
            self.rxor[i] = self.rnd();
            self.rand[i] = if self.rnd() & 1 == 0 { !0 } else { 0 };
            self.shift[i] = (self.rnd() & 63) as u8;
            self.cap[i] = params.init_cap;
            self.hist[i] = params.newborn_hist;
        }
        self.treasury = (N as i64 * params.init_cap as i64) >> 2;
    }

    #[inline(always)]
    fn rnd(&mut self) -> u64 {
        xs64(&mut self.rng)
    }

    /// Bitmap of active agents base..base+64: popcnt((ctx ^ trig) & mask) <= tol && cap > 0.
    #[inline(always)]
    fn scan_word(&self, ctx: u64, base: usize) -> u64 {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            // SAFETY: base + 64 <= N for every caller (base = w * 64, w < N / 64).
            unsafe { self.scan_word_neon(ctx, base) }
        }
        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        {
            let mut bits = 0u64;
            for j in 0..64 {
                let i = base + j;
                let hit = (((ctx ^ self.trig[i]) & self.mask[i]).count_ones()
                    <= self.tol[i] as u32)
                    & (self.cap[i] > 0);
                bits |= (hit as u64) << j;
            }
            bits
        }
    }

    /// NEON: 16 agents per group. CNT per byte, 3x pairwise add (ADDP) = 16 popcounts in one
    /// register, compare with tol (CMHS), alive from cap (CMGT + XTN), bit mask via AND + ADDV.
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    #[inline(always)]
    unsafe fn scan_word_neon(&self, ctx: u64, base: usize) -> u64 {
        use core::arch::aarch64::*;
        const W: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let wv = vld1q_u8(W.as_ptr());
        let cv = vdupq_n_u64(ctx);
        let tp = self.trig.as_ptr().add(base);
        let mp = self.mask.as_ptr().add(base);
        let lp = self.tol.as_ptr().add(base);
        let kp = self.cap.as_ptr().add(base);
        let mut out = 0u64;
        for g in 0..4 {
            let o = g * 16;
            let mut a = [vdupq_n_u8(0); 8];
            for k in 0..8 {
                let t = vld1q_u64(tp.add(o + 2 * k));
                let m = vld1q_u64(mp.add(o + 2 * k));
                a[k] = vcntq_u8(vreinterpretq_u8_u64(vandq_u64(veorq_u64(t, cv), m)));
            }
            let b0 = vpaddq_u8(a[0], a[1]);
            let b1 = vpaddq_u8(a[2], a[3]);
            let b2 = vpaddq_u8(a[4], a[5]);
            let b3 = vpaddq_u8(a[6], a[7]);
            let c0 = vpaddq_u8(b0, b1);
            let c1 = vpaddq_u8(b2, b3);
            let d = vpaddq_u8(c0, c1);
            let le = vcleq_u8(d, vld1q_u8(lp.add(o)));
            let z0 = vcgtzq_s32(vld1q_s32(kp.add(o)));
            let z1 = vcgtzq_s32(vld1q_s32(kp.add(o + 4)));
            let z2 = vcgtzq_s32(vld1q_s32(kp.add(o + 8)));
            let z3 = vcgtzq_s32(vld1q_s32(kp.add(o + 12)));
            let h0 = vcombine_u16(vmovn_u32(z0), vmovn_u32(z1));
            let h1 = vcombine_u16(vmovn_u32(z2), vmovn_u32(z3));
            let alive = vcombine_u8(vmovn_u16(h0), vmovn_u16(h1));
            let m = vandq_u8(vandq_u8(le, alive), wv);
            let lo = vaddv_u8(vget_low_u8(m)) as u64;
            let hi = vaddv_u8(vget_high_u8(m)) as u64;
            out |= (lo | (hi << 8)) << o;
        }
        out
    }

    #[inline(always)]
    fn max_act(&self) -> usize {
        if self.params.max_active == 0 {
            N
        } else {
            self.params.max_active as usize
        }
    }

    #[inline(always)]
    fn pred_of(&self, i: usize, ctx: u64) -> u64 {
        (ctx.rotate_left(self.shift[i] as u32) & self.rand[i]) ^ self.rxor[i]
    }

    #[inline(always)]
    fn bet_of(&self, i: usize) -> u32 {
        let p = &self.params;
        let conf = !p.paper_trading || self.hist[i].count_ones() >= p.conf_min;
        if conf {
            ((self.cap[i] >> p.bet_shift) + 1) as u32
        } else {
            0
        }
    }

    /// Calls `f` for the active agents in scan order (rotating start word, capped).
    #[inline(always)]
    fn for_active(&self, ctx: u64, mut f: impl FnMut(usize)) -> usize {
        let cap_n = self.max_act();
        let nw = N / 64;
        let w0 = (self.t as usize) & (nw - 1);
        let mut na = 0usize;
        for ww in 0..nw {
            let base = ((w0 + ww) & (nw - 1)) * 64;
            let mut bits = self.scan_word(ctx, base);
            while bits != 0 {
                f(base + bits.trailing_zeros() as usize);
                bits &= bits - 1;
                na += 1;
                if na == cap_n {
                    return na;
                }
            }
        }
        na
    }

    /// Read-only inference: the same word `predict` would return, without touching state.
    pub(crate) fn peek(&self, ctx: u64) -> u64 {
        let mut planes = [0u64; PLANES];
        let mut total = 0u32;
        let mut nb = 0u32;
        let na = self.for_active(ctx, |i| {
            let bet = self.bet_of(i);
            if bet != 0 {
                let lvl = (31 - bet.leading_zeros()).min(self.params.max_level);
                vote_add(&mut planes, self.pred_of(i, ctx), lvl as usize);
                total += 1 << lvl;
                nb += 1;
            }
        });
        if nb == 0 {
            self.for_active(ctx, |i| vote_add(&mut planes, self.pred_of(i, ctx), 0));
            total = na as u32;
        }
        if total == 0 {
            self.prev_x
        } else {
            majority(&planes, total >> 1)
        }
    }

    /// Phases 1+2: auction (activation) and weighted bitwise vote.
    #[inline]
    pub(crate) fn predict(&mut self, ctx: u64) -> u64 {
        self.ctx = ctx;
        let p = self.params;

        // 1) activation: SIMD-friendly SoA pass -> bitmap of 64 agents -> compaction via ctz
        let mut na = 0usize;
        let cap_n = self.max_act();
        let nw = N / 64;
        let w0 = (self.t as usize) & (nw - 1);
        'scan: for ww in 0..nw {
            let base = ((w0 + ww) & (nw - 1)) * 64;
            let mut bits = self.scan_word(ctx, base);
            while bits != 0 {
                self.act_idx[na] = (base + bits.trailing_zeros() as usize) as u16;
                na += 1;
                bits &= bits - 1;
                if na == cap_n {
                    break 'scan;
                }
            }
        }

        // 2) predictions of active agents + bets + vote into bit planes
        self.planes = [0; PLANES];
        let mut total: u32 = 0;
        let mut nb: u32 = 0;
        for k in 0..na {
            let i = self.act_idx[k] as usize;
            let pred = self.pred_of(i, ctx);
            self.act_pred[k] = pred;
            let bet = self.bet_of(i);
            self.act_bet[k] = bet;
            if bet != 0 {
                let lvl = (31 - bet.leading_zeros()).min(p.max_level);
                vote_add(&mut self.planes, pred, lvl as usize);
                total += 1 << lvl;
                nb += 1;
            }
        }
        if nb == 0 {
            // nobody is confident -> unweighted vote of the paper traders
            for k in 0..na {
                vote_add(&mut self.planes, self.act_pred[k], 0);
            }
            total = na as u32;
        }
        self.n_act = na as u32;
        self.n_bet = nb;
        self.acc_act += na as u64;
        self.acc_bet += nb as u64;
        let y = if total == 0 {
            self.prev_x
        } else {
            majority(&self.planes, total >> 1)
        };
        self.last_y = y;
        y
    }

    /// Phases 3+4: settlement by compression error and evolution.
    #[inline]
    pub(crate) fn update(&mut self, x: u64) {
        let p = self.params;
        let na = self.n_act as usize;
        // hit = clearly better than the market, but always better than chance (32 +- 4 bits)
        let thr = ((self.ema_q8 + (self.ema_q8 >> p.hit_slack)) as u32).min(p.hit_cap << 8);

        // 3a) errors, hit history, bets into the bank
        let mut bank: u64 = 0;
        for k in 0..na {
            let i = self.act_idx[k] as usize;
            let err = (x ^ self.act_pred[k]).count_ones();
            self.act_err[k] = err as u8;
            let hit = ((err << 8) <= thr) as u8;
            self.hist[i] = (self.hist[i] << 1) | hit;
            let bet = self.act_bet[k];
            if bet != 0 {
                self.cap[i] -= bet as i32;
                bank += bet as u64;
            }
        }

        // 3b) bank redistribution by how much better than the average better an agent is:
        //     share = bet << min(ref-err, 3) (better) or bet >> min(err-ref, 31) (worse),
        //     payout = share * bank / sum(share), multiply and divide spelled out as shifts
        //     and add/sub (q8 fixed point).
        let mut parent = usize::MAX;
        if bank > 0 {
            let mut esum: u64 = 0;
            let mut nset: u64 = 0;
            for k in 0..na {
                let b = (self.act_bet[k] != 0) as u64;
                esum += (self.act_err[k] as u64) & 0u64.wrapping_sub(b);
                nset += b;
            }
            let rf = udiv_shift_sub(esum, nset) as u32;
            let mut w: u64 = 0;
            for k in 0..na {
                let bet = self.act_bet[k] as u64;
                if bet != 0 {
                    w += share(bet, self.act_err[k] as u32, rf);
                }
            }
            let mut q8 = udiv_shift_sub(bank << 8, w);
            if p.payout_pow2 && q8 != 0 {
                q8 = 1u64 << (63 - q8.leading_zeros());
            }
            let mut paid: u64 = 0;
            let mut best_cap = i32::MIN;
            for k in 0..na {
                let bet = self.act_bet[k] as u64;
                if bet == 0 {
                    continue;
                }
                let i = self.act_idx[k] as usize;
                let err = self.act_err[k] as u32;
                let sh = share(bet, err, rf);
                // sh * q8 >> 8 via shift-add
                let mut pay: u64 = 0;
                let mut q = q8;
                let mut b = 0u32;
                while q != 0 {
                    let tz = q.trailing_zeros();
                    b += tz;
                    pay += sh << b;
                    q >>= tz + 1;
                    b += 1;
                }
                pay >>= 8;
                self.cap[i] += pay as i32;
                paid += pay;
                if self.cap[i] <= 0 {
                    self.cap[i] = 0;
                    self.bankruptcies += 1;
                    if (self.n_free as usize) < FREE_CAP {
                        self.free[self.n_free as usize] = i as u16;
                        self.n_free += 1;
                    }
                } else if err <= rf && self.cap[i] > best_cap {
                    best_cap = self.cap[i];
                    parent = i;
                }
            }
            debug_assert!(paid <= bank);
            self.treasury += (bank - paid) as i64;
        }

        // system error -> EMA (q8, 1/32)
        let e_sys = ((x ^ self.last_y).count_ones() << 8) as i32;
        self.ema_q8 += (e_sys - self.ema_q8) >> 5;

        // 4) evolution
        self.t += 1;
        if p.covering {
            let explore = (self.rnd() >> (64 - p.cover_explore_log2.max(1))) == 0;
            if self.n_bet < p.cover_min_betters || explore {
                self.spawn_cover(x);
            }
        }
        if parent != usize::MAX
            && (self.t & ((1u64 << p.repl_log2) - 1)) == 0
            && self.cap[parent] >= p.repl_min
        {
            self.replicate(parent);
        }
        self.prev_ctx = self.ctx;
        self.prev_x = x;
    }

    fn pick_victim(&mut self, avoid: usize) -> usize {
        while self.n_free > 0 {
            self.n_free -= 1;
            let v = self.free[self.n_free as usize] as usize;
            if self.cap[v] <= 0 && v != avoid {
                return v;
            }
        }
        // tournament: poorest of 4 random slots
        let mut best = (self.rnd() as usize) & (N - 1);
        for _ in 0..3 {
            let c = (self.rnd() as usize) & (N - 1);
            if self.cap[c] < self.cap[best] {
                best = c;
            }
        }
        if best == avoid {
            best = (best + 1) & (N - 1);
        }
        best
    }

    #[inline(always)]
    fn reclaim(&mut self, v: usize) {
        self.treasury += self.cap[v].max(0) as i64;
        self.cap[v] = 0;
    }

    /// Covering: a new agent that exactly explains the current observation.
    fn spawn_cover(&mut self, x: u64) {
        let endow = self.treasury.min(self.params.init_cap as i64);
        if endow < 8 {
            return;
        }
        let v = self.pick_victim(usize::MAX);
        self.reclaim(v);
        self.treasury -= endow;
        let ctx = self.ctx;
        let r = self.rnd();
        if r & 1 == 0 {
            // sparse mask, exact match; density 1/8 .. 1/64
            let mut mask = self.rnd() & self.rnd() & self.rnd();
            for _ in 0..((r >> 1) & 3) {
                mask &= self.rnd();
            }
            self.mask[v] = mask;
            self.tol[v] = 0;
        } else {
            // prototype: full mask, Hamming ball of radius 1..8
            self.mask[v] = !0;
            self.tol[v] = 1 + ((r >> 1) & 7) as u8;
        }
        self.trig[v] = ctx & self.mask[v];
        if self.rnd() & 1 == 0 {
            // constant prediction for this context
            self.rand[v] = 0;
            self.rxor[v] = x;
            self.shift[v] = 0;
        } else {
            // rotation whose residual is the same in 2 consecutive steps
            let s = best_shift(self.prev_ctx, self.prev_x, ctx, x);
            self.rand[v] = !0;
            self.rxor[v] = x ^ ctx.rotate_left(s);
            self.shift[v] = s as u8;
        }
        self.cap[v] = endow as i32;
        self.hist[v] = self.params.newborn_hist;
        self.births_cover += 1;
    }

    /// Replication of a rich agent for a 1/4 capital fee + mutation of 1-2 bits.
    fn replicate(&mut self, par: usize) {
        let v = self.pick_victim(par);
        if v == par {
            return;
        }
        self.reclaim(v);
        let fee = self.cap[par] >> 2;
        self.cap[par] -= fee;
        let ctx = self.ctx;
        let mut mask = self.mask[par];
        let mut trig = self.trig[par];
        let mut rxor = self.rxor[par];
        let mut rand = self.rand[par];
        let mut shift = self.shift[par];
        let mut tol = self.tol[par];
        let nm = 1 + (self.rnd() & 1);
        for _ in 0..nm {
            let r = self.rnd();
            let b = 1u64 << (r & 63);
            match (r >> 6) & 3 {
                0 => {
                    // guided mask mutation: the added bit takes its value from the current context
                    mask ^= b;
                    trig = (trig & !b) | (ctx & mask & b);
                }
                1 => rxor ^= b,
                2 => trig ^= b & mask,
                _ => {
                    if (r >> 8) & 3 == 3 {
                        tol = if (r >> 10) & 1 == 0 {
                            tol.saturating_add(1).min(16)
                        } else {
                            tol.saturating_sub(1)
                        };
                    } else if (r >> 8) & 1 == 0 && rand != 0 {
                        shift = (shift + if (r >> 9) & 1 == 0 { 1 } else { 63 }) & 63;
                    } else {
                        rand ^= b;
                    }
                }
            }
        }
        self.mask[v] = mask;
        self.trig[v] = trig & mask;
        self.rxor[v] = rxor;
        self.rand[v] = rand;
        self.shift[v] = shift;
        self.tol[v] = tol;
        self.cap[v] = fee;
        self.hist[v] = self.params.newborn_hist;
        self.births_repl += 1;
    }

    /// Money in agents plus treasury (conserved by every step).
    #[cfg(test)]
    pub(crate) fn total_money(&self) -> i64 {
        self.cap.iter().map(|&c| c.max(0) as i64).sum::<i64>() + self.treasury
    }

    pub(crate) fn n_alive(&self) -> u32 {
        self.cap.iter().filter(|&&c| c > 0).count() as u32
    }
}

#[inline(always)]
fn share(bet: u64, err: u32, rf: u32) -> u64 {
    if err <= rf {
        bet << (rf - err).min(3)
    } else {
        bet >> (err - rf).min(31)
    }
}

/// Integer division by shift and subtract (restoring division); scalar, once per step.
#[inline]
pub(crate) fn udiv_shift_sub(n: u64, d: u64) -> u64 {
    if d == 0 {
        return 0;
    }
    let mut q = 0u64;
    let mut r = 0u64;
    let mut i = 64 - n.leading_zeros();
    while i > 0 {
        i -= 1;
        r = (r << 1) | ((n >> i) & 1);
        if r >= d {
            r -= d;
            q |= 1 << i;
        }
    }
    q
}

/// Rotation with the most consistent residual over two steps (64 iterations, births only).
/// d(s) = popcnt((x ^ px) ^ rotl(ctx ^ pctx, s)); argmin s (smallest s on ties).
#[inline]
pub(crate) fn best_shift(pctx: u64, px: u64, ctx: u64, x: u64) -> u32 {
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    {
        // SAFETY: NEON is mandatory on aarch64; only register operations.
        unsafe { best_shift_neon(x ^ px, ctx ^ pctx) }
    }
    #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
    {
        let (a, b) = (x ^ px, ctx ^ pctx);
        let mut best = 0u32;
        let mut bd = u32::MAX;
        for s in 0..64u32 {
            let d = (a ^ b.rotate_left(s)).count_ones();
            if d < bd {
                bd = d;
                best = s;
            }
        }
        best
    }
}

/// NEON: 2 rotations per register (USHL with positive/negative shift), CNT + 3x ADDP ->
/// 16 distances in bytes, key (d << 6 | s) in u16 and UMINV.
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
#[inline]
unsafe fn best_shift_neon(a: u64, b: u64) -> u32 {
    use core::arch::aarch64::*;
    let av = vdupq_n_u64(a);
    let bv = vdupq_n_u64(b);
    const SL: [i64; 2] = [0, 1];
    let mut sl = vld1q_s64(SL.as_ptr());
    let two = vdupq_n_s64(2);
    let s64 = vdupq_n_s64(64);
    let mut best = vdupq_n_u16(u16::MAX);
    const I: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    let mut sidx = vld1q_u16(I.as_ptr());
    for _g in 0..4 {
        let mut c = [vdupq_n_u8(0); 8];
        for ck in c.iter_mut() {
            // rotl(b, s) = (b << s) | (b >> (64 - s)); USHL with a negative shift = shift right
            let r = vorrq_u64(vshlq_u64(bv, sl), vshlq_u64(bv, vsubq_s64(sl, s64)));
            *ck = vcntq_u8(vreinterpretq_u8_u64(veorq_u64(av, r)));
            sl = vaddq_s64(sl, two);
        }
        let d = vpaddq_u8(
            vpaddq_u8(vpaddq_u8(c[0], c[1]), vpaddq_u8(c[2], c[3])),
            vpaddq_u8(vpaddq_u8(c[4], c[5]), vpaddq_u8(c[6], c[7])),
        );
        let lo = vorrq_u16(vshlq_n_u16::<6>(vmovl_u8(vget_low_u8(d))), sidx);
        sidx = vaddq_u16(sidx, vdupq_n_u16(8));
        let hi = vorrq_u16(vshlq_n_u16::<6>(vmovl_high_u8(d)), sidx);
        sidx = vaddq_u16(sidx, vdupq_n_u16(8));
        best = vminq_u16(best, vminq_u16(lo, hi));
    }
    (vminvq_u16(best) & 63) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::zeroed;

    fn rnd(s: &mut u64) -> u64 {
        xs64(s)
    }

    #[test]
    fn majority_matches_scalar() {
        let mut r = seed_state(7);
        for _ in 0..200 {
            let mut planes = [0u64; PLANES];
            let mut cnt = [0u32; 64];
            let mut total = 0u32;
            for _ in 0..(rnd(&mut r) % 50 + 1) {
                let w = rnd(&mut r);
                let lvl = (rnd(&mut r) % 6) as usize;
                vote_add(&mut planes, w, lvl);
                total += 1 << lvl;
                for (b, c) in cnt.iter_mut().enumerate() {
                    *c += (((w >> b) & 1) as u32) << lvl;
                }
            }
            let y = majority(&planes, total >> 1);
            for (b, c) in cnt.iter().enumerate() {
                assert_eq!((y >> b) & 1 == 1, 2 * c > total, "bit {b}");
            }
        }
    }

    #[test]
    fn udiv_matches() {
        let mut r = seed_state(9);
        for _ in 0..10_000 {
            let n = rnd(&mut r) >> (rnd(&mut r) & 63);
            let d = (rnd(&mut r) >> (rnd(&mut r) & 63)).max(1);
            assert_eq!(udiv_shift_sub(n, d), n / d);
        }
    }

    #[test]
    fn best_shift_is_argmin() {
        let mut r = seed_state(11);
        for _ in 0..2_000 {
            let (pc, px, c, x) = (rnd(&mut r), rnd(&mut r), rnd(&mut r), rnd(&mut r));
            let s = best_shift(pc, px, c, x);
            let d = |s: u32| ((x ^ px) ^ (c ^ pc).rotate_left(s)).count_ones();
            assert!((0..64).all(|t| d(s) < d(t) || (d(s) == d(t) && s <= t)));
        }
    }

    #[test]
    fn money_is_conserved_and_rule_is_learned() {
        let mut m = zeroed::<Market<1024>>();
        m.init(2, Params::DEFAULT);
        let m0 = m.total_money();
        let mut r = seed_state(5);
        let mut ctx = rnd(&mut r);
        let (mut early, mut late) = (0u32, 0u32);
        for t in 0..10_000 {
            let x = (ctx.rotate_left(11) ^ 0x0123_4567_89AB_CDEF) & !0xFF | (rnd(&mut r) & 0xFF);
            assert_eq!(m.peek(ctx), m.predict(ctx));
            let y = m.last_y;
            m.update(x);
            assert_eq!(m.total_money(), m0);
            let e = (x ^ y).count_ones();
            if t < 50 {
                early += e;
            }
            if t >= 9_500 {
                late += e;
            }
            ctx = x;
        }
        // late mean < 8 bits and < half of the early mean (50 vs 500 samples)
        assert!(
            late < 8 * 500 && late * 50 * 2 < early * 500,
            "early {early}/50 late {late}/500"
        );
    }
}
