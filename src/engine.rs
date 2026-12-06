//! BKT v5.1 hybrid market: 512 BKT agents (rotation + XOR/AND rules, settled by whole-word
//! compression error) + 512 LUT agents (6-input tables, settled per bit, event-driven).
//!
//! Both populations trade inside their own sub-markets and also compete for every output bit
//! in a shared bit auction (Meta-Wallet): for bit j each population holds a wallet w[j]. Where
//! the populations agree there is nothing to decide. On disagreement the richer wallet decides,
//! and once x is revealed both stake w >> 3 into a common pot of the bit, which the population
//! that was right takes. Money is conserved per bit, so the market itself gives weight to BKT
//! agents where they win (waves) and to LUT agents where they win (bit logic).
//!
//! Market sleep: a population whose decisions on disputed bits earn nothing sleeps (runs only
//! every 8th step as a shadow probe). A sustained jump of the error (surprise) wakes it up.
//! No floats, no multiply/divide, no allocation; everything in one struct <= 64 KiB.

use core::mem::MaybeUninit;

use crate::lut::{LutMarket, LutParams};
use crate::market::{Market, Params};

/// Agents in the BKT population.
pub const BKT_AGENTS: usize = 512;
/// Agents in the LUT population.
pub const LUT_AGENTS: usize = 512;

/// v5.1: BKT 512 capped at 128 active agents per step.
const V5_BKT: Params = Params {
    max_active: 128,
    ..Params::DEFAULT
};
/// v5.1: LUT 512 (6 inputs) with event-driven (sparse) settlement; LTM Vault off.
const V5_LUT: LutParams = LutParams {
    sparse: true,
    ..LutParams::DEFAULT
};

/// Sleep threshold: a population sleeps when its net gain on disputed bits is <= -0.5 b/step (q8)…
const GAIN_WIN: i32 = 128;
/// "Agreement": < 0.5 disputed bit per step (q8).
const DIS_LOW: i32 = 128;
/// Default input-jump threshold (context bits changed against the previous step).
const JUMP_BITS: u32 = 6;
/// A sleeping population runs every 2^PROBE_LOG2-th step.
const PROBE_LOG2: u32 = 3;
/// Minimum awake time after a wake-up (steps).
const MIN_AWAKE: u32 = 256;
/// Initial per-bit wallet of each population.
const WALLET0: i32 = 1 << 12;

/// Outcome of one [`BktEngine::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepReport {
    /// Word the engine predicted for this step (before seeing `actual`).
    pub prediction: u64,
    /// `actual ^ prediction`: which bits were mispredicted (per-bit anomaly attribution).
    pub error_mask: u64,
    /// `error_mask.count_ones()`.
    pub error_bits: u8,
    /// The integer surprise detector fired: the fast error EMA jumped above the slow one.
    /// It wakes a sleeping population.
    pub surprise_triggered: bool,
    /// Populations that ran this step: bit 0 = BKT, bit 1 = LUT.
    pub active_mask: u8,
}

/// Which population is asleep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepState {
    Awake,
    BktAsleep,
    LutAsleep,
}

/// Read-only engine telemetry for monitoring and UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Telemetry {
    /// Steps since `reset`.
    pub steps: u64,
    pub sleep: SleepState,
    /// Steps each population spent asleep: [BKT, LUT].
    pub sleep_steps: [u64; 2],
    /// Wake-ups caused by surprise.
    pub wakeups: u64,
    /// Proven agents locked in the LTM Vault.
    pub vault_locked: u32,
    /// Vault capacity in slots (0: vault disabled, as in the v5.1 configuration).
    pub vault_slots: u32,
    /// Living BKT agents (capital > 0).
    pub bkt_alive: u32,
    /// Output bits currently controlled by the LUT population's wallet.
    pub lut_bits: u32,
}

/// The BKT v5.1 engine: online predictor of the next `u64` word from a `u64` context.
///
/// About 56 KiB, 128 B aligned. On small stacks construct it with
/// [`BktEngine::init_in_place`] in a `static`/arena slot, never by value.
///
/// All fields are integers, bools or arrays of them: the all-zero bit pattern is valid.
#[repr(C, align(128))]
pub struct BktEngine {
    pub(crate) bkt: Market<BKT_AGENTS>,
    pub(crate) lut: LutMarket<LUT_AGENTS>,
    /// per-bit wallets of the populations (BKT, LUT)
    pub(crate) wb: [i32; 64],
    pub(crate) wl: [i32; 64],
    /// bit j = 1 <=> on disagreement LUT decides (wl[j] > wb[j])
    pub(crate) lut_wins: u64,
    pub(crate) yb: u64,
    pub(crate) yl: u64,
    pub(crate) acc_lut_bits: u64,
    pub(crate) acc_dis: u64,
    /// market sleep: 0 = both awake, 1 = BKT sleeps, 2 = LUT sleeps
    pub(crate) sleep: u8,
    pub(crate) sleep_on: bool,
    /// populations running this step: bit0 BKT, bit1 LUT
    pub(crate) run: u8,
    pub(crate) t: u64,
    /// slow EMA of the hybrid error in q12 (4096 = 1 bit), rate 1/64
    pub(crate) ema_q12: i32,
    /// fast EMA (rate 1/4): surprise = sustained jump, not a single spike
    pub(crate) fast_q12: i32,
    pub(crate) awake_for: u32,
    pub(crate) acc_sleep_steps: [u64; 2],
    pub(crate) wakeups: u64,
    /// previous context (input-jump detection)
    pub(crate) prev_ctx: u64,
    /// this step the sleeping BKT was woken by an input jump (full auction)
    pub(crate) jump: bool,
    pub(crate) acc_jumps: u64,
    /// jump threshold: popcnt(ctx ^ prev_ctx) >= jump_bits (0 = off)
    pub(crate) jump_bits: u32,
    /// net gain of a population on disputed bits it decided (bits/step, q8, EMA 1/256)
    pub(crate) gain_q8: [i32; 2],
    /// disputed bits per step (q8, EMA 1/256)
    pub(crate) dis_q8: i32,
}

#[inline(always)]
fn blend(yb: u64, yl: u64, lut_wins: u64) -> u64 {
    let d = yb ^ yl;
    (yb & !d) | (d & ((yl & lut_wins) | (yb & !lut_wins)))
}

impl BktEngine {
    /// Initialise the engine directly inside `slot` (e.g. a `static` or arena on an RP2040)
    /// without building a temporary copy on the stack.
    pub fn init_in_place(slot: &mut MaybeUninit<Self>, seed: u64) -> &mut Self {
        // SAFETY: every field is an integer, a bool or an array of them, so all-zero bytes are a
        // valid `BktEngine`; after zeroing, the slot is fully initialised.
        let e = unsafe {
            core::ptr::write_bytes(slot.as_mut_ptr(), 0, 1);
            slot.assume_init_mut()
        };
        e.init(seed);
        e
    }

    /// Heap-allocated engine (no stack temporary).
    #[cfg(feature = "std")]
    pub fn boxed(seed: u64) -> std::boxed::Box<Self> {
        let mut b = std::boxed::Box::<Self>::new_uninit();
        Self::init_in_place(&mut b, seed);
        // SAFETY: init_in_place fully initialised the value.
        unsafe { b.assume_init() }
    }

    /// Back to the freshly constructed state for `seed`.
    pub fn reset(&mut self, seed: u64) {
        // SAFETY: all-zero bytes are a valid `BktEngine` (see init_in_place).
        unsafe { core::ptr::write_bytes(self as *mut Self, 0, 1) };
        self.init(seed);
    }

    /// Fields are already zero.
    fn init(&mut self, seed: u64) {
        self.bkt.init(seed, V5_BKT);
        self.lut.init(seed ^ 0x5EED, V5_LUT);
        self.wb = [WALLET0; 64];
        self.wl = [WALLET0; 64];
        self.sleep_on = true;
        self.run = 3;
        self.ema_q12 = 32 << 12;
        self.fast_q12 = 32 << 12;
        self.jump_bits = JUMP_BITS;
        self.gain_q8 = [64 << 8; 2];
        self.dis_q8 = 64 << 8;
    }

    /// Turn the LTM Vault on (off in v5.1, which stays the default): the lowest 1/2^`log2` of each
    /// bit's LUT slots become long-term memory. Proven agents are promoted there, their tables are
    /// read-only and the slot is never overwritten, so a learned regime survives a long foreign one.
    /// `log2` 1..=3 (4, 2 or 1 of the 8 slots per bit); 0 turns it off. Call right after
    /// construction or `reset` (`reset` turns it off again). Snapshots record the setting.
    pub fn set_vault(&mut self, log2: u32) {
        assert!(log2 <= 3, "vault_log2 must be 0..=3");
        self.lut.params.vault_log2 = log2;
    }

    /// BKT v7 input selection (off in v5.1, which stays the default): a newborn LUT agent copies
    /// the 3 most influential inputs of the richest agent of its bit (boolean influence of the
    /// input on that agent's learned table) instead of its first 3. No extra state. Call right
    /// after construction or `reset` (`reset` turns it off again). Snapshots record the setting.
    pub fn set_influence_inputs(&mut self, on: bool) {
        self.lut.params.infl_elite = on;
    }

    /// Engine size in bytes (`size_of::<BktEngine>()`).
    pub const fn footprint_bytes() -> usize {
        core::mem::size_of::<Self>()
    }

    /// Which populations run in the next step, and whether a sleeping BKT is woken by a jump.
    #[inline(always)]
    fn schedule(&self, ctx: u64) -> (u8, bool) {
        let probe = (self.t & ((1 << PROBE_LOG2) - 1)) == 0;
        // input jump (e.g. a QRS onset): a sleeping BKT joins the full auction for this step
        let jb = self.jump_bits;
        let jump = self.sleep == 1 && jb != 0 && (ctx ^ self.prev_ctx).count_ones() >= jb;
        let run = match self.sleep {
            1 if !probe && !jump => 2,
            2 if !probe => 1,
            _ => 3,
        };
        (run, jump)
    }

    /// Pure inference: the word the next `step(context, _)` would predict. No state changes.
    pub fn predict(&self, context: u64) -> u64 {
        let (run, jump) = self.schedule(context);
        match run {
            1 => self.bkt.peek(context),
            2 => self.lut.peek(context),
            _ => {
                let (yb, yl) = (self.bkt.peek(context), self.lut.peek(context));
                match self.sleep {
                    1 if !jump => yl,
                    2 => yb,
                    _ => blend(yb, yl, self.lut_wins),
                }
            }
        }
    }

    /// Predict the word for `context`, then learn from the `actual` word.
    pub fn step(&mut self, context: u64, actual: u64) -> StepReport {
        let prediction = self.predict_mut(context);
        let active_mask = self.run;
        let surprise_triggered = self.update(actual);
        let error_mask = actual ^ prediction;
        StepReport {
            prediction,
            error_mask,
            error_bits: error_mask.count_ones() as u8,
            surprise_triggered,
            active_mask,
        }
    }

    #[inline]
    fn predict_mut(&mut self, ctx: u64) -> u64 {
        let (run, jump) = self.schedule(ctx);
        self.jump = jump;
        self.prev_ctx = ctx;
        self.acc_jumps += jump as u64;
        self.run = run;
        if run != 3 {
            let y = if run == 1 {
                self.bkt.predict(ctx)
            } else {
                self.lut.predict(ctx)
            };
            self.yb = y;
            self.yl = y;
            return y;
        }
        let yb = self.bkt.predict(ctx);
        let yl = self.lut.predict(ctx);
        self.yb = yb;
        self.yl = yl;
        // probe of the sleeping population: it plays only in the shadow (wallets, gain)
        match self.sleep {
            1 if !self.jump => return yl,
            2 => return yb,
            _ => {}
        }
        let dis = yb ^ yl;
        self.acc_dis += dis.count_ones() as u64;
        self.acc_lut_bits += (dis & self.lut_wins).count_ones() as u64;
        // agreement -> common prediction; disagreement -> richer wallet of the bit
        blend(yb, yl, self.lut_wins)
    }

    /// Returns whether the surprise detector fired.
    #[inline]
    fn update(&mut self, x: u64) -> bool {
        self.t += 1;
        if self.run & 1 != 0 {
            self.bkt.update(x);
        }
        if self.run & 2 != 0 {
            self.lut.update(x);
        }
        let y = if self.run == 3 {
            // settlement on disputed bits only (sparse -> ctz loop)
            let mut dis = self.yb ^ self.yl;
            let lut_right = !(self.yl ^ x);
            // net gain: where LUT (BKT) decided, how many bits better than the other's choice
            let cl = dis & self.lut_wins;
            let cb = dis & !self.lut_wins;
            let gl =
                ((cl & lut_right).count_ones() as i32 - (cl & !lut_right).count_ones() as i32) << 8;
            let gb =
                ((cb & !lut_right).count_ones() as i32 - (cb & lut_right).count_ones() as i32) << 8;
            self.gain_q8[0] += (gb - self.gain_q8[0]) >> 8;
            self.gain_q8[1] += (gl - self.gain_q8[1]) >> 8;
            self.dis_q8 += (((dis.count_ones() as i32) << 8) - self.dis_q8) >> 8;
            while dis != 0 {
                let j = dis.trailing_zeros() as usize;
                dis &= dis - 1;
                let sb = self.wb[j] >> 3;
                let sl = self.wl[j] >> 3;
                let pot = sb + sl;
                let m = -(((lut_right >> j) & 1) as i32); // LUT was right -> pot goes to LUT
                self.wb[j] += (pot & !m) - sb;
                self.wl[j] += (pot & m) - sl;
                let bit = 1u64 << j;
                self.lut_wins = (self.lut_wins & !bit) | (((self.wl[j] > self.wb[j]) as u64) << j);
            }
            match self.sleep {
                1 if !self.jump => self.yl,
                2 => self.yb,
                // v5.1 scores the blend with the wallets just settled
                _ => blend(self.yb, self.yl, self.lut_wins),
            }
        } else {
            self.yb
        };
        // market sleep + surprise wake-up (all integer, q12)
        let err = ((y ^ x).count_ones() as i32) << 12;
        self.fast_q12 += (err - self.fast_q12) >> 3;
        let surprise = self.fast_q12 > self.ema_q12 + (self.ema_q12 >> 1).max(3 << 12);
        self.ema_q12 += (err - self.ema_q12) >> 6;
        if self.sleep != 0 {
            self.acc_sleep_steps[self.sleep as usize - 1] += 1;
            if surprise {
                self.sleep = 0;
                self.awake_for = 0;
                self.wakeups += 1;
            }
        } else {
            self.awake_for += 1;
            if self.sleep_on && self.awake_for >= MIN_AWAKE && !surprise && (self.t & 15) == 0 {
                // a population whose disputed-bit decisions earn nothing on average,
                // while the other clearly earns, falls asleep
                let [gb, gl] = self.gain_q8;
                if gl <= -GAIN_WIN {
                    self.sleep = 2;
                } else if (gb <= -GAIN_WIN && gl >= 4 * GAIN_WIN)
                    || (self.dis_q8 < DIS_LOW && gb < GAIN_WIN / 4)
                {
                    // second case: populations almost always agree and BKT adds nothing ->
                    // the more expensive BKT sleeps
                    self.sleep = 1;
                }
            }
        }
        surprise
    }

    /// Read-only telemetry.
    pub fn telemetry(&self) -> Telemetry {
        Telemetry {
            steps: self.t,
            sleep: match self.sleep {
                1 => SleepState::BktAsleep,
                2 => SleepState::LutAsleep,
                _ => SleepState::Awake,
            },
            sleep_steps: self.acc_sleep_steps,
            wakeups: self.wakeups,
            vault_locked: self.lut.vault_locked(),
            vault_slots: self.lut.vault_end() as u32,
            bkt_alive: self.bkt.n_alive(),
            lut_bits: self.lut_wins.count_ones(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wallets_are_conserved() {
        let mut e = crate::tests_support::zeroed::<BktEngine>();
        e.reset(7);
        let mut ctx = 1u64;
        for t in 0..3000u64 {
            let x = ctx.rotate_left(13) ^ (t & 0xFF);
            e.step(ctx, x);
            ctx = x;
        }
        for j in 0..64 {
            assert_eq!(e.wb[j] + e.wl[j], 2 * WALLET0);
        }
    }
}
