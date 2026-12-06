//! Deterministic binary snapshot of a [`BktEngine`].
//!
//! Layout (all little-endian):
//!
//! | bytes | content |
//! |---|---|
//! | 4 | magic `b"BKT5"` |
//! | 2 | format version ([`SNAPSHOT_VERSION`]) |
//! | 2 | flags: bits 0-1 = LTM Vault `vault_log2` (0 = off, as in v5.1); bit 2 = v7 influence
//! |   | inputs (`set_influence_inputs`, since v0.2.1); other bits 0 |
//! | n | fixed payload: every persistent field in declaration order |
//! | 4 | CRC-32 (IEEE, reflected 0xEDB88320) of everything before it |
//!
//! Per-step scratch (active-agent lists, vote planes, per-step bets) is recomputed by the next
//! `step` and is not stored. The same state always gives the same bytes, on any platform and
//! with or without the `simd` feature.

use crate::{BktEngine, BktError};

pub const SNAPSHOT_MAGIC: [u8; 4] = *b"BKT5";
pub const SNAPSHOT_VERSION: u16 = 1;
const HEADER: usize = 8;

/// CRC-32 (IEEE 802.3), bitwise: no table, no dependency.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
        }
    }
    !c
}

struct Writer<'a> {
    out: &'a mut [u8],
    pos: usize,
}
impl Writer<'_> {
    fn put(&mut self, b: &[u8]) {
        self.out[self.pos..self.pos + b.len()].copy_from_slice(b);
        self.pos += b.len();
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Reader<'_> {
    fn take<const K: usize>(&mut self) -> [u8; K] {
        let mut a = [0u8; K];
        a.copy_from_slice(&self.data[self.pos..self.pos + K]);
        self.pos += K;
        a
    }
}

trait Field {
    const SIZE: usize;
    fn put(&self, w: &mut Writer);
    fn get(&mut self, r: &mut Reader);
    fn size(&self) -> usize {
        Self::SIZE
    }
}

macro_rules! int_field {
    ($($t:ty),*) => {$(
        impl Field for $t {
            const SIZE: usize = core::mem::size_of::<$t>();
            fn put(&self, w: &mut Writer) {
                w.put(&self.to_le_bytes());
            }
            fn get(&mut self, r: &mut Reader) {
                *self = <$t>::from_le_bytes(r.take());
            }
        }
    )*};
}
int_field!(u8, u16, u32, u64, i32, i64);

impl Field for bool {
    const SIZE: usize = 1;
    fn put(&self, w: &mut Writer) {
        w.put(&[*self as u8]);
    }
    fn get(&mut self, r: &mut Reader) {
        *self = r.take::<1>()[0] != 0;
    }
}

// Out-of-line loops per element type: inlining one loop per array field into a single function
// made LLVM take minutes on thumbv6m at opt-level >= 2.
#[inline(never)]
fn put_all<T: Field>(xs: &[T], w: &mut Writer) {
    xs.iter().for_each(|v| v.put(w));
}

#[inline(never)]
fn get_all<T: Field>(xs: &mut [T], r: &mut Reader) {
    xs.iter_mut().for_each(|v| v.get(r));
}

impl<T: Field, const N: usize> Field for [T; N] {
    const SIZE: usize = N * T::SIZE;
    fn put(&self, w: &mut Writer) {
        put_all(self, w);
    }
    fn get(&mut self, r: &mut Reader) {
        get_all(self, r);
    }
}

/// The persistent fields, listed once for both directions.
macro_rules! fields {
    ($op:ident, $e:expr, $io:expr) => {
        // BKT population
        $op!(
            $io,
            $e.bkt.mask,
            $e.bkt.trig,
            $e.bkt.rxor,
            $e.bkt.rand,
            $e.bkt.cap,
            $e.bkt.free,
            $e.bkt.shift,
            $e.bkt.hist,
            $e.bkt.tol
        );
        $op!(
            $io,
            $e.bkt.treasury,
            $e.bkt.rng,
            $e.bkt.ctx,
            $e.bkt.prev_ctx,
            $e.bkt.prev_x,
            $e.bkt.last_y,
            $e.bkt.t,
            $e.bkt.ema_q8,
            $e.bkt.n_free
        );
        $op!(
            $io,
            $e.bkt.births_cover,
            $e.bkt.births_repl,
            $e.bkt.bankruptcies,
            $e.bkt.acc_act,
            $e.bkt.acc_bet
        );
        // LUT population
        $op!(
            $io,
            $e.lut.hi,
            $e.lut.lo,
            $e.lut.seen,
            $e.lut.cap,
            $e.lut.bbase,
            $e.lut.hist,
            $e.lut.age,
            $e.lut.pos,
            $e.lut.idx,
            $e.lut.chg
        );
        $op!(
            $io,
            $e.lut.fl,
            $e.lut.score,
            $e.lut.proven,
            $e.lut.treasury,
            $e.lut.rng,
            $e.lut.ctx,
            $e.lut.prev_ctx,
            $e.lut.prev_x,
            $e.lut.last_y
        );
        $op!(
            $io,
            $e.lut.t,
            $e.lut.acc_bet,
            $e.lut.births,
            $e.lut.promotions,
            $e.lut.low_margin,
            $e.lut.acc_upd_bits,
            $e.lut.nchg
        );
        // Meta-Wallet and market sleep
        $op!(
            $io,
            $e.wb,
            $e.wl,
            $e.lut_wins,
            $e.acc_lut_bits,
            $e.acc_dis,
            $e.sleep,
            $e.sleep_on,
            $e.t,
            $e.ema_q12,
            $e.fast_q12
        );
        $op!(
            $io,
            $e.awake_for,
            $e.acc_sleep_steps,
            $e.wakeups,
            $e.prev_ctx,
            $e.acc_jumps,
            $e.jump_bits,
            $e.gain_q8,
            $e.dis_q8
        );
    };
}
macro_rules! size {
    ($c:expr, $($f:expr),*) => { $( *$c += Field::size(&$f); )* };
}
macro_rules! put {
    ($s:expr, $($f:expr),*) => { $( Field::put(&$f, $s); )* };
}
macro_rules! get {
    ($r:expr, $($f:expr),*) => { $( Field::get(&mut $f, $r); )* };
}

impl BktEngine {
    /// Exact size of a snapshot in bytes.
    pub fn snapshot_size(&self) -> usize {
        let mut n = HEADER + 4;
        fields!(size, self, &mut n);
        n
    }

    /// Write a snapshot into `out`; returns the number of bytes written.
    pub fn save_to_slice(&self, out: &mut [u8]) -> Result<usize, BktError> {
        let n = self.snapshot_size();
        if out.len() < n {
            return Err(BktError::BufferTooSmall);
        }
        let mut w = Writer { out, pos: 0 };
        w.put(&SNAPSHOT_MAGIC);
        w.put(&SNAPSHOT_VERSION.to_le_bytes());
        let flags = self.lut.params.vault_log2 as u16 | (self.lut.params.infl_elite as u16) << 2;
        w.put(&flags.to_le_bytes());
        fields!(put, self, &mut w);
        let crc = crc32(&w.out[..n - 4]);
        w.put(&crc.to_le_bytes());
        Ok(n)
    }

    /// Restore a snapshot. The header, length and CRC are checked before any field changes, so
    /// on error the engine is untouched. Trailing bytes after the snapshot are ignored.
    pub fn load_from_slice(&mut self, data: &[u8]) -> Result<(), BktError> {
        let n = self.snapshot_size();
        if data.len() < HEADER {
            return Err(BktError::BufferTooSmall);
        }
        if data[..4] != SNAPSHOT_MAGIC {
            return Err(BktError::InvalidMagic);
        }
        let version = u16::from_le_bytes([data[4], data[5]]);
        let flags = u16::from_le_bytes([data[6], data[7]]);
        if version != SNAPSHOT_VERSION || flags > 7 {
            return Err(BktError::UnsupportedVersion);
        }
        if data.len() < n {
            return Err(BktError::BufferTooSmall);
        }
        let stored = u32::from_le_bytes([data[n - 4], data[n - 3], data[n - 2], data[n - 1]]);
        if crc32(&data[..n - 4]) != stored {
            return Err(BktError::ChecksumMismatch);
        }
        let mut r = Reader {
            data: &data[..n - 4],
            pos: HEADER,
        };
        fields!(get, self, &mut r);
        self.lut.params.vault_log2 = (flags & 3) as u32;
        self.lut.params.infl_elite = flags & 4 != 0;
        self.sanitize();
        Ok(())
    }

    /// A valid CRC proves integrity, not origin: clamp values used as indices or shift amounts
    /// so that a crafted snapshot cannot panic or make the NEON and scalar paths diverge.
    fn sanitize(&mut self) {
        let nb = self.bkt.cap.len();
        self.bkt.free.iter_mut().for_each(|v| *v &= (nb - 1) as u16);
        self.bkt.n_free = self.bkt.n_free.min(self.bkt.free.len() as u32);
        self.bkt.shift.iter_mut().for_each(|v| *v &= 63);
        self.lut.pos.iter_mut().flatten().for_each(|v| *v &= 63);
        self.lut.idx.iter_mut().for_each(|v| *v &= 63);
        self.lut.chg.iter_mut().for_each(|v| *v &= 7);
        self.lut.fl.iter_mut().for_each(|v| *v &= 7);
        self.lut
            .proven
            .iter_mut()
            .for_each(|v| *v = (*v != 0) as u8);
        if self.sleep > 2 {
            self.sleep = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc32_check_value() {
        assert_eq!(super::crc32(b"123456789"), 0xCBF4_3926);
    }
}
