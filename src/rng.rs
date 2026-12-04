//! xorshift64* - 3 shifts + 3 XORs + 1 multiply by a constant (only evolution calls it).

/// splitmix-style seed scrambling so that seeds 0/1/2 give unrelated streams.
pub(crate) fn seed_state(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 {
        0x1234_5678_9ABC_DEF1
    } else {
        z
    }
}

#[inline(always)]
pub(crate) fn xs64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}
