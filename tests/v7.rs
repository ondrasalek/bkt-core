//! Optional BKT v7 influence inputs (v0.2.1): off by default (v5.1 unchanged), switchable at
//! runtime, recorded in snapshots.
mod common;
use common::*;

fn digest(seed: u64, s: &[(u64, u64)]) -> u64 {
    let mut e = engine(seed);
    e.set_influence_inputs(true);
    s.iter().fold(0u64, |d, &(c, x)| {
        (d ^ e.step(c, x).prediction)
            .wrapping_mul(0x0000_0100_0000_01B3)
            .rotate_left(17)
    })
}

/// Digests of the original BKT `Hybrid::<512, 512>::with_sleep(seed, V5_BKT,
/// LutParams { infl: 4, ..V5_LUT }, true)` (aarch64, NEON), same streams as
/// `matches_original_v51_predictions`. Runs on the NEON and the scalar path alike.
#[test]
fn matches_original_v7_predictions() {
    assert_eq!(digest(7, &logic_drift(12_000, 7)), 0x7717_52cd_8fde_8c97);
    let mut s = wave_delta(10_000, 1, 64);
    s.extend(logic_drift(3_000, 3));
    assert_eq!(digest(1, &s), 0xbd1d_b792_7158_65b5);
}

#[test]
fn reset_turns_influence_inputs_off() {
    let s = logic_drift(3_000, 4);
    let mut e = engine(4);
    e.set_influence_inputs(true);
    e.reset(4);
    let mut fresh = engine(4);
    assert_eq!(run(&mut e, &s), run(&mut fresh, &s));
}

#[cfg(feature = "snapshot")]
#[test]
fn snapshot_records_influence_inputs() {
    let s = logic_drift(6_000, 5);
    let mut a = engine(5);
    a.set_influence_inputs(true);
    a.set_vault(1);
    run(&mut a, &s[..4_000]);
    let mut buf = vec![0u8; a.snapshot_size()];
    a.save_to_slice(&mut buf).unwrap();
    assert_eq!(u16::from_le_bytes([buf[6], buf[7]]), 4 | 1);
    let mut b = engine(99); // both off: the snapshot turns them on
    b.load_from_slice(&buf).unwrap();
    assert_eq!(run(&mut a, &s[4_000..]), run(&mut b, &s[4_000..]));
}
