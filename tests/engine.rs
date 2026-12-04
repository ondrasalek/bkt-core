//! Behavioural gates of the v5.1 engine (ported from BKT v5.1 plus the bkt-core contract).

mod common;
use bkt_core::{BktEngine, SleepState};
use common::*;

#[test]
fn engine_fits_in_64_kib() {
    let n = core::mem::size_of::<BktEngine>();
    println!("size_of::<BktEngine>() = {n} B");
    assert!(n <= 65_536, "{n}");
    assert_eq!(n, BktEngine::footprint_bytes());
}

/// Convergence: on hidden bit logic the error before the first drift is well below the
/// error of the first 500 steps (the v5.1 bench criterion: < 0.7x).
#[test]
fn converges_on_bit_logic() {
    let s = logic_drift(30_000, 42);
    let errs = run(&mut engine(42), &s);
    let (first, pre) = (mean_mbits(&errs, 0, 500), mean_mbits(&errs, 9_000, 10_000));
    println!("first 500: {first} mb, before drift: {pre} mb");
    assert!(pre * 10 < first * 7, "first {first} pre {pre}");
    // after A -> B -> A the engine re-converges below the cold-start error
    let ret = mean_mbits(&errs, 29_000, 30_000);
    assert!(ret * 10 < first * 7, "first {first} end {ret}");
}

/// Market sleep + surprise wake-up: on a calm wave the more expensive BKT population falls
/// asleep; a regime switch to bit logic fires the surprise detector and wakes it.
#[test]
fn surprise_wakes_sleeping_population() {
    let mut s = wave_delta(10_000, 1, 64);
    s.extend(logic_drift(3_000, 3));
    let mut e = engine(1);
    let mut first_surprise = None;
    for (t, &(c, x)) in s.iter().enumerate() {
        let r = e.step(c, x);
        if t == 9_999 {
            let tm = e.telemetry();
            assert_eq!(tm.sleep, SleepState::BktAsleep, "{tm:?}");
            assert!(tm.sleep_steps[0] > 5_000, "{tm:?}");
            assert_eq!(tm.wakeups, 0);
        }
        if t >= 10_000 && r.surprise_triggered && first_surprise.is_none() {
            first_surprise = Some(t);
        }
    }
    let t = first_surprise.expect("no surprise after the regime switch");
    assert!(t < 10_050, "surprise too late: {t}");
    let tm = e.telemetry();
    assert!(tm.wakeups >= 1, "{tm:?}");
    assert_eq!(tm.steps, 13_000);
}

/// `predict(&self)` is pure and equals the prediction the next `step` makes, in every
/// sleep state (both awake, BKT asleep, LUT asleep, probes, input jumps).
#[test]
fn predict_is_pure_and_matches_step() {
    let mut s = logic_drift(6_000, 5);
    s.extend(wave_delta(6_000, 5, 48));
    s.extend(logic_drift(2_000, 6));
    s.extend(wave_abs(14_000, 42));
    let mut e = engine(5);
    let mut masks = 0u8;
    for &(c, x) in &s {
        let before = e.telemetry();
        let p = e.predict(c);
        assert_eq!(p, e.predict(c));
        assert_eq!(before, e.telemetry());
        let r = e.step(c, x);
        assert_eq!(p, r.prediction);
        assert_eq!(r.error_mask, x ^ p);
        assert_eq!(r.error_bits as u32, (x ^ p).count_ones());
        assert!((1..=3).contains(&r.active_mask));
        masks |= 1 << r.active_mask;
    }
    assert_eq!(
        masks,
        0b1100 | (masks & 0b0010),
        "both-awake and LUT-only steps expected: {masks:b}"
    );
}

/// Same seed + same stream = identical output. The golden hash pins the exact prediction
/// stream, so `cargo test` (NEON on aarch64) and `cargo test --no-default-features
/// --features snapshot` (scalar) and x86 CI must all agree bit for bit.
#[test]
fn bitwise_determinism_golden() {
    let mut s = logic_drift(12_000, 7);
    s.extend(wave_delta(8_000, 7, 40));
    let digest = |e: &mut BktEngine| {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &(c, x) in &s {
            let r = e.step(c, x);
            h = (h ^ r.prediction)
                .wrapping_mul(0x0000_0100_0000_01B3)
                .rotate_left(17)
                ^ r.surprise_triggered as u64
                ^ ((r.active_mask as u64) << 8);
        }
        h
    };
    let mut a = engine(7);
    let h1 = digest(&mut a);
    let mut b = engine(7);
    assert_eq!(h1, digest(&mut b));
    a.reset(7);
    assert_eq!(h1, digest(&mut a), "reset must reproduce a fresh engine");
    println!(
        "golden = {h1:#018x} (simd = {})",
        cfg!(all(target_arch = "aarch64", feature = "simd"))
    );
    assert_eq!(h1, GOLDEN);
}

const GOLDEN: u64 = 0x59cd_43ea_521e_c95a;

#[test]
fn init_in_place_and_reset() {
    let mut slot = slot();
    let e = BktEngine::init_in_place(&mut slot, 9);
    let s = logic_drift(1_000, 9);
    let a = run(e, &s);
    e.reset(9);
    assert_eq!(e.telemetry().steps, 0);
    assert_eq!(a, run(e, &s));
}

/// Faithfulness to BKT v5.1: digests of the prediction streams produced by the original
/// `Hybrid::<512, 512>::with_sleep(seed, V5_BKT, V5_LUT, true)` from the BKT bench crate
/// (aarch64, NEON). The second stream puts BKT to sleep (8578 steps, 374 input jumps) and
/// wakes it by surprise, so probes, jumps and wake-up are covered too.
#[test]
fn matches_original_v51_predictions() {
    let digest = |seed: u64, s: &[(u64, u64)]| {
        let mut e = engine(seed);
        s.iter().fold(0u64, |d, &(c, x)| {
            (d ^ e.step(c, x).prediction)
                .wrapping_mul(0x0000_0100_0000_01B3)
                .rotate_left(17)
        })
    };
    assert_eq!(digest(7, &logic_drift(12_000, 7)), 0x1434_8344_efb4_b1ca);
    let mut s = wave_delta(10_000, 1, 64);
    s.extend(logic_drift(3_000, 3));
    assert_eq!(digest(1, &s), 0xeffd_2456_e0ed_814e);
}
