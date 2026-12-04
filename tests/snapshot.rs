//! Deterministic binary snapshot: roundtrip, determinism and rejection of bad data.
#![cfg(feature = "snapshot")]

mod common;
use bkt_core::{crc32, BktError, SNAPSHOT_MAGIC};
use common::*;

fn trained(seed: u64, steps: usize) -> (Box<bkt_core::BktEngine>, Stream) {
    let mut s = logic_drift(steps, seed);
    s.extend(wave_delta(steps, seed, 50));
    let mut e = engine(seed);
    for &(c, x) in &s[..steps + steps / 2] {
        e.step(c, x);
    }
    (e, s)
}

#[test]
fn snapshot_roundtrip() {
    let (mut a, s) = trained(11, 4_000);
    let n = a.snapshot_size();
    println!("snapshot_size() = {n} B");
    let mut buf = vec![0u8; n + 16];
    assert_eq!(a.save_to_slice(&mut buf), Ok(n));
    assert_eq!(buf[..4], SNAPSHOT_MAGIC);

    // load into an engine with a different seed and history
    let mut b = engine(999);
    run(&mut b, &logic_drift(700, 1));
    b.load_from_slice(&buf).unwrap();
    assert_eq!(a.telemetry(), b.telemetry());
    let mut again = vec![0u8; n];
    b.save_to_slice(&mut again).unwrap();
    assert_eq!(
        buf[..n],
        again[..],
        "save -> load -> save must be byte identical"
    );

    // the next 500 steps are bit-identical
    for &(c, x) in &s[6_000..6_500] {
        assert_eq!(a.predict(c), b.predict(c));
        assert_eq!(a.step(c, x), b.step(c, x));
    }
    assert_eq!(a.telemetry(), b.telemetry());
}

/// Roundtrip while both populations are awake (mid bit-logic), so a field missing from the
/// snapshot cannot hide behind a sleeping population.
#[test]
fn snapshot_roundtrip_both_awake() {
    let s = logic_drift(4_000, 21);
    let mut a = engine(21);
    run(&mut a, &s[..3_000]);
    let mut buf = vec![0u8; a.snapshot_size()];
    a.save_to_slice(&mut buf).unwrap();
    let mut b = engine(77);
    b.load_from_slice(&buf).unwrap();
    for &(c, x) in &s[3_000..3_500] {
        let (ra, rb) = (a.step(c, x), b.step(c, x));
        assert_eq!(ra, rb);
        assert_eq!(ra.active_mask, 3);
    }
    assert_eq!(a.telemetry(), b.telemetry());
}

#[test]
fn snapshot_rejects_corrupted_crc() {
    let (a, _) = trained(12, 2_000);
    let n = a.snapshot_size();
    let mut buf = vec![0u8; n];
    a.save_to_slice(&mut buf).unwrap();

    let mut b = engine(5);
    let mut before = vec![0u8; n];
    b.save_to_slice(&mut before).unwrap();
    for pos in [8, n / 2, n - 5, n - 1] {
        let mut bad = buf.clone();
        bad[pos] ^= 0x10;
        assert_eq!(
            b.load_from_slice(&bad),
            Err(BktError::ChecksumMismatch),
            "flip at {pos}"
        );
    }
    // a failed load leaves the engine untouched
    let mut after = vec![0u8; n];
    b.save_to_slice(&mut after).unwrap();
    assert_eq!(before, after);
}

#[test]
fn snapshot_header_and_buffer_errors() {
    let a = engine(1);
    let n = a.snapshot_size();
    let mut buf = vec![0u8; n];
    assert_eq!(
        a.save_to_slice(&mut buf[..n - 1]),
        Err(BktError::BufferTooSmall)
    );
    a.save_to_slice(&mut buf).unwrap();
    let mut b = engine(2);
    assert_eq!(
        b.load_from_slice(&buf[..n - 1]),
        Err(BktError::BufferTooSmall)
    );
    assert_eq!(b.load_from_slice(&buf[..3]), Err(BktError::BufferTooSmall));

    let mut bad = buf.clone();
    bad[0] = b'X';
    assert_eq!(b.load_from_slice(&bad), Err(BktError::InvalidMagic));

    let mut bad = buf.clone();
    bad[4] = 2; // version 2, CRC refreshed so only the version is wrong
    let crc = crc32(&bad[..n - 4]).to_le_bytes();
    bad[n - 4..].copy_from_slice(&crc);
    assert_eq!(b.load_from_slice(&bad), Err(BktError::UnsupportedVersion));
}

#[test]
fn snapshot_is_deterministic() {
    let (a, _) = trained(13, 1_500);
    let (b, _) = trained(13, 1_500);
    let n = a.snapshot_size();
    let (mut x, mut y) = (vec![0u8; n], vec![0u8; n]);
    a.save_to_slice(&mut x).unwrap();
    b.save_to_slice(&mut y).unwrap();
    assert_eq!(x, y);
}
