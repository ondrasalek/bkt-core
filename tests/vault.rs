//! Optional LTM Vault (v0.2.0): off by default (v5.1 unchanged), switchable at runtime, recorded
//! in snapshots.
mod common;
use common::*;

#[test]
fn vault_is_off_by_default_and_switchable() {
    let mut e = engine(3);
    assert_eq!(e.telemetry().vault_slots, 0);
    e.set_vault(1);
    assert_eq!(e.telemetry().vault_slots, 256); // 4 of 8 slots for each of 64 bits
    e.set_vault(3);
    assert_eq!(e.telemetry().vault_slots, 64);
    e.reset(3);
    assert_eq!(e.telemetry().vault_slots, 0);
}

#[test]
#[should_panic]
fn vault_rejects_out_of_range() {
    engine(3).set_vault(4);
}

#[test]
fn vault_locks_proven_agents_deterministically() {
    let s = logic_drift(30_000, 21);
    let run_vault = || {
        let mut e = engine(21);
        e.set_vault(1);
        (run(&mut e, &s), e.telemetry().vault_locked)
    };
    let (errs, locked) = run_vault();
    assert!(locked > 0, "no agent was promoted into the vault");
    assert_eq!(run_vault(), (errs.clone(), locked));
    let mut off = engine(21);
    assert_ne!(run(&mut off, &s), errs, "vault had no effect");
}

#[cfg(feature = "snapshot")]
#[test]
fn snapshot_records_the_vault() {
    use bkt_core::{crc32, BktError};
    let s = logic_drift(6_000, 5);
    let mut a = engine(5);
    a.set_vault(2);
    run(&mut a, &s[..4_000]);
    let n = a.snapshot_size();
    let mut buf = vec![0u8; n];
    a.save_to_slice(&mut buf).unwrap();
    assert_eq!(u16::from_le_bytes([buf[6], buf[7]]), 2);
    let mut b = engine(99); // vault off: the snapshot turns it on
    b.load_from_slice(&buf).unwrap();
    assert_eq!(b.telemetry().vault_slots, a.telemetry().vault_slots);
    assert_eq!(run(&mut a, &s[4_000..]), run(&mut b, &s[4_000..]));

    let mut bad = buf.clone();
    bad[6] = 4;
    let crc = crc32(&bad[..n - 4]).to_le_bytes();
    bad[n - 4..].copy_from_slice(&crc);
    assert_eq!(b.load_from_slice(&bad), Err(BktError::UnsupportedVersion));
}
