//! Per-bit anomaly attribution: four sensors share one u64 word (16-bit fields). The engine
//! learns their joint dynamics; on a fault, `error_mask` tells which sensor broke the pattern.
//!
//! cargo run --release --example anomaly_attribution

use bkt_core::encoders::{pack, therm_from_level, unpack};
use bkt_core::BktEngine;

const NAMES: [&str; 4] = ["temperature", "humidity", "power", "door"];

/// Each sensor as a 16-level thermometer in its own 16-bit field.
fn encode(levels: [u32; 4]) -> u64 {
    (0..4).fold(0, |w, k| {
        pack(w, therm_from_level(levels[k]), 16 * k as u32, 16)
    })
}

/// Deterministic dynamics: every reading follows from the previous word.
fn sensors(t: u32) -> [u32; 4] {
    let temp = 4 + t % 9; // sawtooth
    let hum = 12 - t % 5; // falling sawtooth
    let power = if t % 2 == 0 { 5 } else { 9 }; // alternating load
    [temp, hum, power, 0]
}

fn main() {
    let mut engine = BktEngine::boxed(7);
    let mut prev = encode(sensors(0));
    let (mut false_bits, mut quiet_steps) = (0u32, 0u32);
    for t in 1..20_000u32 {
        let mut levels = sensors(t);
        let fault = t >= 19_000 && t % 97 == 0;
        if fault {
            levels[2] = 15; // power reading stuck high
        }
        let actual = encode(levels);
        let r = engine.step(prev, actual);
        if t >= 19_000 {
            if fault {
                let blame: Vec<String> = (0..4)
                    .map(|k| {
                        (
                            NAMES[k],
                            unpack(r.error_mask, 16 * k as u32, 16).count_ones(),
                        )
                    })
                    .filter(|&(_, bits)| bits > 0)
                    .map(|(n, bits)| format!("{n} ({bits} b)"))
                    .collect();
                println!(
                    "t={t}: fault injected -> {} wrong bits, blame: {}",
                    r.error_bits,
                    blame.join(", ")
                );
            } else if t % 97 != 1 {
                // (the step after a fault sees an unusual context, so it is not counted)
                false_bits += r.error_bits as u32;
                quiet_steps += 1;
            }
        }
        prev = actual;
    }
    println!("normal steps in the last 1000: {quiet_steps}, wrong bits on them: {false_bits}");
}
