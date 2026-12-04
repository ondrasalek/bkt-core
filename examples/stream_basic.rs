//! Predict a noisy integer wave one step ahead and watch the error fall.
//!
//! cargo run --release --example stream_basic

use bkt_core::encoders::{therm32_from_level, therm_from_level, therm_to_level};
use bkt_core::BktEngine;

fn main() {
    let mut engine = BktEngine::boxed(42);
    let mut noise = 0x9E37_79B9_7F4A_7C15u64;
    // triangle wave, period 50 steps, levels 0..=64, +-1 level noise
    let mut level = |t: u32| -> u32 {
        noise ^= noise << 13;
        noise ^= noise >> 7;
        noise ^= noise << 17;
        let ph = t % 50;
        let base = if ph < 25 {
            ph * 64 / 25
        } else {
            (50 - ph) * 64 / 25
        };
        (base + (noise % 3) as u32).saturating_sub(1).min(64)
    };
    let (mut prev2, mut prev1) = (level(0), level(1));
    let mut window_err = 0u32;
    for t in 2..20_002u32 {
        let now = level(t);
        // context: the last two levels as 32-bit thermometers; target: 64-bit thermometer
        let context = therm32_from_level(prev1 / 2) | (therm32_from_level(prev2 / 2) << 32);
        let actual = therm_from_level(now);
        let report = engine.step(context, actual);
        window_err += report.error_bits as u32;
        if (t - 1) % 2_000 == 0 {
            println!(
                "t={t:>6}  mean error {:>5.2} levels / step   predicted level {:>2} (actual {now:>2})   {:?}",
                window_err as f32 / 2_000.0,
                therm_to_level(report.prediction),
                engine.telemetry().sleep,
            );
            window_err = 0;
        }
        (prev2, prev1) = (prev1, now);
    }
    println!(
        "engine: {} B, {:?}",
        BktEngine::footprint_bytes(),
        engine.telemetry()
    );
}
