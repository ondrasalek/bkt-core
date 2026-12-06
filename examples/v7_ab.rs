//! v5.1 vs v7 influence inputs on the single-threaded 512+512 engine.
//! Error: mean of 10 seeds (bits/word) before drift / after returning to regime A / end.
//! Latency: seed 42, alternating order, min of 6 runs per variant (ns per step).
//! `cargo run --release --example v7_ab`
#[path = "../tests/common/mod.rs"]
mod common;
use common::*;
use std::time::Instant;

fn engine_v(seed: u64, v7: bool) -> Box<bkt_core::BktEngine> {
    let mut e = engine(seed);
    e.set_influence_inputs(v7);
    e
}

fn main() {
    let n = 30_000;
    let (a, b, w) = (n / 3, 2 * n / 3, 3_000);
    let names = ["logic", "wave", "delta"];
    for v7 in [false, true] {
        let mut acc = [0u64; 9];
        for sd in 1..=10 {
            let sc = [logic_drift(n, sd), wave_abs(n, sd), wave_delta(n, sd, 64)];
            for (si, s) in sc.iter().enumerate() {
                let errs = run(&mut engine_v(sd, v7), s);
                acc[si * 3] += mean_mbits(&errs, a - w, a);
                acc[si * 3 + 1] += mean_mbits(&errs, b, b + w);
                acc[si * 3 + 2] += mean_mbits(&errs, n - w, n);
            }
        }
        let f = |i: usize| format!("{:.2}", acc[i] as f64 / 10_000.0);
        print!("{:<5}", if v7 { "v7" } else { "v5.1" });
        for (si, name) in names.iter().enumerate() {
            print!("  {name} {}/{}/{}", f(si * 3), f(si * 3 + 1), f(si * 3 + 2));
        }
        println!();
    }
    let sc = [logic_drift(n, 42), wave_abs(n, 42), wave_delta(n, 42, 64)];
    for (name, s) in names.iter().zip(&sc) {
        let mut best = [f64::MAX; 2];
        for rep in 0..6 {
            for k in 0..2 {
                let v = k ^ (rep & 1);
                let mut e = engine_v(42, v == 1);
                let t0 = Instant::now();
                for &(c, x) in s {
                    std::hint::black_box(e.step(c, x));
                }
                best[v] = best[v].min(t0.elapsed().as_nanos() as f64 / s.len() as f64);
            }
        }
        println!("{name:<5}  v5.1 {:>5.0} ns  v7 {:>5.0} ns", best[0], best[1]);
    }
}
