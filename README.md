# bkt-core

Production core of **BKT v5.1** (*bit compression market*): an online predictor of the next
`u64` word in a stream. It is a micro-economy of 1024 bit agents that bet on their predictions
and compete for the lowest compression error `popcount(x ^ x̂)`.

One crate serves two targets:

- **Servers and desktops** (Linux, macOS): a Home Assistant sensor sentinel, using `std` and
  aarch64 NEON.
- **Microcontrollers**: Raspberry Pi Pico firmware (RP2040, ARM Cortex-M0+, `thumbv6m-none-eabi`),
  using `no_std` with no allocator.

| property | value |
|---|---|
| engine state | `size_of::<BktEngine>()` = **56 576 B** (≤ 64 KiB), 128 B aligned |
| snapshot | **44 990 B** (`b"BKT5"` + version + flags + LE payload + CRC-32) |
| heap | none: zero allocations, including in the hot loop (tested) |
| stack (thumbv6m, opt-level 3) | peak ≈ 3.8 KiB in `step` (2 664 B frame + 1 176 B LUT predict), ≈ 1 KiB in `predict`; measured from the emitted frame sizes |
| floating point | none anywhere in `src/` (statically tested) |
| hot loop | XOR/AND/OR, shifts and rotations, add/sub, compares, `popcount`; no mul/div |
| determinism | same seed + same stream = bit-identical output: NEON or scalar, any target |
| dependencies | none |

## How it works

**BKT population (512 agents).** Each agent has a rule `x̂ = (rotl(ctx, s) & rand) ^ rxor`. It
is active when `popcount((ctx ^ trig) & mask) ≤ tol`. Active agents that are confident (paper
trading: they need enough recent hits before they may bet) stake `(capital >> 4) + 1` and vote
with weight `log2(bet)` in a bit-sliced majority counter. After the true word arrives, the bank
is redistributed by *whole-word* compression error. Agents better than the betting average get
more, and all of it uses shift-add arithmetic. Bankrupt slots are refilled by *covering*: new
agents built to explain the current observation. Rich agents replicate with 1–2 bit mutations.
Money is conserved.

**LUT-Market (512 agents).** Each agent reads 6 context bits and indexes its own table of 64
two-bit saturating counters, so one agent can represent any boolean function of 6 inputs (XOR,
AND, MUX). Slot `i` serves output bit `i & 63`, so voting and settlement are regular
bit-sharded loops. v5.1 settles *sparsely*: money moves only on mispredicted bits,
low-margin bits and one round-robin bit. Tables, scores and confidence are still updated densely.

**LTM Vault.** This is optional and **off in the v5.1 configuration**. Since v0.2.0 it can be
switched on at runtime with `engine.set_vault(log2)` (1..=3, right after construction or `reset`);
snapshots record the setting in their flags field, and with the vault off they are byte-identical to v0.1.0. The lowest 1/2^k slots
of every bit form a vault. Proven agents (score ≥ 160) are promoted into it. There their table
becomes read-only and the slot is never overwritten, so knowledge survives a long foreign
regime. In the BKT bench (N=512, 5 seeds) it cut the error after returning to an old regime
from 11.6 to 8.15 bits, at a cost of +0.5 bit in steady state. The mechanism ships in
`bkt-core` and is unit-tested. `Telemetry::vault_slots` is 0 because v5.1 keeps it disabled.

**v7 influence inputs.** Optional and **off by default** (v0.2.1). `engine.set_influence_inputs(true)`
(right after construction or `reset`) ports the single-threaded part of BKT v7: a newborn LUT
agent copies the 3 most *influential* inputs of the richest agent of its bit instead of its first
3. Influence of input k = number of seen table cell pairs that differ only in index bit k and
predict a different output (6x xor/and/popcount, no extra state, size unchanged). Snapshots
record it in flag bit 2; without it they stay byte-identical to v0.1.0, and older versions reject
a snapshot that has it. The prediction stream matches the original BKT v7 hybrid bit for bit
(test `matches_original_v7_predictions`). On this 512+512 engine the gain is small, which is why
it stays off (`cargo run --release --example v7_ab`, 10 seeds; Apple M5, alternating order):

| 512+512 | v5.1 | v7 |
|---|---|---|
| bit logic, research-crate scenarios (before / return / end) | 4.84 / 6.69 / 4.36 | 4.80 / 6.48 / 4.22 |
| bit logic, `v7_ab` streams | 4.68 / 4.85 / 4.28 | 4.55 / 4.91 / 4.32 |
| wave / Δ-wave, end, `v7_ab` streams | 1.67 / 1.30 | 1.62 / 1.29 |
| latency logic / wave / Δ | 1514 / 887 / 972 ns | 1528 / 1619 / 1008 ns |

On the wave the LUT population no longer falls asleep, which costs ~80 % latency for 0.03 bit.
v7's clear gain (return after drift 7.18 -> 6.34 b) was measured on the 3-core 1024+1024 build.

**Meta-Wallet (bit auction).** Both populations predict every word. On bits where they agree,
the answer is clear. On disputed bit `j`, the population with the richer wallet `w[j]` decides.
Once `x` is revealed, both stake `w >> 3` into the bit's pot, and the one that was right takes
it. Per-bit money is conserved, so the market routes each bit to the population that predicts
it best: BKT on waves, LUT on bit logic.

**Market sleep and surprise wake-up.** A population whose decisions on disputed bits earn
nothing falls asleep. It then runs only every 8th step as a shadow probe, and the sleeping BKT
also wakes for one step on a large input jump. An integer surprise detector compares a fast
(1/8) and a slow (1/64) EMA of the error in q12 fixed point. When the fast EMA jumps clearly
above the slow one, the sleeper wakes. `StepReport::surprise_triggered` exposes that signal.

## Usage

```toml
[dependencies]
bkt-core = { git = "https://github.com/ondrasalek/bkt-core" }
# Pico / no_std:
# bkt-core = { git = "...", default-features = false, features = ["snapshot"] }
```

### std (server)

```rust
use bkt_core::BktEngine;

let mut engine = BktEngine::boxed(42);           // heap, no 56 KiB stack temporary
for (context, actual) in stream {
    let r = engine.step(context, actual);        // predict, then learn
    if r.surprise_triggered || r.error_bits > 12 {
        // r.error_mask: which bits (fields, sensors) broke the learned pattern
    }
}
let next = engine.predict(next_context);         // pure inference, &self
println!("{:?}", engine.telemetry());
```

### no_std (Raspberry Pi Pico)

```rust
#![no_std]
use core::mem::MaybeUninit;
use bkt_core::BktEngine;

// 56 KiB state in .bss, never on the stack
static mut ENGINE: MaybeUninit<BktEngine> = MaybeUninit::uninit();

fn engine() -> &'static mut BktEngine {
    // SAFETY: called once, single core
    let slot = unsafe { &mut *core::ptr::addr_of_mut!(ENGINE) };
    BktEngine::init_in_place(slot, 0xC0FFEE)       // zeroes + initialises in place
}

// persist across reboots (e.g. into a flash sector)
fn save(e: &BktEngine, buf: &mut [u8]) -> Result<usize, bkt_core::BktError> {
    e.save_to_slice(buf)                           // e.snapshot_size() bytes
}
```

### Encoders

`bkt_core::encoders` has integer-only helpers:

- thermometer code (`therm_from_level`, `therm32_from_level`, `therm_to_level`), where Hamming
  distance equals level distance;
- delta coding (`signed_therm64`, `signed_therm32` and their decoders);
- `quantize`, SDR, Gray code;
- bit-field packing (`pack`, `unpack`, `field_mask`) to put several sensors into one word.

```sh
cargo run --release --example stream_basic          # error falls on a noisy wave
cargo run --release --example anomaly_attribution   # error_mask blames the faulty sensor
```

## Features

| feature | default | effect |
|---|---|---|
| `std` | yes | `BktEngine::boxed`, `std::error::Error for BktError` |
| `simd` | yes | aarch64 NEON kernels (scan, gather, vote, update lanes, best shift). Without it, or on x86/Cortex-M, a safe scalar fallback runs with no `unsafe`. Output is bit-identical either way. |
| `snapshot` | yes | `snapshot_size`, `save_to_slice`, `load_from_slice`, `crc32`; no serde |

The only `unsafe` outside the NEON kernels is the zero-fill in `init_in_place`/`reset`. It is
sound because every field is an integer, a bool or an array of them.

## Verified benchmarks (Apple M5)

All numbers come from `bench-m5.txt` in the original BKT research crate. That crate was built
with `-C target-cpu=native` and run for 30 000 steps per synthetic scenario with seed 42 and
min latency over 3 runs. The engine row there is labelled `BKT v5 512+512` and is the v5.1
configuration shipped here. `bkt-core` reproduces its prediction stream bit for bit (test
`matches_original_v51_predictions`). Latency is per step (predict + learn).

**Prediction error in bits per 64-bit word** (before drift / after returning to regime A / end;
lower is better):

| scenario | BKT v5.1 | BKT v2 N=1024 | MLP 64-128-64 (f32) | MLP + replay |
|---|---|---|---|---|
| hidden bit logic + drift | **5.05** / **7.69** / 4.78 | 6.65 / 8.01 / 5.94 | 6.76 / 24.69 / 5.15 | 5.41 / 14.34 / 6.55 |
| noisy wave (thermometer) | 3.09 / 3.34 / 3.07 | 3.00 / 3.24 / 2.76 | 2.61 / 2.85 / 2.49 | 2.31 / 2.43 / 2.36 |
| wave, Δ-coded | 2.22 / 2.54 / 2.25 | 2.22 / 2.59 / 2.21 | 2.26 / 2.52 / 2.25 | 2.14 / 2.44 / 2.23 |
| pseudo-ECG, Δ-coded | 0.63 / 0.69 / 0.62 | 0.60 / 0.71 / 0.58 | 0.58 / 0.60 / 0.53 | 0.53 / 0.55 / 0.54 |
| **real 24-bit audio** (macOS AIFF, 48 kHz, LPC2 residual) | 0.00 / 0.01 / 0.00 | 0.00 / 0.01 / 0.00 | 0.00 / 0.01 / 0.00 | 0.00 / 0.02 / 0.00 |

| model | latency / step | memory |
|---|---|---|
| **BKT v5.1 512+512** | **944–2108 ns** (1385 logic, 1473 wave, 1035 ECG, 944 audio) | **56 576 B** |
| BKT v2 N=1024 | 1006–4582 ns | 55 936 B |
| MLP 64-128-64 (f32, SGD) | 4189–4686 ns | 67 840 B |
| MLP + replay k=2 | 12 529–14 201 ns | 133 376 B |
| Tsetlin machine 64×64 | 12 667–34 814 ns | 524 288 B |

**Real 24-bit audio as a compressor.** The source was macOS Submarine → Glass → Submarine, and
the residual after LPC2 was coded with Rice codes. Results in bits per sample (raw = 24.00):

| method | bits/sample | ratio |
|---|---|---|
| MLP 64-128-64 | 12.679 | 1.89× |
| **BKT v5.1** | **12.705** | **1.89×**, at 944 ns per step (fastest model) |
| LPC2 + Rice (Shorten/FLAC fixed) | 12.810 | 1.87× |
| xz -9e (whole file) | 14.163 | 1.69× |
| zstd -19 (whole file) | 14.810 | 1.62× |

### Where BKT does *not* shine

- **Real 24-bit audio.** The gain over plain LPC2 + Rice is only about 1%. The quantisation
  step is coarse, so most corrections are 0. BKT wins on speed, not on ratio.
- **General bytes.** On `/bin/zsh` → dictionary → zsh, BKT v5.1 needs 4.98 bits/byte. A
  64 KiB order-1 context model needs 3.70 and `xz -9e` needs 2.87. A single deterministic
  prediction per byte is the wrong tool where probabilistic context modelling wins.
- **Branch traces.** BKT mispredicts 18.2% of branches before drift. A 4 KiB perceptron
  mispredicts 14.5% at 588 ns, and MLP + replay 10.6% at 14.2 µs.
- **Smooth signals in steady state.** The f32 MLPs and context mixing are as good or slightly
  better on waves and ECG: compression 0.4–5% better than v5.1. v5.1 runs about 9–13× faster
  than MLP + replay in 2.4× less memory, and the sleeping BKT population costs about 3% on ECG.
- **Bit logic at seed 42.** The error before drift is 5.05 bits, just above the 5.0 target.
  Seeds 1 and 2 give 4.50 and 4.87 bits.

BKT is strongest on streams with **hidden bit-level logic and regime changes**, where
f32 networks forget. It runs within a fixed 56 KiB budget with no floating point, which is what
a Cortex-M0+ needs.

## Verification gates

```sh
cargo test                                              # NEON on aarch64
cargo test --no-default-features --features snapshot    # scalar path, same golden hash
cargo clippy --all-targets -- -D warnings
cargo check --no-default-features --features snapshot --target thumbv6m-none-eabi
```

The tests cover:

- convergence;
- the LTM Vault against forgetting;
- surprise wake-up;
- `predict == step().prediction`;
- the golden determinism hash;
- parity with the original v5.1;
- zero allocations;
- no float types in `src/`;
- `size_of ≤ 65 536`;
- snapshot roundtrip with 500 identical steps afterwards;
- rejection of bad CRC, magic, version and length.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
