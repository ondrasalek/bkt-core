//! Zero heap allocations in the hot loop (step, predict, telemetry, reset, snapshot save/load).

mod common;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

struct Counting;
// count only on the measuring thread (other tests run in parallel)
thread_local! { static ARMED: Cell<bool> = const { Cell::new(false) }; }
static ALLOCS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if ARMED.try_with(|a| a.get()).unwrap_or(false) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn hot_loop_does_not_allocate() {
    let logic = common::logic_drift(5_000, 3);
    let wave = common::wave_delta(5_000, 3, 64);
    let mut e = common::engine(3);
    #[cfg(feature = "snapshot")]
    let mut buf = vec![0u8; e.snapshot_size()];
    let before = ALLOCS.load(Ordering::Relaxed);
    ARMED.with(|a| a.set(true));
    let mut acc = 0u64;
    for s in [&logic, &wave] {
        for &(c, x) in s.iter() {
            acc ^= e.predict(c);
            acc ^= e.step(c, x).error_mask;
        }
        acc ^= e.telemetry().steps;
    }
    #[cfg(feature = "snapshot")]
    {
        e.save_to_slice(&mut buf).unwrap();
        e.load_from_slice(&buf).unwrap();
    }
    e.reset(4);
    ARMED.with(|a| a.set(false));
    std::hint::black_box(acc);
    assert_eq!(
        ALLOCS.load(Ordering::Relaxed) - before,
        0,
        "allocation in the hot loop"
    );
}
