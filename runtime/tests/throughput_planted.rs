//! Planted R11 bugs, each caught by a named check (`planted-bugs` builds only).
#![cfg(feature = "planted-bugs")]

#[path = "throughput.rs"]
#[allow(dead_code, unused_imports)]
mod checks;

use fp_play_runtime::throughput::speculative::{simulate, simulate_planted};
use fp_play_runtime::throughput::{weight_bits, weight_bits_planted};

/// NVFP4 counted without its block scales: caught by the Python bit counts.
#[test]
fn missing_block_scales_are_caught_by_the_python_bit_counts() {
    assert!(checks::vector_check(weight_bits).is_ok());
    let e = checks::vector_check(weight_bits_planted).unwrap_err();
    assert!(e.starts_with("bits nvfp4"), "{e}");
}

/// A verification charged for k tokens instead of k + 1: caught by the
/// hand-timed cases.
#[test]
fn a_short_verification_step_is_caught_by_the_hand_timed_cases() {
    assert!(checks::hand_timed_check(simulate).is_ok());
    let e = checks::hand_timed_check(simulate_planted).unwrap_err();
    assert!(e.starts_with("always accepted"), "{e}");
}
