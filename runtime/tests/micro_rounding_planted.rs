//! Planted R7d bugs, each caught by a named check (`planted-bugs` builds only).
#![cfg(feature = "planted-bugs")]

use fp_play_runtime::precision::micro::{
    mx_block_mode_planted, quantize_e2m1_mode, quantize_e2m1_mode_planted, split_e2m1, MicroMutation, NvTensor,
    Rounding,
};
use fp_play_runtime::precision::micro_rounding::{frequency_check, rounding_vector_check};
use fp_play_runtime::rng::SplitMix64;

const VECTORS: &str = include_str!("vectors/micro-rounding.txt");

/// Flooring instead of truncating (negative elements move away from zero):
/// caught by the Python toward-zero vectors, for elements and for blocks.
#[test]
fn toward_zero_flooring_is_caught_by_the_python_vectors() {
    let bug = MicroMutation::TowardZeroFloors;
    let rz = Rounding::TowardZero;
    let good = |w, s| quantize_e2m1_mode(w, s, rz, &mut SplitMix64::new(0));
    let nv = |x: &[f32]| NvTensor::with_rounding(x, rz, &mut SplitMix64::new(0));
    let e = rounding_vector_check(
        VECTORS,
        |w, s| quantize_e2m1_mode_planted(w, s, rz, &mut SplitMix64::new(0), bug),
        |x| mx_block_mode_planted(x, rz, &mut SplitMix64::new(0), bug),
        nv,
        split_e2m1,
    )
    .unwrap_err();
    assert!(e.starts_with("`rz "), "{e}");
    let e = rounding_vector_check(
        VECTORS,
        good,
        |x| mx_block_mode_planted(x, rz, &mut SplitMix64::new(0), bug),
        nv,
        split_e2m1,
    )
    .unwrap_err();
    assert!(e.starts_with("`rzmx "), "{e}");
}

/// A fair coin instead of the remainder: caught by the frequency check.
#[test]
fn stochastic_coin_flip_is_caught_by_the_frequency_check() {
    let bug = MicroMutation::StochasticCoinFlip;
    let e = frequency_check(200_000, |w, s, rng| {
        quantize_e2m1_mode_planted(w, s, Rounding::Stochastic, rng, bug)
    })
    .unwrap_err();
    eprintln!("StochasticCoinFlip: {e}");
    assert!(frequency_check(200_000, |w, s, rng| quantize_e2m1_mode(w, s, Rounding::Stochastic, rng)).is_ok());
}
