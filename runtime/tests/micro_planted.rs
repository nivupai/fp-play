//! Planted FP4 block-scaling bugs, each caught by a named check (`planted-bugs` builds only).
#![cfg(feature = "planted-bugs")]

use fp_play_runtime::precision::micro::{
    midpoint_check, mx_block_planted, nvfp4_planted, quantize_e2m1, quantize_e2m1_planted, vector_check, MicroMutation,
    MxBlock, NvTensor,
};

const VECTORS: &str = include_str!("vectors/micro.txt");

/// Ties away from zero: caught by the exhaustive midpoint check and by the
/// Python vectors (element ties, and blocks that contain ties).
#[test]
fn ties_away_from_zero_is_caught_by_the_midpoint_check() {
    let m = MicroMutation::TiesAwayFromZero;
    assert!(midpoint_check(|w, s| quantize_e2m1_planted(w, s, m)).is_err());
    assert!(vector_check(
        VECTORS,
        |w, s| quantize_e2m1_planted(w, s, m),
        MxBlock::new,
        NvTensor::new
    )
    .is_err());
    assert!(vector_check(VECTORS, quantize_e2m1, |x| mx_block_planted(x, m), NvTensor::new).is_err());
    assert!(vector_check(VECTORS, quantize_e2m1, MxBlock::new, |x| nvfp4_planted(x, m)).is_err());
}

/// ceil(log2 absmax) for the MXFP4 scale: caught by the Python vectors.
#[test]
fn mxfp4_ceil_exponent_is_caught_by_the_python_vectors() {
    let m = MicroMutation::MxCeilExponent;
    assert!(vector_check(VECTORS, quantize_e2m1, |x| mx_block_planted(x, m), NvTensor::new).is_err());
    // The other record kinds are untouched by this bug.
    assert!(vector_check(VECTORS, quantize_e2m1, MxBlock::new, |x| nvfp4_planted(x, m)).is_ok());
}

/// A truncated NVFP4 block scale: caught by the Python vectors.
#[test]
fn nvfp4_truncated_block_scale_is_caught_by_the_python_vectors() {
    let m = MicroMutation::NvScaleTruncates;
    assert!(vector_check(VECTORS, quantize_e2m1, MxBlock::new, |x| nvfp4_planted(x, m)).is_err());
    assert!(vector_check(VECTORS, quantize_e2m1, |x| mx_block_planted(x, m), NvTensor::new).is_ok());
}
