//! Planted R9 bugs, each caught by the Python references (`planted-bugs`
//! builds only).
#![cfg(feature = "planted-bugs")]

use fp_play_runtime::precision::micro::Micro;
use fp_play_runtime::quant::methods::{
    compensation_elements, compensation_elements_planted, hadamard_transform, vector_check,
};

const VECTORS: &str = include_str!("vectors/quant.txt");

/// Columns quantized independently: caught by the exact-rational
/// compensation vectors.
#[test]
fn missing_error_propagation_is_caught_by_the_python_vectors() {
    let e = vector_check(
        VECTORS,
        |x| hadamard_transform(x, false),
        |rows, cols, w, c| compensation_elements_planted(Micro::Mxfp4, rows, cols, w, c),
    )
    .unwrap_err();
    assert!(e.starts_with("comp"), "{e}");
}

/// A wrong butterfly sign: caught by the exact transform vectors.
#[test]
fn flipped_hadamard_butterfly_is_caught_by_the_python_vectors() {
    let e = vector_check(
        VECTORS,
        |x| hadamard_transform(x, true),
        |rows, cols, w, c| compensation_elements(Micro::Mxfp4, rows, cols, w, c),
    )
    .unwrap_err();
    assert!(e.starts_with("fwht"), "{e}");
}
