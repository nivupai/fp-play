//! Planted R7c bugs, each caught by the Python block-pair product vectors
//! (`planted-bugs` builds only).
#![cfg(feature = "planted-bugs")]

use fp_play_runtime::precision::micro_levels::{apply_planted, dot_vector_check, MicroLevelMutation};

const VECTORS: &str = include_str!("vectors/micro-dots.txt");

#[test]
fn the_unplanted_product_passes() {
    assert!(dot_vector_check(VECTORS, |m, x| m.apply(x)).is_ok());
}

/// Every block pair scaled by the activation's first block scale.
#[test]
fn first_activation_scale_is_caught_by_the_python_vectors() {
    let bug = MicroLevelMutation::FirstActivationScale;
    let e = dot_vector_check(VECTORS, |m, x| apply_planted(m, x, bug)).unwrap_err();
    eprintln!("FirstActivationScale: {}", &e[..e.len().min(120)]);
}

/// NVFP4's two tensor scales applied with one rounding instead of two:
/// caught in the last place of an output. MXFP4 records are untouched.
#[test]
fn nvfp4_fused_tensor_scales_is_caught_by_the_python_vectors() {
    let bug = MicroLevelMutation::NvFusedTensorScales;
    let e = dot_vector_check(VECTORS, |m, x| apply_planted(m, x, bug)).unwrap_err();
    assert!(e.starts_with("nvdot"), "{e}");
    let mx_only: String = VECTORS
        .lines()
        .filter(|l| l.starts_with("mxdot"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(dot_vector_check(&mx_only, |m, x| apply_planted(m, x, bug)).is_ok());
}
