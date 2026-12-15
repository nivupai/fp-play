//! Planted R10 kernel bugs, each caught by the Python `Fraction` reference
//! (`planted-bugs` builds only).
#![cfg(feature = "planted-bugs")]

use fp_play_runtime::attn::kernel::{vector_check, weighted_sum, weighted_sum_planted, Form, KernelMutation};
use fp_play_runtime::format::Format;

const VECTORS: &str = include_str!("vectors/attention.txt");

fn only(kind: &str, format: &str) -> String {
    VECTORS
        .lines()
        .filter(|l| l.starts_with(&format!("{kind} {format} ")))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The online rescale skips the weighted sums.
#[test]
fn a_rescale_of_the_denominator_only_is_caught_by_the_python_reference() {
    let bug = KernelMutation::RescaleDenominatorOnly;
    let e = vector_check(VECTORS, |f, form, s, v, d| weighted_sum_planted(f, form, s, v, d, bug)).unwrap_err();
    assert!(e.starts_with("online"), "{e}");
    // The two-pass records are untouched by this bug.
    let two = [only("two", "fp32"), only("two", "bf16")].join("\n");
    assert!(vector_check(&two, |f, form, s, v, d| weighted_sum_planted(f, form, s, v, d, bug)).is_ok());
}

/// The two-pass denominator summed in FP32 whatever the format.
#[test]
fn a_wide_denominator_is_caught_by_the_python_reference() {
    let bug = KernelMutation::WideDenominator;
    let e = vector_check(&only("two", "bf16"), |f, form, s, v, d| {
        weighted_sum_planted(f, form, s, v, d, bug)
    })
    .unwrap_err();
    assert!(e.starts_with("two bf16"), "{e}");
    // In FP32 the "bug" is the definition.
    let fp32 = only("two", "fp32");
    assert!(vector_check(&fp32, |f, form, s, v, d| weighted_sum_planted(f, form, s, v, d, bug)).is_ok());
    let _ = weighted_sum(Format::Fp32, Form::TwoPass, &[0.0], &[1.0], 1);
}
