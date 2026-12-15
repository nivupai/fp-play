//! R7d: element rounding modes. Toward zero and the stochastic probability
//! against independent Python `Fraction` vectors, a frequency check of the
//! seeded draws, and the recorded bias experiment (results/r7-rounding.*).

use std::sync::OnceLock;

use fp_play_runtime::decoder::config::DecoderConfig;
use fp_play_runtime::precision::micro::{
    quantize_e2m1, quantize_e2m1_mode, split_e2m1, store, store_mode, Micro, MxBlock, NvTensor, Rounding,
};
use fp_play_runtime::precision::micro_rounding::{
    frequency_check, rounding_vector_check, run, to_json, to_markdown, RoundingConfig, RoundingResult,
};
use fp_play_runtime::precision::model::MasterWeights;
use fp_play_runtime::rng::SplitMix64;
use fp_play_runtime::train::load_trained;

const VECTORS: &str = include_str!("vectors/micro-rounding.txt");

fn unused() -> SplitMix64 {
    SplitMix64::new(0)
}

#[test]
fn toward_zero_and_stochastic_probabilities_match_the_python_vectors() {
    let counts = rounding_vector_check(
        VECTORS,
        |w, s| quantize_e2m1_mode(w, s, Rounding::TowardZero, &mut unused()),
        |x| MxBlock::with_rounding(x, Rounding::TowardZero, &mut unused()),
        |x| NvTensor::with_rounding(x, Rounding::TowardZero, &mut unused()),
        split_e2m1,
    )
    .unwrap();
    assert_eq!(counts.0, counts.3);
    assert_eq!((counts.1, counts.2), (401, 402));
    assert!(counts.0 > 4000, "{counts:?}");
}

#[test]
fn stochastic_draws_follow_the_exact_probability() {
    let n = frequency_check(200_000, |w, s, rng| quantize_e2m1_mode(w, s, Rounding::Stochastic, rng)).unwrap();
    assert_eq!(n, 8);
}

/// The nearest-even mode is the original conversion, and never draws.
#[test]
fn nearest_even_mode_is_the_original_conversion() {
    let mut rng = SplitMix64::new(0x7d01);
    let x: Vec<f32> = (0..96).map(|_| rng.next_normalish() as f32).collect();
    let mut draw = SplitMix64::new(5);
    for &w in &x {
        assert_eq!(
            quantize_e2m1_mode(w, 0.37, Rounding::NearestEven, &mut draw),
            quantize_e2m1(w, 0.37)
        );
    }
    for f in Micro::ALL {
        assert_eq!(store_mode(f, &x, Rounding::NearestEven, &mut draw), store(f, &x));
    }
    assert_eq!(draw.next_u64(), SplitMix64::new(5).next_u64());
}

#[test]
fn modes_bracket_the_quotient() {
    let mut rng = SplitMix64::new(0x7d02);
    let mut draw = SplitMix64::new(0x7d03);
    for _ in 0..50_000 {
        let w = (rng.next_normalish() * 2.5) as f32;
        let s = (0.05 + rng.next_unit()) as f32;
        let q = (f64::from(w) / f64::from(s)).abs();
        let split = split_e2m1(w, s);
        assert!(split.lo <= split.hi && split.up_num < split.up_den);
        let rz = quantize_e2m1_mode(w, s, Rounding::TowardZero, &mut draw);
        assert_eq!(rz.abs(), split.lo, "{w} / {s}");
        assert!(rz.abs() <= q * (1.0 + 1e-12));
        let sr = quantize_e2m1_mode(w, s, Rounding::Stochastic, &mut draw);
        assert!(sr.abs() == split.lo || sr.abs() == split.hi);
        assert_eq!(sr.is_sign_negative(), w.is_sign_negative());
        let near = quantize_e2m1(w, s).abs();
        assert!(near == split.lo || near == split.hi);
    }
    // A value of the format is kept by every mode, without a draw.
    let before = SplitMix64::new(9).next_u64();
    let mut d = SplitMix64::new(9);
    for mode in Rounding::ALL {
        assert_eq!(quantize_e2m1_mode(-0.75, 0.5, mode, &mut d), -1.5);
        assert_eq!(quantize_e2m1_mode(100.0, 1.0, mode, &mut d), 6.0);
    }
    assert_eq!(d.next_u64(), before);
}

#[test]
fn stochastic_storage_is_reproducible_from_its_seed() {
    let mut rng = SplitMix64::new(0x7d04);
    let x: Vec<f32> = (0..160).map(|_| rng.next_normalish() as f32).collect();
    for f in Micro::ALL {
        let a = store_mode(f, &x, Rounding::Stochastic, &mut SplitMix64::new(1));
        let b = store_mode(f, &x, Rounding::Stochastic, &mut SplitMix64::new(1));
        let c = store_mode(f, &x, Rounding::Stochastic, &mut SplitMix64::new(2));
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}

fn result() -> &'static RoundingResult {
    static RESULT: OnceLock<RoundingResult> = OnceLock::new();
    RESULT.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/results/r4-trained-weights.bin");
        let trained = load_trained(&std::fs::read(path).expect("weights file")).unwrap();
        run(
            &RoundingConfig::default(),
            &MasterWeights::generate(&DecoderConfig::TINY),
            &trained,
        )
    })
}

#[test]
fn recorded_artifact_is_current() {
    let command = "fp-play-runtime experiment --out results";
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/results");
    let recorded_json = std::fs::read_to_string(format!("{dir}/r7-rounding.json"))
        .expect("results/r7-rounding.json missing: run `cargo run --release -- experiment --out results`");
    let recorded_md = std::fs::read_to_string(format!("{dir}/r7-rounding.md")).unwrap();
    assert!(
        to_json(result(), command).to_pretty() == recorded_json,
        "results/r7-rounding.json is stale; re-run the documented command"
    );
    assert!(
        to_markdown(result(), command) == recorded_md,
        "results/r7-rounding.md is stale; re-run the documented command"
    );
}

/// The properties the report's sentences rely on.
#[test]
fn biases_have_the_signs_the_report_states() {
    for m in &result().models {
        for f in &m.formats {
            let (near, zero, stoch) = (Rounding::NearestEven, Rounding::TowardZero, Rounding::Stochastic);
            // Toward zero shrinks every inexact element.
            assert!(f.magnitude_bias(zero) < -0.05, "{} {}", m.model, f.format.name());
            assert!(f.magnitude_bias(zero) < f.magnitude_bias(near).min(f.magnitude_bias(stoch)));
            // Nearest even has the smallest single-conversion error.
            assert!(f.relative_rms(near) < f.relative_rms(stoch).min(f.relative_rms(zero)));
            // Symmetric weights: no mode has a large signed bias.
            for mode in Rounding::ALL {
                assert!(f.signed_bias(mode).abs() < 0.01);
            }
            // Averaging helps the unsaturated weights at nearly 1/sqrt(n).
            let last = f.means.len() - 1;
            let n = (f.means[last].draws / f.means[0].draws) as f64;
            let gain = f.mean_rms_unsaturated(0) / f.mean_rms_unsaturated(last);
            assert!(
                (gain / n.sqrt() - 1.0).abs() < 0.05,
                "{} {} {gain}",
                m.model,
                f.format.name()
            );
            assert!(f.mean_rms(last) < f.relative_rms(near));
            assert_eq!(f.means[0].sum_sq_error, f.modes[stoch as usize].sum_sq_error);
        }
        // MXFP4's power-of-two scale saturates some weights; they do not average away.
        let mx = &m.formats[0];
        assert!(mx.saturated > 0);
        let last = mx.means.len() - 1;
        assert!(mx.mean_rms(last) > mx.mean_rms_unsaturated(last));
    }
}
