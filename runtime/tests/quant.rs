//! R9: the quantization methods against independent Python references,
//! and their defining properties on small cases. The recorded study is in
//! `tests/quant_experiment.rs` (slow).

use fp_play_runtime::precision::micro::Micro;
use fp_play_runtime::precision::model::MasterWeights;
use fp_play_runtime::quant::experiment::{skew, QuantConfig};
use fp_play_runtime::quant::methods::{
    compensation_elements, hadamard_block, hadamard_transform, migration_scales, nearest_e2m1, output_error, quantize,
    search_scales, store, vector_check, Calibration, Method, SEARCH_TENTHS,
};
use fp_play_runtime::rng::SplitMix64;

const VECTORS: &str = include_str!("vectors/quant.txt");

fn random(seed: u64, n: usize, scale: f64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    (0..n).map(|_| (rng.next_normalish() * scale) as f32).collect()
}

fn calibration(seed: u64, n: usize, cols: usize) -> (Vec<Vec<f32>>, Calibration) {
    let flat = random(seed, n * cols, 1.0);
    let vectors: Vec<Vec<f32>> = flat.chunks(cols).map(<[f32]>::to_vec).collect();
    let c = Calibration::new(&vectors);
    (vectors, c)
}

#[test]
fn methods_match_the_python_references() {
    let counts = vector_check(
        VECTORS,
        |x| hadamard_transform(x, false),
        |rows, cols, w, c| compensation_elements(Micro::Mxfp4, rows, cols, w, c),
    )
    .unwrap();
    assert_eq!(counts, (32, 40, 60));
}

/// `rtn` is the stored matrix; every method's result has the right shape
/// and is finite; the scale search records its exponent.
#[test]
fn every_method_runs_on_both_formats() {
    let (rows, cols) = (6, 64);
    let w = random(0x9001, rows * cols, 0.1);
    let (_, c) = calibration(0x9002, 96, cols);
    for f in Micro::ALL {
        for method in Method::ALL {
            let q = quantize(method, f, rows, cols, &w, &c).unwrap();
            assert_eq!(q.effective.len(), w.len());
            assert!(
                q.effective.iter().all(|v| v.is_finite()),
                "{} {}",
                f.name(),
                method.name()
            );
            assert_eq!(q.search_tenths.is_some(), method == Method::ScaleSearch);
            if method == Method::Rtn {
                assert_eq!(q.effective, store(f, cols, &w));
            }
        }
    }
}

/// The scale search returns the grid point with the smallest calibration
/// error, measured here directly from the vectors rather than through the
/// Gram matrix.
#[test]
fn scale_search_picks_the_best_exponent_on_the_calibration_set() {
    let (rows, cols) = (4, 32);
    let w = random(0x9003, rows * cols, 0.2);
    let (mut vectors, _) = calibration(0x9004, 80, cols);
    for v in &mut vectors {
        v[3] *= 20.0; // one loud channel, so the exponent matters
    }
    let c = Calibration::new(&vectors);
    let direct = |effective: &[f32]| -> f64 {
        vectors
            .iter()
            .map(|x| {
                (0..rows)
                    .map(|r| {
                        let d: f64 = (0..cols)
                            .map(|j| {
                                (f64::from(effective[r * cols + j]) - f64::from(w[r * cols + j])) * f64::from(x[j])
                            })
                            .sum();
                        d * d
                    })
                    .sum::<f64>()
            })
            .sum()
    };
    for f in Micro::ALL {
        let chosen = quantize(Method::ScaleSearch, f, rows, cols, &w, &c).unwrap();
        let best = direct(&chosen.effective);
        let via_gram = output_error(rows, cols, &w, &chosen.effective, &c.gram);
        assert!((best - via_gram).abs() <= 1e-9 * best, "{best} against {via_gram}");
        // No other exponent does better (allowing rounding in the two sums).
        for tenths in SEARCH_TENTHS {
            let s = search_scales(&c, tenths);
            let moved: Vec<f32> = w.iter().enumerate().map(|(i, &v)| v * s[i % cols]).collect();
            let e: Vec<f32> = store(f, cols, &moved)
                .into_iter()
                .enumerate()
                .map(|(i, v)| v / s[i % cols])
                .collect();
            assert!(direct(&e) >= best * (1.0 - 1e-9), "{} tenths {tenths}", f.name());
        }
        assert!(
            chosen.search_tenths.unwrap() > 0,
            "the loud channel should move the exponent"
        );
    }
    // Exponent 0 is the identity scaling; the scales are normalized.
    assert!(search_scales(&c, 0).iter().all(|&s| s == 1.0));
    let s = search_scales(&c, 5);
    let (lo, hi) = s
        .iter()
        .fold((f32::INFINITY, 0.0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    assert!((f64::from(lo) * f64::from(hi) - 1.0).abs() < 1e-6);
}

/// Scale migration balances each channel: the activation range after
/// scaling equals the scaled weight column's range.
#[test]
fn scale_migration_balances_activation_and_weight_ranges() {
    let (rows, cols) = (5, 16);
    let w = random(0x9005, rows * cols, 0.05);
    let (_, c) = calibration(0x9006, 40, cols);
    let s = migration_scales(rows, cols, &w, &c);
    for j in 0..cols {
        let wmax = (0..rows).map(|r| f64::from(w[r * cols + j]).abs()).fold(0.0, f64::max);
        let (activation, weight) = (c.max_abs[j] / f64::from(s[j]), wmax * f64::from(s[j]));
        assert!((activation / weight - 1.0).abs() < 1e-6, "channel {j}");
    }
}

/// On the calibration set itself, spreading the error never loses to
/// quantizing the same columns with the same scales independently.
#[test]
fn error_compensation_lowers_the_calibration_error() {
    let (rows, cols) = (8, 64);
    let w = random(0x9007, rows * cols, 0.1);
    let mut rng = SplitMix64::new(0x9008);
    // Correlated channels: a shared component plus an own one.
    let vectors: Vec<Vec<f32>> = (0..160)
        .map(|_| {
            let shared = rng.next_normalish();
            (0..cols)
                .map(|_| (shared + 0.5 * rng.next_normalish()) as f32)
                .collect()
        })
        .collect();
    let c = Calibration::new(&vectors);
    for f in Micro::ALL {
        let rtn = quantize(Method::Rtn, f, rows, cols, &w, &c).unwrap();
        let comp = quantize(Method::Compensation, f, rows, cols, &w, &c).unwrap();
        let (a, b) = (
            output_error(rows, cols, &w, &rtn.effective, &c.gram),
            output_error(rows, cols, &w, &comp.effective, &c.gram),
        );
        assert!(b < 0.5 * a, "{}: {b} against {a}", f.name());
    }
    assert_eq!(nearest_e2m1(-2.4), -2.0);
    assert_eq!(nearest_e2m1(2.5), 2.0);
    assert_eq!(nearest_e2m1(9.0), 6.0);
    assert_eq!(nearest_e2m1(0.2), 0.0);
}

/// The rotation is orthonormal: rotating twice is the identity, and a
/// matrix whose rotation is exactly storable comes back unchanged.
#[test]
fn hadamard_rotation_is_orthonormal() {
    assert_eq!(
        (hadamard_block(256), hadamard_block(704), hadamard_block(40)),
        (256, 64, 8)
    );
    let x: Vec<f64> = random(0x9009, 64, 1.0).into_iter().map(f64::from).collect();
    let twice = hadamard_transform(&hadamard_transform(&x, false), false);
    for (a, b) in twice.iter().zip(&x) {
        assert!((a / 64.0 - b).abs() < 1e-12);
    }
    // W = e_0 · 8 on 64 columns rotates to a row of ones: exact in FP4.
    let (rows, cols) = (2, 64);
    let mut w = vec![0.0f32; rows * cols];
    w[0] = 8.0;
    w[cols] = -8.0;
    let (_, c) = calibration(0x900a, 70, cols);
    for f in Micro::ALL {
        let q = quantize(Method::Hadamard, f, rows, cols, &w, &c).unwrap();
        assert_eq!(q.effective, w, "{}", f.name());
        // Stored directly, the same matrix loses nothing either.
        assert_eq!(store(f, cols, &w), w);
    }
}

/// The skewed model multiplies and divides by a power of two only.
#[test]
fn the_skew_moves_only_the_chosen_channels_by_a_power_of_two() {
    let c = QuantConfig::default();
    let w = MasterWeights::generate(&c.model);
    let s = skew(&w, &c);
    let factor = 2f32.powi(c.skew_log2);
    for (a, b) in w.layers.iter().zip(&s.layers) {
        let moved: Vec<usize> = (0..a.attn_norm.len())
            .filter(|&j| a.attn_norm[j] != b.attn_norm[j])
            .collect();
        assert_eq!(moved.len(), c.skew_channels);
        for (m, n) in [(&a.wq, &b.wq), (&a.wk, &b.wk), (&a.wv, &b.wv)] {
            for r in 0..m.rows {
                for j in 0..m.cols {
                    let (x, y) = (m.w[r * m.cols + j], n.w[r * m.cols + j]);
                    if moved.contains(&j) {
                        assert_eq!(y * factor, x);
                    } else {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
            }
        }
        for &j in &moved {
            assert_eq!(b.attn_norm[j], a.attn_norm[j] * factor);
        }
        assert_eq!(a.wo.w, b.wo.w);
        assert_eq!(a.w_down.w, b.w_down.w);
    }
    assert_eq!(w.embed.w, s.embed.w);
    assert_eq!(w.final_norm, s.final_norm);
}
