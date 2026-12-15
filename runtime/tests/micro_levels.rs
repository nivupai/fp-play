//! R7c: MXFP4 and NVFP4 as precision levels. The block-pair product against
//! independent Python `Fraction` vectors, the stored layout against
//! `micro::store`, and the wiring of every site.

use fp_play_runtime::decoder::config::DecoderConfig;
use fp_play_runtime::decoder::decode::prompts;
use fp_play_runtime::format::Format;
use fp_play_runtime::precision::micro::{self, Micro};
use fp_play_runtime::precision::micro_levels::{dot_vector_check, MicroMatrix};
use fp_play_runtime::precision::model::{site_product, MasterWeights, PolicyModel};
use fp_play_runtime::precision::policy::{Level, Policy, Site};
use fp_play_runtime::rng::SplitMix64;

const VECTORS: &str = include_str!("vectors/micro-dots.txt");

#[test]
fn block_pair_products_match_the_python_vectors() {
    let (mx, nv) = dot_vector_check(VECTORS, |m, x| m.apply(x)).unwrap();
    assert_eq!((mx, nv), (305, 305));
}

/// The stored matrix is R7b's layout: MXFP4 row by row, NVFP4 as one tensor.
#[test]
fn stored_rows_are_the_r7b_layout() {
    let w = MasterWeights::generate(&DecoderConfig::REFERENCE);
    let m = &w.layers[0].w_gate;
    for f in Micro::ALL {
        let stored = MicroMatrix::new(f, m.rows, m.cols, &m.w);
        let want: Vec<f32> = match f {
            Micro::Mxfp4 => m.w.chunks(m.cols).flat_map(|row| micro::store(f, row)).collect(),
            Micro::Nvfp4 => micro::store(f, &m.w),
        };
        let got: Vec<f32> = (0..m.rows).flat_map(|o| stored.row(o)).collect();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{}",
            f.name()
        );
    }
}

/// The product is close to the binary64 product of the decoded values: the
/// only differences are the per-block and tensor-scale roundings.
#[test]
fn product_is_the_dot_of_the_decoded_values_up_to_rounding() {
    let w = MasterWeights::generate(&DecoderConfig::TINY);
    let m = &w.layers[1].w_up;
    let mut rng = SplitMix64::new(0x7c01);
    let x: Vec<f32> = (0..m.cols).map(|_| rng.next_normalish() as f32).collect();
    for f in Micro::ALL {
        let stored = MicroMatrix::new(f, m.rows, m.cols, &m.w);
        let xs = micro::store(f, &x);
        let got = stored.apply(&x);
        for (o, &g) in got.iter().enumerate() {
            let row = stored.row(o);
            let exact: f64 = row.iter().zip(&xs).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            let magnitude: f64 = row
                .iter()
                .zip(&xs)
                .map(|(&a, &b)| (f64::from(a) * f64::from(b)).abs())
                .sum();
            assert!(
                (f64::from(g) - exact).abs() <= 1e-5 * magnitude,
                "{} row {o}: {g} against {exact}",
                f.name()
            );
        }
    }
}

#[test]
fn micro_levels_compute_their_site_as_the_block_pair_product() {
    let c = DecoderConfig::TINY;
    let w = MasterWeights::generate(&c);
    let m = &w.layers[0].w_down;
    let mut rng = SplitMix64::new(0x7c02);
    let x: Vec<f32> = (0..m.cols).map(|_| rng.next_normalish() as f32).collect();
    for level in Level::MICRO {
        let f = level.micro().unwrap();
        let got = site_product(&Policy::uniform(c.layers, level), m, level, &x);
        assert_eq!(
            got,
            MicroMatrix::new(f, m.rows, m.cols, &m.w).apply(&x),
            "{}",
            level.name()
        );
        assert_eq!(level.accumulator(), Format::Fp32);
        assert!(level.narrow().is_none());
        assert_eq!(level.name(), f.name());
    }
    // The recorded R4 artifacts iterate EVERY: the new levels are not in it.
    assert!(Level::MICRO.iter().all(|l| !Level::EVERY.contains(l)));
}

/// Lowering any single site to a 4-bit level changes some logit, and
/// nothing becomes non-finite.
#[test]
fn every_site_is_wired_to_its_micro_level() {
    let c = DecoderConfig::TINY;
    let w = MasterWeights::generate(&c);
    let p = &prompts(0x7c03, 1, 10, c.vocab)[0];
    let base = PolicyModel::new(c, &w, Policy::uniform(c.layers, Level::Fp32)).teacher_forced(p);
    for level in Level::MICRO {
        for site in Site::all(c.layers) {
            let got = PolicyModel::new(c, &w, Policy::only(c.layers, site, level)).teacher_forced(p);
            assert_ne!(got, base, "{} at {}", site.name(), level.name());
            assert!(got.iter().flatten().all(|v| v.is_finite()));
        }
        let all = PolicyModel::new(c, &w, Policy::uniform(c.layers, level)).teacher_forced(p);
        assert!(all.iter().flatten().all(|v| v.is_finite()), "{}", level.name());
    }
}

/// A non-finite activation makes every output NaN.
#[test]
fn non_finite_activations_give_nan() {
    for f in Micro::ALL {
        let m = MicroMatrix::new(f, 2, 32, &[0.5; 64]);
        let mut x = [1.0f32; 32];
        x[31] = f32::INFINITY;
        assert!(m.apply(&x).iter().all(|v| v.is_nan()));
        assert_eq!(m.blocks_per_row(), 32 / f.block());
    }
}
