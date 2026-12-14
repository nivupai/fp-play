//! R12: the bit-exact reference of the MXFP4 dot-product RTL unit. The
//! committed vector file is current, the block dot agrees with the format's
//! element values, and the unit's fixed-point sum agrees with R7c's
//! block-pair product wherever both are exact.

use fp_play_runtime::precision::micro::Micro;
use fp_play_runtime::precision::micro::{decode_e2m1, decode_ue8m0, MxBlock};
use fp_play_runtime::precision::micro_hw::{
    accumulate, accumulator_value, block_dot_quarters, vectors, ACC_LSB, ACC_WIDTH, BLOCK,
};
use fp_play_runtime::precision::micro_levels::MicroMatrix;
use fp_play_runtime::rng::SplitMix64;

#[test]
fn committed_vectors_are_current() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../rtl/mxfp4/vectors/mxfp4-dot.txt");
    let recorded = std::fs::read_to_string(path)
        .expect("rtl/mxfp4/vectors/mxfp4-dot.txt missing: run `cargo run --release -- hw-vectors`");
    let fresh = vectors();
    assert!(
        fresh == recorded,
        "rtl/mxfp4/vectors/mxfp4-dot.txt is stale; run `cargo run --release -- hw-vectors`"
    );
    assert_eq!(fresh.lines().count(), 20_997);
    // Every pair of patterns in every position comes first.
    assert_eq!(
        fresh
            .lines()
            .take(32 * 256)
            .filter(|l| l.contains(" 7f 7f 000000000000 "))
            .count(),
        32 * 256
    );
}

/// The integer block dot is four times the dot product of the element
/// values, for every pair of patterns and for random blocks.
#[test]
fn block_dot_is_four_times_the_dot_of_the_element_values() {
    for a in 0..16u8 {
        for b in 0..16u8 {
            assert_eq!(
                f64::from(block_dot_quarters(&[a], &[b])),
                4.0 * decode_e2m1(a) * decode_e2m1(b)
            );
        }
    }
    let mut rng = SplitMix64::new(0xc001);
    for _ in 0..2000 {
        let w: Vec<u8> = (0..BLOCK).map(|_| rng.below(16) as u8).collect();
        let x: Vec<u8> = (0..BLOCK).map(|_| rng.below(16) as u8).collect();
        let exact: f64 = w.iter().zip(&x).map(|(&a, &b)| decode_e2m1(a) * decode_e2m1(b)).sum();
        let got = block_dot_quarters(&w, &x);
        assert_eq!(f64::from(got), 4.0 * exact);
        assert!(got.abs() <= 4608);
    }
    assert_eq!(block_dot_quarters(&[7; BLOCK], &[7; BLOCK]), 4608);
    assert_eq!(block_dot_quarters(&[7; BLOCK], &[15; BLOCK]), -4608);
}

/// Where neither rounds, the unit's fixed-point sum is R7c's block-pair
/// product: values that are multiples of 1/8 below 8 make every block term
/// and every partial sum exact in binary32 and on the accumulator's grid.
#[test]
fn the_fixed_point_sum_is_r7cs_product_where_both_are_exact() {
    let mut rng = SplitMix64::new(0xc002);
    let cols = 4 * BLOCK;
    for _ in 0..200 {
        let draw =
            |rng: &mut SplitMix64| -> Vec<f32> { (0..cols).map(|_| (rng.below(97) as f32 - 48.0) / 8.0).collect() };
        let (w, x) = (draw(&mut rng), draw(&mut rng));
        let reference = MicroMatrix::new(Micro::Mxfp4, 1, cols, &w).apply(&x)[0];
        let mut acc = 0i64;
        for (wc, xc) in w.chunks(BLOCK).zip(x.chunks(BLOCK)) {
            let (wb, xb) = (MxBlock::new(wc), MxBlock::new(xc));
            let exponent = i32::from(wb.scale) + i32::from(xb.scale) - 254;
            let update = accumulate(acc, block_dot_quarters(&wb.elems, &xb.elems), exponent);
            assert!(!update.overflow && !update.inexact);
            assert_eq!(decode_ue8m0(wb.scale) * decode_ue8m0(xb.scale), 2f64.powi(exponent));
            acc = update.acc;
        }
        assert_eq!(accumulator_value(acc), f64::from(reference));
    }
    assert_eq!((ACC_WIDTH, ACC_LSB), (48, -24));
}
