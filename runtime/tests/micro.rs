//! FP4 (E2M1) with block scales, MXFP4 and NVFP4: exhaustive pattern
//! checks, every midpoint, and the independent Python `Fraction` vectors.

use fp_play_runtime::precision::micro::{
    decode_e2m1, decode_ue8m0, encode_e2m1, midpoint_check, mxfp4, positive_values, quantize_e2m1, store, vector_check,
    Micro, MxBlock, NvTensor, E2M1_MAX,
};
use fp_play_runtime::precision::narrow::{self, Narrow};
use fp_play_runtime::rng::SplitMix64;

const VECTORS: &str = include_str!("vectors/micro.txt");

#[test]
fn all_16_e2m1_patterns_decode_as_the_independent_table() {
    let mut seen = 0;
    for line in VECTORS.lines().filter(|l| l.starts_with("d e2m1 ")) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let raw = u8::from_str_radix(f[2], 16).unwrap();
        let want = match f[3].split_once('/') {
            Some((n, d)) => n.parse::<f64>().unwrap() / d.parse::<f64>().unwrap(),
            None => f[3].parse().unwrap(),
        };
        let got = decode_e2m1(raw);
        assert_eq!(got.to_bits(), want.to_bits(), "{line}: got {got}");
        assert_eq!(encode_e2m1(got), raw, "{line}");
        seen += 1;
    }
    assert_eq!(seen, 16);
    assert_eq!(positive_values(), [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
    assert_eq!(*positive_values().last().unwrap(), E2M1_MAX);
    // Sign symmetry, signed zero included.
    for raw in 0..8u8 {
        assert_eq!(decode_e2m1(raw | 8).to_bits(), (-decode_e2m1(raw)).to_bits());
    }
}

#[test]
fn all_256_ue8m0_patterns_decode_as_the_independent_table() {
    let mut seen = 0;
    for line in VECTORS.lines().filter(|l| l.starts_with("d ue8m0 ")) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let got = decode_ue8m0(u8::from_str_radix(f[2], 16).unwrap());
        match f[3] {
            "nan" => assert!(got.is_nan(), "{line}"),
            k => assert_eq!(got, 2f64.powi(k.parse().unwrap()), "{line}"),
        }
        seen += 1;
    }
    assert_eq!(seen, 256);
    assert_eq!(decode_ue8m0(0), 2f64.powi(-127));
    assert_eq!(decode_ue8m0(254), 2f64.powi(127));
}

#[test]
fn every_midpoint_and_its_neighbours_round_correctly() {
    assert_eq!(midpoint_check(quantize_e2m1).unwrap(), 162);
}

#[test]
fn conversions_match_the_python_fraction_vectors() {
    let counts = vector_check(VECTORS, quantize_e2m1, MxBlock::new, NvTensor::new).unwrap();
    assert_eq!(counts, (4800, 887, 677));
}

#[test]
fn mxfp4_scale_and_saturation_follow_the_specification() {
    // floor(log2 5) − 2 = 0: scale 2⁰, values kept as they are.
    let b = MxBlock::new(&[5.0, 1.0, -0.25, 0.75, -0.0]);
    assert_eq!(b.scale, 127);
    // 5 is a tie between 4 and 6: to the even pattern, 4. 0.25 is a tie
    // between 0 and 0.5: to 0, keeping the sign. 0.75 ties to 1.
    assert_eq!(b.values(), [4.0, 1.0, -0.0, 1.0, -0.0]);
    assert!(b.values()[2].is_sign_negative() && b.values()[4].is_sign_negative());
    // The largest element lands in [4, 8) times the scale; above 6 saturates.
    assert_eq!(MxBlock::new(&[7.5, 3.0]).values(), [6.0, 3.0]);
    assert_eq!(MxBlock::new(&[-7.99]).values(), [-6.0]);
    // At 8 the scale doubles: 2.5 ÷ 2 is a tie between 1 and 1.5, to the even pattern.
    assert_eq!(MxBlock::new(&[8.0, 2.5]).values(), [8.0, 2.0]);
    // One outlier sets the scale for the whole block: 1000 gives 2⁷, so
    // everything below 32 rounds to zero and 40 becomes 64.
    let b = MxBlock::new(&[1000.0, 31.9, 40.0, -100.0]);
    assert_eq!(b.scale, 127 + 7);
    assert_eq!(b.values(), [768.0, 0.0, 64.0, -128.0]);
    // Implementation-defined cases: all zeros, NaN and infinity.
    assert_eq!(
        MxBlock::new(&[0.0, -0.0]),
        MxBlock {
            scale: 127,
            elems: vec![0, 8]
        }
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let b = MxBlock::new(&[1.0, bad]);
        assert_eq!((b.scale, b.elems.as_slice()), (0xff, &[0u8, 0][..]));
        assert!(b.values().iter().all(|v| v.is_nan()));
        assert!(store(Micro::Mxfp4, &[1.0, bad]).iter().all(|v| v.is_nan()));
    }
    // The scale exponent clamps at −127; binary32 subnormals below it vanish.
    let b = MxBlock::new(&[f32::from_bits(1), f32::from_bits(0x0040_0000)]);
    assert_eq!(b.scale, 0);
    // The largest binary32 value: scale 2¹²⁵, element saturates to 6.
    let b = MxBlock::new(&[f32::MAX]);
    assert_eq!((b.scale, b.values()[0]), (127 + 125, 6.0 * 2f64.powi(125)));
    // Blocks of 32, a short last block.
    let blocks = mxfp4(&[1.0; 70]);
    assert_eq!(blocks.iter().map(|b| b.elems.len()).collect::<Vec<_>>(), [32, 32, 6]);
}

#[test]
fn nvfp4_scales_follow_the_two_level_procedure() {
    let mut rng = SplitMix64::new(0x6e76);
    for _ in 0..200 {
        let x: Vec<f32> = (0..64).map(|_| rng.next_normalish() as f32).collect();
        let t = NvTensor::new(&x);
        let absmax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert_eq!(t.global, absmax / 2688.0);
        // The block holding the tensor's largest element gets the largest
        // E4M3 scale, and that element is stored as ±6.
        let at = x.iter().position(|v| v.abs() == absmax).unwrap();
        let block = &t.blocks[at / 16];
        assert_eq!(narrow::decode(Narrow::E4M3, block.scale), 448.0);
        assert_eq!(decode_e2m1(block.elems[at % 16]).abs(), 6.0);
        // Every block's largest element is stored at 4 or above (its scale
        // is within a rounding of absmax_b ÷ 6).
        for (c, b) in x.chunks(16).zip(&t.blocks) {
            let top = b.elems.iter().map(|&p| decode_e2m1(p).abs()).fold(0.0, f64::max);
            assert!(top >= 4.0, "{c:?} {b:?}");
        }
        assert_eq!(t.zero_scale_blocks(), 0);
    }
    // A block far below the tensor's largest element loses its scale and
    // decodes as signed zeros.
    let mut x = vec![1.0f32; 16];
    x.extend([1e-7f32, -1e-7, 3e-8]);
    let t = NvTensor::new(&x);
    assert_eq!(t.blocks[1].scale, 0);
    assert_eq!(t.zero_scale_blocks(), 1);
    assert_eq!(
        t.values()[16..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0, 0x8000_0000, 0]
    );
    // MXFP4 keeps the same block: its scale is a per-block power of two.
    assert!(store(Micro::Mxfp4, &x[16..]).iter().all(|&v| v != 0.0));
    // All zeros: tensor scale 1, block scales zero, signs kept.
    let t = NvTensor::new(&[0.0, -0.0]);
    assert_eq!(
        (t.global, t.blocks[0].scale, t.blocks[0].elems.as_slice()),
        (1.0, 0, &[0u8, 8][..])
    );
    assert_eq!(t.zero_scale_blocks(), 1);
    // NaN or infinity anywhere: the whole tensor is NaN.
    let t = NvTensor::new(&[1.0, f32::INFINITY]);
    assert!(t.global.is_nan() && t.blocks[0].scale == 0x7f);
    assert!(t.values().iter().all(|v| v.is_nan()));
}

#[test]
fn storage_cost_and_error_bounds() {
    assert_eq!((Micro::Mxfp4.block(), Micro::Nvfp4.block()), (32, 16));
    assert_eq!(Micro::Mxfp4.stored_bits(64), 4 * 64 + 16); // 4.25 bits per element
    assert_eq!(Micro::Nvfp4.stored_bits(64), 4 * 64 + 32 + 32); // 4.5 bits per element + 32
    assert_eq!(Micro::Mxfp4.stored_bits(33), 4 * 33 + 16);
    let mut rng = SplitMix64::new(0x6d78);
    for f in Micro::ALL {
        for _ in 0..500 {
            let x: Vec<f32> = (0..f.block()).map(|_| rng.next_normalish() as f32).collect();
            let absmax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            for (&v, &d) in x.iter().zip(&store(f, &x)) {
                assert!(d == 0.0 || d.is_sign_negative() == v.is_sign_negative());
                // Never more than a quarter of the block's largest element
                // (the widest gap, 4 to 6, is a quarter of the top binade's
                // upper bound; saturation loses at most 2 of 8).
                assert!((d - v).abs() <= 0.25 * absmax, "{}: {v} stored as {d}", f.name());
            }
        }
    }
}
