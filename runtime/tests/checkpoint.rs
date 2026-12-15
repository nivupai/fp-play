//! R8: the `.safetensors` reader against independent Python files, the
//! writer round trip, the statistics on hand cases, and the recorded
//! artifact (results/r8-checkpoint.*).

use std::sync::OnceLock;

use fp_play_runtime::checkpoint::report::{to_json, to_markdown};
use fp_play_runtime::checkpoint::safetensors::{read_floats, vector_check, write, Dtype, SafeTensors};
use fp_play_runtime::checkpoint::stats::{
    analyze, export_master, master_tensors, tensor_stats, CheckpointStats, HIST_LO, OUTLIER_RATIO,
};
use fp_play_runtime::checkpoint::{TRAINED_METADATA, TRAINED_SOURCE};
use fp_play_runtime::decoder::config::DecoderConfig;
use fp_play_runtime::precision::micro_experiment::{run as run_micro, MicroConfig};
use fp_play_runtime::precision::model::MasterWeights;
use fp_play_runtime::train::load_trained;

const VECTORS: &str = include_str!("vectors/safetensors.txt");

#[test]
fn reader_matches_the_python_files_and_rejects_the_malformed_ones() {
    let (files, tensors, rejected) = vector_check(VECTORS, read_floats).unwrap();
    assert_eq!((files, tensors, rejected), (16, 42, 26));
}

#[test]
fn rejections_say_why() {
    let reason = |name: &str| {
        let line = VECTORS
            .lines()
            .find(|l| l.starts_with(&format!("bad {name} ")))
            .unwrap_or_else(|| panic!("no vector {name}"));
        let hex = line.rsplit(' ').next().unwrap();
        let bytes: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        SafeTensors::parse(&bytes).unwrap_err()
    };
    assert!(reason("unknown-dtype").contains("unknown dtype `F128`"));
    assert!(reason("header-length-above-100MB").contains("100 MB"));
    assert!(reason("size-does-not-match-shape").contains("expected 32"));
    assert!(reason("duplicate-tensor-name").contains("duplicate key `w`"));
    assert!(reason("gap-between-tensors").contains("overlap or gap"));
    assert!(reason("overlapping-tensors").contains("overlap or gap"));
    assert!(reason("unindexed-trailing-bytes").contains("not indexed"));
    assert!(reason("element-count-overflows").contains("overflows"));
    assert!(reason("header-starts-with-a-space").contains("must start with"));
}

#[test]
fn writer_round_trips_bit_for_bit() {
    let a: Vec<f32> = vec![1.5, -0.0, f32::MIN_POSITIVE, f32::MAX, f32::from_bits(0x7fc0_1234), 3.0];
    let b = [0.25f32; 4];
    let bytes = write(
        &[("first \"quoted\"", &[2, 3], &a), ("second", &[4], &b)],
        &[("note", "line\nbreak"), ("k", "v")],
    );
    assert_eq!((bytes.len() - 8) % 8, 0);
    let st = SafeTensors::parse(&bytes).unwrap();
    assert_eq!(
        st.metadata,
        [
            ("note".to_string(), "line\nbreak".to_string()),
            ("k".into(), "v".into())
        ]
    );
    let t = st.tensor("first \"quoted\"").unwrap();
    assert_eq!((t.dtype, &t.shape[..], t.elements()), (Dtype::F32, &[2usize, 3][..], 6));
    let back = st.values(t).unwrap();
    assert_eq!(
        back.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(st.values(st.tensor("second").unwrap()).unwrap(), b);
    assert!(Dtype::F16.exact_in_f32() && Dtype::BF16.exact_in_f32() && !Dtype::F64.exact_in_f32());
}

/// Statistics of a matrix small enough to work out by hand.
#[test]
fn statistics_of_a_hand_case() {
    // Rows: [3, 0, -4, 0], [0, 0, 0, 12]. Σ w² = 9 + 16 + 144 = 169 over 8
    // values: RMS = sqrt(169 / 8). Σ w⁴ = 81 + 256 + 20736 = 21073.
    let w = [3.0f32, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0, 12.0];
    let t = tensor_stats("m", Dtype::F32, &[2, 4], &w);
    let rms = (169.0f64 / 8.0).sqrt();
    assert_eq!((t.rows, t.cols, t.zeros, t.nonfinite), (2, 4, 5, 0));
    assert_eq!(t.rms, rms);
    assert_eq!(t.absmax, 12.0);
    assert_eq!(t.fourth_moment_ratio, 8.0 * 21073.0 / (169.0 * 169.0));
    // 3 / 4.596 and 4 / 4.596 are in [0.5, 1): bin −1. 12 / 4.596 is in [2, 4): bin 1.
    let bin = |b: i32| t.histogram[(b - HIST_LO) as usize];
    assert_eq!((bin(-1), bin(1), t.histogram.iter().sum::<usize>()), (2, 1, 3));
    assert_eq!(t.row_channels.max_index, 1);
    assert_eq!(t.col_channels.max_index, 3);
    assert_eq!(t.col_channels.max_ratio, 12.0 / rms);
    assert_eq!(t.col_channels.outliers, 0);
    assert!(12.0 / rms < OUTLIER_RATIO);
    // Four columns: NVFP4's blocks of 16 run along the flattened tensor.
    assert!(t.nvfp4_straddles_rows);
    let storage = t.storage.as_ref().unwrap();
    assert_eq!(storage[2].stored_bits, 4 * 8 + 8 + 32);
    assert_eq!(storage[1].stored_bits, 2 * (4 * 4 + 8));
    // Every value is exact in MXFP4 here: row scales 2^0 and 2^1.
    assert_eq!(storage[1].sum_sq_error, 0.0);

    // One loud column among quiet ones is an outlier channel.
    let mut loud = vec![0.01f32; 64 * 16];
    for r in 0..64 {
        loud[r * 16 + 5] = 1.0;
    }
    let t = tensor_stats("loud", Dtype::F32, &[64, 16], &loud);
    assert_eq!((t.col_channels.outliers, t.col_channels.max_index), (0, 5));
    loud[5] = 40.0;
    let t = tensor_stats("loud", Dtype::F32, &[64, 16], &loud);
    assert_eq!((t.col_channels.outliers, t.row_channels.outliers), (1, 1));
    assert!(!t.nvfp4_straddles_rows);

    // A non-finite value: statistics over the rest, no storage rows.
    let t = tensor_stats("nan", Dtype::F32, &[1, 3], &[1.0, f32::NAN, -1.0]);
    assert_eq!((t.nonfinite, t.rms, t.storage.is_none()), (1, 1.0, true));
}

fn trained() -> &'static MasterWeights {
    static W: OnceLock<MasterWeights> = OnceLock::new();
    W.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/results/r4-trained-weights.bin");
        load_trained(&std::fs::read(path).expect("weights file")).unwrap()
    })
}

fn result() -> &'static CheckpointStats {
    static R: OnceLock<CheckpointStats> = OnceLock::new();
    R.get_or_init(|| {
        let bytes = export_master(trained(), TRAINED_METADATA);
        analyze(&SafeTensors::parse(&bytes).unwrap()).unwrap()
    })
}

#[test]
fn recorded_artifact_is_current() {
    let command = "fp-play-runtime experiment --out results";
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/results");
    let recorded_json = std::fs::read_to_string(format!("{dir}/r8-checkpoint.json"))
        .expect("results/r8-checkpoint.json missing: run `cargo run --release -- experiment --out results`");
    let recorded_md = std::fs::read_to_string(format!("{dir}/r8-checkpoint.md")).unwrap();
    assert!(
        to_json(result(), TRAINED_SOURCE, command).to_pretty() == recorded_json,
        "results/r8-checkpoint.json is stale; re-run the documented command"
    );
    assert!(
        to_markdown(result(), TRAINED_SOURCE, command) == recorded_md,
        "results/r8-checkpoint.md is stale; re-run the documented command"
    );
}

/// The exported file holds the trained weights bit for bit, and its storage
/// study equals R7b's on the same model (results/r7-microscaling.*).
#[test]
fn the_exported_model_round_trips_and_reproduces_r7b() {
    let w = trained();
    let bytes = export_master(w, TRAINED_METADATA);
    let st = SafeTensors::parse(&bytes).unwrap();
    let expected = master_tensors(w);
    assert_eq!(st.tensors.len(), expected.len());
    for (name, shape, values) in &expected {
        let t = st.tensor(name).unwrap();
        assert_eq!(&t.shape, shape, "{name}");
        let got = st.values(t).unwrap();
        assert!(
            got.iter().zip(values.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}"
        );
    }
    let r = result();
    let c = DecoderConfig::TRAINED;
    assert_eq!(r.tensors.len(), 1 + 7 * c.layers);
    assert_eq!(r.skipped.len(), 2 * c.layers + 1);
    assert!(r.skipped.iter().all(|s| s.reason == "fewer than two dimensions"));
    let r7 = run_micro(
        &MicroConfig::default(),
        &MasterWeights::generate(&DecoderConfig::TINY),
        w,
    );
    let pooled = &r7.models[1].pooled;
    for (a, b) in r.pooled.iter().zip(pooled) {
        assert_eq!(a, b);
    }
    assert!(r.tensors.iter().all(|t| !t.nvfp4_straddles_rows && t.nonfinite == 0));
    let counted: usize = r.histogram.iter().sum::<usize>() + r.zeros;
    assert_eq!(counted, r.pooled[0].elements);
}
