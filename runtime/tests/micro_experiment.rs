//! The recorded R7 experiment (results/r7-microscaling.*): stale check on
//! the committed weights, and the properties its text relies on.

use std::sync::OnceLock;

use fp_play_runtime::decoder::config::DecoderConfig;
use fp_play_runtime::precision::micro::Micro;
use fp_play_runtime::precision::micro_experiment::{matrices, run, tally, MicroConfig, MicroResult, Storage, Tally};
use fp_play_runtime::precision::micro_report as report;
use fp_play_runtime::precision::model::MasterWeights;
use fp_play_runtime::train::load_trained;

fn result() -> &'static MicroResult {
    static RESULT: OnceLock<MicroResult> = OnceLock::new();
    RESULT.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/results/r4-trained-weights.bin");
        let trained = load_trained(&std::fs::read(path).expect("weights file")).unwrap();
        run(
            &MicroConfig::default(),
            &MasterWeights::generate(&DecoderConfig::TINY),
            &trained,
        )
    })
}

#[test]
fn recorded_artifact_is_current() {
    let command = "fp-play-runtime experiment --out results";
    let json = report::to_json(result(), command).to_pretty();
    let markdown = report::to_markdown(result(), command);
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/results");
    let recorded_json = std::fs::read_to_string(format!("{dir}/r7-microscaling.json"))
        .expect("results/r7-microscaling.json missing: run `cargo run --release -- experiment --out results`");
    let recorded_md = std::fs::read_to_string(format!("{dir}/r7-microscaling.md")).unwrap();
    assert!(
        json == recorded_json,
        "results/r7-microscaling.json is stale; re-run the documented command"
    );
    assert!(
        markdown == recorded_md,
        "results/r7-microscaling.md is stale; re-run the documented command"
    );
}

#[test]
fn every_matrix_is_tallied_in_every_storage() {
    let r = result();
    assert_eq!(
        r.models.iter().map(|m| m.model).collect::<Vec<_>>(),
        ["random", "trained"]
    );
    let c = DecoderConfig::TINY;
    for m in &r.models {
        assert_eq!(m.matrices.len(), 1 + 7 * c.layers);
        let elements: usize = m.matrices.iter().map(|x| x.rows * x.cols).sum();
        for (i, storage) in Storage::ALL.iter().enumerate() {
            assert_eq!(m.pooled[i].elements, elements, "{}", storage.name());
            let sum: f64 = m.matrices.iter().map(|x| x.tallies[i].sum_sq_error).sum();
            assert!((sum - m.pooled[i].sum_sq_error).abs() <= 1e-12 * sum);
            // The stored values are not the originals, and not garbage.
            let rms = m.pooled[i].relative_rms();
            assert!(rms > 0.0 && rms < 0.5, "{} {rms}", storage.name());
        }
        // Rows and blocks tile every matrix exactly: 8 + 32 ÷ cols, 4.25 and
        // 4.5 bits (plus 32 per tensor).
        assert_eq!(m.pooled[1].stored_bits * 4, 17 * elements);
        assert_eq!(m.pooled[2].stored_bits * 2, 9 * elements + 64 * m.matrices.len());
        // FP8 with a row scale is finer than either 4-bit format.
        assert!(m.pooled[0].relative_rms() < m.pooled[1].relative_rms().min(m.pooled[2].relative_rms()));
    }
}

#[test]
fn tallies_match_a_direct_computation() {
    let w = MasterWeights::generate(&DecoderConfig::REFERENCE);
    for (name, m) in matrices(&w) {
        for f in Micro::ALL {
            let storage = if f == Micro::Mxfp4 {
                Storage::Mxfp4
            } else {
                Storage::Nvfp4
            };
            // REFERENCE rows are 32 or 48 wide: store row by row for MXFP4,
            // the whole matrix for NVFP4.
            let stored: Vec<f32> = match f {
                Micro::Mxfp4 => {
                    m.w.chunks(m.cols)
                        .flat_map(|row| fp_play_runtime::precision::micro::store(f, row))
                        .collect()
                }
                Micro::Nvfp4 => fp_play_runtime::precision::micro::store(f, &m.w),
            };
            let mut want = Tally::default();
            for (&x, &d) in m.w.iter().zip(&stored) {
                let e = f64::from(d) - f64::from(x);
                want.sum_sq_error += e * e;
                want.sum_sq += f64::from(x) * f64::from(x);
            }
            let got = tally(storage, m.rows, m.cols, &m.w);
            assert_eq!(
                (got.sum_sq_error, got.sum_sq, got.elements),
                (want.sum_sq_error, want.sum_sq, m.w.len()),
                "{name} {}",
                f.name()
            );
        }
    }
}

#[test]
fn a_larger_outlier_costs_the_power_of_two_block_more() {
    let r = result();
    assert_eq!(r.outliers.len(), 11);
    // MXFP4 (index 1): one block of 32, so the scale follows the outlier
    // and the other 31 lose a bit per doubling until they are all zero.
    let mx: Vec<f64> = r.outliers.iter().map(|o| o.others[1].relative_rms()).collect();
    assert!(mx.windows(2).all(|w| w[0] <= w[1]), "{mx:?}");
    let last = r.outliers.last().unwrap();
    assert_eq!(last.others[1].zeroed, last.others[1].elements);
    // NVFP4 (index 2): the block without the outlier keeps its own scale.
    assert!(last.others[2].zeroed < last.others[2].elements);
    assert!(last.others[2].relative_rms() < last.others[1].relative_rms());
}
