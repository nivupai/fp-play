//! Slow: R9 quantizes every matrix of two models ten ways and runs each;
//! run by the trained-model workflow.
//!
//! The recorded R9 study (results/r9-quantization.*): stale check on the
//! committed weights, and the properties its text relies on.

use std::sync::OnceLock;

use fp_play_runtime::precision::micro::Micro;
use fp_play_runtime::quant::experiment::{run, QuantConfig, QuantResult};
use fp_play_runtime::quant::methods::Method;
use fp_play_runtime::quant::report::{best_method, sites_improved, to_json, to_markdown};
use fp_play_runtime::train::load_trained;

const COMMAND: &str = "fp-play-runtime experiment --out results";

fn result() -> &'static QuantResult {
    static R: OnceLock<QuantResult> = OnceLock::new();
    R.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/results/r4-trained-weights.bin");
        let trained = load_trained(&std::fs::read(path).expect("weights file")).unwrap();
        run(&QuantConfig::default(), &trained).unwrap()
    })
}

fn recorded(name: &str) -> String {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/results");
    std::fs::read_to_string(format!("{dir}/{name}"))
        .unwrap_or_else(|_| panic!("results/{name} missing: run `cargo run --release -- experiment --out results`"))
}

#[test]
#[ignore = "slow: runs in .github/workflows/runtime-trained.yml (cargo test -- --include-ignored)"]
fn recorded_artifact_is_current() {
    assert!(
        to_json(result(), COMMAND).to_pretty() == recorded("r9-quantization.json"),
        "results/r9-quantization.json is stale"
    );
    assert!(
        to_markdown(result(), COMMAND) == recorded("r9-quantization.md"),
        "results/r9-quantization.md is stale"
    );
}

/// Structure, and the claims the generated sentences make.
#[test]
#[ignore = "slow: runs in .github/workflows/runtime-trained.yml (cargo test -- --include-ignored)"]
fn the_study_has_the_shape_the_report_describes() {
    let r = result();
    assert!(r.skew_is_exact, "the skewed model must compute the same FP32 logits");
    assert_eq!(
        r.models.iter().map(|m| m.model).collect::<Vec<_>>(),
        ["trained", "skewed"]
    );
    assert!(
        r.calibration_vectors >= r.config.model.ffn,
        "more calibration vectors than columns"
    );
    assert!(r.models[1].activation_peak > 4.0 * r.models[0].activation_peak);
    for m in &r.models {
        assert_eq!(m.sites.len(), 1 + 7 * r.config.model.layers);
        assert_eq!(m.reference_copy_correct, m.scored);
        for (fi, _) in Micro::ALL.iter().enumerate() {
            assert_eq!(m.end_to_end[fi].len(), Method::ALL.len());
            for e in &m.end_to_end[fi] {
                assert_eq!(e.drift.nonfinite, 0);
                assert!(e.drift.mean_kl > 0.0);
            }
            for s in &m.sites {
                for (mi, cell) in s.cells[fi].iter().enumerate() {
                    assert!(cell.output_error > 0.0 && cell.output_error.is_finite(), "{}", s.name);
                    assert_eq!(cell.search_tenths.is_some(), Method::ALL[mi] == Method::ScaleSearch);
                }
            }
            assert!(sites_improved(m, fi, 0) == 0);
            let _ = best_method(m, fi);
        }
    }
}
