//! Slow: R7c reruns the precision study on two models; run by the
//! trained-model workflow.
//!
//! The recorded R7c experiment (results/r7-levels.*): stale check on the
//! committed weights, and the properties its text relies on.

use std::sync::OnceLock;

use fp_play_runtime::precision::experiment::Kind;
use fp_play_runtime::precision::policy::{Level, Site};
use fp_play_runtime::train::levels_report::{most_sensitive, to_json, to_markdown};
use fp_play_runtime::train::load_trained;
use fp_play_runtime::train::rerun::{r7_mixed, run_r7_levels, R4Rerun, R7_LEVELS};

const COMMAND: &str = "fp-play-runtime experiment --out results";

fn result() -> &'static R4Rerun {
    static R: OnceLock<R4Rerun> = OnceLock::new();
    R.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/results/r4-trained-weights.bin");
        let trained = load_trained(&std::fs::read(path).expect("weights file")).unwrap();
        run_r7_levels(&trained).unwrap()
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
        to_json(result(), COMMAND).to_pretty() == recorded("r7-levels.json"),
        "results/r7-levels.json is stale"
    );
    assert!(
        to_markdown(result(), COMMAND) == recorded("r7-levels.md"),
        "results/r7-levels.md is stale"
    );
}

#[test]
#[ignore = "slow: runs in .github/workflows/runtime-trained.yml (cargo test -- --include-ignored)"]
fn every_level_and_site_ran_and_stayed_finite() {
    let r = result();
    for p in [&r.random, &r.trained] {
        let layers = p.config.model.layers;
        let uniform = |level| {
            p.runs
                .iter()
                .find(|x| x.kind == Kind::Uniform(level))
                .unwrap_or_else(|| panic!("{}", level.name()))
        };
        assert_eq!(uniform(Level::Fp32).drift.max_abs, 0.0);
        for level in R7_LEVELS {
            assert!(uniform(level).drift.mean_kl > 0.0);
            for site in Site::all(layers) {
                assert!(p.runs.iter().any(|x| x.kind == Kind::OneSite(site, level)));
            }
            assert!(most_sensitive(p, level).1 > 0.0);
        }
        assert_eq!(
            p.runs.len(),
            1 + R7_LEVELS.len() * (1 + 2 * layers + 2) + r7_mixed(layers).len()
        );
        assert!(p.runs.iter().all(|x| x.drift.nonfinite == 0));
        // Four bits cost more than eight: the text compares against FP8.
        for level in Level::MICRO {
            assert!(uniform(level).drift.mean_kl > uniform(Level::Fp8E4M3).drift.mean_kl);
        }
    }
}

/// The FP8 rows are R4's: the same policy on the same prompts gives the
/// numbers recorded in results/r4-trained.json.
#[test]
#[ignore = "slow: runs in .github/workflows/runtime-trained.yml (cargo test -- --include-ignored)"]
fn fp8_rows_equal_the_recorded_r4_rerun() {
    let r = result();
    let fp8 = r
        .trained
        .runs
        .iter()
        .find(|x| x.kind == Kind::Uniform(Level::Fp8E4M3))
        .unwrap();
    let text = recorded("r4-trained.json");
    let needle = fp_play_runtime::json::Json::Num(fp8.drift.mean_kl).to_pretty();
    assert!(text.contains(needle.trim()), "mean KL {needle} not in r4-trained.json");
}
