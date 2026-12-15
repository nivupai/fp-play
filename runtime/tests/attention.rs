//! R10: the attention kernels against the independent Python `Fraction`
//! reference, their defining properties, and the recorded study
//! (results/r10-attention.*).

use std::sync::OnceLock;

use fp_play_runtime::attn::experiment::{kernels, run, AttnConfig, AttnResult, Pattern, CACHES};
use fp_play_runtime::attn::kernel::{reference, vector_check, weighted_sum, Form};
use fp_play_runtime::attn::report::{cache, to_json, to_markdown};
use fp_play_runtime::decoder::config::DecoderConfig;
use fp_play_runtime::format::Format;
use fp_play_runtime::precision::model::{stored_kv, MasterWeights, PolicyModel, Taps};
use fp_play_runtime::precision::policy::{Level, Policy, Site};
use fp_play_runtime::rng::SplitMix64;
use fp_play_runtime::train::load_trained;

const VECTORS: &str = include_str!("vectors/attention.txt");

#[test]
fn kernels_match_the_python_reference() {
    let counts = vector_check(VECTORS, |f, form, s, v, d| weighted_sum(f, form, s, v, d).0).unwrap();
    assert_eq!(counts, (140, 166));
}

fn random(seed: u64, n: usize, d: usize, spread: f64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    (
        (0..n).map(|_| (spread * rng.next_normalish()) as f32).collect(),
        (0..n * d).map(|_| rng.next_normalish() as f32).collect(),
    )
}

/// In FP32 both forms stay within a few units in the last place of the
/// binary64 reference; one key reproduces its value exactly.
#[test]
fn fp32_kernels_track_the_reference() {
    for (seed, n) in [(1u64, 5usize), (2, 64), (3, 500)] {
        let (s, v) = random(0xa000 + seed, n, 8, 2.0);
        let (want, _) = reference(&s, &v, 8);
        for form in [Form::TwoPass, Form::Online { tile: 16 }] {
            let (got, _) = weighted_sum(Format::Fp32, form, &s, &v, 8);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-5 * w.abs().max(0.05),
                    "{} n = {n}: {g} against {w}",
                    form.name()
                );
            }
        }
    }
    let v = [0.25f32, -1.5, 3.0];
    for f in [Format::Fp32, Format::Bf16] {
        for form in [Form::TwoPass, Form::Online { tile: 4 }] {
            let (got, diag) = weighted_sum(f, form, &[-7.5], &v, 3);
            assert_eq!(got, [0.25, -1.5, 3.0]);
            assert_eq!((diag.absorbed, diag.rescales), (0, 0));
        }
    }
}

/// With every key in one tile the online form performs no rescale, and
/// rising scores rescale once per later tile.
#[test]
fn the_online_form_rescales_only_when_the_maximum_grows() {
    let (mut s, v) = random(0xa010, 48, 2, 1.0);
    let (_, one) = weighted_sum(Format::Fp32, Form::Online { tile: 48 }, &s, &v, 2);
    assert_eq!(one.rescales, 0);
    for (j, x) in s.iter_mut().enumerate() {
        *x = j as f32;
    }
    let (_, rising) = weighted_sum(Format::Fp32, Form::Online { tile: 8 }, &s, &v, 2);
    assert_eq!(rising.rescales, 5);
    s.reverse();
    let (_, falling) = weighted_sum(Format::Fp32, Form::Online { tile: 8 }, &s, &v, 2);
    assert_eq!(falling.rescales, 0);
}

/// An 8-bit significand cannot count past 256: with equal scores the BF16
/// denominator absorbs every later term.
#[test]
fn bf16_denominator_stalls_at_256_equal_terms() {
    let n = 1000;
    let s = vec![0.5f32; n];
    let v = vec![1.0f32; n];
    let (two, diag) = weighted_sum(Format::Bf16, Form::TwoPass, &s, &v, 1);
    assert_eq!(diag.absorbed, n - 256);
    // Each probability is 1/256 and 1000 of them are summed in BF16: the
    // sum stalls too, at 1 (256 × 1/256), which happens to be the answer.
    assert_eq!(two, [1.0]);
    let (fp32, clean) = weighted_sum(Format::Fp32, Form::TwoPass, &s, &v, 1);
    assert_eq!(clean.absorbed, 0);
    // A thousand rounded probabilities summed in FP32: a few units in the fifth place.
    assert!((fp32[0] - 1.0).abs() < 1e-4, "{}", fp32[0]);
}

fn trained() -> &'static MasterWeights {
    static W: OnceLock<MasterWeights> = OnceLock::new();
    W.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/results/r4-trained-weights.bin");
        load_trained(&std::fs::read(path).expect("weights file")).unwrap()
    })
}

/// `stored_kv` is the model's storage rule: a model whose KV cache is at a
/// level computes the logits that the kernel inputs imply. Checked here by
/// the KV taps of that model being unchanged (taps are taken before
/// storage) and by storage being the identity at FP32.
#[test]
fn stored_kv_is_the_models_storage_rule() {
    let c = DecoderConfig::TINY;
    let w = MasterWeights::generate(&c);
    let tokens: Vec<u32> = (0..6).map(|i| 5 + 7 * i).collect();
    let tap = |policy: Policy| {
        let mut m = PolicyModel::new(c, &w, policy);
        m.taps = Some(Taps::new(c.layers));
        let logits = m.teacher_forced(&tokens);
        (m.taps.take().unwrap(), logits)
    };
    let (base, base_logits) = tap(Policy::uniform(c.layers, Level::Fp32));
    let k = &base.layers[0].k[2];
    assert_eq!(k.len(), c.kv_width());
    assert_eq!(&stored_kv(Level::Fp32, k, c.head_dim), k);
    for level in [Level::Bf16, Level::Fp8E4M3, Level::Mxfp4, Level::Nvfp4] {
        let stored = stored_kv(level, k, c.head_dim);
        assert_ne!(&stored, k, "{}", level.name());
        assert!(stored.iter().all(|v| v.is_finite()));
        // Layer 0's keys do not depend on the cache level; the logits do.
        let (taps, logits) = tap(Policy::only(c.layers, Site::KvCache, level));
        assert_eq!(taps.layers[0].k, base.layers[0].k);
        assert_ne!(logits, base_logits);
    }
    // Taps are off by default and recording changes no logit.
    let mut plain = PolicyModel::new(c, &w, Policy::uniform(c.layers, Level::Fp32));
    assert!(plain.taps.is_none());
    assert_eq!(plain.teacher_forced(&tokens), base_logits);
}

fn result() -> &'static AttnResult {
    static R: OnceLock<AttnResult> = OnceLock::new();
    R.get_or_init(|| run(&AttnConfig::default(), trained()))
}

#[test]
fn recorded_artifact_is_current() {
    let command = "fp-play-runtime experiment --out results";
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/results");
    let recorded_json = std::fs::read_to_string(format!("{dir}/r10-attention.json"))
        .expect("results/r10-attention.json missing: run `cargo run --release -- experiment --out results`");
    let recorded_md = std::fs::read_to_string(format!("{dir}/r10-attention.md")).unwrap();
    assert!(
        to_json(result(), command).to_pretty() == recorded_json,
        "results/r10-attention.json is stale; re-run the documented command"
    );
    assert!(
        to_markdown(result(), command) == recorded_md,
        "results/r10-attention.md is stale; re-run the documented command"
    );
}

/// The claims the generated sentences make.
#[test]
fn the_study_supports_its_sentences() {
    let r = result();
    let c = &r.config;
    assert_eq!(r.synthetic.len(), Pattern::ALL.len() * c.synthetic_keys.len());
    assert_eq!(r.caches.len(), CACHES.len());
    assert_eq!(kernels(c.tile).len(), 4);
    let tokens = 2 * 24 + 1;
    assert_eq!(r.evaluations, c.sequences * c.model.layers * c.model.q_heads * tokens);
    assert_eq!(r.longest_context, tokens);
    // FP32 kernels are far more accurate than BF16 ones on every input.
    for row in &r.synthetic {
        assert!(row.cells[0].relative_error < 1e-5 && row.cells[1].relative_error < 1e-5);
        assert_eq!(row.cells[0].absorbed, 0, "{} {}", row.pattern.name(), row.keys);
        assert!(row.cells[2].relative_error > row.cells[0].relative_error);
        if row.pattern == Pattern::Uniform {
            assert_eq!(row.cells[2].absorbed, row.keys.saturating_sub(256));
            assert_eq!(row.cells[3].rescales, 0);
        }
        if row.pattern == Pattern::Rising {
            assert_eq!(row.cells[3].rescales, row.keys / c.tile - 1);
        }
    }
    // An exact cache changes no top key; the reference and it share scores.
    let fp32 = cache(r, "fp32");
    assert_eq!((fp32.top_key_changed, fp32.mean_total_variation), (0, 0.0));
    assert!(fp32.relative_error[0] < 1e-6);
    // Coarser storage, larger error (FP32 two-pass kernel).
    let e = |name: &str| cache(r, name).relative_error[0];
    assert!(e("fp32") < e("bf16") && e("bf16") < e("fp8-e4m3") && e("fp8-e4m3") < e("nvfp4"));
    assert!(e("nvfp4") < e("mxfp4"));
    // Values-only storage leaves the scores exact.
    for name in ["fp32 keys, mxfp4 values", "fp32 keys, nvfp4 values"] {
        assert_eq!(cache(r, name).top_key_changed, 0);
        assert_eq!(cache(r, name).mean_total_variation, 0.0);
    }
    for row in &r.caches {
        assert!(row.relative_error.iter().all(|x| x.is_finite()));
    }
}
