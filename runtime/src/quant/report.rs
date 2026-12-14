//! JSON and Markdown for R9 (results/r9-quantization.*). Every number and
//! every generated sentence comes from the [`QuantResult`].

use super::experiment::{ModelResult, QuantResult};
use super::methods::{hadamard_block, Method, DAMPING};
use crate::json::Json;
use crate::precision::micro::Micro;

fn sci(x: f64) -> String {
    if x == 0.0 {
        "0".into()
    } else {
        format!("{x:.2e}")
    }
}

pub fn to_json(r: &QuantResult, command: &str) -> Json {
    let c = &r.config;
    Json::obj(vec![
        ("command", Json::str(command)),
        (
            "config",
            Json::obj(vec![
                ("calibration_sequences", Json::uint(c.calibration_sequences)),
                ("calibration_vectors", Json::uint(r.calibration_vectors)),
                ("eval_sequences", Json::uint(c.eval_sequences)),
                ("eval_vectors", Json::uint(r.eval_vectors)),
                ("skew_channels", Json::uint(c.skew_channels)),
                ("skew_factor", Json::uint(1usize << c.skew_log2)),
                ("damping", Json::Num(DAMPING)),
            ]),
        ),
        ("skewed_logits_equal_trained", Json::Bool(r.skew_is_exact)),
        (
            "methods",
            Json::Arr(Method::ALL.iter().map(|m| Json::str(m.name())).collect()),
        ),
        (
            "models",
            Json::Arr(
                r.models
                    .iter()
                    .map(|m| {
                        Json::obj(vec![
                            ("model", Json::str(m.model)),
                            ("activation_peak_over_rms", Json::Num(m.activation_peak)),
                            ("scored_tokens", Json::uint(m.scored)),
                            ("reference_copy_tokens_correct", Json::uint(m.reference_copy_correct)),
                            (
                                "end_to_end",
                                Json::Arr(
                                    Micro::ALL
                                        .iter()
                                        .enumerate()
                                        .flat_map(|(fi, f)| {
                                            Method::ALL.iter().enumerate().map(move |(mi, method)| {
                                                let e = &m.end_to_end[fi][mi];
                                                Json::obj(vec![
                                                    ("format", Json::str(f.name())),
                                                    ("method", Json::str(method.name())),
                                                    ("mean_kl", Json::Num(e.drift.mean_kl)),
                                                    ("max_abs_logit_difference", Json::Num(e.drift.max_abs)),
                                                    ("top1_agreement", Json::uint(e.drift.top1_agree)),
                                                    ("copy_tokens_correct", Json::uint(e.copy_correct)),
                                                    ("nonfinite_logits", Json::uint(e.drift.nonfinite)),
                                                ])
                                            })
                                        })
                                        .collect(),
                                ),
                            ),
                            (
                                "sites",
                                Json::Arr(
                                    m.sites
                                        .iter()
                                        .map(|s| {
                                            Json::obj(vec![
                                                ("name", Json::str(s.name.clone())),
                                                ("rows", Json::uint(s.rows)),
                                                ("cols", Json::uint(s.cols)),
                                                (
                                                    "cells",
                                                    Json::Arr(
                                                        Micro::ALL
                                                            .iter()
                                                            .enumerate()
                                                            .flat_map(|(fi, f)| {
                                                                Method::ALL.iter().enumerate().map(
                                                                    move |(mi, method)| {
                                                                        let cell = &s.cells[fi][mi];
                                                                        Json::obj(vec![
                                                                            ("format", Json::str(f.name())),
                                                                            ("method", Json::str(method.name())),
                                                                            (
                                                                                "weight_error",
                                                                                Json::Num(cell.weight_error),
                                                                            ),
                                                                            (
                                                                                "output_error",
                                                                                Json::Num(cell.output_error),
                                                                            ),
                                                                            (
                                                                                "search_exponent_tenths",
                                                                                match cell.search_tenths {
                                                                                    Some(t) => Json::uint(t as usize),
                                                                                    None => Json::Null,
                                                                                },
                                                                            ),
                                                                        ])
                                                                    },
                                                                )
                                                            })
                                                            .collect(),
                                                    ),
                                                ),
                                            ])
                                        })
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

/// The method with the smallest end-to-end mean KL for a format.
pub fn best_method(m: &ModelResult, format: usize) -> Method {
    Method::ALL
        .into_iter()
        .enumerate()
        .min_by(|a, b| {
            m.end_to_end[format][a.0]
                .drift
                .mean_kl
                .partial_cmp(&m.end_to_end[format][b.0].drift.mean_kl)
                .expect("finite")
        })
        .expect("methods")
        .1
}

/// In how many sites `method`'s held-out output error is below round to nearest's.
pub fn sites_improved(m: &ModelResult, format: usize, method: usize) -> usize {
    m.sites
        .iter()
        .filter(|s| s.cells[format][method].output_error < s.cells[format][0].output_error)
        .count()
}

pub fn to_markdown(r: &QuantResult, command: &str) -> String {
    let c = &r.config;
    let mut md = String::new();
    md.push_str("# R9: quantization methods for the 4-bit formats\n\n");
    md.push_str(&format!(
        "Generated by `{command}`. Every number below comes from that run.\n\n"
    ));
    md.push_str("## Setup\n\n");
    md.push_str(&format!(
        "- Models: `trained` is the copy-task model. `skewed` is the same model with {} channels of every layer norm's gain multiplied by {} and the matching columns of the matrices reading that norm divided by {}; powers of two are exact, and its FP32 logits {} the trained model's bit for bit on the probe sequences. The largest channel maximum over RMS among the norms' outputs is {:.1} for `trained` and {:.1} for `skewed`.\n",
        c.skew_channels,
        1usize << c.skew_log2,
        1usize << c.skew_log2,
        if r.skew_is_exact { "equal" } else { "DO NOT equal" },
        r.models[0].activation_peak,
        r.models[1].activation_peak
    ));
    md.push_str(&format!(
        "- Calibration: the inputs of every matrix product of the FP32 model on {} copy sequences ({} vectors per matrix). Held-out evaluation: {} other sequences ({} vectors).\n",
        c.calibration_sequences, r.calibration_vectors, c.eval_sequences, r.eval_vectors
    ));
    md.push_str("- Each method gives an effective matrix Ŵ for the original activation (`quant/mod.rs`): `rtn` Q(W); `scale-migration` Q(W·S)·S⁻¹ with s = sqrt(max |x| ÷ max |W column|); `scale-search` the same form with s = (mean |x|)^α, α from 0 to 1 in tenths chosen on the calibration set; ");
    md.push_str(&format!(
        "`error-compensation` column-by-column quantization with the error spread through the inverse of XᵀX ÷ n + {DAMPING} · mean diagonal · I, block scales fixed from `rtn`; `hadamard` Q(W·H)·Hᵀ with orthonormal Walsh–Hadamard blocks of {} columns ({} for the 704-column matrices).\n",
        hadamard_block(c.model.hidden),
        hadamard_block(c.model.ffn)
    ));
    md.push_str("- Storage is R7's exact conversion in `mxfp4` and `nvfp4`. Only weights are quantized; activations and arithmetic stay binary32.\n");
    md.push_str("- Output error: sqrt(Σ ‖(Ŵ − W) x‖² ÷ Σ ‖W x‖²) over the held-out inputs. End to end: every matrix replaced by its Ŵ, logits compared with the unquantized model teacher-forced on the held-out copies.\n\n");

    let mut section = 1;
    for m in &r.models {
        md.push_str(&format!(
            "## {section}. End to end, `{}` model\n\nThe unquantized model gets {} of {} copy tokens right.\n\n| Format | Method | Mean KL | Max abs logit change | Top-1 agreement | Copy tokens correct |\n|---|---|---:|---:|---:|---:|\n",
            m.model, m.reference_copy_correct, m.scored
        ));
        section += 1;
        for (fi, f) in Micro::ALL.iter().enumerate() {
            for (mi, method) in Method::ALL.iter().enumerate() {
                let e = &m.end_to_end[fi][mi];
                md.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} |\n",
                    f.name(),
                    method.name(),
                    sci(e.drift.mean_kl),
                    sci(e.drift.max_abs),
                    e.drift.top1_agree,
                    e.copy_correct
                ));
            }
        }
        md.push('\n');
        for (fi, f) in Micro::ALL.iter().enumerate() {
            let best = best_method(m, fi);
            let bi = Method::ALL.iter().position(|x| *x == best).expect("listed");
            let (rtn, b) = (&m.end_to_end[fi][0], &m.end_to_end[fi][bi]);
            md.push_str(&format!(
                "- `{}`: the lowest mean KL is `{}`'s, {} against `rtn`'s {} ({:.1}× lower).\n",
                f.name(),
                best.name(),
                sci(b.drift.mean_kl),
                sci(rtn.drift.mean_kl),
                rtn.drift.mean_kl / b.drift.mean_kl
            ));
        }
        md.push('\n');
    }

    for m in &r.models {
        for (fi, f) in Micro::ALL.iter().enumerate() {
            md.push_str(&format!(
                "## {section}. Held-out output error per matrix, `{}` model, `{}`\n\n| Matrix | Shape |",
                m.model,
                f.name()
            ));
            section += 1;
            for method in Method::ALL {
                md.push_str(&format!(" {} |", method.name()));
            }
            md.push_str(" scale-search α |\n|---|---|");
            md.push_str(&"---:|".repeat(Method::ALL.len() + 1));
            md.push('\n');
            for s in &m.sites {
                md.push_str(&format!("| {} | {} × {} |", s.name, s.rows, s.cols));
                for cell in &s.cells[fi] {
                    md.push_str(&format!(" {:.4} |", cell.output_error));
                }
                let tenths = s.cells[fi][2].search_tenths.expect("scale search records its exponent");
                md.push_str(&format!(" {:.1} |\n", f64::from(tenths) / 10.0));
            }
            md.push('\n');
            for (mi, method) in Method::ALL.iter().enumerate().skip(1) {
                md.push_str(&format!(
                    "- `{}` is below `rtn` in {} of {} matrices.\n",
                    method.name(),
                    sites_improved(m, fi, mi),
                    m.sites.len()
                ));
            }
            md.push('\n');
        }
    }

    md.push_str("## What this does and does not show\n\n");
    md.push_str("- It compares five ways of choosing the stored 4-bit values for one small trained model and for a function-identical variant with outlier channels, by output error per matrix and by logit drift. Weights only: activations are not quantized, so the benefit `scale-migration` is designed for is not measured.\n");
    md.push_str("- The `skewed` model is constructed, not found: its outlier channels were put there. It shows what the methods do when such channels exist; R8's local run found them in an open model's weights, but that model was not run here.\n");
    md.push_str("- The methods are simplified: one fixed α for scale migration, a ten-step grid for the scale search, natural column order and one damping value for the compensation, no search over block layouts, no retraining. Published results use tuned versions on much larger models.\n");
    md.push_str("- The copy task is synthetic and the model's predictions are confident; logit drift is the informative column, since the copy accuracy barely moves.\n");
    md
}
