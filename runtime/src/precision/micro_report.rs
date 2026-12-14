//! JSON and Markdown for the R7 experiment (results/r7-microscaling.*).
//! Every number and every generated sentence comes from the [`MicroResult`].

use super::micro::Micro;
use super::micro_experiment::{MicroResult, ModelRows, Storage, Tally};
use crate::json::Json;

fn tally_json(storage: Storage, t: &Tally) -> Json {
    Json::obj(vec![
        ("storage", Json::str(storage.name())),
        ("elements", Json::uint(t.elements)),
        ("relative_rms_error", Json::Num(t.relative_rms())),
        ("max_abs_error", Json::Num(t.max_abs_error)),
        ("zeroed", Json::uint(t.zeroed)),
        ("clipped", Json::uint(t.clipped)),
        ("zero_scale_blocks", Json::uint(t.zero_scale_blocks)),
        ("stored_bits", Json::uint(t.stored_bits)),
    ])
}

fn tallies_json(tallies: &[Tally]) -> Json {
    Json::Arr(
        Storage::ALL
            .iter()
            .zip(tallies)
            .map(|(&s, t)| tally_json(s, t))
            .collect(),
    )
}

pub fn to_json(r: &MicroResult, command: &str) -> Json {
    Json::obj(vec![
        ("command", Json::str(command)),
        (
            "formats",
            Json::Arr(
                Micro::ALL
                    .iter()
                    .map(|f| {
                        Json::obj(vec![
                            ("name", Json::str(f.name())),
                            ("block", Json::uint(f.block())),
                            ("element", Json::str("FP4 E2M1")),
                            (
                                "block_scale",
                                Json::str(match f {
                                    Micro::Mxfp4 => "UE8M0 (power of two)",
                                    Micro::Nvfp4 => "FP8 E4M3, with one binary32 scale per tensor",
                                }),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "models",
            Json::Arr(
                r.models
                    .iter()
                    .map(|m| {
                        Json::obj(vec![
                            ("model", Json::str(m.model)),
                            ("pooled", tallies_json(&m.pooled)),
                            (
                                "matrices",
                                Json::Arr(
                                    m.matrices
                                        .iter()
                                        .map(|x| {
                                            Json::obj(vec![
                                                ("name", Json::str(x.name.clone())),
                                                ("rows", Json::uint(x.rows)),
                                                ("cols", Json::uint(x.cols)),
                                                ("storage", tallies_json(&x.tallies)),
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
        (
            "outlier",
            Json::obj(vec![
                ("seed", Json::str(format!("{:#x}", r.config.outlier_seed))),
                ("blocks", Json::uint(r.config.outlier_blocks)),
                (
                    "rows",
                    Json::Arr(
                        r.outliers
                            .iter()
                            .map(|o| {
                                Json::obj(vec![
                                    ("outlier", Json::uint(4usize << o.log2)),
                                    ("others", tallies_json(&o.others)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]),
        ),
    ])
}

fn model_table(md: &mut String, m: &ModelRows) {
    md.push_str("| Matrix | Shape | fp8-e4m3 | mxfp4 | nvfp4 | mxfp4 clipped | mxfp4 zeroed | nvfp4 zeroed |\n");
    md.push_str("|---|---|---:|---:|---:|---:|---:|---:|\n");
    let mut line = |name: &str, shape: String, t: &[Tally]| {
        md.push_str(&format!(
            "| {name} | {shape} | {:.5} | {:.5} | {:.5} | {} | {} | {} |\n",
            t[0].relative_rms(),
            t[1].relative_rms(),
            t[2].relative_rms(),
            t[1].clipped,
            t[1].zeroed,
            t[2].zeroed
        ));
    };
    for x in &m.matrices {
        line(&x.name, format!("{} × {}", x.rows, x.cols), &x.tallies);
    }
    line(
        "**all matrices**",
        format!("{} elements", m.pooled[0].elements),
        &m.pooled,
    );
    md.push('\n');
}

/// In how many matrices NVFP4's relative RMS error is below MXFP4's.
pub fn nvfp4_wins(m: &ModelRows) -> usize {
    m.matrices
        .iter()
        .filter(|x| x.tallies[2].relative_rms() < x.tallies[1].relative_rms())
        .count()
}

pub fn to_markdown(r: &MicroResult, command: &str) -> String {
    let mut md = String::new();
    md.push_str("# R7: 4-bit block-scaled storage (MXFP4, NVFP4)\n\n");
    md.push_str(&format!(
        "Generated by `{command}`. Every number below comes from that run.\n\n"
    ));
    md.push_str("## Setup\n\n");
    md.push_str("- Formats: FP4 E2M1 elements (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6). `mxfp4` (OCP MX v1.1): blocks of 32 along each row, one power-of-two UE8M0 scale per block, 2^(floor(log2 absmax) − 2). `nvfp4`: each matrix is one tensor with a binary32 scale, blocks of 16 along each row, one FP8 E4M3 scale per block. `fp8-e4m3` is R4's level: FP8 E4M3 elements with one binary32 scale per row. Every conversion divides exactly and rounds once to nearest, ties to even, saturating (`precision/micro.rs`, `precision/narrow.rs`).\n");
    md.push_str("- Models: R4's random FP32 master weights and the trained copy-task model (`results/r4-trained-weights.bin`), same architecture. Every weight matrix is stored and decoded back to binary32.\n");
    md.push_str("- Relative RMS error: sqrt(Σ (stored − w)² ÷ Σ w²) in binary64. Clipped: stored at ±6 times the block scale although the magnitude is at least 7 times it. Zeroed: a non-zero weight stored as zero.\n");
    md.push_str("- This measures stored weights only. The model is not run, so nothing here is a statement about output quality.\n\n");

    md.push_str("## 1. Storage cost\n\n");
    md.push_str("| Storage | Bits per weight (all matrices) |\n|---|---:|\n");
    for (i, s) in Storage::ALL.iter().enumerate() {
        md.push_str(&format!(
            "| {} | {:.4} |\n",
            s.name(),
            r.models[0].pooled[i].bits_per_element()
        ));
    }
    md.push('\n');

    for (i, m) in r.models.iter().enumerate() {
        md.push_str(&format!("## {}. Relative RMS error, {} weights\n\n", i + 2, m.model));
        model_table(&mut md, m);
        md.push_str(&format!(
            "NVFP4's error is below MXFP4's in {} of {} matrices; pooled over all matrices it is {:.5} against {:.5} ({:.2}× MXFP4's), and FP8 E4M3's is {:.5}. NVFP4 blocks with a zero scale: {}.\n\n",
            nvfp4_wins(m),
            m.matrices.len(),
            m.pooled[2].relative_rms(),
            m.pooled[1].relative_rms(),
            m.pooled[2].relative_rms() / m.pooled[1].relative_rms(),
            m.pooled[0].relative_rms(),
            m.pooled[2].zero_scale_blocks
        ));
    }

    md.push_str(&format!("## {}. One outlier in a block of 32\n\n", r.models.len() + 2));
    md.push_str(&format!(
        "{} blocks of 32 bell-shaped values (Irwin–Hall, bounded to ±6, standard deviation 1); the first element is replaced by the outlier. The table gives the relative RMS error of the other 31 elements, pooled over the blocks, and how many of them are stored as zero. `fp8-e4m3` uses one scale for the 32 values, `mxfp4` one block, `nvfp4` a tensor of two blocks of 16, so the outlier shares a block scale with 15 of the 31.\n\n",
        r.config.outlier_blocks
    ));
    md.push_str("| Outlier | fp8-e4m3 | mxfp4 | nvfp4 | fp8-e4m3 zeroed | mxfp4 zeroed | nvfp4 zeroed |\n|---:|---:|---:|---:|---:|---:|---:|\n");
    for o in &r.outliers {
        md.push_str(&format!(
            "| {} | {:.5} | {:.5} | {:.5} | {} | {} | {} |\n",
            4usize << o.log2,
            o.others[0].relative_rms(),
            o.others[1].relative_rms(),
            o.others[2].relative_rms(),
            o.others[0].zeroed,
            o.others[1].zeroed,
            o.others[2].zeroed
        ));
    }
    let of = r.outliers[0].others[0].elements;
    md.push_str(&format!("\nEach row pools {of} elements.\n"));
    md
}
