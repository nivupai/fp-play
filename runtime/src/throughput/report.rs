//! The recorded R11 study (results/r11-throughput.*) and its JSON and
//! Markdown. Every number and every generated sentence comes from the
//! [`ThroughputResult`].

use super::speculative::{expected_tokens_per_round, grid, SpecGrid};
use super::{
    base_model, capacity_sequences, decode_table, kv_bits_per_token_per_device, roofline_table, weight_bits, DecodeRow,
    RooflineRow, Storage, Stored, STORAGES,
};
use crate::dataflow::machine::Machine;
use crate::json::Json;
use crate::serving::model::{DeviceConfig, ModelConfig};

#[derive(Clone, Debug)]
pub struct ThroughputConfig {
    pub model: ModelConfig,
    /// The draft model of the speculative-decoding study.
    pub draft: ModelConfig,
    pub device: DeviceConfig,
    pub worlds: Vec<u64>,
    pub batches: Vec<u64>,
    pub contexts: Vec<u64>,
    /// (batch, context) decode shapes for R5's roofline.
    pub roofline_shapes: Vec<(u64, u64)>,
    pub capacity_context: u64,
    pub spec_seed: u64,
    pub spec_context: u64,
    pub spec_tokens: u64,
    pub spec_batches: Vec<usize>,
    pub spec_acceptances: Vec<u32>,
    pub spec_draft_lens: Vec<u64>,
    /// The storages the speculative study runs.
    pub spec_storages: Vec<Storage>,
}

impl Default for ThroughputConfig {
    fn default() -> Self {
        let model = ModelConfig::EIGHT_B_CLASS;
        ThroughputConfig {
            model,
            // A quarter of the width and a quarter of the depth, same heads' dimension.
            draft: ModelConfig {
                hidden: 1024,
                layers: 8,
                q_heads: 8,
                kv_heads: 8,
                head_dim: 128,
                ffn: 3584,
                ..model
            },
            device: DeviceConfig::default(),
            worlds: vec![1, 2],
            batches: vec![1, 16, 64, 256],
            contexts: vec![1024, 8192],
            roofline_shapes: vec![(1, 1024), (8, 1024), (32, 1024), (128, 1024), (1, 8192), (32, 8192)],
            capacity_context: 8192,
            spec_seed: 0x000b_5bec_0001,
            spec_context: 1024,
            spec_tokens: 1024,
            spec_batches: vec![1, 64],
            spec_acceptances: vec![500, 600, 700, 800, 900, 950],
            spec_draft_lens: vec![1, 2, 4, 8],
            spec_storages: vec![Storage::uniform(Stored::Bf16), Storage::uniform(Stored::Nvfp4)],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ThroughputResult {
    pub config: ThroughputConfig,
    pub decode: Vec<DecodeRow>,
    pub roofline: Vec<RooflineRow>,
    pub roofline_machine: Machine,
    /// Sequences of `capacity_context` tokens per device at P = 1, per [`STORAGES`] entry.
    pub capacity: Vec<u64>,
    pub speculative: Vec<SpecGrid>,
}

pub fn run(c: &ThroughputConfig) -> Result<ThroughputResult, String> {
    let machine = Machine::illustrative("1 ns cycle (illustrative)", 1.0);
    let target = base_model(c.model, c.device, 1)?;
    let draft = base_model(c.draft, c.device, 1)?;
    let mut speculative = Vec::new();
    for &storage in &c.spec_storages {
        for &batch in &c.spec_batches {
            speculative.push(grid(
                &target,
                &draft,
                storage,
                batch,
                c.spec_context,
                c.spec_tokens,
                &c.spec_acceptances,
                &c.spec_draft_lens,
                c.spec_seed,
            ));
        }
    }
    Ok(ThroughputResult {
        decode: decode_table(&c.model, &c.device, &c.worlds, &c.batches, &c.contexts)?,
        roofline: roofline_table(&c.model, &machine, &c.roofline_shapes),
        roofline_machine: machine,
        capacity: STORAGES
            .iter()
            .map(|&s| capacity_sequences(&c.model, &c.device, 1, s, c.capacity_context))
            .collect(),
        speculative,
        config: c.clone(),
    })
}

fn bits_json(m: &ModelConfig) -> Json {
    Json::Arr(
        Stored::ALL
            .iter()
            .map(|&s| {
                let w = weight_bits(m, s);
                Json::obj(vec![
                    ("format", Json::str(s.name())),
                    ("weight_bits_stored", Json::Int(w.stored as i64)),
                    ("weight_bits_read_per_decode_step", Json::Int(w.moved as i64)),
                    (
                        "bits_per_weight",
                        Json::Num(w.stored as f64 / (m.params() - 2 * m.layers * m.hidden - m.hidden) as f64),
                    ),
                    (
                        "kv_bits_per_token",
                        Json::Int(kv_bits_per_token_per_device(m, s, 1) as i64),
                    ),
                ])
            })
            .collect(),
    )
}

pub fn to_json(r: &ThroughputResult, command: &str) -> Json {
    let c = &r.config;
    Json::obj(vec![
        ("command", Json::str(command)),
        (
            "device",
            Json::obj(vec![
                ("peak_flops", Json::Num(c.device.peak_flops)),
                ("memory_bytes_per_s", Json::Num(c.device.hbm_bytes_per_s)),
                ("memory_bytes", Json::Int(c.device.memory_bytes as i64)),
            ]),
        ),
        ("model_parameters", Json::Int(c.model.params() as i64)),
        ("draft_parameters", Json::Int(c.draft.params() as i64)),
        (
            "storages",
            Json::Arr(STORAGES.iter().map(|s| Json::str(s.name())).collect()),
        ),
        ("bits", bits_json(&c.model)),
        (
            "decode",
            Json::Arr(
                r.decode
                    .iter()
                    .map(|row| {
                        Json::obj(vec![
                            ("world", Json::uint(row.world as usize)),
                            ("batch", Json::uint(row.batch as usize)),
                            ("context", Json::uint(row.context as usize)),
                            (
                                "storages",
                                Json::Arr(
                                    STORAGES
                                        .iter()
                                        .enumerate()
                                        .map(|(i, s)| {
                                            let step = &row.steps[i];
                                            Json::obj(vec![
                                                ("storage", Json::str(s.name())),
                                                ("step_ns", Json::Num(step.total_ns)),
                                                ("tokens_per_s", Json::Num(row.tokens_per_s(i))),
                                                ("flops_ns", Json::Num(step.flops_ns)),
                                                ("memory_ns", Json::Num(step.memory_ns)),
                                                ("communication_ns", Json::Num(step.comm_ns)),
                                                (
                                                    "bound",
                                                    Json::str(if step.memory_bound() { "memory" } else { "compute" }),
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
        (
            "capacity",
            Json::obj(vec![
                ("context", Json::uint(c.capacity_context as usize)),
                (
                    "sequences",
                    Json::Arr(
                        STORAGES
                            .iter()
                            .zip(&r.capacity)
                            .map(|(s, &n)| {
                                Json::obj(vec![
                                    ("storage", Json::str(s.name())),
                                    ("sequences", Json::Int(n as i64)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]),
        ),
        (
            "roofline",
            Json::obj(vec![
                ("machine", Json::str(r.roofline_machine.name.clone())),
                (
                    "shapes",
                    Json::Arr(
                        r.roofline
                            .iter()
                            .map(|row| {
                                Json::obj(vec![
                                    ("batch", Json::uint(row.batch as usize)),
                                    ("context", Json::uint(row.context as usize)),
                                    ("simulated_bf16_cycles", Json::Int(row.simulated_bf16_cycles as i64)),
                                    (
                                        "bounds",
                                        Json::Arr(
                                            STORAGES
                                                .iter()
                                                .zip(&row.bounds)
                                                .map(|(s, b)| {
                                                    Json::obj(vec![
                                                        ("storage", Json::str(s.name())),
                                                        ("cycles", Json::Int(b.cycles() as i64)),
                                                        ("compute_cycles", Json::Int(b.compute_cycles as i64)),
                                                        ("memory_cycles", Json::Int(b.memory_cycles as i64)),
                                                        ("hbm_bytes", Json::Int(b.hbm_bytes as i64)),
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
            ]),
        ),
        (
            "speculative",
            Json::Arr(
                r.speculative
                    .iter()
                    .map(|g| {
                        Json::obj(vec![
                            ("storage", Json::str(g.storage.name())),
                            ("batch", Json::uint(g.batch)),
                            ("baseline_tokens_per_s", Json::Num(g.baseline.tokens_per_s())),
                            ("draft_step_over_target_step", Json::Num(g.draft_cost_ratio)),
                            (
                                "target_step_bound",
                                Json::str(if g.target_step.memory_bound() {
                                    "memory"
                                } else {
                                    "compute"
                                }),
                            ),
                            (
                                "cells",
                                Json::Arr(
                                    g.cells
                                        .iter()
                                        .map(|cell| {
                                            Json::obj(vec![
                                                (
                                                    "acceptance",
                                                    Json::Num(f64::from(cell.acceptance_per_mille) / 1000.0),
                                                ),
                                                ("draft_length", Json::uint(cell.draft_len as usize)),
                                                ("speedup", Json::Num(cell.speedup)),
                                                ("tokens_per_s", Json::Num(cell.run.tokens_per_s())),
                                                ("tokens_per_round", Json::Num(cell.run.tokens_per_sequence_round())),
                                                (
                                                    "expected_tokens_per_round",
                                                    Json::Num(expected_tokens_per_round(
                                                        cell.acceptance_per_mille,
                                                        cell.draft_len,
                                                    )),
                                                ),
                                                ("rounds", Json::Int(cell.run.rounds as i64)),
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

/// The cell with the largest speedup in a grid.
pub fn best_cell(g: &SpecGrid) -> &super::speculative::SpecCell {
    g.cells
        .iter()
        .max_by(|a, b| a.speedup.partial_cmp(&b.speedup).expect("finite"))
        .expect("cells")
}

/// The smallest acceptance of the grid at which some draft length is
/// faster than ordinary decoding, if any.
pub fn break_even(g: &SpecGrid) -> Option<u32> {
    g.cells
        .iter()
        .filter(|c| c.speedup > 1.0)
        .map(|c| c.acceptance_per_mille)
        .min()
}

fn gb(bits: u64) -> f64 {
    bits as f64 / 8e9
}

pub fn to_markdown(r: &ThroughputResult, command: &str) -> String {
    let c = &r.config;
    let m = &c.model;
    let mut md = String::new();
    md.push_str("# R11: from stored bits to tokens per second\n\n");
    md.push_str(&format!(
        "Generated by `{command}`. Every number below comes from that run.\n\n"
    ));
    md.push_str("## Setup\n\n");
    md.push_str(&format!(
        "- Model: R2's 8B-class dimensions ({} parameters). Device: R2's illustrative constants ({:.0e} FLOP/s peak, {:.1e} bytes/s of memory bandwidth, {} GB of memory); not a named device.\n",
        m.params(),
        c.device.peak_flops,
        c.device.hbm_bytes_per_s,
        c.device.memory_bytes / 1_000_000_000
    ));
    md.push_str("- Step time: R2's model (a roofline of FLOPs ÷ peak against bytes ÷ bandwidth, plus the tensor-parallel AllReduces and a fixed overhead), with the bytes computed from each format's stored bits (`throughput/mod.rs`). At BF16 it equals R2's own step time.\n");
    md.push_str("- Stored bits are counted matrix by matrix: BF16 16 per element; FP8 E4M3 8 plus a binary32 scale per row; MXFP4 4 plus an 8-bit scale per block of 32; NVFP4 4 plus an 8-bit scale per block of 16 and a binary32 scale per matrix. Norm gains stay BF16. The KV cache uses R4's and R7c's layouts.\n");
    md.push_str("- **Only memory traffic and capacity change with the format.** The peak FLOP rate is not scaled, so a compute-bound step takes the same time at 4 bits as at 16. Whether 4-bit arithmetic is faster on a real device is not modeled.\n\n");

    md.push_str("## 1. Stored bits\n\n| Format | Weights stored (GB) | Weights read per decode step (GB) | Bits per weight | KV cache per token (bytes) |\n|---|---:|---:|---:|---:|\n");
    let matrix_elements = m.params() - 2 * m.layers * m.hidden - m.hidden;
    for s in Stored::ALL {
        let w = weight_bits(m, s);
        md.push_str(&format!(
            "| {} | {:.3} | {:.3} | {:.4} | {} |\n",
            s.name(),
            gb(w.stored),
            gb(w.moved),
            w.stored as f64 / matrix_elements as f64,
            kv_bits_per_token_per_device(m, s, 1) / 8
        ));
    }
    md.push_str(&format!(
        "\nBits per weight divides the stored bits (norm gains included) by the {matrix_elements} matrix elements.\n\n"
    ));

    md.push_str("## 2. Decode ceiling\n\nOne decode step of the whole batch; tokens per second = batch ÷ step time. (m) marks a memory-bound step, (c) a compute-bound one.\n\n| P | Context | Batch |");
    for s in &STORAGES {
        md.push_str(&format!(" {} |", s.name()));
    }
    md.push_str("\n|---:|---:|---:|");
    md.push_str(&"---:|".repeat(STORAGES.len()));
    md.push('\n');
    for row in &r.decode {
        md.push_str(&format!("| {} | {} | {} |", row.world, row.context, row.batch));
        for i in 0..STORAGES.len() {
            md.push_str(&format!(
                " {:.0} ({}) |",
                row.tokens_per_s(i),
                if row.steps[i].memory_bound() { "m" } else { "c" }
            ));
        }
        md.push('\n');
    }
    md.push('\n');
    let find = |world: u64, batch: u64, context: u64| {
        r.decode
            .iter()
            .find(|x| x.world == world && x.batch == batch && x.context == context)
    };
    let (b0, b1) = (c.batches[0], *c.batches.last().expect("batches"));
    let ctx = c.contexts[0];
    let index = |s: Storage| STORAGES.iter().position(|x| *x == s).expect("listed");
    let (bf16, mx, nv) = (
        index(Storage::uniform(Stored::Bf16)),
        index(Storage::uniform(Stored::Mxfp4)),
        index(Storage::uniform(Stored::Nvfp4)),
    );
    if let (Some(small), Some(large)) = (find(1, b0, ctx), find(1, b1, ctx)) {
        md.push_str(&format!(
            "- P = 1, context {ctx}, batch {b0}: {:.0} tokens/s in BF16, {:.0} in MXFP4 ({:.2}×) and {:.0} in NVFP4 ({:.2}×). The step is memory-bound and almost all of its traffic is the weights.\n",
            small.tokens_per_s(bf16),
            small.tokens_per_s(mx),
            small.tokens_per_s(mx) / small.tokens_per_s(bf16),
            small.tokens_per_s(nv),
            small.tokens_per_s(nv) / small.tokens_per_s(bf16)
        ));
        md.push_str(&format!(
            "- P = 1, context {ctx}, batch {b1}: {:.0} tokens/s in BF16 and {:.0} in MXFP4 ({:.2}×). {}\n",
            large.tokens_per_s(bf16),
            large.tokens_per_s(mx),
            large.tokens_per_s(mx) / large.tokens_per_s(bf16),
            if large.steps[mx].memory_bound() {
                "The step is still memory-bound in MXFP4."
            } else {
                "In MXFP4 the step is compute-bound: fewer bits no longer help in this model."
            }
        ));
    }
    let compute_bound = |i: usize| r.decode.iter().filter(|x| !x.steps[i].memory_bound()).count();
    md.push_str(&format!(
        "- Compute-bound shapes of the {} in the table: {} in BF16, {} in FP8 E4M3, {} in MXFP4, {} in NVFP4.\n",
        r.decode.len(),
        compute_bound(bf16),
        compute_bound(index(Storage::uniform(Stored::Fp8E4M3))),
        compute_bound(mx),
        compute_bound(nv)
    ));

    md.push_str(&format!(
        "\n## 3. Capacity\n\nSequences of {} tokens that fit on one {} GB device beside the weights and R2's reserve (P = 1).\n\n| Storage | Sequences |\n|---|---:|\n",
        c.capacity_context,
        c.device.memory_bytes / 1_000_000_000
    ));
    for (s, n) in STORAGES.iter().zip(&r.capacity) {
        md.push_str(&format!("| {} | {n} |\n", s.name()));
    }

    md.push_str(&format!(
        "\n## 4. R5's roofline per format\n\nOne decode layer on R5's toy accelerator (`{}`). The bound is max(useful MACs ÷ array size, HBM bytes ÷ bytes per cycle); the HBM traffic is R5's simulation at BF16 with the weight and KV bytes replaced by each format's. R5's simulated cycle count (its tiling) is given for BF16 only: the simulation was not rerun per format.\n\n| Batch | Context | Simulated, BF16 |",
        r.roofline_machine.name
    ));
    for s in &STORAGES {
        md.push_str(&format!(" {} bound |", s.name()));
    }
    md.push_str("\n|---:|---:|---:|");
    md.push_str(&"---:|".repeat(STORAGES.len()));
    md.push('\n');
    for row in &r.roofline {
        md.push_str(&format!(
            "| {} | {} | {} |",
            row.batch, row.context, row.simulated_bf16_cycles
        ));
        for b in &row.bounds {
            md.push_str(&format!(
                " {} ({}) |",
                b.cycles(),
                if b.memory_cycles >= b.compute_cycles { "m" } else { "c" }
            ));
        }
        md.push('\n');
    }
    let memory_bound = |i: usize| {
        r.roofline
            .iter()
            .filter(|x| x.bounds[i].memory_cycles >= x.bounds[i].compute_cycles)
            .count()
    };
    md.push_str(&format!(
        "\nCycles; (m) memory-bound, (c) compute-bound. Memory-bound shapes of {}: {} in BF16, {} in MXFP4, {} in NVFP4.\n",
        r.roofline.len(),
        memory_bound(bf16),
        memory_bound(mx),
        memory_bound(nv)
    ));

    md.push_str(&format!(
        "\n## 5. Speculative decoding\n\nA draft model ({} parameters, {:.1}% of the target's) proposes k tokens per round, one decode step each; the target verifies them in one step of k + 1 tokens per sequence. Each proposal is accepted independently with probability α (a seeded draw); a round emits the accepted proposals and one token of the target's. Sequences start at context {} and emit {} tokens each. Speedup is tokens per second over ordinary decoding in the same storage.\n",
        c.draft.params(),
        100.0 * c.draft.params() as f64 / m.params() as f64,
        c.spec_context,
        c.spec_tokens
    ));
    for g in &r.speculative {
        md.push_str(&format!(
            "\n**{}, batch {}**: ordinary decoding {:.0} tokens/s ({}-bound); one draft step costs {:.3} of a target step.\n\n| α |",
            g.storage.name(),
            g.batch,
            g.baseline.tokens_per_s(),
            if g.target_step.memory_bound() { "memory" } else { "compute" },
            g.draft_cost_ratio
        ));
        for k in &c.spec_draft_lens {
            md.push_str(&format!(" k = {k} |"));
        }
        md.push_str("\n|---:|");
        md.push_str(&"---:|".repeat(c.spec_draft_lens.len()));
        md.push('\n');
        for &a in &c.spec_acceptances {
            md.push_str(&format!("| {:.2} |", f64::from(a) / 1000.0));
            for &k in &c.spec_draft_lens {
                let cell = g
                    .cells
                    .iter()
                    .find(|x| x.acceptance_per_mille == a && x.draft_len == k)
                    .expect("grid cell");
                md.push_str(&format!(" {:.2}× |", cell.speedup));
            }
            md.push('\n');
        }
        let best = best_cell(g);
        md.push_str(&format!(
            "\nBest: {:.2}× at α = {:.2}, k = {} ({:.2} tokens per round; the independent-acceptance formula gives {:.2}). {}\n",
            best.speedup,
            f64::from(best.acceptance_per_mille) / 1000.0,
            best.draft_len,
            best.run.tokens_per_sequence_round(),
            expected_tokens_per_round(best.acceptance_per_mille, best.draft_len),
            match break_even(g) {
                Some(a) => format!(
                    "The smallest α of the grid with any speedup above 1 is {:.2}.",
                    f64::from(a) / 1000.0
                ),
                None => "No cell of the grid is faster than ordinary decoding.".into(),
            }
        ));
    }

    md.push_str("\n## What this does and does not show\n\n");
    md.push_str("- It converts the formats' stored bits into memory traffic and capacity in R2's and R5's models, and shows where fewer bits raise the decode ceiling (memory-bound steps) and where they do not (compute-bound steps).\n");
    md.push_str("- Every device constant is illustrative. No arithmetic speed, energy or area of 4-bit hardware is modeled, and no accuracy: what the formats do to the numbers is in `r7-levels`, `r9-quantization` and `r10-attention`.\n");
    md.push_str("- Speculative decoding's acceptance rate is an input here. Real acceptance depends on the two models and the text, and is neither independent nor constant; the draft model is a size, not a trained model.\n");
    md.push_str("- The speculative study is a decode loop on R2's step-time model. It is not part of R2's scheduler: no arrivals, admission, preemption or memory pressure.\n");
    md
}
