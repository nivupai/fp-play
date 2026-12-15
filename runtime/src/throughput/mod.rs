//! Milestone R11: from stored bits to tokens per second.
//!
//! * [`Stored`] and the bit counts — how many bits the 8B-class serving
//!   model's weights and KV cache occupy in BF16, FP8 E4M3, MXFP4 and
//!   NVFP4, counted matrix by matrix with R4's and R7's layouts
//! * [`step`] — R2's step-time model with those bit counts in place of
//!   its two bytes per element (identical to R2's at BF16)
//! * [`decode_table`] — the decode ceiling per format
//! * [`roofline_table`] — R5's roofline bound per format
//! * [`speculative`] — speculative decoding on that step-time model:
//!   acceptance rate against speedup
//! * [`report`] — the recorded study (results/r11-throughput.*)
//!
//! Boundary: only memory traffic and capacity change with the format. The
//! device's peak FLOP rate is R2's illustrative BF16 constant and is not
//! scaled, so a compute-bound step is as slow at 4 bits as at 16. Device
//! constants are illustrative, not a named device. No accuracy enters
//! here: what the formats do to the numbers is R7, R9 and R10.

pub mod report;
pub mod speculative;

use crate::collectives::WirePolicy;
use crate::cost::LinkModel;
use crate::dataflow::graph::{layer, OpKind, Phase};
use crate::dataflow::machine::Machine;
use crate::dataflow::sim::time_layer;
use crate::format::Format;
use crate::serving::model::{DeviceConfig, ModelConfig};
use crate::serving::step_time::{Collective, SeqWork, StepModel};

/// A storage format for weights or for the KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stored {
    Bf16,
    Fp8E4M3,
    Mxfp4,
    Nvfp4,
}

impl Stored {
    pub const ALL: [Stored; 4] = [Stored::Bf16, Stored::Fp8E4M3, Stored::Mxfp4, Stored::Nvfp4];

    pub const fn name(self) -> &'static str {
        match self {
            Stored::Bf16 => "bf16",
            Stored::Fp8E4M3 => "fp8-e4m3",
            Stored::Mxfp4 => "mxfp4",
            Stored::Nvfp4 => "nvfp4",
        }
    }

    /// Stored bits of a `rows × cols` weight matrix: BF16 elements; FP8
    /// E4M3 with one binary32 scale per row (R4); MXFP4 in blocks of 32
    /// along each row with an 8-bit scale each; NVFP4 in blocks of 16
    /// along each row with an 8-bit scale each and one binary32 scale per
    /// matrix (R7b). `omit_block_scales` is the planted bug.
    fn matrix_bits_with(self, rows: u64, cols: u64, omit_block_scales: bool) -> u64 {
        let n = rows * cols;
        match self {
            Stored::Bf16 => 16 * n,
            Stored::Fp8E4M3 => 8 * n + 32 * rows,
            Stored::Mxfp4 => 4 * n + 8 * rows * cols.div_ceil(32),
            Stored::Nvfp4 if omit_block_scales => 4 * n + 32,
            Stored::Nvfp4 => 4 * n + 8 * rows * cols.div_ceil(16) + 32,
        }
    }

    pub fn matrix_bits(self, rows: u64, cols: u64) -> u64 {
        self.matrix_bits_with(rows, cols, false)
    }

    /// Stored bits of one token's K (or V) in one layer on a device that
    /// holds `heads` KV heads of `head_dim` values: BF16 elements; FP8
    /// E4M3 with one binary32 scale per head (R4); the token's values as
    /// MXFP4 blocks of 32, or as one NVFP4 tensor with blocks of 16 (R7c).
    pub fn kv_bits(self, heads: u64, head_dim: u64) -> u64 {
        let n = heads * head_dim;
        match self {
            Stored::Bf16 => 16 * n,
            Stored::Fp8E4M3 => 8 * n + 32 * heads,
            Stored::Mxfp4 => 4 * n + 8 * n.div_ceil(32),
            Stored::Nvfp4 => 4 * n + 8 * n.div_ceil(16) + 32,
        }
    }
}

/// The seven weight matrices of one layer as (rows, cols).
pub fn layer_matrices(m: &ModelConfig) -> [(u64, u64); 7] {
    let (h, q, kv) = (m.hidden, m.q_heads * m.head_dim, m.kv_heads * m.head_dim);
    [(q, h), (kv, h), (kv, h), (h, q), (m.ffn, h), (m.ffn, h), (h, m.ffn)]
}

/// Bit counts of a model stored in one weight format. Norm gains stay
/// BF16 in every format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightBits {
    /// One layer's matrices and its two norm vectors.
    pub layer: u64,
    /// One layer's matrices alone (what R5's graph reads).
    pub layer_matrices: u64,
    /// The output head matrix (the input embedding has the same size).
    pub head: u64,
    /// Everything a decode step reads: every layer, the output head and
    /// the final norm (the embedding table is only indexed).
    pub moved: u64,
    /// Everything stored: `moved` plus the embedding table.
    pub stored: u64,
}

fn weight_bits_with(m: &ModelConfig, s: Stored, omit_block_scales: bool) -> WeightBits {
    let matrices: u64 = layer_matrices(m)
        .iter()
        .map(|&(r, c)| s.matrix_bits_with(r, c, omit_block_scales))
        .sum();
    let layer = matrices + 2 * m.hidden * 16;
    let head = s.matrix_bits_with(m.vocab, m.hidden, omit_block_scales);
    let moved = m.layers * layer + head + m.hidden * 16;
    WeightBits {
        layer,
        layer_matrices: matrices,
        head,
        moved,
        stored: moved + head,
    }
}

pub fn weight_bits(m: &ModelConfig, s: Stored) -> WeightBits {
    weight_bits_with(m, s, false)
}

/// Deliberate bug for the planted-bug tests (`planted-bugs` builds only):
/// NVFP4 counted without its block scales.
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn weight_bits_planted(m: &ModelConfig, s: Stored) -> WeightBits {
    weight_bits_with(m, s, true)
}

/// KV bits one token occupies on each of `world` devices (K and V, every layer).
pub fn kv_bits_per_token_per_device(m: &ModelConfig, s: Stored, world: u64) -> u64 {
    2 * m.layers * s.kv_bits(m.kv_heads / world, m.head_dim)
}

/// A weight format and a KV-cache format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Storage {
    pub weights: Stored,
    pub kv: Stored,
}

impl Storage {
    pub const fn uniform(s: Stored) -> Storage {
        Storage { weights: s, kv: s }
    }

    pub fn name(&self) -> String {
        if self.weights == self.kv {
            self.weights.name().to_string()
        } else {
            format!("{} weights, {} KV", self.weights.name(), self.kv.name())
        }
    }
}

/// The configurations the study compares.
pub const STORAGES: [Storage; 6] = [
    Storage::uniform(Stored::Bf16),
    Storage::uniform(Stored::Fp8E4M3),
    Storage::uniform(Stored::Mxfp4),
    Storage::uniform(Stored::Nvfp4),
    Storage {
        weights: Stored::Nvfp4,
        kv: Stored::Bf16,
    },
    Storage {
        weights: Stored::Bf16,
        kv: Stored::Nvfp4,
    },
];

/// One step's time and what bounds its compute part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub total_ns: f64,
    pub flops_ns: f64,
    pub memory_ns: f64,
    pub comm_ns: f64,
}

impl Step {
    pub fn memory_bound(&self) -> bool {
        self.memory_ns >= self.flops_ns
    }
}

/// R2's step time ([`StepModel`]'s formula, operation for operation) with
/// the weights and KV cache stored as `storage`. `sampled` is the number
/// of tokens whose logits are computed (R2 samples at most one per
/// sequence; a speculative verification needs them all).
pub fn step(base: &StepModel, storage: Storage, work: &[SeqWork], sampled: u64) -> Step {
    let m = &base.model;
    let p = base.world as f64;
    let tokens: u64 = work.iter().map(|s| s.tokens).sum();
    let layer_flops = 2.0 * (m.layers * m.layer_params()) as f64 * tokens as f64;
    let head_flops = 2.0 * (m.vocab * m.hidden) as f64 * sampled as f64;
    let attended: u64 = work
        .iter()
        .map(|s| s.tokens * s.context + s.tokens * (s.tokens + 1) / 2)
        .sum();
    let attn_flops = 4.0 * (m.layers * m.q_heads * m.head_dim) as f64 * attended as f64;
    let flops = (layer_flops + head_flops + attn_flops) / p;
    let kv_tokens: u64 = work.iter().map(|s| s.context + 2 * s.tokens).sum();
    let weight_bytes = weight_bits(m, storage.weights).moved as f64 / 8.0;
    let kv_bytes = (kv_tokens * kv_bits_per_token_per_device(m, storage.kv, base.world)) as f64 / 8.0;
    let bytes = weight_bytes / p + kv_bytes;
    let flops_ns = flops / base.device.peak_flops * 1e9;
    let memory_ns = bytes / base.device.hbm_bytes_per_s * 1e9;
    let comm_ns = if tokens == 0 {
        0.0
    } else {
        (2 * m.layers) as f64 * base.allreduce_ns(tokens * m.hidden)
    };
    Step {
        total_ns: base.overhead_ns + flops_ns.max(memory_ns) + comm_ns,
        flops_ns,
        memory_ns,
        comm_ns,
    }
}

/// R2's step-time model for `model` at tensor-parallel size `world`, with
/// R2's default collective, wire policy, link, block size and overhead.
pub fn base_model(model: ModelConfig, device: DeviceConfig, world: u64) -> Result<StepModel, String> {
    StepModel::new(
        model,
        device,
        world,
        crate::serving::experiment::BLOCK_SIZE,
        Collective::Schedule(crate::collectives::Algorithm::Ring),
        WirePolicy::uniform(Format::Bf16),
        LinkModel::default(),
        crate::serving::experiment::STEP_OVERHEAD_NS,
    )
    .map_err(|e| e.to_string())
}

/// A decode step of `batch` sequences at `context`, one new token each.
pub fn decode_work(batch: u64, context: u64) -> Vec<SeqWork> {
    vec![
        SeqWork {
            context,
            tokens: 1,
            samples: true,
        };
        batch as usize
    ]
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodeRow {
    pub world: u64,
    pub batch: u64,
    pub context: u64,
    /// One step per [`STORAGES`] entry.
    pub steps: Vec<Step>,
}

impl DecodeRow {
    pub fn tokens_per_s(&self, i: usize) -> f64 {
        self.batch as f64 / self.steps[i].total_ns * 1e9
    }
}

/// How many sequences of `context` tokens fit beside the weights on one
/// device (R2's capacity rule with stored bits; fractional bytes rounded up).
pub fn capacity_sequences(m: &ModelConfig, d: &DeviceConfig, world: u64, storage: Storage, context: u64) -> u64 {
    let weights = (weight_bits(m, storage.weights).stored.div_ceil(8)).div_ceil(world);
    let per_sequence = (context * kv_bits_per_token_per_device(m, storage.kv, world)).div_ceil(8);
    d.memory_bytes.saturating_sub(weights + d.reserve_bytes) / per_sequence
}

pub fn decode_table(
    model: &ModelConfig,
    device: &DeviceConfig,
    worlds: &[u64],
    batches: &[u64],
    contexts: &[u64],
) -> Result<Vec<DecodeRow>, String> {
    let mut rows = Vec::new();
    for &world in worlds {
        let base = base_model(*model, *device, world)?;
        for &context in contexts {
            for &batch in batches {
                let work = decode_work(batch, context);
                rows.push(DecodeRow {
                    world,
                    batch,
                    context,
                    steps: STORAGES.iter().map(|&s| step(&base, s, &work, batch)).collect(),
                });
            }
        }
    }
    Ok(rows)
}

/// R5's roofline bound for one decode shape with the layer's weights and
/// the KV cache stored as `storage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Roofline {
    pub compute_cycles: u64,
    pub memory_cycles: u64,
    pub hbm_bytes: u64,
}

impl Roofline {
    pub fn cycles(&self) -> u64 {
        self.compute_cycles.max(self.memory_cycles)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RooflineRow {
    pub batch: u64,
    pub context: u64,
    /// The cycles R5's simulation takes at BF16 (its tiling; not rerun per format).
    pub simulated_bf16_cycles: u64,
    /// One bound per [`STORAGES`] entry.
    pub bounds: Vec<Roofline>,
}

/// R5's roofline for decode shapes: the layer's HBM traffic from R5's own
/// simulation at BF16, with the weight bytes and the KV bytes (read and
/// written) replaced by the stored bits of each format. Activations that
/// do not fit in SRAM stay BF16.
pub fn roofline_table(model: &ModelConfig, machine: &Machine, shapes: &[(u64, u64)]) -> Vec<RooflineRow> {
    let kv_width = model.kv_heads * model.head_dim;
    shapes
        .iter()
        .map(|&(batch, context)| {
            let ops = layer(model, Phase::Decode { batch, context });
            let timing = time_layer(&ops, machine);
            let bf16_weights = crate::dataflow::graph::weight_bytes(model);
            let kv_read = crate::dataflow::graph::decode_kv_read_bytes(model, batch, context);
            let kv_write: u64 = ops
                .iter()
                .map(|op| match op.kind {
                    OpKind::KvWrite { elements } => elements * crate::dataflow::graph::ELEMENT_BYTES,
                    _ => 0,
                })
                .sum();
            let other = timing.hbm_bytes() - bf16_weights - kv_read - kv_write;
            let compute_cycles = timing.useful_macs().div_ceil(machine.peak_macs());
            let bounds = STORAGES
                .iter()
                .map(|s| {
                    let weights = weight_bits(model, s.weights).layer_matrices.div_ceil(8);
                    // K and V of (context + 1) tokens read and one token written, per sequence.
                    let token = 2 * s.kv.kv_bits(model.kv_heads, model.head_dim);
                    let kv = (batch * (context + 2) * token).div_ceil(8);
                    let hbm_bytes = other + weights + kv;
                    Roofline {
                        compute_cycles,
                        memory_cycles: hbm_bytes.div_ceil(machine.hbm_bytes_per_cycle),
                        hbm_bytes,
                    }
                })
                .collect();
            debug_assert_eq!(kv_read + kv_write, 2 * batch * (context + 2) * kv_width * 2);
            RooflineRow {
                batch,
                context,
                simulated_bf16_cycles: timing.cycles(),
                bounds,
            }
        })
        .collect()
}
