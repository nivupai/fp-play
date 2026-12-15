//! FP Play runtime: exact simulation of multi-device inference collectives.
//!
//! Milestone R1 models how AllReduce schedules change the bits of a
//! tensor-parallel layer. Modules:
//!
//! * [`format`] — FP16 / BF16 / FP32 encodings and exact decoding
//! * [`exact`] — exact superaccumulator with one nearest-even rounding
//! * [`ops`] — correctly rounded add, convert, fused-chain and exact dot products
//! * [`collectives`] — message-level AllReduce schedules over virtual ranks
//! * [`cost`] — α–β latency/bandwidth estimate of a schedule
//! * [`tensor_parallel`] — the row-parallel linear-layer experiment
//! * [`report`] / [`json`] — deterministic artifacts
//! * [`serving`] — R2: the deterministic serving simulator
//! * [`decoder`] — R3: a tiny decoder run tensor-parallel through the collectives
//! * [`precision`] — R4: per-layer precision policies for that decoder
//! * [`dataflow`] — R5: mapping a transformer layer onto a toy accelerator
//! * [`train`] — R4 completion: a tiny model trained deterministically on a copy task
//! * [`attn`] — R10: attention at low precision (4-bit KV cache, online softmax)
//! * [`checkpoint`] — R8: a `.safetensors` reader and per-tensor storage statistics
//! * [`quant`] — R9: quantization methods for the 4-bit formats, compared on calibration data
//! * [`throughput`] — R11: stored bits to tokens per second, and speculative decoding
//! * [`sha256`] — SHA-256 for pinning committed binary artifacts
//! * [`ui_export`] — R6: data for the FP Play `#collectives` workspace

/// Whether this build compiles in the deliberate bugs used by the
/// planted-bug tests (the `planted-bugs` Cargo feature). The `experiment`
/// and `traces` commands refuse to run when it is true.
pub const PLANTED_BUGS: bool = cfg!(feature = "planted-bugs");

pub mod attn;
pub mod checkpoint;
pub mod collectives;
pub mod cost;
pub mod dataflow;
pub mod decoder;
pub mod exact;
pub mod format;
pub mod json;
pub mod ops;
pub mod policies;
pub mod precision;
pub mod quant;
pub mod report;
pub mod rng;
pub mod serving;
pub mod sha256;
pub mod shard_experiment;
pub mod shard_tree;
pub mod sweep;
pub mod tensor_parallel;
pub mod throughput;
pub mod train;
pub mod ui_export;
