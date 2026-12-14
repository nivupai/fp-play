//! Milestone R4: per-layer precision policies for the R3 decoder.
//!
//! * [`mac`] — a fast fused multiply–accumulate in FP32, BF16 or FP16,
//!   bit-identical to the exact fused chain
//! * [`narrow`] — FP8 (E4M3, E5M2) and INT8 with explicit scales
//! * [`micro`] — R7: FP4 (E2M1) with block scales, MXFP4 and NVFP4
//! * [`micro_experiment`] / [`micro_report`] — R7's recorded storage-error
//!   experiment (results/r7-microscaling.*)
//! * [`micro_hw`] — R12: the bit-exact reference of the MXFP4 dot-product RTL unit
//! * [`micro_levels`] — R7c: MXFP4 and NVFP4 as levels (block-pair products)
//! * [`micro_rounding`] — R7d: element rounding modes and their bias (results/r7-rounding.*)
//! * [`policy`] — precision levels (storage and accumulator) per site
//! * [`model`] — FP32 master weights and the decoder under a policy
//! * [`metrics`] — logit drift, KL divergence, top-1 agreement, perplexity
//! * [`experiment`] / [`report`] — the recorded experiment (results/r4-precision.*)

pub mod experiment;
pub mod mac;
pub mod metrics;
pub mod micro;
pub mod micro_experiment;
pub mod micro_hw;
pub mod micro_levels;
pub mod micro_report;
pub mod micro_rounding;
pub mod model;
pub mod narrow;
pub mod policy;
pub mod report;
