//! Milestone R8: real checkpoints.
//!
//! * [`json_parse`] — a small strict JSON parser (the crate has no
//!   dependencies; [`crate::json`] only writes)
//! * [`safetensors`] — a reader and a binary32 writer for the
//!   `.safetensors` container: an 8-byte little-endian header length, a
//!   JSON header, then raw little-endian tensor data
//! * [`stats`] — per-tensor statistics (magnitude histogram, tails,
//!   outlier channels) and R7b's storage study (FP8 E4M3, MXFP4, NVFP4)
//! * [`report`] — JSON and Markdown
//!
//! The `checkpoint` command reads a file supplied locally and writes its
//! report where asked; neither is committed. The recorded artifact
//! `results/r8-checkpoint.*` is the same analysis on the repository's own
//! trained copy-task model, written to the container format in memory and
//! read back through the reader.
//!
//! Boundary: this reads tensors and measures how they store. It does not
//! run any model, and it knows nothing about an architecture: every tensor
//! with two or more dimensions is treated as a matrix whose first
//! dimension indexes rows.

pub mod json_parse;
pub mod report;
pub mod safetensors;
pub mod stats;

/// How the recorded artifact names its source.
pub const TRAINED_SOURCE: &str = "the repository's trained copy-task model (`results/r4-trained-weights.bin`), written to `.safetensors` in memory and read back through the reader";

/// The metadata written into that in-memory file.
pub const TRAINED_METADATA: &[(&str, &str)] = &[("format", "fp-play-runtime"), ("model", "r4-trained copy task")];
