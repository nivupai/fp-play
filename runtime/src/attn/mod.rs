//! Milestone R10: attention at low precision.
//!
//! * [`kernel`] — one attention head's softmax-weighted sum of values in
//!   an accumulator format (FP32 or BF16), in two forms: the two-pass form
//!   (maximum, exponentials, sum, quotients, weighted sum) and the online
//!   form used by tiled kernels (a running maximum, and the partial sums
//!   rescaled when it grows)
//! * [`experiment`] / [`report`] — the recorded study
//!   (results/r10-attention.*): the kernels on synthetic score patterns,
//!   and on the trained model's own queries, keys and values with the KV
//!   cache stored in FP32, BF16, FP8 E4M3, MXFP4 and NVFP4
//!
//! Boundary: one head at a time, scores given in binary32, `exp` from the
//! crate's deterministic binary64 `exp` rounded once to the accumulator
//! format (not a format-specific correctly rounded `exp`). No kernel of
//! any library or device is modeled.

pub mod experiment;
pub mod kernel;
pub mod report;
