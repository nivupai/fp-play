//! Milestone R9: quantization methods for the 4-bit block-scaled formats.
//!
//! Five ways to turn a weight matrix W into MXFP4 or NVFP4, each expressed
//! as the **effective** matrix Ŵ that the stored tensor applies to the
//! original activation, so all are compared on the same footing:
//!
//! * `rtn`: plain round to nearest, `Ŵ = Q(W)`.
//! * `scale-migration` (SmoothQuant-style, α = ½): per input channel j,
//!   `s_j = sqrt(max |x_j| ÷ max |W_·j|)` from calibration activations;
//!   `Ŵ = Q(W · S) · S⁻¹`. The activation the stored matrix sees is
//!   `x ÷ s`, whose channel ranges equal the scaled weights'.
//! * `scale-search` (AWQ-style): `s_j = (mean |x_j|)^α`, normalized so
//!   that `max s · min s = 1`, with α chosen from 0, 0.1, …, 1 to minimize
//!   the output error on the calibration activations;
//!   `Ŵ = Q(W · S) · S⁻¹`.
//! * `error-compensation` (GPTQ-style): block scales fixed from the
//!   round-to-nearest conversion; columns quantized left to right, each
//!   column's error spread over the columns not yet quantized through the
//!   inverse of the damped calibration Hessian `XᵀX ÷ n + λ · mean diag · I`.
//! * `hadamard`: columns rotated by an orthonormal Walsh–Hadamard matrix
//!   in blocks (the largest power of two dividing the column count, at
//!   most 256), `Ŵ = Q(W · H) · Hᵀ`.
//!
//! Everything except the storage itself is binary64 measurement code using
//! only IEEE basic operations, `sqrt`, and the crate's deterministic
//! `exp` / `ln`, so results are identical on every platform. The storage
//! uses R7's exact conversions; a transformed matrix is rounded once to
//! binary32 before it is stored, and an effective matrix once after.
//!
//! Boundary: these are simplified forms of published methods, applied to
//! weights only (activations stay binary32), one matrix at a time, with
//! no retraining and no search over block layouts. `scale-migration`
//! exists to help activation quantization, which is not measured here.
//!
//! * [`linalg`] — Gram matrices, a Cholesky inverse, quadratic traces
//! * [`methods`] — the five methods
//! * [`experiment`] / [`report`] — the recorded study (results/r9-quantization.*)

pub mod experiment;
pub mod linalg;
pub mod methods;
pub mod report;
