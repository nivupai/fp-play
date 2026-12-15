# R9 progress: quantization methods

Rules are unchanged: recorded results change only through
`cargo run --release -- experiment --out results`, earlier recorded files
stay byte-identical, every number in the docs comes from committed
results, and every planted bug is caught by a named check.

## Status

Done, on branch `runtime-r9-quantization`: `quant/linalg.rs`,
`quant/methods.rs`, `quant/experiment.rs`, `quant/report.rs`,
`scripts/gen_quant_vectors.py`, `results/r9-quantization.*`.

## Sources (the ideas; these are simplified forms, not reproductions)

- Scale migration: "SmoothQuant", arXiv:2211.10438.
- Per-channel scale search: "AWQ", arXiv:2306.00978.
- Second-order error compensation: "GPTQ", arXiv:2210.17323, in the
  equivalent form that eliminates one column at a time from the inverse
  Hessian (Optimal Brain Surgeon).
- Rotation before quantization: Hadamard-based incoherence processing as
  in "QuIP", arXiv:2307.13304, and later rotation methods.

## Decisions (made without approval)

- **D1 One footing.** Every method returns the effective matrix Ŵ that
  the stored tensor applies to the original activation, so methods are
  compared by ‖(Ŵ − W) x‖ on held-out activations and by replacing every
  matrix in the FP32 model. Only weights are quantized.
- **D2 Scale migration.** α = ½: s_j = sqrt(max |x_j| ÷ max |W_·j|) from
  the calibration activations, Ŵ = Q(W·S)·S⁻¹. Its purpose is to make
  activations easier to quantize, which this study does not measure; it
  is included for its effect on the weights.
- **D3 Scale search.** s_j = (mean |x_j|)^α, normalized so that
  max s · min s = 1, α from 0 to 1 in tenths, chosen by the output error
  on the calibration set (through the Gram matrix); α = 0 is `rtn`. The
  power uses the crate's deterministic `exp` and `ln`.
- **D4 Error compensation.** Block scales (and NVFP4's tensor scale) are
  fixed from the `rtn` conversion. Hessian XᵀX ÷ n + 0.01 · mean
  diagonal · I, inverted by Cholesky. Columns left to right in natural
  order; each element is the FP4 value nearest in binary64 to the
  compensated weight over its scale; the error is spread over the later
  columns; the column is then eliminated from the inverse. No column
  reordering, no blocking, no scale re-estimation.
- **D5 Rotation.** Orthonormal Walsh–Hadamard blocks of the largest power
  of two dividing the column count, at most 256 (64 for the 704-column
  matrices): Ŵ = Q(W·H)·Hᵀ. No random sign flips and no rotation of the
  rows.
- **D6 Rounding of working values.** A transformed matrix is rounded once
  to binary32 before R7's exact storage conversion, and an effective
  matrix once after. Everything else is binary64 measurement code that
  uses only IEEE basic operations, `sqrt` and the crate's `exp` / `ln`.
- **D7 The skewed model.** R8 showed the trained copy-task model has no
  outlier channels. The study adds a variant with 8 channels of every
  layer norm's gain multiplied by 16 and the matching columns of the
  matrices reading that norm divided by 16. Powers of two are exact, so
  its FP32 logits equal the trained model's bit for bit (checked in the
  run and recorded). It is constructed, and the report says so.
- **D8 Data.** Calibration: 24 copy sequences (1,176 input vectors per
  matrix, more than the widest matrix's 704 columns). Held-out: 16 other
  sequences (784 vectors; 384 scored copy tokens).
- **D9 Activation taps.** `PolicyModel` gained an optional recorder of
  every matrix product's input. It is off by default and changes no
  arithmetic; every earlier recorded result is byte-identical.

## Results (from `results/r9-quantization.md`)

End to end, mean KL against the unquantized model (every matrix replaced):

| Model   | Format | rtn     | scale-migration | scale-search | error-compensation | hadamard |
| ------- | ------ | ------- | --------------- | ------------ | ------------------ | -------- |
| trained | mxfp4  | 2.85e-4 | 3.12e-4         | 2.86e-4      | 1.18e-4            | 3.57e-4  |
| trained | nvfp4  | 1.55e-4 | 1.35e-4         | 1.36e-4      | 7.06e-5            | 1.40e-4  |
| skewed  | mxfp4  | 5.61e-4 | 3.12e-4         | 3.08e-4      | 2.26e-4            | 2.61e-3  |
| skewed  | nvfp4  | 2.79e-4 | 1.35e-4         | 1.37e-4      | 1.29e-4            | 1.04e-3  |

- Error compensation has the lowest mean KL in all four rows (2.2× to
  2.5× below `rtn`) and a lower held-out output error than `rtn` in all
  15 matrices of both models and both formats.
- On the trained model, whose weights are nearly normal, the scale
  methods and the rotation change little; in MXFP4 scale migration and
  the rotation are slightly worse than `rtn`.
- On the skewed model `rtn`'s mean KL roughly doubles. Scale migration
  gives exactly the trained model's numbers again (it is invariant to
  the skew by construction), and the scale search picks exponents of 0.6
  to 1.0 on the skewed matrices and gets close to it.
- The rotation is the worst method on the skewed model (4.7× `rtn`'s
  mean KL in MXFP4): rotating the weights alone spreads the columns that
  the loud activation channels read across the whole block, where they
  are rounded at the block's coarse scale.
- Top-1 agreement and copy accuracy stay at 384 of 384 for every method:
  the copy task's margins are large, so logit drift is the informative
  measure.

## Checks

- `tests/quant.rs` against `scripts/gen_quant_vectors.py`: 32 exact
  Walsh–Hadamard transforms (recursive definition in `Fraction`, lengths
  1 to 256); 40 sets of scale-migration scales (IEEE binary64 in Python);
  60 error-compensation cases in **exact rational arithmetic** (1–3 rows,
  4–36 columns, correlated activations, also fewer vectors than columns),
  comparing every chosen FP4 element. The Rust binary64 code matched all
  of them on its first run. CI regenerates and compares the file.
- The scale search returns the grid minimum, measured directly from the
  vectors instead of through the Gram matrix; scale migration balances
  channel ranges; compensation more than halves the calibration error on
  correlated inputs; the rotation is orthonormal and a matrix whose
  rotation is exactly storable comes back unchanged; the skew moves only
  the chosen channels by a power of two.
- Unit tests: the Cholesky inverse times the matrix is the identity; the
  Gram-matrix trace equals the sum of squared outputs.
- Planted bugs (`tests/quant_planted.rs`): compensation without error
  propagation (caught by the exact-rational vectors); a wrong sign in the
  Hadamard butterfly (caught by the exact transforms).
- `tests/quant_experiment.rs` (slow, `#[ignore]`, run by
  `runtime-trained.yml`): the recorded files against a fresh run (about
  50 s), the skew's exactness, and the structure the report describes.

## Not verified, and boundaries

- Not compared with any reference implementation of the published
  methods; the references here check that the code computes what this
  file defines.
- Activation quantization is not part of the study, so scale migration's
  intended benefit is not measured. R7c's block-pair product with these
  effective matrices was not run.
- One small model on a synthetic task, one calibration set, one damping
  value, one search grid. No claim about any language model.
- The open model read in R8 was not used here: the runtime cannot run
  it, so it has no calibration activations for it.
