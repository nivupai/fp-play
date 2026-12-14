# R7 progress: 4-bit block-scaled formats

Plan of record for R7 (see `PLAN.md`). Rules are unchanged from R4–R6:
recorded results change only through
`cargo run --release -- experiment --out results`, earlier recorded files
stay byte-identical, every number in the docs comes from committed results,
and every planted bug is caught by a named check.

## Status

- R7a, formats (`precision/micro.rs`, `tests/micro.rs`,
  `scripts/gen_micro_vectors.py`): done, not merged.
- R7b, stored-weights experiment (`precision/micro_experiment.rs`,
  `precision/micro_report.rs`, `results/r7-microscaling.*`): done, not
  merged.
- R7c (levels in the R4 forward pass), R7d (rounding modes), R7e (app):
  not started.

## Sources

- OCP Microscaling Formats (MX) Specification v1.1.0 (October 2026): FP4
  E2M1 (section 5.3.3), the UE8M0 scale (section 5.4.1, named E8M0 in
  v1.0), conversion from a vector of scalars (section 6.3).
- "Pretraining Large Language Models with NVFP4", arXiv:2509.25149,
  appendix B: the tensor scale, the E4M3 block scale and the element
  conversion.

## Decisions (made without approval)

- **D1 MXFP4 scale.** `2^(floor(log2 absmax) − 2)` with the
  specification's optional `expAdj` at 0, clamped to 2⁻¹²⁷ … 2¹²⁷. The
  largest element lands in [4, 8) times the scale and saturates above 6;
  the experiment counts those elements as clipped when they reach 7.
- **D2 Cases the MX specification leaves open.** An all-zero block gets
  the scale 2⁰. A block containing a NaN or an infinity gets the NaN scale
  (0xff) and every element +0. Conversion from NaN is implementation
  defined in the specification.
- **D3 NVFP4 with exact intermediates.** The paper computes the encode
  scales in binary32 and does not say how the intermediate products and
  reciprocals round. Here the tensor scale is one correctly rounded
  binary32 division (`absmax ÷ 2688`), the block scale is the exact
  quotient `(absmax_b ÷ 6) ÷ g` rounded once to E4M3, and each element is
  the exact quotient `x ÷ (b · g)` rounded once to E2M1. A real
  implementation can differ from this in the last place of a scale.
- **D4 NVFP4 open cases.** All-zero tensor: tensor scale 1, block scales 0. A tensor scale that underflows to zero becomes the smallest
  subnormal. A block whose scale rounds to zero stores signed zeros. A NaN
  or an infinity anywhere makes the tensor scale NaN and every block scale
  the E4M3 NaN (0x7f).
- **D5 Block layout in the experiment.** MXFP4 blocks of 32 and NVFP4
  blocks of 16 run along each weight row (one output's weights) and never
  straddle rows; an NVFP4 tensor is one whole matrix. Every matrix of the
  model has a column count divisible by 32.
- **D6 Experiment scope.** R7b stores weights and measures the error of
  the stored values. It does not run the model, so it says nothing about
  logits; that is R7c.
- **D7 Shared helpers.** `narrow.rs`'s `pow2` and `parts` became
  `pub(super)` so `micro.rs` reuses them; nothing else in R4's code
  changed.

## Checks

- All 16 E2M1 and all 256 UE8M0 patterns against the Python table;
  encode ∘ decode; sign symmetry.
- Every midpoint between adjacent E2M1 values and its two binary32
  neighbours, both signs, three scales, and saturation: 162 cases.
- Python `Fraction` vectors (brute-force nearest value): 4,800 element
  quotients, 887 MXFP4 blocks and 677 NVFP4 tensors, comparing scale
  patterns, element patterns and decoded binary32 bits. They include
  outliers, exact ties, zeros of both signs, subnormals, values near the
  largest binary32, zero-scale blocks, NaN and infinity. CI regenerates
  and compares the file.
- `round_ratio` on the E4M3 grid against R4's separately written FP8
  quantizer on 200,000 random quotients.
- Planted bugs: element ties away from zero (midpoint check and vectors),
  `ceil` instead of `floor` in the MXFP4 scale (vectors), a truncated
  NVFP4 block scale (vectors).
- The experiment's tallies against a direct computation; the recorded
  files against a fresh run.

## Not verified in this run

- `npm run check` (ESLint, Prettier, Vitest, build) and
  `npm run check:release` passed before the pull request, but on Node
  26.13.1, not the 22.9.0 in `.nvmrc`. This file was reformatted with
  Prettier.
- No comparison against a hardware or vendor implementation of either
  format.
