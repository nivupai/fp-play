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
- R7c, levels (`precision/micro_levels.rs`, `tests/micro_levels.rs`,
  `scripts/gen_micro_dot_vectors.py`, `train/levels_report.rs`,
  `results/r7-levels.*`): done, on branch `runtime-r7c-levels` stacked on
  R7a/R7b.
- R7d, rounding modes (`Rounding` in `precision/micro.rs`,
  `precision/micro_rounding.rs`, `scripts/gen_micro_round_vectors.py`,
  `results/r7-rounding.*`): done, on branch `runtime-r7d-rounding`.
- R7e, app (`src/lib/microscaling/`, `src/components/microscaling/`,
  `src/lib/runtime/microscaling.ts`): done, on branch `runtime-r7e-app`.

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

## R7c decisions (made without approval)

- **D8 Block-pair product.** For a weight row and an activation vector
  converted to the same format, aligned blocks k contribute the exact dot
  product `D_k` of their 4-bit elements (a multiple of ¼, at most 1152 in
  magnitude). MXFP4: `acc = fl32(acc + D_k · 2^(e_w + e_x))`, output `acc`.
  NVFP4: `acc = fl32(acc + D_k · (b_w · b_x))`, output
  `fl32(fl32(acc · g_w) · g_x)`. One rounding per accumulator update,
  blocks in increasing column order from +0. This is this project's
  definition; no vendor kernel is claimed to work this way.
- **D9 Activations.** The activation vector entering a product is
  converted like a weight row: MXFP4 blocks of 32, or one NVFP4 tensor
  (its own binary32 scale) with blocks of 16. A NaN or an infinity in it
  makes every output NaN.
- **D10 KV cache.** One token's K (or V), all KV heads together (128
  values in the recorded model), is the stored unit: four MXFP4 blocks of
  32 (each spans two heads of 16) or one NVFP4 tensor of eight blocks.
  R4's FP8 level scales each head slice separately; the 4-bit levels do
  not, because a 16-value slice is half an MXFP4 block. The attention core
  stays a fused FP32 chain over the decoded values, as in R4.
- **D11 Level tables.** `Level::Mxfp4` and `Level::Nvfp4` are in the new
  `Level::MICRO`, not in `Level::EVERY`, because the recorded R4 artifacts
  iterate `EVERY`. All earlier recorded results are byte-identical after
  the change (checked by regenerating everything).
- **D12 Experiment.** `r7-levels` reuses R4's rerun (same prompts, both
  models, same metrics) with the levels FP32, FP8 E4M3, MXFP4 and NVFP4,
  every site alone at each level, and two mixed policies (4-bit everywhere
  except the embedding and head at FP8 E4M3). `PrecisionConfig` gained
  `mixed` and `extra`; R4's configurations set them so their policies are
  unchanged.
- **D13 Signed zeros.** A stored matrix keeps the E2M1 patterns, so a row
  decodes −0 as −0, exactly as `micro::store` does.

## R7c results (from `results/r7-levels.md`)

- Trained model, every site at one level: mean KL against FP32 is
  2.04e-5 for FP8 E4M3, 6.00e-4 for NVFP4 and 1.70e-2 for MXFP4. Top-1
  agreement stays 192 of 192 and no greedy continuation changes at any of
  them.
- Random weights: mean KL 1.13e-2, 1.47e-1 and 1.96e-1; top-1 agreement
  160, 74 and 66 of 192; all 8 greedy continuations change at both 4-bit
  levels.
- Trained model, most sensitive single site: the KV cache for MXFP4 (mean
  KL 3.22e-3, against 6.50e-5 for NVFP4 at the same site); the embedding
  and head for NVFP4 and FP8.
- No non-finite logit in any run.

## R7c checks

- `tests/micro_levels.rs`: 305 MXFP4 and 305 NVFP4 products (1–4 rows,
  7–128 columns, outliers, block scales several binades apart, exact
  cancellation, zeros of both signs, NaN and infinity) against
  `scripts/gen_micro_dot_vectors.py`, which reuses only the Python block
  conversion of `gen_micro_vectors.py` and does everything else in
  `Fraction`. The Rust code matched on its first run. CI regenerates and
  compares the file.
- Stored rows equal R7b's layout bit for bit; the product is within
  rounding of the binary64 dot of the decoded values; every site changes
  the logits at both levels and stays finite.
- Planted bugs (`tests/micro_levels_planted.rs`): every block pair scaled
  by the activation's first block scale; NVFP4's tensor scales applied
  with one rounding instead of two. Both are caught by the vectors, the
  second only in NVFP4 records.
- `tests/levels_experiment.rs` (slow, `#[ignore]`, run by
  `runtime-trained.yml` and locally with `--include-ignored`): the
  recorded files against a fresh run (about 65 s), every level and site
  present and finite, and the FP8 row equal to `r4-trained.json`'s.
- Full run before the commit: `cargo fmt --check`; clippy with and without
  `planted-bugs`; `cargo test --release`; the planted-bug test list; all
  seven Python vector comparisons; `npm run check`. Results are in the
  pull request.

## R7d decisions (made without approval)

- **D14 Only elements have modes.** Block and tensor scales are computed
  as in R7a under every mode. `Rounding::NearestEven` is the default and
  runs the original code path.
- **D15 Toward zero.** The magnitude of the exact quotient is truncated,
  so it is symmetric in sign.
- **D16 Stochastic.** Between the neighbouring values lo ≤ q ≤ hi the
  result is hi with probability exactly (q − lo) ÷ (hi − lo): a uniform
  integer below the denominator is drawn from `SplitMix64` by rejection
  and compared with the remainder. No draw is taken for a value of the
  format or for a quotient at or above 6, which saturates. Draws are
  taken element by element in storage order, so a seed fixes the result.
- **D17 Tiny quotients.** A quotient below 2⁻⁷⁸ of the smallest quantum
  is stored as zero without a draw (its probability of rounding up is
  below 2⁻⁷⁸; the exact comparison would need more than 128 bits). This
  is the one place the stochastic mode is not exact and it is stated in
  the report.
- **D18 What "bias" means here.** Signed bias Σ (d − w) ÷ Σ |w|, magnitude
  bias Σ (|d| − |w|) ÷ Σ |w|, and the error of the mean of 1, 4 and 16
  stochastic draws, over all weights and over the unsaturated ones. The
  model is not run; the effect of a mode on logits is not measured.

## R7d results (from `results/r7-rounding.md`, trained weights)

- Toward zero shrinks the weights by 18.75% (MXFP4) and 18.39% (NVFP4) of
  their total magnitude, against 1.54% and 0.73% for nearest even and
  0.52% and 0.17% for stochastic. Its relative RMS error is 1.71× and
  2.17× nearest even's.
- One stochastic conversion has 1.38× (MXFP4) and 1.44× (NVFP4) nearest
  even's relative RMS error.
- The mean of 16 stochastic draws: over the unsaturated weights its error
  falls by 4.00×, as 1 ÷ sqrt(16) predicts for an unbiased rounding. Over
  all weights it falls by 2.87× for MXFP4 and 3.85× for NVFP4, because
  saturated weights are stored as 6 scales in every draw.
- Saturated weights: 39,004 (MXFP4) and 69,095 (NVFP4) of 1,998,848.
  NVFP4's count is higher but each is a small excess: its block scale is
  the block maximum ÷ 6 rounded to E4M3, and when that rounds down the
  block's largest element sits just above 6 scales.

## R7d checks

- `tests/micro_rounding.rs`: 4,312 toward-zero element quotients, 401
  MXFP4 blocks and 402 NVFP4 tensors, and 4,312 stochastic neighbour
  pairs with their exact probability (compared by cross-multiplication),
  against `scripts/gen_micro_round_vectors.py`. CI regenerates and
  compares the file.
- Frequency check: 8 quotients × 200,000 seeded draws each, every result
  one of the two neighbours and the share of "up" within five standard
  deviations of the exact probability.
- Nearest-even mode equals the original conversion and takes no draw;
  every mode keeps a value of the format; stochastic storage is
  reproducible from its seed.
- The recorded files against a fresh run, and the signs and ratios the
  report's sentences state.
- Planted bugs (`tests/micro_rounding_planted.rs`): toward zero that
  floors (caught by the element and block vectors); a fair coin instead of
  the remainder (caught by the frequency check).

## R7e decisions (made without approval)

- **D19 A second implementation, not a port of results.** The block
  explorer converts in the browser with its own exact BigInt rationals
  and exhaustive nearest-value search (`src/lib/microscaling/fp4.ts`). It
  is checked against the same independent Python vectors as the Rust code
  (`runtime/tests/vectors/micro.txt`, read from disk by the test, not
  bundled). Only round to nearest even is in the app.
- **D20 Input.** Typed decimals are parsed to binary64 and rounded to
  binary32, the formats' input; `-0`, `nan`, `inf` and `-inf` are
  accepted; a value beyond binary32's range becomes an infinity and so a
  NaN block. 1 to 32 values: one MXFP4 block, or an NVFP4 tensor of up to
  two blocks.
- **D21 A new hash.** The explorer is a lazily loaded entry at `#blocks`,
  linked from the landing page's Part 2 and the footer. The existing
  entries and hashes are unchanged.
- **D22 Precision workspace.** The R7c studies are two more entries of
  the existing model list (the default selection is unchanged); the R7b
  and R7d tables are a new section. Existing tests are unchanged.
- **D23 Display.** Values and errors are shown as the shortest decimal
  that identifies the binary64 number, with exact hexadecimal patterns
  beside them; the page says so. Error figures are binary64 estimates.

## R7e checks

- `src/tests/fp4.test.ts`: all 16 E2M1 and all 256 UE8M0 patterns, all
  887 MXFP4 blocks and all 677 NVFP4 tensors of the Python vectors (scale
  patterns, element patterns, decoded binary32 bits). The TypeScript
  model matched on its first run.
- `src/tests/BlockExplorer.test.tsx`: parsing, hand-derived analyses
  (ties to even, saturation, an outlier zeroing a block, per-block NVFP4
  scales, a NaN block), the interface (lazy hash entry, apply, invalid
  input keeps the previous result, one polite announcement, native
  selects, examples), an axe-core audit in jsdom, and the R7 tables in
  the precision workspace against values copied by hand from the
  Markdown reports. `src/tests/microscalingData.test.ts`: the three
  recorded files, and rejection of malformed data.
- `npm run check`: 573 tests (the 547 earlier ones unchanged) and the
  production build; `npm run check:release`.
- Headless Chromium (build 1259, production preview, 1280 and 390 px,
  light and dark, reduced motion): `#blocks` and `#precision` load with no
  console error and no page-level horizontal overflow; axe-core 4.14.0
  with every rule reports 0 violations on both. "Needs review" items:
  link-in-text-block, and color-contrast on phone-width scrolled tables
  and the existing loss chart's SVG text. I looked at the `#blocks`
  screenshots at both widths; they are not committed.
- Not verified: no screen reader or other assistive technology, no
  keyboard walkthrough in a real browser (the jsdom tests drive the
  native controls), no other browser engine, no touch device.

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
