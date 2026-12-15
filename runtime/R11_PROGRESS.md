# R11 progress: from stored bits to tokens per second

Rules are unchanged: recorded results change only through
`cargo run --release -- experiment --out results`, earlier recorded files
stay byte-identical, every number in the docs comes from committed
results, and every planted bug is caught by a named check.

## Status

Done, on branch `runtime-r11-throughput`, with one part of the proposal
not done (see "Not done"): `throughput/mod.rs`,
`throughput/speculative.rs`, `throughput/report.rs`,
`scripts/gen_throughput_vectors.py`, `results/r11-throughput.*`.

## Decisions (made without approval)

- **D1 Bits are counted, not assumed.** Stored bits come from the
  layouts already defined: BF16 16 per element; FP8 E4M3 8 plus a
  binary32 scale per row (R4); MXFP4 4 plus 8 per block of 32 along each
  row; NVFP4 4 plus 8 per block of 16 along each row plus 32 per matrix
  (R7b). They are summed over the seven matrices of each layer and the
  head of R2's 8B-class model. Norm gains stay BF16.
- **D2 KV cache.** One token's K (or V) per layer: BF16; FP8 with a scale
  per head (R4); MXFP4 blocks of 32 or one NVFP4 tensor over the token's
  values (R7c). With tensor parallelism each device holds its share of
  the heads.
- **D3 Step time.** R2's formula, operation for operation, with bytes
  from stored bits. A test checks it equals `StepModel::time` at BF16 for
  random work at P = 1, 2 and 4. `ModelConfig` and R2's code are
  unchanged, so `r2-serving` is byte-identical.
- **D4 Only memory changes.** The peak FLOP rate is R2's BF16 constant
  and is not scaled by format. A compute-bound step is therefore as slow
  at 4 bits as at 16. Whether narrow arithmetic is faster on a real
  device is outside the model, and the report says so in its setup.
- **D5 R5's roofline.** The bound max(useful MACs ÷ array, HBM bytes ÷
  bytes per cycle) with R5's simulated BF16 traffic and the weight and KV
  bytes replaced per format; activations that do not fit in SRAM stay
  BF16. A test checks the BF16 bound equals R5's own for the shapes R5
  records. R5's cycle-level simulation (its tiling) was not rerun per
  format; its BF16 cycle count is printed beside the bounds.
- **D6 Speculative decoding.** A draft model with a quarter of the width
  and a quarter of the depth (4.8% of the parameters) proposes k tokens,
  one decode step each; the target verifies in one step of k + 1 tokens
  per sequence with logits at every one; proposals are accepted in order
  with independent probability α from a seeded SplitMix64; a round emits
  the accepted proposals plus one token of the target's. k = 0 is
  ordinary decoding. Finished sequences leave the batch.
- **D7 Acceptance is an input.** α is not measured from any pair of
  models. The draft is a size, not a trained model.

## Not done

- **Speculative decoding inside R2's scheduler.** The proposal said "in
  the R2 scheduler". What exists is a separate decode loop that uses
  R2's step-time model. Integrating it into the engine would touch
  admission, preemption, the KV cache (allocating and freeing blocks for
  rejected tokens), the independent reference scheduler and the golden
  traces, and would have to keep `r2-serving` byte-identical. That was
  not attempted in this run.

## Results (from `results/r11-throughput.md`)

- Stored weights: 16.056 GB in BF16, 8.035 in FP8 E4M3, 4.516 in NVFP4,
  4.265 in MXFP4 (4.5005 and 4.2505 bits per weight). KV cache per token:
  131,072, 67,584, 37,120 and 34,816 bytes.
- Decode ceiling, P = 1, context 1024, batch 1: 197 tokens/s in BF16, 695
  in NVFP4 (3.52×), 735 in MXFP4 (3.72×). The step is memory-bound and
  nearly all its traffic is weights.
- At batch 256 the same model is compute-bound in FP8 and both 4-bit
  formats, all at 25,680 tokens/s against BF16's 15,517 (1.65×): fewer
  bits stop helping once the FLOP roof is reached.
- At context 8192 the KV cache dominates: NVFP4 weights with a BF16 KV
  cache give 2,750 tokens/s at batch 256, against 9,349 with both in
  NVFP4.
- Capacity, 8192-token sequences on one 80 GB device: 55 in BF16, 122 in
  FP8, 235 in NVFP4, 251 in MXFP4.
- R5's roofline: 4 of 6 decode shapes are memory-bound in BF16, 2 in
  either 4-bit format; the batch-1 bound falls from 293,607 cycles to
  82,583 (NVFP4).
- Speculative decoding, BF16, batch 1 (memory-bound; a draft step costs
  0.039 of a target step): up to 5.34× at α = 0.95 with k = 8, and above
  1× everywhere in the grid. At batch 64 the best is 2.34× (k = 4) and
  k = 8 loses below α = 0.8.
- In NVFP4 at batch 64 ordinary decoding is already compute-bound and no
  cell of the grid is faster than it (best 0.96×): verification's extra
  tokens cost FLOPs there, which fewer bits do not buy back.

## Checks

- `tests/throughput.rs` against `scripts/gen_throughput_vectors.py`
  (Python integers and `Fraction`, written from the rules above): bit
  counts of four models (R2's, the draft, the copy-task model, and one
  with widths that are not multiples of 16 or 32) in four formats; 42
  step times of the 8B-class model to a relative 1e-12; 48 values of the
  closed-form expected tokens per round. CI regenerates and compares.
- Against the crate's own earlier code: the BF16 step time equals R2's
  `StepModel::time` on 120 random steps; the BF16 roofline bound equals
  R5's for R5's decode shapes.
- Bit counts of matrices small enough to count by hand; fewer bits never
  slow a step and never change its FLOPs.
- Speculative decoding with a per-token timer worked out by hand
  (ordinary decoding, always accepted, always rejected); simulated tokens
  per round within five standard errors of the closed form over 320,000
  tokens; a seed fixes the run; finished sequences leave the batch.
- The recorded files against a fresh run, and the properties the
  generated sentences state.
- Planted bugs (`tests/throughput_planted.rs`): NVFP4 counted without its
  block scales (caught by the Python bit counts); a verification step
  charged for k tokens instead of k + 1 (caught by the hand-timed cases).

## Not verified, and boundaries

- Every device constant is R2's illustrative one. Nothing is measured on
  hardware and no throughput of any real system is claimed.
- No accuracy enters: the cost of the formats in logits is R7c, R9 and
  R10.
- The speculative table's cells are single seeded runs of 1,024 tokens
  per sequence; at batch 1 a cell has as few as 145 rounds, so its tokens
  per round can differ from the closed form (7.06 against 7.40 in the
  best cell).
