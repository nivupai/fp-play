# R10 progress: attention at low precision

Rules are unchanged: recorded results change only through
`cargo run --release -- experiment --out results`, earlier recorded files
stay byte-identical, every number in the docs comes from committed
results, and every planted bug is caught by a named check.

## Status

Done, on branch `runtime-r10-attention`: `attn/kernel.rs`,
`attn/experiment.rs`, `attn/report.rs`,
`scripts/gen_attention_vectors.py`, `results/r10-attention.*`.

## Decisions (made without approval)

- **D1 What a kernel is.** One query head: `n` binary32 scores and `n`
  value vectors in, the softmax-weighted sum out. Every operation is
  rounded once to the accumulator format F (FP32 or BF16); scores are
  first rounded to F; the weighted sums are fused chains (exact product,
  one rounding per term), like the model's attention core.
- **D2 Two-pass.** m = max s; e_j = exp(s_j − m); Z = Σ e_j in order from
  +0; p_j = e_j ÷ Z; o = Σ p_j v_j.
- **D3 Online.** Keys in tiles of 16; a running maximum; when a tile
  raises it, Z and the partial sums Σ e_j v_j are multiplied by
  exp(m − m′); the probabilities are never formed; one division at the
  end. This is the structure of tiled attention kernels; no particular
  library's kernel is modeled.
- **D4 exp.** The crate's deterministic binary64 `exp`, rounded once to
  F, and 0 below −700. It is accurate to a few binary64 ulps, not
  correctly rounded, so a result within half a unit of a rounding
  boundary of F can differ from a correctly rounded `exp`.
- **D5 Division.** `a ÷ b` in binary64, rounded to F. Both operands have
  at most 24 significant bits, so the second rounding cannot change the
  result (53 ≥ 2 · 24 + 2).
- **D6 Reference.** The two-pass form in binary64, for the model on the
  unquantized keys and values. It is a measurement reference, not exact.
- **D7 KV-cache configurations.** FP32, BF16, FP8 E4M3, MXFP4 and NVFP4
  for keys and values together, and each 4-bit format for keys only and
  for values only. Storage is the model's own rule (`stored_kv`, the same
  code path as `PolicyModel`'s cache). Scores are the model's: a fused
  FP32 dot product of the query with each stored key, times
  1 ÷ sqrt(head dimension) in binary32.
- **D8 Taps.** The model's optional recorder also keeps each token's
  query, key and value before storage. It is off by default; earlier
  recorded results are byte-identical.
- **D9 Synthetic patterns.** Equal scores, bell-shaped scores, one key 8
  above the rest, and scores rising linearly from −16 to 0 (every tile
  raises the maximum), each with 64, 256, 1024 and 4096 keys.

## Results (from `results/r10-attention.md`)

Kernels on synthetic scores:

- FP32: the largest relative error over all sixteen inputs is 1.88e-6
  (two-pass) and 3.84e-6 (online). The online form's largest is on rising
  scores with 4096 keys, where it rescales 255 times.
- BF16 with equal scores: 6.17e-3 at 64 keys, 2.79e-2 at 256, 3.00 at
  1024 and 13.8 at 4096, in both forms. An 8-bit significand cannot count
  past 256, so 3840 of the 4096 additions to the denominator change
  nothing. With equal scores the online form never rescales and meets the
  same limit.
- BF16 on the other patterns: between 3.12e-3 and 0.98; it grows with the
  number of keys.

The trained model's attention (12,544 head evaluations, contexts up to 49):

| KV cache | fp32 two-pass | bf16 online | Top key changed |
| -------- | ------------- | ----------- | --------------- |
| fp32     | 4.54e-8       | 4.12e-3     | 0               |
| bf16     | 5.40e-3       | 6.50e-3     | 6               |
| fp8-e4m3 | 4.80e-2       | 4.82e-2     | 95              |
| nvfp4    | 1.82e-1       | 1.82e-1     | 362             |
| mxfp4    | 3.10e-1       | 3.10e-1     | 770             |

- With these short contexts the kernel's form and accumulator matter
  little next to the cache's storage format: for a 4-bit cache all four
  kernels agree to three digits.
- The keys carry most of the 4-bit error: MXFP4 keys with exact values
  give 2.91e-1, exact keys with MXFP4 values 1.14e-1 (NVFP4: 1.57e-1 and
  9.45e-2). Quantized keys change which key scores highest in 770
  (MXFP4) and 362 (NVFP4) of 12,544 evaluations; quantized values cannot.
- This matches R7c, where the KV cache was the trained model's most
  sensitive single site for MXFP4.

## A correction made before the first commit

The first version of the report generated the sentence that, with equal
scores in BF16, the online form "keeps more of the answer" than the
two-pass form. The run showed the same error for both (13.8 at 4096
keys). The sentence was an expectation written before the measurement;
it was replaced by one that states the two measured numbers and the
measured count of absorbed additions.

## Checks

- `tests/attention.rs` against `scripts/gen_attention_vectors.py`: 140
  two-pass and 166 online runs in FP32 and BF16, in exact `Fraction`
  arithmetic with an explicit rounding after every operation (random
  scores at three spreads, rising scores, 200 to 520 equal scores, one
  key far above the rest, scores more than 700 apart, a single key,
  zeros of both signs; tiles of 1 to 16). The Rust kernels matched all
  306 on their first run. The reference shares one thing with the crate:
  `exp` is the operation-for-operation Python mirror already used for the
  decoder vectors, because the crate's `exp` is not correctly rounded.
  CI regenerates and compares the file.
- FP32 kernels within 1e-5 of the binary64 reference; one key returns its
  value exactly; the online form rescales only when the maximum grows; a
  BF16 denominator absorbs exactly n − 256 of n equal terms.
- `stored_kv` is the identity at FP32, changes the values at the other
  levels, and recording changes no logit.
- The recorded files against a fresh run, and the properties the
  generated sentences state.
- Planted bugs (`tests/attention_planted.rs`): an online rescale that
  skips the weighted sums; a two-pass denominator summed in FP32 whatever
  the format. Both are caught by the Python reference.

## Not verified, and boundaries

- No comparison with any real attention kernel, and no hardware.
- The model's contexts are at most 49 keys; long contexts appear only in
  the synthetic part.
- One tile size (16). The effect of a 4-bit cache on logits is R7c's
  result, not repeated here.
