# R8 progress: real checkpoints

Rules are unchanged: recorded results change only through
`cargo run --release -- experiment --out results`, earlier recorded files
stay byte-identical, every number in the docs comes from committed results
or is labeled as a local run, and every planted bug is caught by a named
check.

## Status

Done, on branch `runtime-r8-checkpoints`: the reader and writer
(`checkpoint/safetensors.rs`), a strict JSON parser
(`checkpoint/json_parse.rs`), statistics (`checkpoint/stats.rs`), the
report (`checkpoint/report.rs`), the `checkpoint` command, and the recorded
artifact `results/r8-checkpoint.*`.

## Source

The safetensors format description in the `huggingface/safetensors`
repository (README, "Format"): an 8-byte unsigned little-endian header
size, a JSON UTF-8 header starting with `{` that may be padded with
spaces, a 100 MB header limit, `dtype` / `shape` / `data_offsets` per
tensor with offsets relative to the byte buffer, a special
`__metadata__` string map, no duplicate keys, and a byte buffer that the
tensors index entirely, without holes or overlap.

## Decisions (made without approval)

- **D1 Strictness.** The reader enforces every rule above before reading
  a tensor, and also: every dtype is one of the thirteen it knows, sizes
  are computed with overflow checks, and offsets and dimensions must be
  JSON integers. A file that breaks a rule is rejected with a reason.
  This can reject a file that a more lenient reader accepts.
- **D2 Values are binary32.** F32 is read bit for bit (NaN payloads
  kept), BF16 as the top half of a binary32, F16 widened exactly, F64
  rounded once to nearest even. Integer and boolean tensors are listed
  and skipped.
- **D3 What is a matrix.** A floating-point tensor with two or more
  dimensions: the first indexes rows, the rest are flattened into
  columns. The reader knows no architecture, so it cannot tell which
  dimension a framework treats as the output; block layouts follow the
  stored order. One-dimensional tensors (biases, norm gains) are skipped.
- **D4 NVFP4 on odd widths.** When the column count is not a multiple of
  16, NVFP4's blocks run along the flattened tensor and straddle rows;
  the report marks those tensors.
- **D5 Statistics.** RMS, largest magnitude, the fourth-moment ratio
  n · Σ w⁴ ÷ (Σ w²)² (3 for a normal distribution), a histogram of
  floor(log2(|w| ÷ RMS)) from −12 to 4, and outlier channels: rows and
  columns whose largest magnitude exceeds 8 times the tensor's RMS. The
  threshold is a choice, stated in the report.
- **D6 Non-finite tensors.** Statistics over the finite values, no
  storage rows.
- **D7 The recorded artifact.** A checkpoint is never committed, so the
  recorded file analyzes the repository's trained copy-task model after
  writing it to the container in memory and parsing it back. A test
  checks that its pooled storage tallies equal R7b's bit for bit.
- **D8 Writer.** Binary32 only, header padded with spaces to a multiple
  of 8 bytes. It exists for the round trip and the recorded artifact.
- **D9 No dependencies.** The JSON parser is written here (RFC 8259,
  duplicate keys rejected, 64 levels of nesting).

## Checks

- `tests/checkpoint.rs` against `scripts/gen_safetensors_vectors.py`
  (Python `struct` and `json`, no shared code): 16 valid files with 42
  float tensors compared value by value as binary32 patterns (F32, F16,
  BF16 and F64; signed zeros, subnormals, extremes, infinities and NaNs;
  a header in a different order from the data; an unpadded header; an
  empty tensor; a scalar; escaped and non-ASCII metadata), 10 non-float
  tensors that must not be read, and 26 malformed files that must be
  rejected (truncated, oversized or non-JSON headers, duplicate names,
  unknown dtypes, sizes that do not match shapes, overflowing element
  counts, overlaps, gaps, unindexed bytes). CI regenerates and compares
  the file.
- Rejection messages name the cause; the writer round-trips bit for bit;
  statistics of a matrix worked out by hand; the exported model equals
  the trained weights bit for bit and its storage tallies equal R7b's;
  the recorded files against a fresh run.
- Planted bugs (`tests/checkpoint_planted.rs`): offsets taken from the
  start of the file; BF16 decoded as FP16. Both are caught by the Python
  files.
- Unit tests of the JSON parser: the grammar, and 18 texts JSON rejects.

## A correction after the first push

The first version of `gen_safetensors_vectors.py` drew values with
`random.gauss`, which goes through the platform's math library. CI's
Python therefore wrote different bytes from the committed fixture file and
the comparison step failed (the Rust tests passed). The generator now uses
sums of `random.random()` like the other vector scripts, and the fixtures
were regenerated; the counts above are the regenerated file's. The fix
commit was itself first pushed with the reader test's expected tensor
count still at the old value, because my check command did not stop on the
failing test; the next commit corrected the count.

## A local run on an open model (not committed, not checked by CI)

`HuggingFaceTB/SmolLM2-135M` (`model.safetensors`, Apache-2.0, 269,060,552
bytes, SHA-256
`80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`),
downloaded to a scratch directory on 2026-12-13 and read with
`fp-play-runtime checkpoint --file`. The file and the report were not
added to the repository. One run, about 40 seconds:

- 211 BF16 matrices (134,479,872 values) analyzed, 61 one-dimensional
  tensors skipped; no NaN or infinity; no tensor needed the straddling
  NVFP4 layout.
- Relative RMS error over all matrices: FP8 E4M3 0.02621, MXFP4 0.11861,
  NVFP4 0.09438. NVFP4 is below MXFP4 in all 211 matrices. MXFP4 clips
  1,139,638 values and stores 12,890,687 as zero.
- Tails: the median fourth-moment ratio is 4.12 and the largest 28.01
  (`model.layers.0.self_attn.o_proj.weight`); 170 of 211 matrices have at
  least one outlier column.

These are stored-weight errors of round-to-nearest conversion with no
calibration. The model was not run.

## What the two models show side by side

The repository's trained copy-task model
(`results/r8-checkpoint.md`) has nearly normal weights: every matrix has
a fourth-moment ratio between 2.87 and 3.06 and none has an outlier
channel. The open model above has heavy tails and outlier columns in most
matrices. Their pooled storage errors are nevertheless close (MXFP4
0.11340 against 0.11861, NVFP4 0.09535 against 0.09438). For R9 this
means the copy-task model alone cannot show what outlier-oriented methods
are for.

## Not verified

- No comparison against the reference `safetensors` library itself (it is
  not a dependency and was not installed); the Python files are written
  from the format description.
- Only one real checkpoint was read. Big-endian hosts are untested (the
  reader decodes little-endian explicitly, so it should not matter).
