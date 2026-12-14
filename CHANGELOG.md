# Changelog

## Unreleased — brutalist redesign of the web explorer

- Restyled every page: near-black on off-white (pure black and white in the dark theme), one accent reserved for state, hard rules instead of cards, no rounded corners, shadows, transitions or decorative gradients, oversized uppercase grotesk headings, monospace for every number, boxed bit cells that invert instantly, and a CSS-generated archive index on every top-level entry. System fonts only.
- The three bit fields are distinguished by rules and labels instead of hue. No feature, hash or control changed; all 577 tests pass unedited. Rules, before and after screenshots and verification are in `docs/REDESIGN.md`.

## Unreleased — runtime R12: an MXFP4 block dot-product unit in RTL

- New `rtl/mxfp4/`: a combinational SystemVerilog unit computing the exact dot product of two blocks of 32 FP4 elements and one update of a 48-bit fixed-point accumulator, verified in Verilator against 20,997 vectors from the runtime's bit-exact reference (`runtime/src/precision/micro_hw.rs`), with a mutation check of five broken copies.
- New record `rtl/vectors/mxfp4-analysis.json`: Nangate45 mapping and ideal-interconnect timing with the same pinned tools, settings and constraints as the FP16 units, whose numbers and artifact are unchanged. Cell area is not chip area or power; the delay is not a clock period.

## Unreleased — runtime R11: from stored bits to tokens per second

- New `runtime/src/throughput/`: stored bits of BF16, FP8 E4M3, MXFP4 and NVFP4 for the 8B-class serving model, R2's step-time model with those bits (equal to R2's own at BF16), R5's roofline bound per format, and a speculative-decoding simulation (acceptance rate against speedup). Speculative decoding is not integrated into R2's scheduler.
- New recorded artifact `runtime/results/r11-throughput.{json,md}`. Checked against Python bit counts, step times and the closed-form expected tokens per round (`runtime/scripts/gen_throughput_vectors.py`); two planted bugs are caught. Earlier recorded results are unchanged.

## Unreleased — runtime R10: attention at low precision

- New `runtime/src/attn/`: one attention head's softmax-weighted sum in FP32 or BF16, in the two-pass form and the online (tiled, rescaling) form, checked against 306 runs of an exact Python `Fraction` reference (`runtime/scripts/gen_attention_vectors.py`); two planted bugs are caught.
- New recorded artifact `runtime/results/r10-attention.{json,md}`: both forms on synthetic score patterns up to 4096 keys, and the trained model's attention with the KV cache stored in FP32, BF16, FP8 E4M3, MXFP4 and NVFP4. Earlier recorded results are unchanged.

## Unreleased — runtime R9: quantization methods

- New `runtime/src/quant/`: round to nearest, scale migration (SmoothQuant-style), per-channel scale search (AWQ-style), second-order error compensation (GPTQ-style) and a Hadamard rotation for MXFP4 and NVFP4, each as an effective matrix, with binary64 linear algebra that is identical on every platform.
- New recorded artifact `runtime/results/r9-quantization.{json,md}`: held-out output error per matrix and end-to-end logit drift on the trained model and on a function-identical variant with constructed outlier channels. Checked against exact-rational error-compensation cases, exact Hadamard transforms and migration scales from `runtime/scripts/gen_quant_vectors.py`; two planted bugs are caught. Earlier recorded results are unchanged.

## Unreleased — runtime R8: real checkpoints

- New `runtime/src/checkpoint/`: a dependency-free `.safetensors` reader with the format's validation rules, a strict JSON parser, a binary32 writer, and per-tensor statistics (tails, magnitude histogram, outlier channels) with R7b's storage study. New command `fp-play-runtime checkpoint --file PATH`; the checkpoint and its report stay local.
- Checked against 16 valid and 26 malformed files written independently in Python (`runtime/scripts/gen_safetensors_vectors.py`, compared in CI); two planted reader bugs are caught. New recorded artifact `runtime/results/r8-checkpoint.{json,md}` analyzes the repository's own trained model through the container. Earlier recorded results are unchanged.

## Unreleased — runtime R7: 4-bit block-scaled formats (MXFP4, NVFP4)

- New `runtime/src/precision/micro.rs`: FP4 E2M1, the UE8M0 scale, MXFP4 (OCP MX v1.1, blocks of 32 with a power-of-two scale) and NVFP4 (blocks of 16 with an FP8 E4M3 scale and a binary32 tensor scale); exact-quotient conversion with one round-to-nearest-even per stored quantity.
- Exhaustive checks over all 16 and all 256 patterns and every midpoint; independent Python `Fraction` vectors for whole blocks and tensors (`runtime/scripts/gen_micro_vectors.py`, compared in CI). Three planted bugs, each caught.
- New recorded artifact `runtime/results/r7-microscaling.{json,md}`: the error of every weight matrix (random and trained) stored in FP8 E4M3, MXFP4 and NVFP4, and how far one outlier reaches inside a block. Earlier recorded results are unchanged.
- `runtime/PLAN.md` lists the proposed inference milestones R8–R12.
- R7c: `mxfp4` and `nvfp4` are precision levels for every site (`runtime/src/precision/micro_levels.rs`): exact block-pair dot products with one rounding per accumulator update, checked against 610 independent Python `Fraction` vectors, with two planted bugs caught. New recorded artifact `runtime/results/r7-levels.{json,md}` reruns R4's logit-drift study on both models.
- R7d: round toward zero and seeded stochastic rounding for the FP4 element conversion (`Rounding` in `runtime/src/precision/micro.rs`), checked against independent Python vectors and a frequency test, with two planted bugs caught. New recorded artifact `runtime/results/r7-rounding.{json,md}` measures each mode's bias on every weight matrix.
- R7e: a `#blocks` workspace in the app converts up to 32 typed values to MXFP4 or NVFP4 with an exact BigInt model (`src/lib/microscaling/`, checked against the runtime's Python vectors) and shows the scale, every pattern and the effect of one outlier. The `#precision` workspace lists the recorded R7 level, storage and rounding results.

## Unreleased — cleanup

- CI: the slow trained-model stale tests moved to `.github/workflows/runtime-trained.yml` (path-filtered, and on demand); the normal runtime job is back to a 15-minute limit and still checks the weights' SHA-256.
- Accessibility: the landing cards' and Bit Explorer buttons' accessible names now contain their visible text (`label-content-name-mismatch`); no visual change; the axe audit reports 0 violations on the landing page.
- `docs/RUNTIME_CASE_STUDY.md`: R4 as worst (random weights) and best (trained model) cases, and an updated R5.

## Unreleased — runtime R6 completion: workspaces, landing refresh, accessibility

- New lazy workspaces `#serving` (R2 scenarios), `#decode` (R3 divergence, margins and batch invariance, random against trained weights), `#precision` (R4 levels including FP8/INT8, the one-site table, the training run) and `#dataflow` (R5 cycle breakdown and ops), each reading committed JSON from `runtime/results/` with an exact table after every chart.
- Landing refresh: FP Play's two parts on the first screen, with Part 2 linking to the five runtime workspaces; the four original entries and the visual identity are unchanged.
- Accessibility: `axe-core` (dev dependency) audit in the tests and in headless Chromium, a scripted keyboard-only walkthrough, and 20 screenshots (desktop and phone, light and dark) in `docs/images/verification/`; results in `docs/RELEASE_VERIFICATION.md`. No assistive technology was used.

## Unreleased — runtime R4 completion: reruns on the trained model

- New recorded artifacts `runtime/results/r3-trained.{json,md}` (R3's divergence grid, top-2 margins and batch-invariance matrix on the trained model beside R3's random-weight model, same copy prompts) and `runtime/results/r4-trained.{json,md}` (R4's precision study at every level including FP8 and INT8, both models). Stale-checked against the committed weights.
- The precision and decode experiments accept given weights and prompts; their defaults and recorded artifacts are unchanged.

## Unreleased — runtime R4 completion: FP8 and INT8 levels

- New `runtime/src/precision/narrow.rs`: FP8 E4M3 and E5M2 (OCP) and symmetric INT8 with one binary32 scale per weight row, activation vector and KV slice; exact-quotient quantization with one round-to-nearest-even and saturation. New levels `fp8-e4m3`, `fp8-e5m2` and `int8` for every site, including the KV cache.
- Exhaustive checks over all 256 patterns and every midpoint; independent Python `Fraction` vectors (`runtime/scripts/gen_narrow_vectors.py`, compared in CI). Two planted bugs, each caught. `results/r4-precision.*` is unchanged.

## Unreleased — runtime R4 completion: a trained model

- New `runtime/src/train/`: the R3 decoder's architecture trained deterministically in binary32 on a synthetic copy task, with a hand-written backward pass (checked against central finite differences in binary64 for every parameter of a small model) and Adam. The training forward pass is checked against the R4 all-FP32 inference model.
- New recorded artifact `runtime/results/r4-training.{json,md}` (loss curve, held-out accuracy) and the weights `runtime/results/r4-trained-weights.bin`, SHA-256 pinned in the source; the stale test retrains and compares every byte, and CI checks the hash with Python's `hashlib`.
- Two planted bugs, each caught by a different check. `runtime/src/sha256.rs` (dependency-free SHA-256, FIPS 180-2 examples).

## Unreleased — runtime milestone R6

- New `#collectives` workspace in the FP Play app (lazy, native hash link, footer entry): a rank × round schedule table stepped or played on request, element associations as text and trees, the fixed shard tree, and error against the exact sum versus P with an exact data table. Presentation in `src/lib/collectives/`, components in `src/components/collectives/`.
- `collectives::trace_association` traces transfer ranges and element associations beside the executed R1 simulator; `runtime/results/r6-collectives.json` is written by the documented experiment command, stale-checked, and imported by the app directly.
- One planted bug (swapped operands in the trace), caught. Checked with jsdom tests and in headless Chromium; no assistive-technology check.

## Unreleased — runtime milestone R5

- New `runtime/src/dataflow/`: a static graph of one 8B-class transformer layer (prefill and decode) mapped onto an illustrative accelerator (MAC array, vector unit, SRAM, HBM, one DMA engine, double buffering), timed in cycles with stall reasons and a roofline.
- The timing recurrence is checked against an independent cycle-by-cycle simulation; mapped work and HBM traffic are checked against analytic counts; two planted bugs, each caught.
- New recorded artifact `runtime/results/r5-dataflow.{json,md}`. One machine variant takes FP Play's recorded FP16 FMA path delay as an assumed cycle time, labeled as an assumption.

## Unreleased — runtime milestone R4

- New `runtime/src/precision/`: per-site precision policies (storage and accumulator format for each layer's attention and MLP, the KV cache and the embedding/head) for the R3 decoder with FP32 master weights.
- A fast fused multiply–accumulate in FP32, BF16 or FP16, tested bit-identical to `ops::fused_chain_dot` and to 3,600 independent Python `Fraction` chain vectors (`runtime/scripts/gen_chain_vectors.py`, compared in CI).
- New recorded artifact `runtime/results/r4-precision.{json,md}`: logit drift, KL, top-1 agreement and perplexity against FP32 for uniform, one-site-at-a-time and mixed policies.
- Two planted bugs, each caught (listed in `runtime/ROADMAP_PROGRESS.md`).

## Unreleased — runtime milestone R3

- New `runtime/src/decoder/`: a tiny Llama-style decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings; deterministic random BF16 weights) with native binary32 local kernels in a written order and `exp`/`sin`/`cos` from binary64 basic operations.
- Tensor parallelism: the row-parallel projections' per-rank or per-shard partials run through the executed R1 collectives or the shard tree under each wire policy.
- The R2 engine drives the model (`engine::run_model`, a `StepExecutor`); a paged K/V tensor store replays copy-on-write and swap block copies and is checked after every step.
- `ops::add` and `ops::convert` use a native binary32/BF16 fast path, checked against the exact superaccumulator; every earlier recorded artifact is byte-identical.
- New recorded artifact `runtime/results/r3-decode.{json,md}`: divergence from P = 1 across P, schedule and policy at two logit scales; divergence against the top-2 margin; a batch-invariance matrix over seven batch compositions. The prediction that only the ring depends on batch composition held exactly.
- Verification: a stdlib-only Python reference (`runtime/scripts/gen_decoder_vectors.py`) matched bit for bit and compared in CI; three planted bugs, each caught (listed in `runtime/R3_PROGRESS.md`).
- `r2-serving` adds the swap-mechanism check: shared blocks copied by swap at 1 and 4 samples.

## Unreleased — runtime milestone R2

- New `runtime/src/serving/`: a deterministic discrete-event serving simulator for one tensor-parallel group. It models an 8B-class model (not a specific released model) on an illustrative device.
  - A paged KV cache: LIFO free list, refcounts, block tables, a prefix cache with LRU retention, fork with copy-on-write, and a host swap pool.
  - Continuous batching with chunked prefill and n ∈ {1, 2, 4} samples, plus recompute or swap preemption.
  - Fail-stop rank failures handled by abort, retry or drain.
  - Step times combine a roofline compute model with the AllReduce schedules, recorded by a new dry-run mode for the collectives and the shard tree.
- Verification:
  - A slow reference scheduler whose trace must equal the engine's on 600 random workloads (300 with failures).
  - Hand-derived traces and golden JSON-lines traces (`runtime/tests/traces/`, regenerated by `cargo run --release -- traces`).
  - Per-step invariant checks and model-based KV-cache property tests.
  - Eight planted bugs (plus one manual mutation), each caught by a named check. They are listed in `runtime/R2_PROGRESS.md`.
- New recorded artifact `runtime/results/r2-serving.{json,md}`, written by the documented `experiment` command and stale-checked. It covers a load sweep, preemption under memory pressure, prefix sharing, collective choice and failures. Every earlier recorded JSON file is byte-identical.
- A named company in the R1 disclaimers is replaced with generic wording. The only text change is in `tp-allreduce.md`.
- Planted bugs are compile-time only: they exist only with the non-default `planted-bugs` Cargo feature, and such a build refuses to write results or traces. CI runs the planted-bug tests in a separate `--features planted-bugs` step.
- `r2-serving` adds swap sensitivity rows (host link 25–1600 GB/s, and one sample per request) and a table of the deterministic pairing (shard tree + `fp32-rs/bf16-ag`) against ring under both wire policies. The runtime README states the KV-check interval of each scenario, and the runtime case study gains an R2 section.

## Unreleased — runtime milestone R1.1

- The Rust toolchain is pinned in `runtime/rust-toolchain.toml` (1.97.0, clippy, rustfmt). CI installs from that file and checks the active version, so local and CI runs cannot drift apart.
- Shard tree: a deterministic AllReduce over a fixed binary tree of S logical shards (default 64, `--shards`), for any P ≤ S with contiguous ownership. Every node uses the same formats whether its children are on one rank or two, and policies with a lossy reduce wire are rejected. Messages are packed into single-port rounds, and the scheduled count is reported.
- Independent shard-tree vectors: `runtime/scripts/gen_tree_vectors.py` (6,000 `Fraction` cases) and `runtime/tests/vectors/tree-sums.txt`, with their own CI `cmp` step.
- New recorded artifacts, each stale-checked by a normal test:
  - `runtime/results/r1.1-shard-tree.{json,md}`: identical bits for every P from 1 to 64, compared with ring and exact-gather;
  - `runtime/results/r1.1-sweep.{json,md}`: min / median / max over 8 seeds × 3 hidden sizes × 7 world sizes × 4 policies × every schedule, at 1,024 elements per run, with every run that changed a top-1 output listed by seed, hidden size, P, policy and schedule. It also records each token's top-1 lead over its runner-up, in ulps of the output format, for every token and for each changed token: the 6 tokens that changed led by 1–4 BF16 ulps, against a median of 16 over all 96 tokens.
- The shard-tree page and README say plainly that the tree buys determinism, not accuracy. Under `bf16` it is the least accurate option up to P = 8, so it is meant to be paired with `fp32-rs/bf16-ag`. P-invariance holds by construction, and the tests check the distributed implementation. The output equals a single-device shard-tree kernel, not the plain single-device kernel.
- Wire policies: a policy names the accumulator, reduce-wire, gather-wire and output formats. Two mixed BF16-output policies are modeled, `fp32-rs/bf16-ag` and `bf16-wire/fp32-add`, and neither is attributed to any library. The uniform policy reproduces R1 bit for bit against a frozen copy of the R1 simulator.
- Reduce-scatter and all-gather are available as separate collectives (ring and halving-doubling). Per-element rounding counts are now measured from the schedule.
- New recorded artifact `runtime/results/r1.1-policies.{json,md}`, which is stale-checked like R1's. It leads with absolute error and bytes, and gives the share of the gap from `bf16` to the ideal for these partials (their exact sum rounded once) that each mixed policy closes. The ratio against BF16 exact-gather is in the JSON only. Every policy applies to all five schedules through their reduce and gather phases; the reduce-scatter-only comparison covers ring and halving-doubling.
- `runtime/results/tp-allreduce.md` regenerated with corrected **text only**: it now defines the roundings/elem column, says the pairwise list covers the four reduction schedules (pairs with exact-gather are in the JSON), and states that the BF16 wire rounds each FP32 partial before the collective. No number changed; `tp-allreduce.json` is byte-identical to R1 and a test pins it.

## Unreleased — runtime milestone R1

- New `runtime/` Rust crate (no dependencies): exact FP16/BF16/FP32 superaccumulator numerics, five message-level AllReduce schedules with a single-port round model and α–β cost estimate, and a row-parallel linear-layer experiment with a recorded, stale-checked artifact.
- Independent checks: Python `Fraction` sum vectors, host IEEE FP32 add/convert differentials, BF16 bit-rounding oracle, exhaustive FP16/BF16 round trips. New `runtime.yml` CI workflow.
- Frontend, numerical APIs, RTL and historical records are unchanged.

## 0.2.0-rc.1 — research showcase candidate (local preparation)

- Compact landing evidence, exact FP16/FMA examples and architecture overview, with entry points to all existing workspaces.
- Dedicated interactive hardware showcase: seven source-hashed measurements, baseline/tree area-delay comparison, selected critical endpoints, conditions and observation-versus-hypothesis explanations.
- Technical case study, fast/advanced reproduction guide, documentation index, contributor workflows, issue/PR templates and explicit third-party attribution.
- Candidate version synchronized across package/lockfile/UI; manual-only Pages behavior preserved. No new tag, GitHub release or deployment is created by this preparation.
- Preserves the 502 Milestone 13 tests, numerical APIs, RTL and historical records. New presentation checks and actual browser evidence are recorded in `docs/RELEASE_VERIFICATION.md`.

## Milestone 13 — Hardware Datapath Explorer

- Added logical FP16 add/sub, multiply, true FMA and two-round nonfused diagrams with accessible stage navigation.
- Connected 97 recorded operation/examples to exact numerical traces, result/flag/internal-signal agreement and simulator/source provenance; unavailable wires and special bypasses stay explicit.
- Added stepwise GRS/parity/increment/carry explanations and source-linked baseline/tree whole-unit synthesis metrics with exact library/tool/constraint metadata.
- Added a bounded offline VCD exporter, 51 correlated directed waveform examples, native signal/zoom/pan controls and genuine raw downloads.
- Preserved historical tests, numerical engines, RTL and synthesis records; documented evidence layers, regeneration and outstanding manual browser checks. Actual headless Chrome desktop/mobile/theme/keyboard/emulated-touch checks and screenshots caught and resolved mobile grid overflow.

## Milestone 12 — RTL synthesis and design-space analysis

- Reproducible functional-only Yosys/ABC mapping with pinned public Nangate45, constrained OpenSTA timing, graph depth, raw netlists/reports, per-run manifests, and a read-only Hardware Analysis view.
- Seven measured baseline/normalization-variant configurations; all result/flag/signal comparisons pass. The changed rounder additionally passes two-state combinational formal equivalence.
- Preserves 457 historical tests, numerical APIs, and original RTL. Cell area/timing are synthesis estimates, not physical implementation, power, or post-layout claims. See [the methodology and actual results](docs/HARDWARE_SYNTHESIS.md).

## Milestone 11 — FP16 multiplier and true FMA RTL (local preparation)

- Exact 11×11 multiplication, 81-bit exact fused accumulation, shared nearest-even rounder, and nonfused comparison through the unchanged adder.
- 301,544 triples per path, independent lattice checks, 904,632 direct SoftFloat outputs, and all supported flags validated.
- Genuine source-hashed hardware inspection, bounded VCD replay, read-only RTL CI, and generic Yosys synthesis sanity checks.
- Preserves all 430 previous tests and numerical APIs. No physical implementation, new formats, HLS, publication, or deployment. See [the contract](rtl/MULTIPLY_FMA.md).

## Milestone 10 — FP16 RTL arithmetic (local preparation)

- Original combinational SystemVerilog FP16 add/subtract, lossless fixed-width alignment, explicit GRS/nearest-even rounding, NaN/signed-zero policies, and all four indicators.
- Separate Verilator lint/build/differential workflow, VCD output, strict flags/payloads, reproducible failure records, and read-only RTL CI.
- 462,172 RTL transactions pass against TypeScript and directly against SoftFloat under the stated metadata policy; source-hashed recorded signals power optional browser inspection.
- All 424 earlier tests remain unchanged; 430 tests now pass. No multiplication/FMA RTL, HLS, transformer hardware, area/power optimization, actual synthesis/device/timing claims, publication, or deployment. See [the RTL contract](rtl/README.md).

## Milestone 9 — attention precision (local preparation)

- Bounded Q/K/V attention with five named precision policies, exact modeled arithmetic/normalization, stable and deliberately unstable naive softmax, and explicitly labeled binary64 exp/scaling approximations.
- Accessible matrix editing, dual-configuration/shared-scale heatmaps, raw encodings, probability rows, reference/error views, complete boundary inspection, and twelve verified experiments.
- Preserve all 390 earlier tests; 424 now pass. Independent verification covers 240 pipelines, 12,916 stage results/flags, aligned NumPy FP32, and Decimal(100) references. Full deterministic JSON export is development-only.
- No training, backpropagation, GPU kernels, benchmarking, RTL, publication, or deployment. Real-browser review remains unperformed. See [the attention contract](docs/ATTENTION_PRECISION.md).

## Milestone 8 — multi-precision lab (local preparation)

- Typed FP16/BF16/FP32 conversion, raw decoding, exact dyadics, adjacency, and ULP; BF16 rounds directly from binary64.
- Exact BigInt multi-format add/multiply/FMA, destination rounding, and documented NaN/tininess/exception semantics.
- Format Comparison plus a bounded five-mode Dot Product Precision Lab with sequential/pairwise graphs, exact original/quantized references, computation steps, error chart, and twelve verified presets.
- Preserve all 344 historical tests; add exhaustive BF16, native FP32, independent arithmetic/reduction, and actual-engine UI checks. Optional SoftFloat FP32 verification compares 169,011 operations with zero result/flag mismatches under the stated NaN policy.
- No browser automation, publication, push, merge, deployment, attention, arbitrary formats, or RTL in this milestone. See [the model contract](docs/MIXED_PRECISION.md).

## 0.1.0 — existing foundation tag

The repository contains `v0.1.0` at `977ccc8` (Milestone 7). The following notes describe that foundation release preparation; they do not assert GitHub release or deployment status. Milestone 14 prepares a separate subsequent candidate.

- Interactive IEEE 754 binary16 Bit Explorer, decimal quantization, exact decoding, signed zeros, subnormals, infinities, NaNs, and neighbors.
- Precision Microscope with viewport-generated FP16 points, zoom/pan, rounding cells, quantization error, and ULP/binade exploration.
- Exact BigInt addition, subtraction, multiplication, single-rounding FMA, nonfused comparison, typed computation traces, and per-operation indicators.
- Ten multiplication/FMA presets, deterministic counterexamples, exhaustive numerical checks, and independent lattice/SoftFloat validation.
- Four-experience landing page, direct FMA hash entry, responsive typography, larger controls, stronger borders, visible stages, keyboard-scrollable data, metadata/favicon, and a no-JavaScript explanation.
- Manual-only, main-only GitHub Pages workflow, `/fp-play/` assets, immutable action pins, complete validation before deployment, and narrowly scoped permissions.
- Contributor, usage, deployment, and verification guides. Numerical coverage is preserved; the suite contains 344 tests.

Historical Milestone 7 limits: binary16 nearest-even only; no full IEEE conformance claim, other formats, division, FP32 accumulation simulator, transformer attention, or RTL. Real-browser, mobile/touch, and screen-reader review remain unperformed because no browser was connected. See [the verification record](docs/RELEASE_VERIFICATION.md) and [model contracts](src/lib/arithmetic/MULTIPLY_FMA.md).
