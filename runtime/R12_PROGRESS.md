# R12 progress: an MXFP4 block dot-product unit

Rules: the RTL conventions of `rtl/README.md` (combinational, complete
defaults, bounded loops, strict lint, expected values only from the
software reference, no claim of area, power, timing or latency beyond what
is measured and labeled), and the runtime's rules for recorded results.

## Status

Done, on branch `runtime-r12-hardware`: `rtl/mxfp4/src/*.sv`,
`rtl/mxfp4/sim/main.cpp`, `rtl/mxfp4.mk`, `rtl/mxfp4/mutants.mjs`,
`rtl/mxfp4/analyze.mjs`, `rtl/mxfp4/vectors/mxfp4-dot.txt`,
`rtl/vectors/mxfp4-analysis.json`, and the reference
`runtime/src/precision/micro_hw.rs`.

## Decisions (made without approval)

- **D1 What the unit is.** Two combinational modules and a top.
  `mxfp4_block_dot`: 32 pairs of FP4 E2M1 patterns and two UE8M0 scales
  in; `D₄ = 4 · Σ w_i · x_i` as a 14-bit two's complement integer
  (|D₄| ≤ 4608), the exponent `e = (scale_w − 127) + (scale_x − 127)` and
  a NaN flag out. Nothing is rounded. `mxfp4_accumulate`: one update
  `acc + D₄ · 2^(e − 2)` of a fixed-point accumulator.
- **D2 The accumulator is fixed point, not binary32.** 48 bits, two's
  complement, least significant bit 2⁻²⁴. A term below the grid is
  truncated toward zero and reported as inexact; a term or sum that does
  not fit is reported as overflow (the output holds the low bits). R7c's
  software definition rounds every update to binary32 instead. The two
  agree wherever neither rounds (a test checks this); elsewhere they are
  different arithmetic, and the unit is not a hardware implementation of
  R7c's level.
- **D3 MXFP4 only.** The power-of-two scale makes the shared-scale add an
  integer adder tree and the scaling a shift. NVFP4's FP8 block scales
  and binary32 tensor scale would need multipliers; not built.
- **D4 NaN.** If either scale is 0xff the accumulator passes through
  unchanged and only the NaN flag is meaningful.
- **D5 Separate from the FP16 units.** Everything is under `rtl/mxfp4/`
  with its own makefile. `rtl/src/`, the FP16 corpora and
  `rtl/vectors/hardware-analysis.json` are untouched; the new record
  copies the FP16 whole-unit numbers with that file's SHA-256.
- **D6 The reference is the Rust runtime.** The existing RTL units take
  expected values from the TypeScript engine; this unit takes them from
  `precision/micro_hw.rs`, which is itself tested against the format's
  element values and R7c's product. `fp-play-runtime hw-vectors` writes
  the vector file; a cargo test rejects a stale file.
- **D7 Plain-vector ports.** OpenSTA's netlist reader rejected the
  `signed` declarations Yosys wrote for signed ports and signals, so the
  RTL uses plain vectors holding two's complement values. The change was
  re-verified on the full corpus before measuring.
- **D8 Measured tops.** The unit and each of its two parts, with the
  unit's two observation outputs (`dot_quarters`, `exponent`) left in:
  they are intermediate values of the datapath.

## Results (from `rtl/vectors/mxfp4-analysis.json`)

Tools: Yosys 0.70+219 (git sha1 5053d0e26), its ABC, OpenSTA
3.1.0; Nangate45 typical; the mapping settings and
timing constraints of `rtl/analysis/config.json` and `timing.sdc`. The
Yosys, ABC and OpenSTA version strings and the library checksum equal
those recorded for the FP16 units.

| Top                | Mapped cells | Cell area | Input-to-output delay (ns) |
| ------------------ | -----------: | --------: | -------------------------: |
| `mxfp4_dot_unit`   |         5193 |  5828.592 |                      7.513 |
| `mxfp4_block_dot`  |         4235 |   4728.15 |                   4.753537 |
| `mxfp4_accumulate` |          805 |   1009.47 |                   2.525825 |

FP16 units, copied from their own record for reference:

| Unit              | Mapped cells | Cell area | Delay (ns) |
| ----------------- | -----------: | --------: | ---------: |
| baseline-add      |         1539 |  1685.908 |   2.917984 |
| baseline-mul      |         1851 |  2048.466 |     3.3185 |
| baseline-fma      |         3221 |  3588.074 |   4.179512 |
| baseline-nonfused |         3374 |  3981.754 |   5.652442 |

- The whole unit has 1.62× the cell area of
  the FP16 fused multiply–add and 1.80×
  its delay. It computes 32 products and their sum, against the FMA's one
  product and one add: per product, 182.1 area
  units against 3588.074.
- That per-product figure is arithmetic on two measured numbers. The two
  units compute different things at different precision, so it is a
  statement about size, not a claim that one replaces the other.

Cell area is a sum of library cell areas, not placed or routed area and
not power. The delay is an OpenSTA path with ideal interconnect under the
stated IO constraints, not a clock period. The record was written from a
working tree with uncommitted changes (`gitDirty: true`), as it had to be:
it is committed together with the sources it hashes.

## Checks

- Strict Verilator lint (`--Wall`), Verilator 5.052: clean.
- `make -C rtl -f mxfp4.mk test`: 20,997 vectors,
  0 mismatches. The corpus: every pair of element patterns in every one
  of the 32 positions (8,192); 6,000 block pairs converted from binary32
  values by the runtime's MXFP4 conversion; 6,000 with uniformly random
  patterns, scales and accumulators; and directed extremes (all ±6,
  alternating signs, shifts across both ends of the accumulator, NaN
  scales).
- `make -C rtl -f mxfp4.mk mutants`: five broken copies of the RTL
  (products ignoring the sign; magnitude 3 encoded as 2.5; a shift off by
  one; dropped bits not reported; NaN not holding the accumulator), each
  rejected by the testbench.
- `tests/micro_hw.rs`: the committed vectors equal a fresh run; the
  integer block dot is four times the dot of the element values for every
  pattern pair and 2,000 random blocks; the fixed-point sum equals R7c's
  block-pair product on 200 four-block rows where neither rounds.
- `src/tests/mxfp4Artifact.test.ts`: the record's source hashes match the
  files, its verification is complete, timing is present or explained,
  and its FP16 numbers equal the FP16 artifact's.
- Generic synthesis checks (`make -C rtl -f mxfp4.mk synth`): no latches
  or flip-flops, `check -assert` clean.

## What the mutation check found

On its first run the fifth mutant (the accumulator not held on a NaN
scale) was **not** caught: in every NaN vector the other scale was large
enough that the update overflowed to an unchanged accumulator anyway.
Vectors with a NaN scale beside a small one were added (40 cases now
catch it), and the vector file was regenerated before anything was
measured.

## Not verified, and boundaries

- Simulation of a fixed corpus is not a proof; no formal equivalence was
  run. Only Verilator was used. CI uses the distribution's older
  Verilator, which had not seen this RTL when this file was written.
- No placement, routing, power, clocking or pipelining. No device.
- The unit was not synthesized in variants and no optimization was
  attempted; these are the first numbers, not tuned ones.
- The macOS build of the pinned tool suite was used (SHA-256 of the
  downloaded archive
  `8342bb25039fb87ec585f32594fe55615b02cf25e9dad249154c05f0c91ece6e`);
  the repository pins a checksum only for the Linux archive.
