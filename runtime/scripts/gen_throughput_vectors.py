#!/usr/bin/env python3
"""Independent reference for R11's bit counts and step times.

Standard library only; shares no code with the Rust crate. Written from
the documented rules:

  weights  BF16: 16 bits per element.
           FP8 E4M3: 8 per element + 32 per row.
           MXFP4: 4 per element + 8 per block of 32 along each row.
           NVFP4: 4 per element + 8 per block of 16 along each row + 32
           per matrix.
           Norm gains stay BF16 (2 * hidden per layer, hidden at the end).
  KV       one token's K (or V) of one layer on a device holding `heads`
           heads: BF16 16 per element; FP8 8 per element + 32 per head;
           MXFP4 4 per element + 8 per block of 32 of the token's values;
           NVFP4 4 per element + 8 per block of 16 + 32.
  step     R2's roofline for P = 1: FLOPs = 2 * layers * layer_params *
           tokens + 2 * vocab * hidden * sampled + 4 * layers * q_heads *
           head_dim * attended; bytes = weights read + KV tokens * KV bytes
           per token, with KV tokens = sum(context + 2 * tokens).

Output (tests/vectors/throughput.txt):

  bits <format> <hidden> <layers> <q_heads> <kv_heads> <head_dim> <ffn>
       <vocab> <stored> <moved> <layer matrices> <kv per token, P=1>
       <kv per token, P=2>
  step <weights> <kv> <batch> <context> <tokens per sequence> <sampled>
       <flops ns> <memory ns>           (8B-class model, R2's device)
  spec <acceptance per mille> <draft length> <expected tokens per round>

Times and expectations are decimal floats with 17 significant digits; the
Rust check compares them to a relative tolerance of 1e-12.

Usage: python3 -I scripts/gen_throughput_vectors.py > tests/vectors/throughput.txt
"""

from fractions import Fraction

FORMATS = ["bf16", "fp8-e4m3", "mxfp4", "nvfp4"]


def ceil_div(a, b):
    return -(-a // b)


def matrix_bits(fmt, rows, cols):
    n = rows * cols
    if fmt == "bf16":
        return 16 * n
    if fmt == "fp8-e4m3":
        return 8 * n + 32 * rows
    if fmt == "mxfp4":
        return 4 * n + 8 * rows * ceil_div(cols, 32)
    return 4 * n + 8 * rows * ceil_div(cols, 16) + 32


def kv_bits(fmt, heads, head_dim):
    n = heads * head_dim
    if fmt == "bf16":
        return 16 * n
    if fmt == "fp8-e4m3":
        return 8 * n + 32 * heads
    if fmt == "mxfp4":
        return 4 * n + 8 * ceil_div(n, 32)
    return 4 * n + 8 * ceil_div(n, 16) + 32


def model_bits(fmt, hidden, layers, q_heads, kv_heads, head_dim, ffn, vocab):
    q, kv = q_heads * head_dim, kv_heads * head_dim
    shapes = [(q, hidden), (kv, hidden), (kv, hidden), (hidden, q), (ffn, hidden), (ffn, hidden), (hidden, ffn)]
    matrices = sum(matrix_bits(fmt, r, c) for r, c in shapes)
    head = matrix_bits(fmt, vocab, hidden)
    moved = layers * (matrices + 2 * hidden * 16) + head + hidden * 16
    return moved + head, moved, matrices


def layer_params(hidden, q_heads, kv_heads, head_dim, ffn):
    return 2 * hidden * q_heads * head_dim + 2 * hidden * kv_heads * head_dim + 3 * hidden * ffn + 2 * hidden


MODELS = [
    (4096, 32, 32, 8, 128, 14336, 128000),  # R2's 8B-class
    (1024, 8, 8, 8, 128, 3584, 128000),  # the draft
    (256, 2, 16, 8, 16, 704, 2048),  # the copy-task model
    (40, 3, 4, 2, 10, 72, 100),  # widths that are not multiples of 16 or 32
]
PEAK_FLOPS = 400e12
BYTES_PER_S = 3e12


def main():
    lines = []
    for model in MODELS:
        hidden, layers, q_heads, kv_heads, head_dim, ffn, vocab = model
        for fmt in FORMATS:
            stored, moved, matrices = model_bits(fmt, *model)
            lines.append(
                "bits %s %s %d %d %d %d %d"
                % (
                    fmt,
                    " ".join(str(v) for v in model),
                    stored,
                    moved,
                    matrices,
                    2 * layers * kv_bits(fmt, kv_heads, head_dim),
                    2 * layers * kv_bits(fmt, kv_heads // 2, head_dim),
                )
            )
    hidden, layers, q_heads, kv_heads, head_dim, ffn, vocab = MODELS[0]
    params = layer_params(hidden, q_heads, kv_heads, head_dim, ffn)
    for wfmt, kfmt in [(f, f) for f in FORMATS] + [("nvfp4", "bf16"), ("bf16", "nvfp4"), ("mxfp4", "fp8-e4m3")]:
        _, moved, _ = model_bits(wfmt, *MODELS[0])
        kv = 2 * layers * kv_bits(kfmt, kv_heads, head_dim)
        for batch, context, tokens, sampled in [
            (1, 1024, 1, 1),
            (64, 1024, 1, 64),
            (256, 8192, 1, 256),
            (1, 0, 512, 1),
            (16, 1024, 5, 80),
            (3, 4000, 9, 27),
        ]:
            total = batch * tokens
            attended = batch * (tokens * context + tokens * (tokens + 1) // 2)
            flops = Fraction(2 * layers * params * total + 2 * vocab * hidden * sampled + 4 * layers * q_heads * head_dim * attended)
            bits = moved + batch * (context + 2 * tokens) * kv
            flops_ns = flops / Fraction(PEAK_FLOPS) * 10**9
            memory_ns = Fraction(bits, 8) / Fraction(BYTES_PER_S) * 10**9
            lines.append(
                "step %s %s %d %d %d %d %.17g %.17g" % (wfmt, kfmt, batch, context, tokens, sampled, float(flops_ns), float(memory_ns))
            )
    for a in (0, 250, 500, 700, 900, 950, 999, 1000):
        for k in (0, 1, 2, 4, 8, 16):
            alpha = Fraction(a, 1000)
            expected = Fraction(k + 1) if a == 1000 else (1 - alpha ** (k + 1)) / (1 - alpha)
            lines.append("spec %d %d %.17g" % (a, k, float(expected)))

    print("# R11 bit counts and step times: scripts/gen_throughput_vectors.py (integers and Fraction)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
