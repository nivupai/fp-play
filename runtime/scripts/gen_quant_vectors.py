#!/usr/bin/env python3
"""Independent references for the R9 quantization methods.

Standard library only; shares no code with the Rust crate. Block
conversions come from gen_micro_vectors.py (loaded from the file next to
this one). Three kinds of record (tests/vectors/quant.txt):

  fwht <n> <x hex>*n <y hex64>*n
      The unnormalized Walsh-Hadamard transform y = H x of binary32 inputs,
      by the recursive definition H_2n = [[H_n, H_n], [H_n, -H_n]] in exact
      Fractions. Every result is checked to be a binary64 value and is
      written as its bit pattern.

  mig <rows> <cols> <n> <w hex>*(rows*cols) <x hex>*(n*cols) <s hex>*cols
      Scale-migration scales fl32(sqrt(max|x_j| / max|W_.j|)) in IEEE
      binary64 arithmetic (Python floats; sqrt and division are correctly
      rounded), 1 where either maximum is zero.

  comp <rows> <cols> <n> <w hex>*(rows*cols) <x hex>*(n*cols) <patterns>
      MXFP4 error compensation in exact rational arithmetic: block scales
      fixed from the round-to-nearest conversion of each row, the Hessian
      H = X^T X / n + (1/100) * mean(diag) * I inverted exactly, columns
      quantized left to right to the nearest FP4 value, each error spread
      over the later columns by w_k -= (w_j - q_j) / Hinv_jj * Hinv_jk, and
      column j then eliminated from the inverse. <patterns> is one hex digit
      per element, row-major. (The Rust code uses the binary64 constant
      0.01 for the damping; the vectors avoid near-ties, where that could
      matter.)

Usage: python3 -I scripts/gen_quant_vectors.py > tests/vectors/quant.txt
"""

import importlib.util
import math
import pathlib
import random
import struct
import sys
from fractions import Fraction

# Loading the sibling module must not leave a __pycache__ directory behind.
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location(
    "gen_micro_vectors", pathlib.Path(__file__).resolve().with_name("gen_micro_vectors.py")
)
mv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mv)


def hadamard(x):
    if len(x) == 1:
        return list(x)
    half = len(x) // 2
    a, b = hadamard(x[:half]), hadamard(x[half:])
    return [p + q for p, q in zip(a, b)] + [p - q for p, q in zip(a, b)]


def f64_bits(x):
    f = float(x)
    assert Fraction(f) == x, "the transform must be exact in binary64"
    return struct.unpack("<Q", struct.pack("<d", f))[0]


def to_float(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32_of_float(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def invert(a):
    """Exact inverse of a square Fraction matrix (Gauss-Jordan)."""
    n = len(a)
    m = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[p] = m[p], m[c]
        pivot = m[c][c]
        m[c] = [v / pivot for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [v - f * u for v, u in zip(m[r], m[c])]
    return [row[n:] for row in m]


def nearest_pattern(q):
    """The E2M1 pattern nearest to the Fraction q, and how close it was to a tie."""
    mag = abs(q)
    ranked = sorted((abs(mag - v), raw & 1, raw, v) for v, raw in mv.E2M1)
    best, second = ranked[0], ranked[1]
    margin = second[0] - best[0]
    return best[2] | (8 if q < 0 else 0), best[3] * (-1 if q < 0 else 1), margin


def compensate(rows, cols, n, w_bits, x_bits):
    w = [[mv.f32_value(w_bits[r * cols + j]) for j in range(cols)] for r in range(rows)]
    x = [[mv.f32_value(x_bits[i * cols + j]) for j in range(cols)] for i in range(n)]
    scales = []
    for r in range(rows):
        row_scales = []
        for start in range(0, cols, 32):
            s, _, _ = mv.mx_block(w_bits[r * cols + start : r * cols + min(cols, start + 32)])
            row_scales += [Fraction(2) ** (s - 127)] * (min(cols, start + 32) - start)
        scales.append(row_scales)
    h = [[sum(x[i][a] * x[i][b] for i in range(n)) / n for b in range(cols)] for a in range(cols)]
    mean_diag = sum(h[j][j] for j in range(cols)) / cols
    for j in range(cols):
        h[j][j] += Fraction(1, 100) * mean_diag
    hinv = invert(h)
    patterns = [[0] * cols for _ in range(rows)]
    smallest_margin = None
    for j in range(cols):
        pivot = hinv[j][j]
        for r in range(rows):
            s = scales[r][j]
            raw, value, margin = nearest_pattern(w[r][j] / s)
            smallest_margin = margin if smallest_margin is None else min(smallest_margin, margin)
            patterns[r][j] = raw
            err = (w[r][j] - value * s) / pivot
            for k in range(j + 1, cols):
                w[r][k] -= err * hinv[j][k]
        for a in range(j + 1, cols):
            f = hinv[a][j] / pivot
            for b in range(j + 1, cols):
                hinv[a][b] -= f * hinv[j][b]
    return [p for row in patterns for p in row], smallest_margin


def main():
    rng = random.Random(0x7175_616E)
    lines = []

    for n in (1, 2, 4, 8, 16, 32, 64, 256):
        for _ in range(4):
            xs = mv.gaussian_block(rng, n, rng.randint(-6, 3))
            ys = hadamard([mv.f32_value(b) for b in xs])
            lines.append("fwht %d %s %s" % (n, mv.hexes(xs), " ".join("%016x" % f64_bits(y) for y in ys)))

    for _ in range(40):
        rows, cols, n = rng.randint(1, 5), rng.choice([8, 16, 32]), rng.randint(1, 12)
        w = [b for _ in range(rows) for b in mv.gaussian_block(rng, cols, rng.randint(-8, 2))]
        x = [b for _ in range(n) for b in mv.gaussian_block(rng, cols, rng.randint(-4, 4))]
        if rng.random() < 0.3:
            j = rng.randrange(cols)
            for r in range(rows):
                w[r * cols + j] &= 0x80000000  # a zero weight column
        if rng.random() < 0.3:
            j = rng.randrange(cols)
            for i in range(n):
                x[i * cols + j] = 0  # a channel that is always zero
        scales = []
        for j in range(cols):
            a = max(abs(to_float(x[i * cols + j])) for i in range(n))
            m = max(abs(to_float(w[r * cols + j])) for r in range(rows))
            scales.append(f32_of_float(1.0 if a == 0.0 or m == 0.0 else math.sqrt(a / m)))
        lines.append("mig %d %d %d %s %s %s" % (rows, cols, n, mv.hexes(w), mv.hexes(x), mv.hexes(scales)))

    made = 0
    while made < 60:
        rows = rng.randint(1, 3)
        cols = rng.choice([4, 8, 8, 12, 16, 36])
        n = cols + rng.randint(1, 8) if rng.random() < 0.8 else rng.randint(2, cols)
        w = [b for _ in range(rows) for b in mv.gaussian_block(rng, cols, rng.randint(-5, 1))]
        base = rng.randint(-2, 2)
        x = []
        for _ in range(n):
            # Correlated channels, so that spreading the error matters.
            shared = sum(rng.random() for _ in range(4)) - 2
            for _ in range(cols):
                own = sum(rng.random() for _ in range(4)) - 2
                x.append(mv.f32_bits(Fraction(shared + 0.7 * own) * Fraction(2) ** base))
        patterns, margin = compensate(rows, cols, n, w, x)
        # Keep only cases decided by a clear margin (in units of the scale).
        if margin < Fraction(1, 10**6):
            continue
        lines.append("comp %d %d %d %s %s %s" % (rows, cols, n, mv.hexes(w), mv.hexes(x), mv.pattern_text(patterns)))
        made += 1

    print("# R9 quantization references: scripts/gen_quant_vectors.py (Fraction and IEEE binary64)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
