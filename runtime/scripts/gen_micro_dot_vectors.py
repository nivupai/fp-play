#!/usr/bin/env python3
"""Independent reference vectors for the MXFP4 and NVFP4 block-pair products.

Standard library only; shares no code with the Rust crate. The block
conversions are those of gen_micro_vectors.py (loaded from the file next to
this one, because `python3 -I` does not put the script directory on the
import path); everything else is exact `fractions.Fraction` arithmetic with
an explicit round to binary32 wherever precision/micro_levels.rs rounds:

  MXFP4:  acc = fl32(acc + D_k * 2^(ew_k + ex_k)) for block pairs k in
          order from 0, with D_k the exact dot product of the 4-bit
          elements; y = acc.
  NVFP4:  acc = fl32(acc + D_k * bw_k * bx_k); y = fl32(fl32(acc * gw) * gx).

Output (tests/vectors/micro-dots.txt), one record per line, binary32
patterns in hex, the matrix row-major:

  mxdot <rows> <cols> <w>*(rows*cols) <x>*cols <y>*rows
  nvdot <rows> <cols> <w>*(rows*cols) <x>*cols <y>*rows

MXFP4 weight blocks run along each row (32, the last may be short). An
NVFP4 matrix is one tensor with blocks of 16 along each row (cols is a
multiple of 16). A NaN or infinity in x makes every output 7fc00000.

Usage: python3 -I scripts/gen_micro_dot_vectors.py > tests/vectors/micro-dots.txt
"""

import importlib.util
import pathlib
import random
import sys
from fractions import Fraction

# Loading the sibling module must not leave a __pycache__ directory behind.
sys.dont_write_bytecode = True

_spec = importlib.util.spec_from_file_location(
    "gen_micro_vectors", pathlib.Path(__file__).resolve().with_name("gen_micro_vectors.py")
)
mv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mv)

NAN32 = mv.NAN32


def fl32(x):
    """Round a Fraction to binary32 and return the rounded value (finite)."""
    bits = mv.f32_bits(x)
    assert mv.is_finite(bits), "the vectors stay inside binary32's range"
    return mv.f32_value(bits)


def block_dot(wp, xp):
    return sum(mv.e2m1_value(a) * mv.e2m1_value(b) for a, b in zip(wp, xp))


def chunks(xs, n):
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def mx_dot(rows, cols, w, x):
    if not all(mv.is_finite(b) for b in x):
        return [NAN32] * rows
    xb = [mv.mx_block(c) for c in chunks(x, 32)]
    out = []
    for r in range(rows):
        wb = [mv.mx_block(c) for c in chunks(w[r * cols : (r + 1) * cols], 32)]
        acc = Fraction(0)
        for (ws, wp, _), (xs, xp, _) in zip(wb, xb):
            acc = fl32(acc + block_dot(wp, xp) * Fraction(2) ** ((ws - 127) + (xs - 127)))
        out.append(mv.f32_bits(acc))
    return out


def nv_dot(rows, cols, w, x):
    assert cols % 16 == 0
    if not all(mv.is_finite(b) for b in x):
        return [NAN32] * rows
    gw_bits, wblocks, _ = mv.nv_tensor(w)
    gx_bits, xblocks, _ = mv.nv_tensor(x)
    gw, gx = mv.f32_value(gw_bits), mv.f32_value(gx_bits)
    per_row = cols // 16
    out = []
    for r in range(rows):
        acc = Fraction(0)
        for k in range(per_row):
            ws, wp = wblocks[r * per_row + k]
            xs, xp = xblocks[k]
            acc = fl32(acc + block_dot(wp, xp) * mv.e4m3_value(ws) * mv.e4m3_value(xs))
        out.append(mv.f32_bits(fl32(fl32(acc * gw) * gx)))
    return out


def main():
    rng = random.Random(0x646F_7473)
    lines = []

    def emit(kind, fn, rows, cols, w, x):
        y = fn(rows, cols, w, x)
        lines.append("%s %d %d %s %s %s" % (kind, rows, cols, mv.hexes(w), mv.hexes(x), mv.hexes(y)))

    def vector(n, block, spread):
        """Bell-shaped blocks, each at its own magnitude within `spread` binades."""
        out = []
        base = rng.randint(-6, 4)
        while len(out) < n:
            out += mv.gaussian_block(rng, min(block, n - len(out)), base + rng.randint(-spread, 0))
        return out

    for kind, fn, block, widths in (
        ("mxdot", mx_dot, 32, [32, 64, 96, 40, 7, 128]),
        ("nvdot", nv_dot, 16, [16, 32, 48, 64, 128]),
    ):
        for i in range(260):
            cols = rng.choice(widths)
            rows = rng.randint(1, 4)
            spread = rng.choice([0, 0, 3, 8])
            w = []
            for _ in range(rows):
                w += vector(cols, block, spread)
            x = vector(cols, block, spread)
            if i % 5 == 0:
                # One outlier in the activations and one in the weights.
                x[rng.randrange(cols)] = mv.random_f32(rng, 2, 8)
                w[rng.randrange(len(w))] = mv.random_f32(rng, 2, 8)
            if i % 7 == 0:
                x = mv.special(rng, x)
                w = mv.special(rng, w)
            emit(kind, fn, rows, cols, w, x)
        for _ in range(40):
            # Exactly representable inputs with heavy cancellation between blocks.
            cols = 4 * block
            unit = Fraction(2) ** rng.randint(-8, 8)
            grid = [Fraction(v, 2) for v in (0, 1, 2, 3, 4, 6, 8, 12)]
            row = [mv.f32_bits(unit * rng.choice(grid)) | (rng.getrandbits(1) << 31) for _ in range(cols)]
            x = [mv.f32_bits(rng.choice(grid)) | (rng.getrandbits(1) << 31) for _ in range(cols)]
            emit(kind, fn, 1, cols, row, x)
        # Zero vectors, signed zeros, and non-finite activations.
        cols = 2 * block
        w = vector(cols, block, 0)
        emit(kind, fn, 1, cols, w, [0] * cols)
        emit(kind, fn, 1, cols, w, [0x80000000] * cols)
        emit(kind, fn, 1, cols, [0] * cols, vector(cols, block, 0))
        emit(kind, fn, 2, cols, w + w, [0x7FC00000] + vector(cols - 1, block, 0))
        emit(kind, fn, 1, cols, w, vector(cols - 1, block, 0) + [0xFF800000])

    print("# MXFP4 / NVFP4 block-pair product vectors: scripts/gen_micro_dot_vectors.py (Fraction)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
