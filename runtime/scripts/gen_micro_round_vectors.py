#!/usr/bin/env python3
"""Independent reference vectors for the FP4 element rounding modes (R7d).

Standard library only; shares no code with the Rust crate. Scales and
helpers are those of gen_micro_vectors.py (loaded from the file next to
this one, because `python3 -I` does not put the script directory on the
import path). Toward zero is the largest E2M1 magnitude not above the exact
quotient; the stochastic probability is the exact Fraction
(q - lo) / (hi - lo) between the neighbouring magnitudes.

Output (tests/vectors/micro-rounding.txt), one record per line:

  rz <w hex> <s hex> <pattern>          w / s toward zero on the E2M1 grid
  rzmx <k> <x hex>*k <scale hex> <patterns>
                                        one MXFP4 block, elements toward zero
  rznv <n> <x hex>*n <global hex> <blocks> (<scale hex> <patterns>)*blocks
                                        one NVFP4 tensor, elements toward zero
  sr <w hex> <s hex> <lo> <hi> <num> <den>
                                        the neighbouring magnitude patterns
                                        of |w / s| and the probability
                                        num/den (lowest terms) of rounding
                                        up; lo = hi and 0/1 when |w / s| is a
                                        value of the format or at least 6

Usage: python3 -I scripts/gen_micro_round_vectors.py > tests/vectors/micro-rounding.txt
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

GRID = sorted(mv.E2M1)


def neighbours(q):
    """(lo value, lo pattern, hi value, hi pattern) around q >= 0, saturating."""
    lo = max((v, r) for v, r in GRID if v <= q)
    above = [(v, r) for v, r in GRID if v >= q]
    hi = min(above) if above else lo
    return lo[0], lo[1], hi[0], hi[1]


def toward_zero(w_bits, s):
    w = mv.f32_value(w_bits)
    _, raw, _, _ = neighbours(abs(w) / s)
    return raw | (8 if w_bits >> 31 else 0)


def rz_mx(xs):
    scale, _, _ = mv.mx_block(xs)
    if scale == 0xFF:
        return scale, [0] * len(xs)
    x = Fraction(2) ** (scale - 127)
    return scale, [toward_zero(b, x) for b in xs]


def rz_nv(xs):
    g_bits, blocks, _ = mv.nv_tensor(xs)
    if g_bits == mv.NAN32:
        return g_bits, blocks
    g = mv.f32_value(g_bits)
    out = []
    for i, (b_raw, _) in enumerate(blocks):
        c = xs[16 * i : 16 * i + 16]
        b = mv.e4m3_value(b_raw)
        if b == 0:
            out.append((b_raw, [8 if w >> 31 else 0 for w in c]))
        else:
            out.append((b_raw, [toward_zero(w, b * g) for w in c]))
    return g_bits, out


def main():
    rng = random.Random(0x726F_756E)
    lines = []

    def rz(wb, s_bits):
        lines.append("rz %08x %08x %x" % (wb, s_bits, toward_zero(wb, mv.f32_value(s_bits))))

    def sr(wb, s_bits):
        q = abs(mv.f32_value(wb)) / mv.f32_value(s_bits)
        lo, lo_raw, hi, hi_raw = neighbours(q)
        p = Fraction(0) if hi == lo else (q - lo) / (hi - lo)
        if p == 0:
            hi_raw = lo_raw
        lines.append("sr %08x %08x %x %x %d %d" % (wb, s_bits, lo_raw, hi_raw, p.numerator, p.denominator))

    for _ in range(2500):
        wb = mv.random_f32(rng, -12, 8)
        sb = mv.random_f32(rng, -10, 4) & 0x7FFFFFFF
        rz(wb, sb)
        sr(wb, sb)
    # Values of the format, their binary32 neighbours, and saturation.
    values = [v for v, _ in GRID] + [Fraction(13, 2), Fraction(7), Fraction(8), Fraction(100)]
    for _ in range(600):
        s = Fraction(rng.choice([1, 3, 5])) * Fraction(2) ** rng.randint(-12, 4)
        v = rng.choice(values)
        wb = mv.f32_bits(v * s) | (rng.getrandbits(1) << 31)
        # Next to zero the probability's denominator is near 2^149, beyond
        # the Rust check's 128-bit cross-multiplication: zero itself only.
        for b in (wb, wb + 1, wb - 1) if v != 0 else (wb,):
            rz(b, mv.f32_bits(s))
            sr(b, mv.f32_bits(s))
    # Tiny quotients: far below the smallest quantum but well above 2^-78 of it.
    for _ in range(100):
        wb = mv.random_f32(rng, -40, -20)
        sb = mv.random_f32(rng, 0, 4) & 0x7FFFFFFF
        rz(wb, sb)
        sr(wb, sb)

    def mx(xs):
        scale, pats = rz_mx(xs)
        lines.append("rzmx %d %s %02x %s" % (len(xs), mv.hexes(xs), scale, mv.pattern_text(pats)))

    def nv(xs):
        g, blocks = rz_nv(xs)
        body = " ".join("%02x %s" % (s, mv.pattern_text(p)) for s, p in blocks)
        lines.append("rznv %d %s %08x %d %s" % (len(xs), mv.hexes(xs), g, len(blocks), body))

    for _ in range(200):
        mx(mv.special(rng, mv.gaussian_block(rng, 32, rng.randint(-20, 12))))
        mx([mv.random_f32(rng, -40, 30) for _ in range(rng.randint(1, 32))])
    for _ in range(200):
        n = rng.choice([16, 32, 48, 64, rng.randint(1, 80)])
        nv(mv.special(rng, mv.gaussian_block(rng, n, rng.randint(-20, 12))))
        xs = []
        for _ in range(rng.randint(2, 5)):
            xs += mv.gaussian_block(rng, 16, rng.randint(-30, 0))
        nv(xs)
    mx([0x3F800000, 0x7FC00000])
    nv([0x3F800000] * 16 + [0x7F800000])
    nv([0, 0x80000000, 0])

    print("# FP4 rounding-mode vectors: scripts/gen_micro_round_vectors.py (Fraction)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
