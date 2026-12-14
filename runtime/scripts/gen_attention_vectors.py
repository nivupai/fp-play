#!/usr/bin/env python3
"""Independent reference for the R10 attention kernels.

Standard library only. Both forms (two-pass and online) are computed in
exact `fractions.Fraction` arithmetic with an explicit round to the
accumulator format (binary32, or BF16: 8 significant bits, binary32's
exponent range) after every operation that precision/attn/kernel.rs rounds.

The one shared piece is `exp`: the runtime uses its own deterministic
binary64 `exp`, which is not correctly rounded, so this script takes the
operation-for-operation mirror `exp64` from gen_decoder_vectors.py (loaded
from the file next to this one) and rounds its result to the format.
Binary32 helpers come from gen_micro_vectors.py.

Output (tests/vectors/attention.txt), binary32 patterns in hex:

  two <fp32|bf16> 0 <n> <d> <scores>*n <values>*(n*d) <outputs>*d
  online <fp32|bf16> <tile> <n> <d> <scores>*n <values>*(n*d) <outputs>*d

Usage: python3 -I scripts/gen_attention_vectors.py > tests/vectors/attention.txt
"""

import importlib.util
import pathlib
import random
import sys
from fractions import Fraction

# Loading the sibling modules must not leave a __pycache__ directory behind.
sys.dont_write_bytecode = True


def load(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).resolve().with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mv = load("gen_micro_vectors")
dv = load("gen_decoder_vectors")

PRECISION = {"fp32": 24, "bf16": 8}
HALF = Fraction(1, 2)


def rnd(x, p):
    """Round a Fraction to p significant bits (nearest, ties to even), emin = -126."""
    if x == 0:
        return Fraction(0)
    m = abs(x)
    q = max(mv.floor_log2(m), -126) - (p - 1)
    scaled = m / Fraction(2) ** q
    n = scaled.numerator // scaled.denominator
    r = scaled - n
    if r > HALF or (r == HALF and n % 2 == 1):
        n += 1
    v = n * Fraction(2) ** q
    assert v < Fraction(2) ** 128, "the vectors stay inside the format's range"
    return -v if x < 0 else v


def exp_in(x, p):
    """exp of a format value x (a Fraction), rounded to the format; 0 below -700."""
    if x < -700:
        return Fraction(0)
    f = float(x)
    assert Fraction(f) == x
    return rnd(Fraction(dv.exp64(f)), p)


def two_pass(p, scores, values, d):
    s = [rnd(x, p) for x in scores]
    m = max(s)
    e = [exp_in(rnd(x - m, p), p) for x in s]
    z = Fraction(0)
    for term in e:
        z = rnd(z + term, p)
    probs = [rnd(term / z, p) for term in e]
    out = []
    for i in range(d):
        acc = Fraction(0)
        for j, pj in enumerate(probs):
            acc = rnd(acc + pj * values[j * d + i], p)
        out.append(acc)
    return out


def online(p, tile, scores, values, d):
    s = [rnd(x, p) for x in scores]
    m = None
    z = Fraction(0)
    acc = [Fraction(0)] * d
    for start in range(0, len(s), tile):
        part = s[start : start + tile]
        top = max(part)
        if m is None or top > m:
            if m is not None:
                r = exp_in(rnd(m - top, p), p)
                z = rnd(z * r, p)
                acc = [rnd(a * r, p) for a in acc]
            m = top
        for k, x in enumerate(part):
            j = start + k
            e = exp_in(rnd(x - m, p), p)
            z = rnd(z + e, p)
            acc = [rnd(a + e * values[j * d + i], p) for i, a in enumerate(acc)]
    return [rnd(a / z, p) for a in acc]


def bell(rng):
    return sum(rng.random() for _ in range(4)) - 2


def main():
    rng = random.Random(0x6174_746E)
    lines = []

    def emit(scores, values, d, tiles):
        sv = [mv.f32_value(b) for b in scores]
        vv = [mv.f32_value(b) for b in values]
        n = len(scores)
        head = "%d %d %s %s" % (n, d, mv.hexes(scores), mv.hexes(values))
        for name, p in PRECISION.items():
            out = two_pass(p, sv, vv, d)
            lines.append("two %s 0 %s %s" % (name, head, mv.hexes([mv.f32_bits(o) for o in out])))
            for tile in tiles:
                out = online(p, tile, sv, vv, d)
                lines.append("online %s %d %s %s" % (name, tile, head, mv.hexes([mv.f32_bits(o) for o in out])))

    def values_for(n, d):
        return [mv.f32_bits(Fraction(bell(rng))) for _ in range(n * d)]

    for _ in range(40):
        n, d = rng.randint(1, 40), rng.randint(1, 4)
        spread = rng.choice([0.5, 2.0, 8.0])
        scores = [mv.f32_bits(Fraction(bell(rng) * spread)) for _ in range(n)]
        emit(scores, values_for(n, d), d, [rng.choice([1, 4, 8, 16])])
    for _ in range(12):
        # Rising scores: the online form rescales at every tile.
        n, d = rng.randint(8, 48), 2
        step = rng.choice([0.25, 1.0, 3.0])
        scores = [mv.f32_bits(Fraction(step * j + 0.1 * bell(rng))) for j in range(n)]
        emit(scores, values_for(n, d), d, [4, 8])
    for _ in range(8):
        # Equal scores: in BF16 the denominator stops growing at 256.
        n, d = rng.choice([200, 300, 520]), 1
        emit([mv.f32_bits(Fraction(3, 2))] * n, values_for(n, d), d, [16])
    for _ in range(8):
        # One key far above the rest, and scores more than 700 apart.
        n, d = rng.randint(4, 24), 3
        scores = [mv.f32_bits(Fraction(bell(rng))) for _ in range(n)]
        scores[rng.randrange(n)] = mv.f32_bits(Fraction(rng.choice([12, 40, 800])))
        emit(scores, values_for(n, d), d, [4])
    emit([mv.f32_bits(Fraction(-5))], values_for(1, 4), 4, [1, 16])
    emit([0, 0x80000000, 0], values_for(3, 2), 2, [2])

    print("# R10 attention kernel reference: scripts/gen_attention_vectors.py (Fraction; exp mirrored)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
