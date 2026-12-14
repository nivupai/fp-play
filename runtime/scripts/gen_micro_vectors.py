#!/usr/bin/env python3
"""Independent reference vectors for FP4 (E2M1) with block scales: MXFP4, NVFP4.

Standard library only; shares no code with the Rust crate. Values are exact
`fractions.Fraction`s. Rounding is done by brute force: the nearest of every
value of the format (ties to the even pattern), which also saturates.

Output (tests/vectors/micro.txt), one record per line:

  d e2m1 <raw hex> <value>          every one of the 16 E2M1 patterns
  d ue8m0 <raw hex> <exponent|nan>  every one of the 256 UE8M0 patterns
                                    (value 2^exponent)
  e <w hex> <s hex> <pattern>       Q(w / s) on the E2M1 grid, binary32 w, s
  mx <k> <x hex>*k <scale hex> <patterns> <decoded hex>*k
                                    one MXFP4 block (OCP MX v1.1 section 6.3,
                                    expAdj = 0)
  nv <n> <x hex>*n <global hex> <blocks> (<scale hex> <patterns>)*blocks
     <decoded hex>*n                one NVFP4 tensor (see precision/micro.rs)

<patterns> is one hex digit per element. Decoded values are binary32
patterns; a NaN block or tensor decodes as 7fc00000.

Usage: python3 -I scripts/gen_micro_vectors.py > tests/vectors/micro.txt
"""

import random
from fractions import Fraction

NAN32 = 0x7FC00000
HALF = Fraction(1, 2)


def e2m1_value(raw):
    sign = -1 if raw & 8 else 1
    field = (raw >> 1) & 3
    frac = raw & 1
    if field == 0:
        return sign * Fraction(frac, 2)
    return sign * (1 + Fraction(frac, 2)) * Fraction(2) ** (field - 1)


def e4m3_value(raw):
    """A finite E4M3 value (the NaN pattern is never passed)."""
    sign = -1 if raw & 0x80 else 1
    field = (raw >> 3) & 15
    frac = raw & 7
    assert not (field == 15 and frac == 7)
    if field == 0:
        return sign * Fraction(frac, 8) * Fraction(2) ** -6
    return sign * (1 + Fraction(frac, 8)) * Fraction(2) ** (field - 7)


E2M1 = [(e2m1_value(r), r) for r in range(8)]
E4M3 = [(e4m3_value(r), r) for r in range(0x7F)]


def nearest(table, x):
    """Nearest non-negative table value to x >= 0, ties to the even pattern."""
    best = None
    for v, raw in table:
        key = (abs(x - v), raw & 1)
        if best is None or key < best[0]:
            best = (key, v, raw)
    return best[1], best[2]


def f32_value(bits):
    sign = -1 if bits >> 31 else 1
    field = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    assert field != 0xFF
    if field == 0:
        return sign * Fraction(frac) * Fraction(2) ** -149
    return sign * (Fraction(frac) + (1 << 23)) * Fraction(2) ** (field - 150)


def floor_log2(x):
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** e > x:
        e -= 1
    assert Fraction(2) ** e <= x < Fraction(2) ** (e + 1)
    return e


def f32_bits(x, negative=False):
    """Round a Fraction to binary32 (nearest, ties to even); returns bits."""
    sign = 0x80000000 if (x < 0 or (x == 0 and negative)) else 0
    if x == 0:
        return sign
    m = abs(x)
    q = max(floor_log2(m), -126) - 23
    scaled = m / Fraction(2) ** q
    n = scaled.numerator // scaled.denominator
    r = scaled - n
    if r > HALF or (r == HALF and n % 2 == 1):
        n += 1
    v = n * Fraction(2) ** q
    if v >= Fraction(2) ** 128:
        return sign | 0x7F800000
    if v < Fraction(2) ** -126:
        return sign | int(v / Fraction(2) ** -149)
    e = floor_log2(v)
    return sign | ((e + 127) << 23) | int((v / Fraction(2) ** e - 1) * (1 << 23))


def is_finite(bits):
    return (bits >> 23) & 0xFF != 0xFF


def element(w_bits, s):
    """The E2M1 pattern of Q(w / s) for a binary32 pattern w and a scale s > 0."""
    w = f32_value(w_bits)
    _, raw = nearest(E2M1, abs(w) / s)
    return raw | (8 if w_bits >> 31 else 0)


def mx_block(xs):
    """(scale pattern, element patterns, decoded binary32 patterns)."""
    if not all(is_finite(b) for b in xs):
        return 0xFF, [0] * len(xs), [NAN32] * len(xs)
    a = max(abs(f32_value(b)) for b in xs)
    exponent = 0 if a == 0 else max(-127, min(127, floor_log2(a) - 2))
    x = Fraction(2) ** exponent
    pats = [element(b, x) for b in xs]
    dec = [f32_bits(e2m1_value(p) * x, p & 8 != 0) for p in pats]
    return exponent + 127, pats, dec


def nv_tensor(xs):
    """(global pattern, [(scale pattern, element patterns)], decoded patterns)."""
    chunks = [xs[i : i + 16] for i in range(0, len(xs), 16)]
    if not all(is_finite(b) for b in xs):
        return NAN32, [(0x7F, [0] * len(c)) for c in chunks], [NAN32] * len(xs)
    a = max(abs(f32_value(b)) for b in xs)
    if a == 0:
        g_bits = f32_bits(Fraction(1))
    else:
        g_bits = f32_bits(a / 2688)
        if g_bits == 0:
            g_bits = 1
    g = f32_value(g_bits)
    blocks, dec = [], []
    for c in chunks:
        ab = max(abs(f32_value(b)) for b in c)
        b_val, b_raw = nearest(E4M3, ab / 6 / g)
        if b_val == 0:
            pats = [8 if w >> 31 else 0 for w in c]
        else:
            pats = [element(w, b_val * g) for w in c]
        blocks.append((b_raw, pats))
        dec += [f32_bits(e2m1_value(p) * b_val * g, p & 8 != 0) for p in pats]
    return g_bits, blocks, dec


def random_f32(rng, lo, hi):
    sign = rng.getrandbits(1) << 31
    e = rng.randint(lo, hi)
    return sign | ((e + 127) << 23) | rng.getrandbits(23)


def subnormal(rng):
    return (rng.getrandbits(1) << 31) | rng.randint(1, 0x7FFFFF)


def gaussian_block(rng, n, scale_exp):
    """Bell-shaped values (sum of four uniforms) times 2^scale_exp."""
    out = []
    for _ in range(n):
        u = sum(rng.random() for _ in range(4)) - 2
        out.append(f32_bits(Fraction(u) * Fraction(2) ** scale_exp))
    return out


def special(rng, xs):
    """Sprinkle zeros, negative zeros, repeated maxima and ties into a block."""
    xs = list(xs)
    for _ in range(rng.randint(0, 3)):
        xs[rng.randrange(len(xs))] = rng.choice([0, 0x80000000])
    return xs


def hexes(bits):
    return " ".join("%08x" % b for b in bits)


def pattern_text(pats):
    return "".join("%x" % p for p in pats)


def main():
    rng = random.Random(0x6D69_6372)
    lines = []
    for raw in range(16):
        v = e2m1_value(raw)
        text = "-0" if (v == 0 and raw & 8) else (str(v.numerator) if v.denominator == 1 else "%d/%d" % (v.numerator, v.denominator))
        lines.append("d e2m1 %x %s" % (raw, text))
    for raw in range(256):
        lines.append("d ue8m0 %02x %s" % (raw, "nan" if raw == 255 else str(raw - 127)))

    # Element quotients: random, and exact ties with their binary32 neighbours.
    for _ in range(3000):
        wb = random_f32(rng, -12, 8)
        sb = random_f32(rng, -10, 4) & 0x7FFFFFFF
        lines.append("e %08x %08x %x" % (wb, sb, element(wb, f32_value(sb))))
    grid = sorted(v for v, _ in E2M1)
    for _ in range(600):
        i = rng.randrange(len(grid) - 1)
        mid = (grid[i] + grid[i + 1]) / 2
        s = Fraction(rng.choice([1, 3, 5])) * Fraction(2) ** rng.randint(-12, 4)
        wb = f32_bits(mid * s) | (rng.getrandbits(1) << 31)
        for b in (wb, wb + 1, wb - 1):
            lines.append("e %08x %08x %x" % (b, f32_bits(s), element(b, s)))

    def mx(xs):
        scale, pats, dec = mx_block(xs)
        lines.append("mx %d %s %02x %s %s" % (len(xs), hexes(xs), scale, pattern_text(pats), hexes(dec)))

    def nv(xs):
        g, blocks, dec = nv_tensor(xs)
        body = " ".join("%02x %s" % (s, pattern_text(p)) for s, p in blocks)
        lines.append("nv %d %s %08x %d %s %s" % (len(xs), hexes(xs), g, len(blocks), body, hexes(dec)))

    # MXFP4 blocks.
    for _ in range(300):
        mx(special(rng, gaussian_block(rng, 32, rng.randint(-20, 12))))
    for _ in range(150):
        # One outlier among small values.
        xs = gaussian_block(rng, 32, -6)
        xs[rng.randrange(32)] = random_f32(rng, 0, 6)
        mx(xs)
    for _ in range(150):
        mx([random_f32(rng, -40, 30) for _ in range(rng.randint(1, 32))])
    for _ in range(60):
        # The largest element sweeps one binade: 4 to 8 times the scale.
        top = f32_bits(Fraction(rng.randint(1 << 23, (1 << 24) - 1), 1 << 23) * Fraction(2) ** rng.randint(-5, 5))
        mx([top] + gaussian_block(rng, 15, -3))
    for _ in range(60):
        mx([subnormal(rng) for _ in range(rng.randint(1, 32))])
    for _ in range(40):
        # Near the top of binary32 and near the bottom of the scale range.
        mx([random_f32(rng, 120, 127) for _ in range(8)])
        mx([random_f32(rng, -126, -120) for _ in range(8)])
    for _ in range(80):
        # Exact ties: quarter multiples of the scale under a largest element in [4, 8).
        unit = Fraction(2) ** rng.randint(-20, 20)
        xs = [f32_bits(unit * rng.choice([4, 5, 6, 7]))]
        xs += [f32_bits(unit * Fraction(rng.randint(0, 31), 4), rng.random() < 0.5) | (rng.getrandbits(1) << 31) for _ in range(31)]
        rng.shuffle(xs)
        mx(xs)
    mx([0] * 32)
    mx([0x80000000] * 5)
    mx([0x7F7FFFFF, 0xFF7FFFFF, 0x7F000000])
    mx([1, 0x80000001, 0])
    mx([0x3F800000, 0x7FC00000, 0xBF800000])
    mx([0x7F800000] + [0x3F800000] * 3)
    mx([0xFF800000])

    # NVFP4 tensors.
    for _ in range(200):
        n = rng.choice([16, 32, 48, 64, rng.randint(1, 80)])
        nv(special(rng, gaussian_block(rng, n, rng.randint(-20, 12))))
    for _ in range(150):
        # Blocks at very different magnitudes: small blocks lose precision,
        # the smallest round their scale to zero.
        xs = []
        for _ in range(rng.randint(2, 5)):
            xs += gaussian_block(rng, 16, rng.randint(-30, 0))
        nv(xs)
    for _ in range(100):
        nv([random_f32(rng, -30, 20) for _ in range(rng.randint(1, 70))])
    for _ in range(60):
        # One outlier in an otherwise small tensor.
        xs = gaussian_block(rng, 64, -8)
        xs[rng.randrange(64)] = random_f32(rng, 0, 8)
        nv(xs)
    for _ in range(40):
        nv([subnormal(rng) for _ in range(rng.randint(1, 40))])
        nv([random_f32(rng, 120, 127) for _ in range(rng.randint(1, 40))])
    for _ in range(80):
        # Exact ties: the tensor's largest element is 2688 * 2^j, so g = 2^j;
        # each block's largest is 6 * b * g for an E4M3 value b, and its
        # other elements are quarter multiples of b * g.
        g = Fraction(2) ** rng.randint(-20, 10)
        xs = []
        for i in range(rng.randint(1, 4)):
            b = Fraction(448) if i == 0 else e4m3_value(rng.randint(0x08, 0x7E))
            block = [f32_bits(6 * b * g)]
            block += [f32_bits(b * g * Fraction(rng.randint(0, 24), 4)) | (rng.getrandbits(1) << 31) for _ in range(15)]
            rng.shuffle(block)
            xs += block
        nv(xs)
    nv([0] * 20)
    nv([0x80000000, 0, 0x80000000])
    nv([1])
    nv([1, 0x80000001] + [0] * 20)
    nv([0x7F7FFFFF] + [0x3F800000] * 31)
    nv([0x3F800000] * 16 + [0x7FC00000])
    nv([0xFF800000, 0x3F800000])

    print("# FP4 block-scaling reference vectors: scripts/gen_micro_vectors.py (Fraction, brute-force nearest)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
