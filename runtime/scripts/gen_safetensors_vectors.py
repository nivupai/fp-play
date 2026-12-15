#!/usr/bin/env python3
"""Independent `.safetensors` files for the reader (R8).

Standard library only (`struct`, `json`); shares no code with the Rust
crate. Each valid file is written here byte by byte, and every float
tensor's expected binary32 patterns are computed here: F32 verbatim, F16
through struct's `e` format, BF16 as the top half of a binary32, F64 by
struct's round-to-nearest conversion to `f`.

Output (tests/vectors/safetensors.txt), one record per line:

  ok <file> <hex>                      a valid file
  t <file> <tensor> <dtype> <dims> <f32 hex>...
                                       a float tensor (dims joined by x,
                                       "-" for a scalar)
  skip <file> <tensor> <dtype>         a non-float tensor
  bad <reason> <hex>                   a file that must be rejected

Usage: python3 -I scripts/gen_safetensors_vectors.py > tests/vectors/safetensors.txt
"""

import json
import random
import struct

SIZES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
         "I32": 4, "U32": 4, "F32": 4, "F64": 8, "I64": 8, "U64": 8}


def build(header, data, pad=True):
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if pad:
        text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + data


def f32_of(dtype, raw):
    """The binary32 patterns of a tensor's raw little-endian bytes."""
    if dtype == "F32":
        return list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    if dtype == "BF16":
        return [b << 16 for b in struct.unpack("<%dH" % (len(raw) // 2), raw)]
    if dtype == "F16":
        values = struct.unpack("<%de" % (len(raw) // 2), raw)
    else:
        values = struct.unpack("<%dd" % (len(raw) // 8), raw)
    return [struct.unpack("<I", struct.pack("<f", v))[0] for v in values]


def count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def main():
    rng = random.Random(0x7361_6665)
    lines = []

    def valid(name, tensors, metadata=None, order=None, pad=True):
        """tensors: [(tensor name, dtype, shape, raw bytes)] in data order."""
        header = {}
        if metadata is not None:
            header["__metadata__"] = metadata
        at = 0
        entries = []
        for tname, dtype, shape, raw in tensors:
            assert len(raw) == count(shape) * SIZES[dtype]
            entries.append((tname, {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(raw)]}))
            at += len(raw)
        for i in order or range(len(entries)):
            header[entries[i][0]] = entries[i][1]
        blob = build(header, b"".join(t[3] for t in tensors), pad)
        lines.append("ok %s %s" % (name, blob.hex()))
        for tname, dtype, shape, raw in tensors:
            if dtype in ("F16", "BF16", "F32", "F64"):
                dims = "x".join(str(d) for d in shape) or "-"
                lines.append("t %s %s %s %s %s" % (name, tname, dtype, dims, " ".join("%08x" % b for b in f32_of(dtype, raw))))
            else:
                lines.append("skip %s %s %s" % (name, tname, dtype))
        return blob

    def bell():
        # A bell-shaped value from uniform draws only: the library's normal
        # generator goes through the platform's math functions and is not
        # reproducible across machines.
        return sum(rng.random() for _ in range(4)) - 2

    def randf32(n):
        return b"".join(struct.pack("<f", bell()) for _ in range(n))

    def rand_f16(n):
        return b"".join(struct.pack("<H", (rng.getrandbits(1) << 15) | (rng.randint(0, 30) << 10) | rng.getrandbits(10)) for _ in range(n))

    def rand_bf16(n):
        return b"".join(struct.pack("<H", (rng.getrandbits(1) << 15) | (rng.randint(0, 254) << 7) | rng.getrandbits(7)) for _ in range(n))

    def rand_f64(n):
        return b"".join(struct.pack("<d", bell() * 2.0 ** rng.randint(-40, 40)) for _ in range(n))

    base = valid("f32", [("w", "F32", [3, 4], randf32(12)), ("b", "F32", [4], randf32(4))])
    valid("mixed", [
        ("half", "F16", [2, 5], rand_f16(10)),
        ("brain", "BF16", [4, 3], rand_bf16(12)),
        ("double", "F64", [2, 2, 2], rand_f64(8)),
        ("ids", "I64", [3], struct.pack("<3q", 1, -2, 3)),
        ("mask", "BOOL", [5], bytes([1, 0, 1, 1, 0])),
        ("scalar", "F32", [], struct.pack("<f", 0.5)),
    ], metadata={"format": "pt", "note": "é \"quoted\" \\ back"})
    # Header order differs from data order; no padding; an empty tensor.
    valid("reordered", [
        ("first", "F32", [2, 2], randf32(4)),
        ("empty", "F32", [0, 7], b""),
        ("second", "BF16", [1, 6], rand_bf16(6)),
        ("third", "U8", [3], bytes([7, 8, 9])),
    ], order=[2, 0, 3, 1], pad=False)
    # Special values: signed zeros, subnormals, extremes, infinities and NaNs.
    valid("special", [
        ("f32", "F32", [2, 4], struct.pack("<8I", 0, 0x80000000, 1, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC01234)),
        ("f16", "F16", [2, 5], struct.pack("<10H", 0, 0x8000, 1, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x3C00)),
        ("bf16", "BF16", [2, 4], struct.pack("<8H", 0, 0x8000, 1, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0, 0x3F80)),
        ("f64", "F64", [2, 4], struct.pack("<8d", 0.0, -0.0, 1.0 + 2.0 ** -24, 1.0 + 2.0 ** -23 + 2.0 ** -24, 5e-324, 1e-46, 3.0e38, -2.5)),
    ])
    for i in range(12):
        tensors = []
        for j in range(rng.randint(1, 5)):
            dtype = rng.choice(["F32", "F32", "F16", "BF16", "F64", "I32", "U16"])
            shape = [rng.randint(1, 5) for _ in range(rng.randint(1, 3))]
            n = count(shape)
            raw = {"F32": randf32, "F16": rand_f16, "BF16": rand_bf16, "F64": rand_f64}.get(
                dtype, lambda k, d=dtype: bytes(rng.getrandbits(8) for _ in range(k * SIZES[d])))(n)
            tensors.append(("t%d.%d" % (i, j), dtype, shape, raw))
        valid("random%d" % i, tensors)

    def bad(reason, blob):
        lines.append("bad %s %s" % (reason, blob.hex()))

    data = randf32(6)
    good = {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}

    def variant(**change):
        entry = dict(good)
        entry.update(change)
        return build({"w": entry}, data)

    bad("shorter-than-8-bytes", b"\x01\x02\x03")
    bad("empty-file", b"")
    bad("header-length-past-the-end", struct.pack("<Q", len(base)) + base[8:])
    bad("header-length-above-100MB", struct.pack("<Q", 100_000_001) + base[8:])
    bad("header-is-not-json", struct.pack("<Q", 8) + b"{not json" [:8] + data)
    bad("header-is-an-array", struct.pack("<Q", 8) + b"[]      " + data)
    bad("header-starts-with-a-space", struct.pack("<Q", 8) + b" {}     ")
    bad("header-is-not-utf8", struct.pack("<Q", 8) + b'{"\xff":1}')
    bad("unknown-dtype", variant(dtype="F128"))
    bad("lowercase-dtype", variant(dtype="f32"))
    bad("size-does-not-match-shape", variant(shape=[2, 4]))
    bad("offsets-past-the-data", variant(data_offsets=[0, 32], shape=[2, 4]))
    bad("begin-after-end", variant(data_offsets=[24, 0]))
    bad("negative-dimension", variant(shape=[-2, -3]))
    bad("fractional-offset", variant(data_offsets=[0, 24.0]))
    bad("missing-shape", build({"w": {"dtype": "F32", "data_offsets": [0, 24]}}, data))
    bad("missing-dtype", build({"w": {"shape": [2, 3], "data_offsets": [0, 24]}}, data))
    bad("three-offsets", variant(data_offsets=[0, 24, 24]))
    bad("tensor-is-not-an-object", build({"w": [1, 2, 3]}, data))
    bad("metadata-value-is-not-a-string", build({"__metadata__": {"n": 1}, "w": good}, data))
    bad("unindexed-trailing-bytes", build({"w": good}, data + b"\x00" * 4))
    bad("gap-between-tensors", build({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                                      "b": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}}, data))
    bad("overlapping-tensors", build({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                                      "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}}, data))
    bad("data-does-not-start-at-zero", build({"a": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}}, data))
    dup = b'{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}'
    dup += b" " * (-len(dup) % 8)
    bad("duplicate-tensor-name", struct.pack("<Q", len(dup)) + dup + data)
    huge = build({"w": {"dtype": "F64", "shape": [1 << 62, 1 << 62], "data_offsets": [0, 24]}}, data)
    bad("element-count-overflows", huge)

    print("# .safetensors reference files: scripts/gen_safetensors_vectors.py (struct, json)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
