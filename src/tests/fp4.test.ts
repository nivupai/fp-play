import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import {
  CANONICAL_NAN32,
  decodeE2M1,
  decodeE4M3,
  decodeUE8M0,
  fromBinary32Bits,
  mxBlock,
  nvTensor,
  storedBits,
  toBinary32Bits,
} from '../lib/microscaling/fp4'

/*
 * The reference is the runtime's independent Python `Fraction` generator
 * (runtime/scripts/gen_micro_vectors.py); the file is read from disk by the
 * test and is not bundled into the app.
 */
const lines = readFileSync(
  resolve(process.cwd(), 'runtime/tests/vectors/micro.txt'),
  'utf8',
).split('\n')
const records = (kind: string) =>
  lines.filter((l) => l.startsWith(`${kind} `)).map((l) => l.split(/\s+/))
const hex = (s: string) => Number.parseInt(s, 16)
const patterns = (s: string) => [...s].map((c) => Number.parseInt(c, 16))
const isNaN32 = (b: number) =>
  ((b >>> 23) & 0xff) === 0xff && (b & 0x7fffff) !== 0
const sameBits = (got: number[], want: number[]) =>
  got.length === want.length &&
  got.every((g, i) => g === want[i] || (isNaN32(g) && isNaN32(want[i])))

describe('FP4 E2M1 and its scales', () => {
  it('decodes all 16 E2M1 patterns as the independent table', () => {
    const table = lines.filter((l) => l.startsWith('d e2m1 '))
    expect(table).toHaveLength(16)
    for (const line of table) {
      const [, , raw, text] = line.split(' ')
      const [n, d] = text.split('/')
      const want = d ? Number(n) / Number(d) : Number(n)
      expect(Object.is(decodeE2M1(hex(raw)), want), line).toBe(true)
    }
    expect(Object.is(decodeE2M1(8), -0)).toBe(true)
  })

  it('decodes all 256 UE8M0 patterns as the independent table', () => {
    const table = lines.filter((l) => l.startsWith('d ue8m0 '))
    expect(table).toHaveLength(256)
    for (const line of table) {
      const [, , raw, text] = line.split(' ')
      const got = decodeUE8M0(hex(raw))
      if (text === 'nan') expect(got).toBeNaN()
      else expect(got).toBe(2 ** Number(text))
    }
  })

  it('decodes E4M3 boundary patterns from the format definition', () => {
    expect(decodeE4M3(0x00)).toBe(0)
    expect(decodeE4M3(0x01)).toBe(2 ** -9)
    expect(decodeE4M3(0x08)).toBe(2 ** -6)
    expect(decodeE4M3(0x38)).toBe(1)
    expect(decodeE4M3(0x7e)).toBe(448)
    expect(decodeE4M3(0xfe)).toBe(-448)
    expect(decodeE4M3(0x7f)).toBeNaN()
  })

  it('rejects values that are not patterns instead of masking them', () => {
    expect(() => decodeE2M1(16)).toThrow(RangeError)
    expect(() => decodeE2M1(1.5)).toThrow(RangeError)
    expect(() => decodeUE8M0(-1)).toThrow(RangeError)
    expect(() => mxBlock([])).toThrow(RangeError)
    expect(() => mxBlock(new Array<number>(33).fill(0))).toThrow(RangeError)
    expect(() => mxBlock([2 ** 32])).toThrow(RangeError)
    expect(() => nvTensor([])).toThrow(RangeError)
  })

  it('converts Numbers to binary32 patterns and back', () => {
    expect(toBinary32Bits(1)).toBe(0x3f800000)
    expect(toBinary32Bits(-0)).toBe(0x80000000)
    expect(toBinary32Bits(0.1)).toBe(0x3dcccccd)
    expect(fromBinary32Bits(0x3dcccccd)).toBe(Math.fround(0.1))
    expect(toBinary32Bits(1e40)).toBe(0x7f800000)
  })
})

describe('MXFP4 blocks against the Python Fraction vectors', () => {
  const mx = records('mx')
  it('matches the scale, every element pattern and every decoded value', () => {
    expect(mx).toHaveLength(887)
    for (const f of mx) {
      const k = Number(f[1])
      const block = mxBlock(f.slice(2, 2 + k).map(hex))
      const label = f.slice(0, 6).join(' ')
      expect(block.scale, label).toBe(hex(f[2 + k]))
      expect(block.elements, label).toEqual(patterns(f[3 + k]))
      expect(
        sameBits(block.decoded, f.slice(4 + k, 4 + 2 * k).map(hex)),
        label,
      ).toBe(true)
    }
  }, 30_000)

  it('follows the stated policies for zero and non-finite blocks', () => {
    expect(mxBlock([0, 0x80000000])).toEqual({
      scale: 127,
      elements: [0, 8],
      decoded: [0, 0x80000000],
    })
    const nan = mxBlock([0x3f800000, 0x7fc00000])
    expect(nan.scale).toBe(0xff)
    expect(nan.elements).toEqual([0, 0])
    expect(nan.decoded).toEqual([CANONICAL_NAN32, CANONICAL_NAN32])
    // 7 lies in [4, 8) scales and saturates to 6: the format's rule.
    expect(mxBlock([toBinary32Bits(7)]).elements).toEqual([7])
  })
})

describe('NVFP4 tensors against the Python Fraction vectors', () => {
  const nv = records('nv')
  it('matches the tensor scale, block scales, patterns and decoded values', () => {
    expect(nv).toHaveLength(677)
    for (const f of nv) {
      const n = Number(f[1])
      const t = nvTensor(f.slice(2, 2 + n).map(hex))
      const label = f.slice(0, 5).join(' ')
      const blocks = Number(f[3 + n])
      expect(sameBits([t.global], [hex(f[2 + n])]), label).toBe(true)
      expect(t.blocks, label).toHaveLength(blocks)
      t.blocks.forEach((b, i) => {
        expect(b.scale, label).toBe(hex(f[4 + n + 2 * i]))
        expect(b.elements, label).toEqual(patterns(f[5 + n + 2 * i]))
      })
      const at = 4 + n + 2 * blocks
      expect(sameBits(t.decoded, f.slice(at, at + n).map(hex)), label).toBe(
        true,
      )
    }
  }, 60_000)

  it('counts stored bits as the formats define them', () => {
    expect(storedBits('mxfp4', 32)).toBe(136)
    expect(storedBits('mxfp4', 33)).toBe(4 * 33 + 16)
    expect(storedBits('nvfp4', 32)).toBe(4 * 32 + 16 + 32)
  })
})
