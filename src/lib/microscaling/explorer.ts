/**
 * Presentation for the block explorer: parsing typed values, the examples,
 * and a per-element analysis of one MXFP4 block or one NVFP4 tensor. The
 * conversions themselves are in `fp4.ts`; nothing here rounds to a format.
 *
 * Typed decimal text is parsed to a binary64 Number and then rounded to
 * binary32 (`Math.fround`); the formats are defined on binary32 inputs. A
 * value beyond binary32's range therefore becomes an infinity, which makes
 * the whole block (or tensor) NaN, as the conversion specifies.
 *
 * The error figures (per-element error, relative RMS error) are binary64
 * estimates of exact differences, for display only.
 */
import {
  decodeE2M1,
  decodeE4M3,
  decodeUE8M0,
  fromBinary32Bits,
  MX_BLOCK,
  mxBlock,
  NV_BLOCK,
  nvTensor,
  storedBits,
  toBinary32Bits,
} from './fp4'

export type BlockFormat = 'mxfp4' | 'nvfp4'

export const MAX_VALUES = 32

export const formatNames: Record<BlockFormat, string> = {
  mxfp4: 'MXFP4 (one block of up to 32, power-of-two scale)',
  nvfp4: 'NVFP4 (blocks of 16, FP8 scale per block, binary32 tensor scale)',
}

export type Parsed =
  { ok: true; values: number[] } | { ok: false; error: string }

const SPECIAL: Record<string, number> = {
  nan: Number.NaN,
  inf: Number.POSITIVE_INFINITY,
  '+inf': Number.POSITIVE_INFINITY,
  '-inf': Number.NEGATIVE_INFINITY,
  infinity: Number.POSITIVE_INFINITY,
  '+infinity': Number.POSITIVE_INFINITY,
  '-infinity': Number.NEGATIVE_INFINITY,
}

/**
 * 1–32 values separated by commas, semicolons or whitespace. Each is a
 * decimal Number literal (`-0`, `1e-3`, …) or one of `nan`, `inf`, `-inf`.
 * Hexadecimal, binary and empty input are rejected.
 */
export function parseValues(text: string): Parsed {
  const tokens = text.split(/[\s,;]+/).filter((t) => t !== '')
  if (tokens.length === 0)
    return { ok: false, error: 'Enter at least one value.' }
  if (tokens.length > MAX_VALUES)
    return {
      ok: false,
      error: `Enter at most ${MAX_VALUES} values (${tokens.length} given).`,
    }
  const values: number[] = []
  for (const t of tokens) {
    const special = SPECIAL[t.toLowerCase()]
    if (special !== undefined) {
      values.push(special)
      continue
    }
    if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t))
      return { ok: false, error: `“${t}” is not a decimal number.` }
    values.push(Number(t))
  }
  return { ok: true, values }
}

export interface Example {
  id: string
  title: string
  format: BlockFormat
  text: string
  /** What the example shows and what to expect. */
  phenomenon: string
}

/** 32 bell-shaped values (fixed; standard deviation near 1). */
const BELL =
  '0.42, -1.13, 0.08, 1.71, -0.56, 0.93, -0.27, 0.64, -1.48, 0.31, 1.05, -0.74, 0.19, -0.02, 2.24, -0.88, ' +
  '0.57, -0.35, 1.36, -1.92, 0.11, 0.79, -0.61, 0.23, -1.27, 0.48, 0.97, -0.15, 1.58, -0.43, 0.05, -1.04'

export const examples: Example[] = [
  {
    id: 'bell',
    title: 'Bell-shaped block',
    format: 'mxfp4',
    text: BELL,
    phenomenon:
      'A typical block of weights. The largest magnitude, 2.24, sets the scale 2^−1, so elements are multiples of 0.25 up to 1, then 1.5, 2 and 3.',
  },
  {
    id: 'outlier',
    title: 'One outlier',
    format: 'mxfp4',
    text: BELL.replace('0.42', '64'),
    phenomenon:
      'The same block with its first value replaced by 64. The scale becomes 2^4 = 16, the smallest non-zero stored magnitude is 8, and every other element is stored as zero. In NVFP4 the second block of 16 keeps its own scale.',
  },
  {
    id: 'ties',
    title: 'Halfway ties and saturation',
    format: 'mxfp4',
    text: '0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 7, -0.25, -7, 4',
    phenomenon:
      'With the scale 2^0 these lie exactly halfway between two FP4 values. Ties go to the pattern with an even last bit: 0.25 → 0, 0.75 → 1, 1.25 → 1, 2.5 → 2, 5 → 4. 7 is the largest element and still saturates to 6.',
  },
  {
    id: 'two-scales',
    title: 'Two blocks, two magnitudes',
    format: 'nvfp4',
    text:
      '1.2, -0.8, 2.1, 0.4, -1.6, 0.9, -0.3, 1.1, 0.7, -2.4, 0.2, 1.5, -1.0, 0.6, -0.5, 1.9, ' +
      '0.012, -0.008, 0.021, 0.004, -0.016, 0.009, -0.003, 0.011, 0.007, -0.024, 0.002, 0.015, -0.010, 0.006, -0.005, 0.019',
    phenomenon:
      'The second sixteen values are a hundred times smaller. NVFP4 gives each block of 16 its own FP8 scale, so both keep their shape; switch to MXFP4 and the small half is stored as zeros.',
  },
  {
    id: 'nan',
    title: 'A NaN in the block',
    format: 'mxfp4',
    text: '1, 2, nan, 4',
    phenomenon:
      'FP4 has no NaN or infinity. This project stores the NaN scale and +0 elements, so the whole block decodes as NaN; the MX specification leaves this case to the implementation.',
  },
]

export interface ScaleInfo {
  block: number
  /** Raw scale pattern (UE8M0 or E4M3). */
  pattern: number
  value: number
  text: string
}

export interface ElementRow {
  index: number
  block: number
  inputBits: number
  input: number
  /** E2M1 pattern 0…15. */
  pattern: number
  element: number
  storedBits: number
  stored: number
  /** stored − input (binary64 estimate; NaN when either is not finite). */
  error: number
  /** A non-zero input stored as zero. */
  zeroed: boolean
  /** |input| above 6 times its scale: stored at the largest magnitude. */
  saturated: boolean
}

export interface Analysis {
  format: BlockFormat
  rows: ElementRow[]
  scales: ScaleInfo[]
  /** NVFP4 only: the binary32 tensor scale. */
  global: { bits: number; value: number } | null
  /** The block or tensor holds a NaN or an infinity and decodes as NaN. */
  nonFinite: boolean
  /** sqrt(Σ error² ÷ Σ input²), or null when undefined. */
  relativeRms: number | null
  zeroed: number
  saturated: number
  storedBits: number
}

function power(exponent: number): string {
  return `2^${exponent < 0 ? '−' : ''}${Math.abs(exponent)}`
}

/** Convert `values` (each first rounded to binary32) and describe every element. */
export function analyze(format: BlockFormat, values: number[]): Analysis {
  if (values.length < 1 || values.length > MAX_VALUES)
    throw new RangeError(`expected 1 to ${MAX_VALUES} values`)
  const bits = values.map(toBinary32Bits)
  let patterns: number[]
  let decoded: number[]
  let scales: ScaleInfo[]
  let limit: number[]
  let global: Analysis['global'] = null
  let block: number
  if (format === 'mxfp4') {
    block = MX_BLOCK
    const b = mxBlock(bits)
    const value = decodeUE8M0(b.scale)
    patterns = b.elements
    decoded = b.decoded
    scales = [
      {
        block: 0,
        pattern: b.scale,
        value,
        text: b.scale === 0xff ? 'NaN' : power(b.scale - 127),
      },
    ]
    limit = bits.map(() => 6 * value)
  } else {
    block = NV_BLOCK
    const t = nvTensor(bits)
    const g = fromBinary32Bits(t.global)
    global = { bits: t.global, value: g }
    patterns = t.blocks.flatMap((b) => b.elements)
    decoded = t.decoded
    scales = t.blocks.map((b, i) => {
      const value = decodeE4M3(b.scale)
      return {
        block: i,
        pattern: b.scale,
        value,
        text: Number.isNaN(value) ? 'NaN' : String(value),
      }
    })
    // 6 · b has at most six significant bits: its product with g is exact.
    limit = bits.map((_, i) => 6 * scales[Math.floor(i / block)].value * g)
  }
  const rows: ElementRow[] = bits.map((inputBits, i) => {
    const input = fromBinary32Bits(inputBits)
    const stored = fromBinary32Bits(decoded[i])
    return {
      index: i,
      block: Math.floor(i / block),
      inputBits,
      input,
      pattern: patterns[i],
      element: decodeE2M1(patterns[i]),
      storedBits: decoded[i],
      stored,
      error: stored - input,
      zeroed: input !== 0 && stored === 0,
      saturated: Math.abs(input) > limit[i],
    }
  })
  const nonFinite = values.some((v) => !Number.isFinite(Math.fround(v)))
  let relativeRms: number | null = null
  if (!nonFinite) {
    const sumSq = rows.reduce((s, r) => s + r.input * r.input, 0)
    const sumErr = rows.reduce((s, r) => s + r.error * r.error, 0)
    relativeRms = sumSq === 0 ? null : Math.sqrt(sumErr / sumSq)
  }
  return {
    format,
    rows,
    scales,
    global,
    nonFinite,
    relativeRms,
    zeroed: nonFinite ? 0 : rows.filter((r) => r.zeroed).length,
    saturated: nonFinite ? 0 : rows.filter((r) => r.saturated).length,
    storedBits: storedBits(format, values.length),
  }
}

export const hex32 = (bits: number): string =>
  `0x${bits.toString(16).padStart(8, '0')}`

export const hex8 = (bits: number): string =>
  `0x${bits.toString(16).padStart(2, '0')}`

/** An E2M1 pattern as its three fields: sign, exponent, fraction. */
export function patternFields(pattern: number): {
  sign: string
  exponent: string
  fraction: string
} {
  const b = pattern.toString(2).padStart(4, '0')
  return { sign: b[0], exponent: b.slice(1, 3), fraction: b[3] }
}

/** A Number as text, keeping the sign of zero visible. */
export function numberText(x: number): string {
  if (Number.isNaN(x)) return 'NaN'
  if (Object.is(x, -0)) return '−0'
  return String(x).replace('-', '−')
}
