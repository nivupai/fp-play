/**
 * FP4 (E2M1) with block scales: MXFP4 and NVFP4, exact.
 *
 * A TypeScript model of the conversions that the Rust runtime defines in
 * `runtime/src/precision/micro.rs` (see that file and
 * `runtime/R7_PROGRESS.md` for the sources and the decisions on cases the
 * sources leave open). Inputs are raw binary32 patterns. Every quotient is
 * an exact BigInt rational and is rounded once, to the nearest value of the
 * target grid by exhaustive comparison, ties to the even pattern,
 * saturating. JavaScript `number` arithmetic is never used to round.
 *
 * - MXFP4 (OCP MX v1.1, expAdj = 0): up to 32 elements, one UE8M0 scale
 *   `2^(floor(log2 absmax) − 2)` clamped to 2^−127 … 2^127; an all-zero
 *   block gets 2^0; a block with a NaN or an infinity gets the NaN scale
 *   0xff and every element +0.
 * - NVFP4: blocks of up to 16 elements with one FP8 E4M3 scale each and one
 *   binary32 scale for the tensor: `g = fl32(absmax ÷ 2688)` (1 for an
 *   all-zero tensor, the smallest subnormal if the quotient rounds to
 *   zero), `b = Q_E4M3((absmax_block ÷ 6) ÷ g)`, element
 *   `Q_E2M1(x ÷ (b · g))`. A NaN or an infinity anywhere gives `g = NaN`,
 *   every block scale 0x7f and every element +0.
 *
 * Only round to nearest, ties to even, is modeled here; the runtime's other
 * rounding modes are not. `src/tests/fp4.test.ts` checks every block and
 * tensor of the runtime's independent Python `Fraction` vectors.
 */

/** A non-negative-denominator rational `n / d`. */
interface Rational {
  n: bigint
  d: bigint
}

export const MX_BLOCK = 32
export const NV_BLOCK = 16
export const CANONICAL_NAN32 = 0x7fc00000

function assertPattern(raw: number, bits: number, what: string): void {
  if (!Number.isInteger(raw) || raw < 0 || raw >= 2 ** bits)
    throw new RangeError(`${what} must be an unsigned ${bits}-bit integer`)
}

/** The raw binary32 pattern of a Number rounded to binary32 (`Math.fround`). */
export function toBinary32Bits(x: number): number {
  const f = new Float32Array(1)
  f[0] = x
  return new Uint32Array(f.buffer)[0]
}

/** The Number equal to a binary32 pattern. */
export function fromBinary32Bits(bits: number): number {
  assertPattern(bits, 32, 'binary32 pattern')
  const u = new Uint32Array(1)
  u[0] = bits
  return new Float32Array(u.buffer)[0]
}

export function isFinite32(bits: number): boolean {
  assertPattern(bits, 32, 'binary32 pattern')
  return ((bits >>> 23) & 0xff) !== 0xff
}

const pow2 = (e: number): Rational =>
  e >= 0 ? { n: 1n << BigInt(e), d: 1n } : { n: 1n, d: 1n << BigInt(-e) }

const mul = (a: Rational, b: Rational): Rational => ({
  n: a.n * b.n,
  d: a.d * b.d,
})
const div = (a: Rational, b: Rational): Rational => ({
  n: a.n * b.d,
  d: a.d * b.n,
})
/** Sign of `a − b` for non-negative rationals. */
const compare = (a: Rational, b: Rational): number => {
  const l = a.n * b.d
  const r = b.n * a.d
  return l < r ? -1 : l > r ? 1 : 0
}
const fromInt = (n: number): Rational => ({ n: BigInt(n), d: 1n })

/** The magnitude of a finite binary32 pattern, exactly. */
function magnitude32(bits: number): Rational {
  const field = (bits >>> 23) & 0xff
  const frac = bits & 0x7fffff
  return field === 0
    ? mul(fromInt(frac), pow2(-149))
    : mul(fromInt(frac + 0x800000), pow2(field - 150))
}

const isNegative32 = (bits: number): boolean => bits >>> 31 === 1

/** floor(log2 x) of a positive rational. */
function floorLog2(x: Rational): number {
  let e = x.n.toString(2).length - x.d.toString(2).length
  if (compare(pow2(e), x) > 0) e -= 1
  return e
}

/** The eight non-negative E2M1 values, indexed by the low three pattern bits. */
export const E2M1_MAGNITUDES = [0, 0.5, 1, 1.5, 2, 3, 4, 6] as const

/** The value of an E2M1 pattern (0…15); pattern 8 is −0. */
export function decodeE2M1(raw: number): number {
  assertPattern(raw, 4, 'E2M1 pattern')
  const m = E2M1_MAGNITUDES[raw & 7]
  return raw & 8 ? -m : m
}

/** The value of a UE8M0 pattern: `2^(raw − 127)`, NaN for 0xff. */
export function decodeUE8M0(raw: number): number {
  assertPattern(raw, 8, 'UE8M0 pattern')
  return raw === 0xff ? Number.NaN : 2 ** (raw - 127)
}

/** The value of an FP8 E4M3 pattern (no infinities; 0x7f and 0xff are NaN). */
export function decodeE4M3(raw: number): number {
  assertPattern(raw, 8, 'E4M3 pattern')
  const sign = raw & 0x80 ? -1 : 1
  const field = (raw >> 3) & 15
  const frac = raw & 7
  if (field === 15 && frac === 7) return Number.NaN
  return field === 0
    ? sign * (frac / 8) * 2 ** -6
    : sign * (1 + frac / 8) * 2 ** (field - 7)
}

interface GridValue {
  value: Rational
  raw: number
}

/** A dyadic Number (a few significant bits) as an exact rational. */
function dyadic(x: number): Rational {
  let d = 1n
  let v = x
  while (!Number.isInteger(v)) {
    v *= 2
    d *= 2n
  }
  return { n: BigInt(v), d }
}

const E2M1_GRID: GridValue[] = E2M1_MAGNITUDES.map((v, raw) => ({
  value: dyadic(v),
  raw,
}))
const E4M3_GRID: GridValue[] = Array.from({ length: 0x7f }, (_, raw) => ({
  value: dyadic(decodeE4M3(raw)),
  raw,
}))

/** The grid value nearest to `q ≥ 0`, ties to the even pattern; saturates. */
function nearest(grid: GridValue[], q: Rational): GridValue {
  let best = grid[0]
  let bestDistance: Rational | null = null
  for (const g of grid) {
    // |q − g| as a rational with a positive denominator.
    const diff = q.n * g.value.d - g.value.n * q.d
    const distance = { n: diff < 0n ? -diff : diff, d: q.d * g.value.d }
    const order = bestDistance === null ? -1 : compare(distance, bestDistance)
    if (order < 0 || (order === 0 && (g.raw & 1) < (best.raw & 1))) {
      best = g
      bestDistance = distance
    }
  }
  return best
}

/** `x` rounded once to binary32 (nearest, ties to even) as a raw pattern. */
function roundToBinary32(x: Rational, negative: boolean): number {
  const sign = negative ? 0x80000000 : 0
  if (x.n === 0n) return sign >>> 0
  const q = Math.max(floorLog2(x), -126) - 23
  const scaled = div(x, pow2(q))
  let n = scaled.n / scaled.d
  const twiceRemainder = 2n * (scaled.n % scaled.d)
  if (
    twiceRemainder > scaled.d ||
    (twiceRemainder === scaled.d && n % 2n === 1n)
  )
    n += 1n
  // n · 2^q, with n at most 2^24.
  if (n >= 1n << 24n) {
    // Carry into the next binade (n is exactly 2^24).
    if (q + 24 > 127) return (sign | 0x7f800000) >>> 0
    return (sign | ((q + 24 + 127) << 23)) >>> 0
  }
  if (n < 1n << 23n) return (sign | Number(n)) >>> 0 // subnormal (q = −149)
  if (q + 23 > 127) return (sign | 0x7f800000) >>> 0
  return (sign | ((q + 23 + 127) << 23) | Number(n - (1n << 23n))) >>> 0
}

function absMax(bits: readonly number[]): Rational {
  let best: Rational = { n: 0n, d: 1n }
  for (const b of bits) {
    const m = magnitude32(b)
    if (compare(m, best) > 0) best = m
  }
  return best
}

function elementPattern(bits: number, scale: Rational): number {
  const g = nearest(E2M1_GRID, div(magnitude32(bits), scale))
  return g.raw | (isNegative32(bits) ? 8 : 0)
}

export interface MxBlock {
  /** UE8M0 pattern; 0xff when the block holds a NaN or an infinity. */
  scale: number
  /** E2M1 patterns, one per element. */
  elements: number[]
  /** Each element decoded to binary32 (canonical NaN for a NaN block). */
  decoded: number[]
}

/** Convert 1–32 binary32 patterns to one MXFP4 block. */
export function mxBlock(bits: readonly number[]): MxBlock {
  if (bits.length < 1 || bits.length > MX_BLOCK)
    throw new RangeError('an MXFP4 block holds 1 to 32 elements')
  bits.forEach((b) => assertPattern(b, 32, 'binary32 pattern'))
  if (!bits.every(isFinite32))
    return {
      scale: 0xff,
      elements: bits.map(() => 0),
      decoded: bits.map(() => CANONICAL_NAN32),
    }
  const a = absMax(bits)
  const exponent =
    a.n === 0n ? 0 : Math.max(-127, Math.min(127, floorLog2(a) - 2))
  const scale = pow2(exponent)
  const elements = bits.map((b) => elementPattern(b, scale))
  return {
    scale: exponent + 127,
    elements,
    decoded: elements.map((p) =>
      roundToBinary32(mul(E2M1_GRID[p & 7].value, scale), (p & 8) !== 0),
    ),
  }
}

export interface NvBlock {
  /** FP8 E4M3 pattern; 0x7f (NaN) when the tensor holds a NaN or an infinity. */
  scale: number
  elements: number[]
}

export interface NvTensor {
  /** The binary32 tensor scale as a raw pattern. */
  global: number
  blocks: NvBlock[]
  decoded: number[]
}

/** Convert binary32 patterns to one NVFP4 tensor (blocks of 16, the last may be short). */
export function nvTensor(bits: readonly number[]): NvTensor {
  if (bits.length < 1) throw new RangeError('an NVFP4 tensor is not empty')
  bits.forEach((b) => assertPattern(b, 32, 'binary32 pattern'))
  const chunks: number[][] = []
  for (let i = 0; i < bits.length; i += NV_BLOCK)
    chunks.push(bits.slice(i, i + NV_BLOCK))
  if (!bits.every(isFinite32))
    return {
      global: CANONICAL_NAN32,
      blocks: chunks.map((c) => ({ scale: 0x7f, elements: c.map(() => 0) })),
      decoded: bits.map(() => CANONICAL_NAN32),
    }
  const a = absMax(bits)
  let global = 0x3f800000
  if (a.n !== 0n) {
    global = roundToBinary32(div(a, fromInt(2688)), false)
    if (global === 0) global = 1
  }
  const g = magnitude32(global)
  const blocks: NvBlock[] = []
  const decoded: number[] = []
  for (const c of chunks) {
    const b = nearest(E4M3_GRID, div(div(absMax(c), fromInt(6)), g))
    const elements =
      b.value.n === 0n
        ? c.map((w) => (isNegative32(w) ? 8 : 0))
        : c.map((w) => elementPattern(w, mul(b.value, g)))
    blocks.push({ scale: b.raw, elements })
    for (const p of elements)
      decoded.push(
        roundToBinary32(
          mul(mul(E2M1_GRID[p & 7].value, b.value), g),
          (p & 8) !== 0,
        ),
      )
  }
  return { global, blocks, decoded }
}

/** Stored bits for `n` elements: 4 each, 8 per block, 32 more for an NVFP4 tensor. */
export function storedBits(format: 'mxfp4' | 'nvfp4', n: number): number {
  const block = format === 'mxfp4' ? MX_BLOCK : NV_BLOCK
  return 4 * n + 8 * Math.ceil(n / block) + (format === 'nvfp4' ? 32 : 0)
}
