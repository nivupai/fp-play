import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import axe from 'axe-core'
import { afterEach, describe, expect, it } from 'vitest'
import { BlockExplorer } from '../components/microscaling/BlockExplorer'
import { MicroscalingEntry } from '../components/microscaling/MicroscalingEntry'
import { PrecisionWorkspace } from '../components/runtime/PrecisionWorkspace'
import {
  analyze,
  examples,
  numberText,
  parseValues,
  patternFields,
} from '../lib/microscaling/explorer'

afterEach(() => window.history.replaceState(null, '', '#main'))

const elements = () => screen.getByRole('table', { name: /Every element/ })
const scales = () =>
  screen.getByRole('table', {
    name: /^The (block’s UE8M0|binary32 tensor) scale/,
  })
const row = (n: number) => within(elements()).getAllByRole('row')[n]

describe('block explorer value parsing', () => {
  it('accepts decimals, signed zero and the named special values', () => {
    const p = parseValues('1, -0  2.5e-1;nan\n-inf .5')
    expect(p.ok).toBe(true)
    if (!p.ok) return
    expect(p.values.slice(0, 3)).toEqual([1, -0, 0.25])
    expect(Object.is(p.values[1], -0)).toBe(true)
    expect(p.values[3]).toBeNaN()
    expect(p.values[4]).toBe(Number.NEGATIVE_INFINITY)
    expect(p.values[5]).toBe(0.5)
  })

  it('rejects empty, oversized and non-decimal input with a reason', () => {
    expect(parseValues('  ')).toEqual({
      ok: false,
      error: 'Enter at least one value.',
    })
    const many = parseValues(new Array(33).fill('1').join(','))
    expect(many.ok).toBe(false)
    for (const bad of ['0x10', '1e', 'abc', '1..2', '--1'])
      expect(parseValues(bad).ok, bad).toBe(false)
  })

  it('every example parses and states what it shows', () => {
    for (const e of examples) {
      expect(parseValues(e.text).ok, e.id).toBe(true)
      expect(e.phenomenon.length).toBeGreaterThan(40)
    }
  })
})

describe('block explorer analysis (hand-derived expectations)', () => {
  it('stores a block with largest magnitude 7 at scale 2^0 with ties to even', () => {
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5 are exact midpoints of the FP4
    // grid 0, 0.5, 1, 1.5, 2, 3, 4, 6; 7 saturates to 6.
    const a = analyze('mxfp4', [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 7, -7])
    expect(a.scales[0]).toMatchObject({ pattern: 127, value: 1, text: '2^0' })
    expect(a.rows.map((r) => r.stored)).toEqual([0, 1, 1, 2, 2, 4, 4, 6, -6])
    expect(a.rows.map((r) => r.pattern)).toEqual([0, 2, 2, 4, 4, 6, 6, 7, 15])
    expect(a.saturated).toBe(2)
    expect(a.zeroed).toBe(1)
    expect(a.storedBits).toBe(4 * 9 + 8)
  })

  it('zeroes the rest of an MXFP4 block under a large outlier', () => {
    const a = analyze('mxfp4', [64, 1, -2, 3.9, 0])
    // floor(log2 64) − 2 = 4: scale 16, smallest non-zero magnitude 8.
    expect(a.scales[0].text).toBe('2^4')
    expect(a.rows.map((r) => r.stored)).toEqual([64, 0, -0, 0, 0])
    expect(Object.is(a.rows[2].stored, -0)).toBe(true)
    expect(a.zeroed).toBe(3)
    expect(a.relativeRms).toBeGreaterThan(0)
  })

  it('gives each NVFP4 block of 16 its own scale', () => {
    const big = new Array<number>(16).fill(6)
    const small = new Array<number>(16).fill(0.75)
    const a = analyze('nvfp4', [...big, ...small])
    // absmax 6: tensor scale fl32(6 / 2688); block scales 448 and 56.
    expect(a.global!.value).toBe(Math.fround(6 / 2688))
    expect(a.scales.map((s) => s.value)).toEqual([448, 56])
    expect(a.rows[0].element).toBe(6)
    expect(a.rows[16].element).toBe(6)
    expect(a.rows[16].block).toBe(1)
    expect(a.storedBits).toBe(4 * 32 + 16 + 32)
  })

  it('reports a non-finite block as NaN with undefined error', () => {
    const a = analyze('mxfp4', [1, Number.NaN, 1e40])
    expect(a.nonFinite).toBe(true)
    expect(a.scales[0]).toMatchObject({ pattern: 0xff, text: 'NaN' })
    expect(a.relativeRms).toBeNull()
    expect(a.rows.every((r) => Number.isNaN(r.stored))).toBe(true)
  })

  it('formats patterns and signed zero for display', () => {
    expect(patternFields(0b1011)).toEqual({
      sign: '1',
      exponent: '01',
      fraction: '1',
    })
    expect(numberText(-0)).toBe('−0')
    expect(numberText(-1.5)).toBe('−1.5')
    expect(numberText(Number.NaN)).toBe('NaN')
  })
})

describe('block explorer interface', () => {
  it('opens lazily from its hash link', async () => {
    render(<MicroscalingEntry />)
    expect(screen.queryByLabelText('Values')).not.toBeInTheDocument()
    act(() => {
      window.history.replaceState(null, '', '#blocks')
      fireEvent(window, new Event('hashchange'))
    })
    expect(await screen.findByLabelText('Values')).toBeInTheDocument()
  })

  it('applies typed values, keeps the previous result on invalid input, and announces once', async () => {
    const user = userEvent.setup()
    render(<BlockExplorer />)
    expect(within(elements()).getAllByRole('row')).toHaveLength(1 + 32)
    const box = screen.getByLabelText('Values')
    await user.clear(box)
    await user.type(box, '64, 1, -2')
    await user.click(screen.getByRole('button', { name: 'Apply values' }))
    expect(within(elements()).getAllByRole('row')).toHaveLength(1 + 3)
    expect(within(scales()).getByText('2^4')).toBeInTheDocument()
    expect(row(2)).toHaveTextContent('zero')
    expect(row(3)).toHaveTextContent('−0')
    expect(
      screen.getByText(/3 values stored as MXFP4: scale 2\^4\./),
    ).toHaveAttribute('aria-live', 'polite')
    expect(document.querySelectorAll('[aria-live]')).toHaveLength(1)

    await user.clear(box)
    await user.type(box, '1, two')
    await user.click(screen.getByRole('button', { name: 'Apply values' }))
    expect(screen.getByRole('alert')).toHaveTextContent(
      '“two” is not a decimal number. The previous values are still shown.',
    )
    expect(box).toHaveAttribute('aria-invalid', 'true')
    expect(within(elements()).getAllByRole('row')).toHaveLength(1 + 3)
    expect(within(scales()).getByText('2^4')).toBeInTheDocument()
  })

  it('switches format and outlier with native selects and marks the chosen example', async () => {
    const user = userEvent.setup()
    render(<BlockExplorer />)
    const bell = screen.getByRole('button', { name: 'Bell-shaped block' })
    expect(bell).toHaveAttribute('aria-pressed', 'true')
    expect(within(scales()).getByText('2^−1')).toBeInTheDocument()
    await user.selectOptions(
      screen.getByLabelText('Replace value 1 with an outlier'),
      '128',
    )
    // floor(log2 128) − 2 = 5: every other bell-shaped value is below 8.
    expect(within(scales()).getByText('2^5')).toBeInTheDocument()
    expect(screen.getByText(/Stored as zero/).nextSibling).toHaveTextContent(
      '31 of 32',
    )
    await user.selectOptions(screen.getByLabelText('Format'), 'nvfp4')
    expect(within(scales()).getAllByRole('row')).toHaveLength(1 + 3)
    // Block 1: the 15 values beside the outlier. Block 2 keeps its own scale
    // (6.5 × 128 ÷ 2688 ≈ 0.31), under which only 0.05 is below a quarter.
    expect(screen.getByText(/Stored as zero/).nextSibling).toHaveTextContent(
      '16 of 32',
    )
    await user.click(screen.getByRole('button', { name: 'A NaN in the block' }))
    expect(screen.getByLabelText('Values')).toHaveValue('1, 2, nan, 4')
    expect(screen.getByLabelText('Format')).toHaveValue('mxfp4')
    expect(row(1)).toHaveTextContent('NaN block')
    expect(screen.getByText(/so it decodes as NaN/)).toBeInTheDocument()
  })

  it('has no axe violations (jsdom, contrast excluded)', async () => {
    const { container } = render(
      <main>
        <BlockExplorer />
      </main>,
    )
    const r = await axe.run(container, {
      rules: { 'color-contrast': { enabled: false } },
    })
    expect(r.violations.map((v) => v.id)).toEqual([])
  }, 30_000)
})

describe('R7 results in the precision workspace', () => {
  it('lists the 4-bit level studies and the recorded storage and rounding tables', async () => {
    const user = userEvent.setup()
    render(<PrecisionWorkspace />)
    await user.selectOptions(
      screen.getByLabelText('Model and prompts'),
      'r7-trained',
    )
    const uniform = screen.getByRole('table', {
      name: /Every site at one level/,
    })
    expect(within(uniform).getAllByRole('row')).toHaveLength(1 + 4)
    // Copied by hand from runtime/results/r7-levels.md.
    expect(within(uniform).getByText('6.00e-4')).toBeInTheDocument()
    expect(within(uniform).getByText('1.70e-2')).toBeInTheDocument()
    const storage = screen.getByRole('table', { name: /Stored-weight error/ })
    expect(within(storage).getAllByRole('row')).toHaveLength(1 + 6)
    // Copied by hand from runtime/results/r7-microscaling.md.
    expect(within(storage).getByText('0.11340')).toBeInTheDocument()
    expect(within(storage).getByText('12,156')).toBeInTheDocument()
    const modes = screen.getByRole('table', { name: /Element rounding modes/ })
    expect(within(modes).getAllByRole('row')).toHaveLength(1 + 12)
    // Copied by hand from runtime/results/r7-rounding.md.
    expect(within(modes).getByText('−18.75%')).toBeInTheDocument()
    const means = screen.getByRole('table', { name: /several independent/ })
    expect(within(means).getAllByRole('row')).toHaveLength(1 + 12)
    expect(within(means).getByText('0.03992')).toBeInTheDocument()
  })
})
