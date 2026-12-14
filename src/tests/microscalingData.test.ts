import { describe, expect, it } from 'vitest'
import levels from '../../runtime/results/r7-levels.json'
import storage from '../../runtime/results/r7-microscaling.json'
import roundingRaw from '../../runtime/results/r7-rounding.json'
import {
  microLevelSources,
  parseMicroLevels,
  parseRounding,
  parseStorage,
  rounding,
  storageRows,
} from '../lib/runtime/microscaling'
import { oneSite, uniformRuns } from '../lib/runtime/precision'
import { RecordedDataError, sci } from '../lib/runtime/validate'

const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T

// Expected values are copied by hand from the committed Markdown reports
// (runtime/results/r7-*.md), not computed from the JSON.

describe('recorded R7 data', () => {
  it('copies the 4-bit level study', () => {
    expect(microLevelSources.map((s) => s.key)).toEqual([
      'r7-random',
      'r7-trained',
    ])
    const trained = microLevelSources[1]
    expect(trained.levels).toEqual(['fp32', 'fp8-e4m3', 'mxfp4', 'nvfp4'])
    expect(uniformRuns(trained).map((r) => sci(r.meanKl))).toEqual([
      '0',
      '2.04e-5',
      '1.70e-2',
      '6.00e-4',
    ])
    expect(sci(oneSite(trained, 'KV cache', 'mxfp4')!.meanKl)).toBe('3.22e-3')
    const random = microLevelSources[0]
    expect(uniformRuns(random).map((r) => r.top1)).toEqual([192, 160, 66, 74])
    expect(uniformRuns(random).map((r) => r.diverged)).toEqual([0, 7, 8, 8])
  })

  it('copies the stored-weight error', () => {
    expect(storageRows).toHaveLength(6)
    const t = storageRows.filter((r) => r.model === 'trained')
    expect(t.map((r) => r.storage)).toEqual(['fp8-e4m3', 'mxfp4', 'nvfp4'])
    expect(t.map((r) => r.relativeRms.toFixed(5))).toEqual([
      '0.02619',
      '0.11340',
      '0.09535',
    ])
    expect(t[1].bitsPerWeight).toBe(4.25)
    expect(t[1].clipped).toBe(12156)
    expect(t[1].elements).toBe(1998848)
  })

  it('copies the rounding-mode bias', () => {
    const m = rounding.modes.filter(
      (r) => r.model === 'trained' && r.format === 'mxfp4',
    )
    expect(m.map((r) => r.rounding)).toEqual([
      'nearest-even',
      'toward-zero',
      'stochastic',
    ])
    expect(m.map((r) => r.magnitudeBias.toFixed(5))).toEqual([
      '-0.01543',
      '-0.18751',
      '-0.00517',
    ])
    const means = rounding.means.filter(
      (r) => r.model === 'trained' && r.format === 'nvfp4',
    )
    expect(means.map((r) => r.draws)).toEqual([1, 4, 16])
    expect(means[2].relativeRmsUnsaturated.toFixed(5)).toBe('0.03724')
  })

  it('rejects malformed data', () => {
    const a = clone(levels) as { models: { model: string }[] }
    a.models[0].model = 'other'
    expect(() => parseMicroLevels(a)).toThrow(RecordedDataError)
    const b = clone(storage) as {
      models: { pooled: { relative_rms_error: unknown }[] }[]
    }
    b.models[0].pooled[0].relative_rms_error = 'small'
    expect(() => parseStorage(b)).toThrow(RecordedDataError)
    const c = clone(roundingRaw) as { models: unknown }
    c.models = []
    expect(() => parseRounding(c)).toThrow(RecordedDataError)
  })
})
