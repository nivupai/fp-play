/**
 * Presentation data for the R7 results in the `#precision` workspace:
 * `runtime/results/r7-levels.json` (MXFP4 and NVFP4 as precision levels),
 * `r7-microscaling.json` (stored-weight error) and `r7-rounding.json`
 * (element rounding modes). Only validation, selection and formatting.
 */
import levelsRaw from '../../../runtime/results/r7-levels.json'
import storageRaw from '../../../runtime/results/r7-microscaling.json'
import roundingRaw from '../../../runtime/results/r7-rounding.json'
import { parseRuns, type PrecisionSource } from './precision'
import { checker } from './validate'

export function parseMicroLevels(value: unknown): PrecisionSource[] {
  const c = checker('r7-levels')
  const d = c.obj(value, 'file')
  const prompts = c.count(c.obj(d.prompts, 'prompts').count, 'count')
  return c.arr(d.models, 'models').map((x, i) => {
    const m = c.obj(x, `models[${i}]`)
    const name = c.str(m.model, 'model')
    if (name !== 'random' && name !== 'trained') c.fail(`unknown model ${name}`)
    const { sites, runs } = parseRuns('r7-levels', m.runs)
    return {
      key: `r7-${name}`,
      title: `R7 4-bit levels: ${name} weights, copy prompts`,
      description:
        name === 'trained'
          ? 'The trained copy-task model on the 8 copy prompts at fp32, fp8-e4m3, mxfp4 and nvfp4: exact block-pair products, nothing calibrated or retrained.'
          : 'R4’s random FP32 master weights on the same 8 copy prompts at fp32, fp8-e4m3, mxfp4 and nvfp4.',
      prompts,
      sites,
      levels: runs.filter((r) => r.kind === 'uniform').map((r) => r.level!),
      runs,
    }
  })
}

export interface StorageRow {
  model: string
  storage: string
  elements: number
  bitsPerWeight: number
  relativeRms: number
  zeroed: number
  clipped: number
}

export function parseStorage(value: unknown): StorageRow[] {
  const c = checker('r7-microscaling')
  const d = c.obj(value, 'file')
  return c.arr(d.models, 'models').flatMap((x, i) => {
    const m = c.obj(x, `models[${i}]`)
    const model = c.str(m.model, 'model')
    return c.arr(m.pooled, 'pooled').map((y, j) => {
      const t = c.obj(y, `pooled[${j}]`)
      const elements = c.count(t.elements, 'elements')
      if (elements === 0) c.fail('pooled tally without elements')
      return {
        model,
        storage: c.str(t.storage, 'storage'),
        elements,
        bitsPerWeight: c.count(t.stored_bits, 'stored_bits') / elements,
        relativeRms: c.num(t.relative_rms_error, 'relative_rms_error'),
        zeroed: c.count(t.zeroed, 'zeroed'),
        clipped: c.count(t.clipped, 'clipped'),
      }
    })
  })
}

export interface RoundingRow {
  model: string
  format: string
  rounding: string
  relativeRms: number
  signedBias: number
  magnitudeBias: number
}

export interface MeanRow {
  model: string
  format: string
  draws: number
  relativeRms: number
  relativeRmsUnsaturated: number
}

export function parseRounding(value: unknown): {
  modes: RoundingRow[]
  means: MeanRow[]
} {
  const c = checker('r7-rounding')
  const d = c.obj(value, 'file')
  const modes: RoundingRow[] = []
  const means: MeanRow[] = []
  c.arr(d.models, 'models').forEach((x, i) => {
    const m = c.obj(x, `models[${i}]`)
    const model = c.str(m.model, 'model')
    c.arr(m.formats, 'formats').forEach((y, j) => {
      const f = c.obj(y, `formats[${j}]`)
      const format = c.str(f.format, 'format')
      c.arr(f.modes, 'modes').forEach((z, k) => {
        const r = c.obj(z, `modes[${k}]`)
        modes.push({
          model,
          format,
          rounding: c.str(r.rounding, 'rounding'),
          relativeRms: c.num(r.relative_rms_error, 'relative_rms_error'),
          signedBias: c.num(r.signed_bias, 'signed_bias'),
          magnitudeBias: c.num(r.magnitude_bias, 'magnitude_bias'),
        })
      })
      c.arr(f.stochastic_mean, 'stochastic_mean').forEach((z, k) => {
        const r = c.obj(z, `stochastic_mean[${k}]`)
        means.push({
          model,
          format,
          draws: c.count(r.draws, 'draws'),
          relativeRms: c.num(r.relative_rms_error, 'relative_rms_error'),
          relativeRmsUnsaturated: c.num(
            r.relative_rms_error_unsaturated,
            'relative_rms_error_unsaturated',
          ),
        })
      })
    })
  })
  if (modes.length === 0) c.fail('no rounding modes recorded')
  return { modes, means }
}

export const microLevelSources: PrecisionSource[] = parseMicroLevels(levelsRaw)
export const storageRows: StorageRow[] = parseStorage(storageRaw)
export const rounding = parseRounding(roundingRaw)
