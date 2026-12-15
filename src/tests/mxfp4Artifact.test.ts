// @vitest-environment node
/// <reference types="node" />
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

/*
 * The recorded Nangate45 analysis of the MXFP4 block dot-product unit
 * (rtl/vectors/mxfp4-analysis.json, written by rtl/mxfp4/analyze.mjs after
 * an actual run). This test does not rerun any tool; it rejects an
 * artifact whose recorded source hashes no longer match the files.
 */
const root = process.cwd()
const sha256 = (path: string) =>
  createHash('sha256')
    .update(readFileSync(resolve(root, path)))
    .digest('hex')

interface Artifact {
  sourceHashes: Record<string, string>
  tools: { yosys: string; abc: string; opensta: string | null }
  config: { library: { sha256: string; name: string } }
  verification: {
    cases: number
    mismatches: number
    vectorsSha256: string
    mutantsCaught: string[]
    proof: boolean
  }
  records: {
    top: string
    generic: { cells: number }
    mapped: { cells: number; area: number }
    timing: { delayNs: number; startpoint: string; endpoint: string } | null
    timingUnavailable: string | null
  }[]
  fp16Reference: {
    source: string
    sha256: string
    sameYosys: boolean
    sameLibrary: boolean
    records: { id: string; area: number; delayNs: number | null }[]
  }
  limitations: string[]
}

const artifact = JSON.parse(
  readFileSync(resolve(root, 'rtl/vectors/mxfp4-analysis.json'), 'utf8'),
) as Artifact

describe('MXFP4 dot-product unit analysis artifact', () => {
  it('was produced from the current sources, vectors and constraints', () => {
    const paths = Object.keys(artifact.sourceHashes)
    expect(paths).toContain('rtl/mxfp4/src/mxfp4_block_dot.sv')
    expect(paths).toContain('rtl/mxfp4/src/mxfp4_accumulate.sv')
    expect(paths).toContain('rtl/mxfp4/src/mxfp4_dot_unit.sv')
    expect(paths).toContain('rtl/mxfp4/vectors/mxfp4-dot.txt')
    expect(paths).toContain('rtl/analysis/timing.sdc')
    for (const path of paths)
      expect(sha256(path), `stale: ${path}`).toBe(artifact.sourceHashes[path])
    expect(artifact.verification.vectorsSha256).toBe(
      artifact.sourceHashes['rtl/mxfp4/vectors/mxfp4-dot.txt'],
    )
  })

  it('records a complete verification before any measurement', () => {
    const vectors = readFileSync(
      resolve(root, 'rtl/mxfp4/vectors/mxfp4-dot.txt'),
      'utf8',
    )
    expect(artifact.verification.cases).toBe(
      vectors.split('\n').filter((l) => l !== '').length,
    )
    expect(artifact.verification.mismatches).toBe(0)
    expect(artifact.verification.mutantsCaught).toHaveLength(5)
    expect(artifact.verification.proof).toBe(false)
  })

  it('measures the unit and its two parts, with timing or an explicit reason', () => {
    expect(artifact.records.map((r) => r.top)).toEqual([
      'mxfp4_dot_unit',
      'mxfp4_block_dot',
      'mxfp4_accumulate',
    ])
    for (const r of artifact.records) {
      expect(r.mapped.cells).toBeGreaterThan(0)
      expect(r.mapped.area).toBeGreaterThan(0)
      expect(r.generic.cells).toBeGreaterThan(0)
      if (r.timing === null) expect(r.timingUnavailable).toBeTruthy()
      else {
        expect(r.timingUnavailable).toBeNull()
        expect(r.timing.delayNs).toBeGreaterThan(0)
      }
    }
    const [unit, dot, accumulate] = artifact.records
    // The parts are smaller than the whole (mapping is not additive).
    expect(dot.mapped.area).toBeLessThan(unit.mapped.area)
    expect(accumulate.mapped.area).toBeLessThan(dot.mapped.area)
  })

  it('copies the FP16 reference numbers from the untouched FP16 artifact', () => {
    expect(artifact.fp16Reference.source).toBe(
      'rtl/vectors/hardware-analysis.json',
    )
    expect(artifact.fp16Reference.sha256).toBe(
      sha256('rtl/vectors/hardware-analysis.json'),
    )
    const recorded = JSON.parse(
      readFileSync(resolve(root, 'rtl/vectors/hardware-analysis.json'), 'utf8'),
    ) as {
      records: {
        id: string
        variant: string
        mapped: { area: number }
        timing: { delayNs: number } | null
      }[]
    }
    const baseline = recorded.records.filter((r) => r.variant === 'baseline')
    expect(artifact.fp16Reference.records.map((r) => r.id)).toEqual(
      baseline.map((r) => r.id),
    )
    artifact.fp16Reference.records.forEach((r, i) => {
      expect(r.area).toBe(baseline[i].mapped.area)
      expect(r.delayNs).toBe(baseline[i].timing?.delayNs ?? null)
    })
    expect(artifact.fp16Reference.sameLibrary).toBe(true)
    expect(artifact.limitations.join(' ')).toMatch(/not placed or routed/)
  })
})
