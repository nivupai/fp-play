/**
 * Mutation check of the MXFP4 dot-product testbench: each entry below is
 * one deliberate bug applied to a copy of the RTL under rtl/build/. The
 * copy is built with Verilator and run on the full vector file; the check
 * passes only if every mutant is rejected (the simulator reports
 * mismatches) and the unmodified RTL is accepted.
 */
import { strict as assert } from 'node:assert'
import { spawnSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import process from 'node:process'
import console from 'node:console'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const build = resolve(root, 'build/mxfp4')
const verilator = process.env.VERILATOR ?? 'verilator'
const files = ['mxfp4_block_dot.sv', 'mxfp4_accumulate.sv', 'mxfp4_dot_unit.sv']
const vectors = resolve(root, 'mxfp4/vectors/mxfp4-dot.txt')

const mutants = [
  {
    name: 'products-ignore-the-sign',
    file: 'mxfp4_block_dot.sv',
    from: "sum = sum - {6'b0, product};",
    to: "sum = sum + {6'b0, product};",
  },
  {
    name: 'magnitude-3-encoded-as-2.5',
    file: 'mxfp4_block_dot.sv',
    from: "2'd2: twice_magnitude = {1'b0, 1'b1, p[0], 1'b0};",
    to: "2'd2: twice_magnitude = {1'b0, 1'b1, 1'b0, p[0]};",
  },
  {
    name: 'shift-off-by-one',
    file: 'mxfp4_accumulate.sv',
    from: "shift = {exponent[9], exponent} + 11'd22;",
    to: "shift = {exponent[9], exponent} + 11'd21;",
  },
  {
    name: 'dropped-bits-not-reported',
    file: 'mxfp4_accumulate.sv',
    from: "inexact = (dropped != 13'd0);",
    to: "inexact = 1'b0;",
  },
  {
    name: 'nan-does-not-hold-the-accumulator',
    file: 'mxfp4_dot_unit.sv',
    from: 'acc_out = is_nan ? acc_in : updated;',
    to: 'acc_out = updated;',
  },
]

function run(name, edit) {
  const dir = resolve(build, 'mutants', name)
  mkdirSync(resolve(dir, 'obj'), { recursive: true })
  const sources = files.map((f) => {
    let text = readFileSync(resolve(root, 'mxfp4/src', f), 'utf8')
    if (edit && edit.file === f) {
      assert.ok(text.includes(edit.from), `${name}: pattern not found`)
      text = text.replace(edit.from, edit.to)
    }
    const path = resolve(dir, f)
    writeFileSync(path, text)
    return path
  })
  const compiled = spawnSync(
    verilator,
    [
      '--cc',
      '--exe',
      '--build',
      '-Wno-fatal',
      '--top-module',
      'mxfp4_dot_unit',
      '-Mdir',
      resolve(dir, 'obj'),
      '-o',
      'mxfp4_sim',
      '-CFLAGS',
      '-std=c++17',
      ...sources,
      resolve(root, 'mxfp4/sim/main.cpp'),
    ],
    { encoding: 'utf8' },
  )
  assert.equal(compiled.status, 0, `${name}: build failed\n${compiled.stderr}`)
  const sim = spawnSync(resolve(dir, 'obj/mxfp4_sim'), [vectors], {
    encoding: 'utf8',
  })
  const match = sim.stdout.match(/cases (\d+) mismatches (\d+)/)
  assert.ok(match, `${name}: no summary line`)
  return { cases: Number(match[1]), mismatches: Number(match[2]) }
}

const clean = run('unmodified', null)
assert.equal(clean.mismatches, 0, 'the unmodified RTL must pass')
console.log(`unmodified: ${clean.cases} cases, 0 mismatches`)
for (const m of mutants) {
  const r = run(m.name, m)
  assert.ok(r.mismatches > 0, `${m.name}: NOT caught`)
  console.log(`${m.name}: caught (${r.mismatches} of ${r.cases} cases)`)
}
