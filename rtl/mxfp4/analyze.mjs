/**
 * Nangate45 mapping and ideal-interconnect timing of the MXFP4 block
 * dot-product unit, with the same pinned library, mapping settings and
 * timing constraints as the FP16 units (rtl/analysis/config.json,
 * rtl/analysis/timing.sdc) and the same Yosys/ABC/OpenSTA commands as
 * rtl/analysis/run.mjs. It writes rtl/vectors/mxfp4-analysis.json and
 * leaves the FP16 artifact (rtl/vectors/hardware-analysis.json) untouched;
 * that artifact's whole-unit numbers are copied into the new file for
 * reference together with its tool versions, so a reader can see whether
 * the two were produced by the same tools.
 *
 * Before measuring it runs the full vector comparison and the mutation
 * check; nothing is measured if either fails.
 *
 * Usage (from the repository root):
 *   YOSYS=/path/to/pinned/yosys STA=/path/to/sta node rtl/mxfp4/analyze.mjs
 */
import { strict as assert } from 'node:assert'
import { createHash } from 'node:crypto'
import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, relative, resolve } from 'node:path'
import { fileURLToPath, URL } from 'node:url'
import process from 'node:process'
import console from 'node:console'

const root = fileURLToPath(new URL('../../', import.meta.url))
const build = resolve(root, 'rtl/build/mxfp4/analysis')
const config = JSON.parse(
  readFileSync(resolve(root, 'rtl/analysis/config.json')),
)
const hash = (p) => createHash('sha256').update(readFileSync(p)).digest('hex')
const quote = (s) => JSON.stringify(s)
mkdirSync(build, { recursive: true })

const yosys = process.env.YOSYS ?? 'yosys'
const version = execFileSync(yosys, ['-V'], { encoding: 'utf8' }).trim()
assert.ok(
  version.startsWith(config.toolchain.yosys),
  `Use pinned ${config.toolchain.yosys}; got ${version}`,
)
const yosysPath = yosys.includes('/')
  ? yosys
  : execFileSync('which', [yosys], { encoding: 'utf8' }).trim()
const abc = process.env.ABC ?? resolve(dirname(yosysPath), 'yosys-abc')
const abcVersion = execFileSync(abc, ['-c', 'version'], {
  encoding: 'utf8',
}).trim()
const sta = process.env.STA ?? 'sta'
const staProbe = spawnSync(sta, ['-version'], { encoding: 'utf8' })
const staVersion = staProbe.status === 0 ? staProbe.stdout.trim() : null

const library = resolve(
  root,
  'rtl/build/analysis/library/NangateOpenCellLibrary_typical.lib',
)
mkdirSync(dirname(library), { recursive: true })
if (!existsSync(library))
  execFileSync(
    'curl',
    [
      '--fail',
      '--location',
      '--retry',
      '3',
      '--output',
      library,
      config.library.url,
    ],
    { stdio: 'inherit' },
  )
assert.equal(hash(library), config.library.sha256, 'Pinned Liberty checksum')

const sourcePaths = [
  'rtl/mxfp4.mk',
  'rtl/mxfp4/src/mxfp4_block_dot.sv',
  'rtl/mxfp4/src/mxfp4_accumulate.sv',
  'rtl/mxfp4/src/mxfp4_dot_unit.sv',
  'rtl/mxfp4/sim/main.cpp',
  'rtl/mxfp4/mutants.mjs',
  'rtl/mxfp4/analyze.mjs',
  'rtl/mxfp4/vectors/mxfp4-dot.txt',
  'rtl/analysis/config.json',
  'rtl/analysis/timing.sdc',
]
const sourceHashes = Object.fromEntries(
  sourcePaths.map((p) => [p, hash(resolve(root, p))]),
)

// Verification first: the full vector comparison and the mutation check.
const make = (target) => {
  const r = spawnSync(
    'make',
    ['-C', resolve(root, 'rtl'), '-f', 'mxfp4.mk', target],
    {
      encoding: 'utf8',
      maxBuffer: 32 * 1024 * 1024,
    },
  )
  assert.equal(r.status, 0, `make ${target} failed\n${r.stdout}\n${r.stderr}`)
  return r.stdout
}
const tested = make('test').match(/cases (\d+) mismatches (\d+)/)
assert.ok(tested, 'the simulator must report its counts')
assert.equal(Number(tested[2]), 0, 'the RTL must match every vector')
const mutantLines = make('mutants')
  .split('\n')
  .filter((l) => /: caught \(/.test(l))
assert.equal(mutantLines.length, 5, 'every mutant must be caught')

const sdc = readFileSync(resolve(root, 'rtl/analysis/timing.sdc'), 'utf8')
assert.ok(
  sdc.includes(
    `create_clock -name virtual_io -period ${config.timing.virtualClockPeriodNs}`,
  ),
  'SDC must agree with the recorded timing assumptions',
)

const command = (executable, args, log) => {
  const result = spawnSync(executable, args, {
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    timeout: 900000,
    cwd: root,
  })
  writeFileSync(log, (result.stdout ?? '') + (result.stderr ?? ''))
  if (result.error) throw result.error
  assert.equal(result.status, 0, `Failed command; see ${log}`)
}

const sources = [
  'rtl/mxfp4/src/mxfp4_block_dot.sv',
  'rtl/mxfp4/src/mxfp4_accumulate.sv',
  'rtl/mxfp4/src/mxfp4_dot_unit.sv',
]
const tops = [
  { top: 'mxfp4_dot_unit', what: 'block dot product and accumulator update' },
  { top: 'mxfp4_block_dot', what: 'block dot product alone' },
  { top: 'mxfp4_accumulate', what: 'accumulator update alone' },
]
const records = []
for (const { top, what } of tops) {
  const directory = resolve(build, top)
  mkdirSync(directory, { recursive: true })
  const constraints = resolve(directory, 'abc.constr')
  writeFileSync(
    constraints,
    `set_driving_cell ${config.mapping.driver}\nset_load ${config.mapping.outputLoadFf}\n`,
  )
  const script =
    [
      `read_verilog -sv ${sources.join(' ')}`,
      `hierarchy -check -top ${top}`,
      'proc',
      'check -assert',
      `synth -top ${top} -flatten -noabc`,
      'check -assert',
      'select -assert-none t:$_DLATCH_* t:$_DFF_* t:$dlatch t:$dff',
      `tee -o ${quote(resolve(directory, 'generic-stat.json'))} stat -json`,
      `read_liberty -lib ${quote(library)}`,
      `abc -exe ${quote(abc)} -liberty ${quote(library)} -constr ${quote(constraints)} -D ${config.mapping.abcDelayTargetPs}`,
      'clean',
      'check -assert',
      `tee -o ${quote(resolve(directory, 'mapped-stat.json'))} stat -json -liberty ${quote(library)}`,
      `write_verilog -noattr -noexpr -nodec ${quote(resolve(directory, 'mapped.v'))}`,
    ].join('\n') + '\n'
  const scriptPath = resolve(directory, 'synthesis.ys')
  writeFileSync(scriptPath, script)
  command(
    yosys,
    ['-Q', '-T', '-s', scriptPath],
    resolve(directory, 'synthesis.log'),
  )
  const stat = (name) =>
    JSON.parse(readFileSync(resolve(directory, name), 'utf8')).modules[
      '\\' + top
    ]
  const generic = stat('generic-stat.json')
  const mapped = stat('mapped-stat.json')
  assert.ok(
    Number.isFinite(mapped.area) && mapped.area > 0,
    'Mapped area must be measured',
  )
  let timing = null
  const timingUnavailable =
    staVersion === null ? 'OpenSTA executable unavailable' : null
  if (staVersion) {
    const staScript = resolve(directory, 'timing.tcl')
    writeFileSync(
      staScript,
      [
        `read_liberty ${quote(library)}`,
        `read_verilog ${quote(resolve(directory, 'mapped.v'))}`,
        `link_design ${top}`,
        `read_sdc ${quote(resolve(root, 'rtl/analysis/timing.sdc'))}`,
        'check_setup -verbose',
        'report_checks -path_delay max -format full -digits 6 -group_path_count 1',
        'exit',
      ].join('\n') + '\n',
    )
    const staLog = resolve(directory, 'timing.log')
    command(sta, ['-exit', staScript], staLog)
    const report = readFileSync(staLog, 'utf8')
    assert.ok(
      !/^Error(?:\s+\d+)?:/m.test(report),
      'OpenSTA errors are not timing results',
    )
    const arrival = report.match(/([\d.]+)\s+data arrival time/)
    const start = report.match(/Startpoint: (.+)/)
    const end = report.match(/Endpoint: (.+)/)
    assert.ok(arrival && start && end, 'Constrained timing path missing')
    timing = {
      delayNs: Number(arrival[1]),
      startpoint: start[1],
      endpoint: end[1],
      pathCells: [
        ...report.matchAll(
          /^\s*([\d.]+)\s+([\d.]+)\s+[\^v]\s+(\S+)\s+\(([^)]+)\)/gm,
        ),
      ].filter((m) => !['in', 'out'].includes(m[4])).length,
    }
  }
  records.push({
    top,
    what,
    generic: { cells: generic.num_cells },
    mapped: { cells: mapped.num_cells, area: mapped.area },
    timing,
    timingUnavailable,
  })
  console.log(
    `${top}: ${mapped.num_cells} cells, area ${mapped.area}, ${timing ? timing.delayNs + ' ns' : 'timing unavailable'}`,
  )
}

// The FP16 units' recorded whole-unit numbers, copied for reference only.
const baselinePath = resolve(root, 'rtl/vectors/hardware-analysis.json')
const baseline = JSON.parse(readFileSync(baselinePath, 'utf8'))
const reference = {
  source: 'rtl/vectors/hardware-analysis.json',
  sha256: hash(baselinePath),
  tools: baseline.tools,
  sameYosys: baseline.tools.yosys === version,
  sameAbc: baseline.tools.abc === abcVersion,
  sameOpenSta: baseline.tools.opensta === staVersion,
  sameLibrary: baseline.config.library.sha256 === config.library.sha256,
  records: baseline.records
    .filter((r) => r.variant === 'baseline')
    .map((r) => ({
      id: r.id,
      mappedCells: r.mapped.cells,
      area: r.mapped.area,
      delayNs: r.timing ? r.timing.delayNs : null,
    })),
}

const gitCommit = execFileSync('git', ['rev-parse', 'HEAD'], {
  encoding: 'utf8',
}).trim()
const gitDirty =
  execFileSync('git', ['status', '--porcelain'], {
    encoding: 'utf8',
  }).trim() !== ''
const artifact = {
  schemaVersion: 1,
  gitCommit,
  gitDirty,
  timestamp: new Date().toISOString(),
  sourceHashes,
  tools: { yosys: version, abc: abcVersion, opensta: staVersion },
  config: {
    library: config.library,
    mapping: config.mapping,
    timing: config.timing,
  },
  verification: {
    cases: Number(tested[1]),
    mismatches: 0,
    vectorsSha256: sourceHashes['rtl/mxfp4/vectors/mxfp4-dot.txt'],
    reference: 'runtime/src/precision/micro_hw.rs (fp-play-runtime hw-vectors)',
    mutantsCaught: mutantLines.map((l) => l.trim()),
    proof: false,
  },
  records,
  fp16Reference: reference,
  limitations: [
    'Cell area is the sum of mapped library cell areas, not placed or routed chip area, and not power.',
    'Delay is an OpenSTA input-to-output path with ideal interconnect under the stated IO constraints, not a clock period or post-layout timing.',
    'The unit is combinational; no throughput, latency or frequency is implied.',
    'Verification is simulation of a fixed vector corpus against the Rust reference, with a mutation check; it is not a proof.',
    'The FP16 numbers are copied from their own artifact for reference. The units compute different things; the comparison is of size, not of merit.',
  ],
}
const out = resolve(root, 'rtl/vectors/mxfp4-analysis.json')
writeFileSync(out, JSON.stringify(artifact, null, 2) + '\n')
console.log(`wrote ${relative(root, out)}`)
