import { useState } from 'react'
import {
  analyze,
  examples,
  formatNames,
  hex32,
  hex8,
  MAX_VALUES,
  numberText,
  parseValues,
  patternFields,
  type BlockFormat,
} from '../../lib/microscaling/explorer'
import { ScrollTable } from '../runtime/charts'

const repo = 'https://github.com/nivupai/fp-play/blob/main/'
const OUTLIERS = [8, 32, 128, 512, 2048]

/**
 * R7e: type up to 32 values and see how MXFP4 or NVFP4 stores them: the
 * scale, every 4-bit pattern, and what one outlier does to its block.
 */
export function BlockExplorer() {
  const first = examples[0]
  const [draft, setDraft] = useState(first.text)
  const [values, setValues] = useState(() => {
    const p = parseValues(first.text)
    return p.ok ? p.values : [0]
  })
  const [format, setFormat] = useState<BlockFormat>(first.format)
  const [outlier, setOutlier] = useState(0)
  const [exampleId, setExampleId] = useState<string | null>(first.id)
  const [error, setError] = useState('')

  const applied = outlier === 0 ? values : [outlier, ...values.slice(1)]
  const a = analyze(format, applied)
  const example = examples.find((e) => e.id === exampleId)
  const scaleSummary =
    a.format === 'mxfp4'
      ? `scale ${a.scales[0].text}`
      : `tensor scale ${numberText(a.global!.value)}, ${a.scales.length} block ${a.scales.length === 1 ? 'scale' : 'scales'}`

  const apply = () => {
    const p = parseValues(draft)
    if (!p.ok) {
      setError(`${p.error} The previous values are still shown.`)
      return
    }
    setError('')
    setValues(p.values)
    setExampleId(null)
  }

  return (
    <section
      className="runtime-ws block-explorer"
      aria-labelledby="blocks-heading"
    >
      <h2 id="blocks-heading">Block-scaled 4-bit formats (runtime R7)</h2>
      <p>
        MXFP4 and NVFP4 store each value in four bits (FP4 E2M1: magnitudes 0,
        0.5, 1, 1.5, 2, 3, 4 and 6) and share a scale across a small block. Type
        up to {MAX_VALUES} values to see the scale that the block gets, every
        stored pattern, and how one large value changes the rest. The conversion
        is exact and rounds each stored quantity once, to nearest with ties to
        even; it is checked against the runtime’s independent vectors.
        Definitions and decisions are in{' '}
        <a href={`${repo}runtime/R7_PROGRESS.md`}>
          <code>R7_PROGRESS.md</code>
        </a>
        .
      </p>
      <div className="presets" role="group" aria-label="Examples">
        {examples.map((e) => (
          <button
            type="button"
            className="preset-button"
            key={e.id}
            aria-pressed={exampleId === e.id}
            onClick={() => {
              const p = parseValues(e.text)
              if (!p.ok) return
              setDraft(e.text)
              setValues(p.values)
              setFormat(e.format)
              setOutlier(0)
              setExampleId(e.id)
              setError('')
            }}
          >
            {e.title}
          </button>
        ))}
      </div>
      {example && <p className="muted">{example.phenomenon}</p>}
      <form
        className="block-form"
        onSubmit={(e) => {
          e.preventDefault()
          apply()
        }}
      >
        <label htmlFor="block-values">Values</label>
        <textarea
          id="block-values"
          rows={4}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          aria-invalid={!!error}
          aria-describedby="block-values-help block-values-error"
          spellCheck={false}
        />
        <p id="block-values-help" className="muted text-small">
          1–{MAX_VALUES} decimal values separated by commas or spaces;{' '}
          <code>-0</code>, <code>nan</code>, <code>inf</code> and{' '}
          <code>-inf</code> are accepted. Each is parsed as binary64 and then
          rounded to binary32, the formats’ input.
        </p>
        <button className="primary-button">Apply values</button>
        <p id="block-values-error" role={error ? 'alert' : undefined}>
          {error}
        </p>
      </form>
      <div className="control-grid">
        <label htmlFor="block-format">Format</label>
        <select
          id="block-format"
          value={format}
          onChange={(e) => setFormat(e.target.value as BlockFormat)}
        >
          {(Object.keys(formatNames) as BlockFormat[]).map((f) => (
            <option key={f} value={f}>
              {formatNames[f]}
            </option>
          ))}
        </select>
        <label htmlFor="block-outlier">Replace value 1 with an outlier</label>
        <select
          id="block-outlier"
          value={outlier}
          onChange={(e) => setOutlier(Number(e.target.value))}
        >
          <option value={0}>No (keep the typed value)</option>
          {OUTLIERS.map((o) => (
            <option key={o} value={o}>
              {o}
            </option>
          ))}
        </select>
      </div>
      <p aria-live="polite" className="block-status">
        {applied.length} {applied.length === 1 ? 'value' : 'values'} stored as{' '}
        {a.format === 'mxfp4' ? 'MXFP4' : 'NVFP4'}: {scaleSummary}
        {a.nonFinite ? '; the input is not finite, so it decodes as NaN' : ''}.
      </p>
      <h3>Scales</h3>
      <ScrollTable label="scale table">
        <table className="runtime-table">
          <caption>
            {a.format === 'mxfp4'
              ? 'The block’s UE8M0 scale: 2 to the power floor(log2 of the largest magnitude) − 2.'
              : 'The binary32 tensor scale (largest magnitude ÷ 2688) and each block’s FP8 E4M3 scale (block maximum ÷ 6 ÷ tensor scale, rounded once).'}
          </caption>
          <thead>
            <tr>
              <th scope="col">Scale</th>
              <th scope="col">Stored pattern</th>
              <th scope="col">Value</th>
              <th scope="col">Largest storable magnitude</th>
            </tr>
          </thead>
          <tbody>
            {a.global && (
              <tr>
                <th scope="row">Tensor (binary32)</th>
                <td>
                  <code>{hex32(a.global.bits)}</code>
                </td>
                <td>
                  <code>{numberText(a.global.value)}</code>
                </td>
                <td>–</td>
              </tr>
            )}
            {a.scales.map((s) => (
              <tr key={s.block}>
                <th scope="row">
                  Block {s.block + 1} (
                  {a.format === 'mxfp4' ? 'UE8M0' : 'FP8 E4M3'})
                </th>
                <td>
                  <code>{hex8(s.pattern)}</code>
                </td>
                <td>
                  <code>{s.text}</code>
                </td>
                <td>
                  <code>
                    {numberText(6 * s.value * (a.global ? a.global.value : 1))}
                  </code>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollTable>
      <h3>Result</h3>
      <dl className="block-summary">
        <div>
          <dt>Relative RMS error</dt>
          <dd>
            {a.relativeRms === null ? (
              'undefined'
            ) : (
              <code>{a.relativeRms.toFixed(5)}</code>
            )}
          </dd>
        </div>
        <div>
          <dt>Stored as zero</dt>
          <dd>
            <code>{a.zeroed}</code> of {a.rows.length} (non-zero inputs)
          </dd>
        </div>
        <div>
          <dt>Saturated</dt>
          <dd>
            <code>{a.saturated}</code> of {a.rows.length} (above 6 scales)
          </dd>
        </div>
        <div>
          <dt>Stored bits</dt>
          <dd>
            <code>{a.storedBits}</code> (
            {(a.storedBits / a.rows.length).toFixed(2)} per value)
          </dd>
        </div>
      </dl>
      <ScrollTable label="element table">
        <table className="runtime-table block-elements">
          <caption>
            Every element: the binary32 input, its FP4 pattern as sign, exponent
            and fraction bits, the element value, and the stored value (element
            × scale). “zero” marks a non-zero input stored as zero; “saturated”
            an input above the largest storable magnitude.
          </caption>
          <thead>
            <tr>
              <th scope="col">#</th>
              <th scope="col">Block</th>
              <th scope="col">Input (binary32)</th>
              <th scope="col">Pattern s | ee | m</th>
              <th scope="col">Element</th>
              <th scope="col">Stored value</th>
              <th scope="col">Error</th>
              <th scope="col">Note</th>
            </tr>
          </thead>
          <tbody>
            {a.rows.map((r) => {
              const f = patternFields(r.pattern)
              return (
                <tr key={r.index}>
                  <th scope="row">{r.index + 1}</th>
                  <td>{r.block + 1}</td>
                  <td>
                    <code>{numberText(r.input)}</code>{' '}
                    <code className="muted">{hex32(r.inputBits)}</code>
                  </td>
                  <td>
                    <code>
                      {f.sign} | {f.exponent} | {f.fraction}
                    </code>{' '}
                    <code className="muted">0x{r.pattern.toString(16)}</code>
                  </td>
                  <td>
                    <code>{numberText(r.element)}</code>
                  </td>
                  <td>
                    <code>{numberText(r.stored)}</code>
                  </td>
                  <td>
                    <code>
                      {Number.isNaN(r.error) ? '–' : numberText(r.error)}
                    </code>
                  </td>
                  <td>
                    {a.nonFinite
                      ? 'NaN block'
                      : r.saturated
                        ? 'saturated'
                        : r.zeroed
                          ? 'zero'
                          : ''}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </ScrollTable>
      <p className="muted text-small">
        Limits: only round to nearest, ties to even, is shown here (the runtime
        also measures toward-zero and stochastic rounding). Values and errors
        are printed as the shortest decimal that identifies the binary64 number,
        not as full exact expansions; the hexadecimal patterns are exact. The
        NVFP4 scales are computed from exact quotients, which a real
        implementation using binary32 intermediates can differ from in the last
        place of a scale. The handling of zero and non-finite blocks is this
        project’s choice where the sources leave it open. Nothing here is a
        hardware or vendor measurement.
      </p>
    </section>
  )
}
