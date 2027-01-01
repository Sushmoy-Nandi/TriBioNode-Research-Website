import { Component, lazy, Suspense, useEffect, useRef, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import { absoluteError, asset, fmt, heroMolecule, label, matchingRecords, research, resultExport } from './research'
import type { Molecule } from './research'
import ArchitectureFilm from './ArchitectureFilm'
import Icon from './Icon'
import MolecularStructure2D from './MolecularStructure2D'
import { predictSmiles } from './api'
import type { LivePredictionResult, Measurement } from './api'
import type { Geometry } from './ConformerViewer'

const ResultsCharts = lazy(() => import('./ResultsCharts'))
const ConformerViewer = lazy(() => import('./ConformerViewer'))

function Arrow({ down = false }: { down?: boolean }) {
  return <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" style={down ? { transform: 'rotate(90deg)' } : undefined}><path d="M4 12h15m-6-6 6 6-6 6" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>
}

function Logo({ paused }: { paused: boolean }) {
  const [failed, setFailed] = useState(false)
  const mark = useRef<HTMLSpanElement>(null)
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    if (!mark.current) return
    let intersecting = false
    const sync = () => setVisible(intersecting && !document.hidden)
    const observer = new IntersectionObserver(([entry]) => { intersecting = entry.isIntersecting; sync() })
    observer.observe(mark.current)
    document.addEventListener('visibilitychange', sync)
    return () => { observer.disconnect(); document.removeEventListener('visibilitychange', sync) }
  }, [])
  return <a className="brand" href="#overview" aria-label="TriBioNode home"><span ref={mark} className="brand-mark" aria-hidden="true"><img className={failed ? 'brand-still' : 'brand-motion'} src={asset(failed ? 'brand/trifold-rendered-icon.png' : 'brand/trifold-gentle.webp')} width="128" height="128" alt="" style={{ animationPlayState: paused || !visible ? 'paused' : 'running' }} onError={() => setFailed(true)} /></span><span>TriBioNode<span className="brand-caption">Molecular research</span></span></a>
}

class VisualBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() {
    return this.state.failed ? <p role="alert" className="notice">This visualization could not load. The measured results remain available in the table and downloads. Reload the page to retry.</p> : this.props.children
  }
}

function SectionHeading({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="section-heading"><div><h2>{title}</h2></div>{children && <div className="section-intro">{children}</div>}</div>
}

function Gating({ molecule }: { molecule: Molecule }) {
  return <div className="gating"><div className="small-heading"><h4>View allocation</h4><span>Gating weights</span></div><div className="gate-track" role="img" aria-label={research.views.slice(0, 3).map((v, i) => `${v.label}: ${fmt(molecule.gates[i] * 100, 2)} percent`).join(', ')}>{research.views.slice(0, 3).map((view, i) => <span key={view.key} style={{ width: `${molecule.gates[i] * 100}%`, background: view.color }} />)}</div><div className="gate-labels">{research.views.slice(0, 3).map((view, i) => <span key={view.key}><i style={{ background: view.color }} />{view.label}<strong>{fmt(molecule.gates[i] * 100, 2)}%</strong></span>)}</div><p className="micro">Gating weights describe routing, not causal importance.</p></div>
}

function PredictionComparison({ molecule }: { molecule: Molecule }) {
  const preds = molecule.predictions
  const refVal = molecule.target
  const refLbl = 'Observed'
  const values = [refVal, preds.view1, preds.view2, preds.view3, preds.fused]
  const min = Math.floor(Math.min(...values)) - 0.5
  const max = Math.ceil(Math.max(...values)) + 0.5
  const span = max - min || 1
  const position = (value: number) => (130 + ((value - min) / span) * 405) / 6.4

  return (
    <div className="prediction-plot">
      <div className="small-heading">
        <h4>Prediction comparison</h4>
        <span>log₁₀(mol/L)</span>
      </div>
      <div
        className="prediction-chart-scroll"
        role="region"
        tabIndex={0}
        aria-label="Prediction comparison chart; scroll horizontally to inspect"
      >
        <svg
          viewBox="0 0 640 210"
          role="img"
          aria-label={`Predictions compared with reference log solubility ${fmt(refVal)}. Dashed line marks ${refLbl.toLowerCase()}.`}
        >
          <line
            x1={position(refVal) * 6.4}
            x2={position(refVal) * 6.4}
            y1="12"
            y2="169"
            stroke="var(--text-2)"
            strokeDasharray="4 4"
          />
          <text
            x={position(refVal) * 6.4}
            y="200"
            textAnchor="middle"
            fill="var(--text-2)"
            fontSize="14"
          >
            {refLbl} {fmt(refVal, 2)}
          </text>
          {research.views.map((view, i) => (
            <g key={view.key}>
              <text x="2" y={34 + i * 39} fill={view.color} fontSize="14" fontWeight="600">
                {view.label}
              </text>
              <line x1="105" x2="572" y1={30 + i * 39} y2={30 + i * 39} stroke="var(--hairline)" />
              <line
                x1={position(refVal) * 6.4}
                x2={position(preds[view.key]) * 6.4}
                y1={30 + i * 39}
                y2={30 + i * 39}
                stroke={view.color}
                strokeWidth="2"
                opacity="0.45"
              />
              <circle
                cx={position(preds[view.key]) * 6.4}
                cy={30 + i * 39}
                r="6"
                fill={view.color}
              >
                <title>{view.label}: {fmt(preds[view.key])}</title>
              </circle>
              <text x="635" y={34 + i * 39} textAnchor="end" fill={view.color} fontSize="14" fontWeight="600">
                {fmt(preds[view.key])}
              </text>
            </g>
          ))}
        </svg>
      </div>
      <p className="chart-scroll-hint">Scroll horizontally to inspect the chart.</p>
    </div>
  )
}

function formatMass(mgMl: number) {
  let formattedMass = ''
  if (mgMl >= 100) formattedMass = `${mgMl.toFixed(1)} mg/mL`
  else if (mgMl >= 1) formattedMass = `${mgMl.toFixed(2)} mg/mL`
  else if (mgMl >= 0.001) formattedMass = `${(mgMl * 1000).toFixed(1)} µg/mL`
  else formattedMass = `${(mgMl * 1e6).toFixed(1)} ng/mL`

  return formattedMass
}

function getFormattedConcentration(logS: number, mw: number) {
  const molar = Math.pow(10, logS)
  const mM = molar * 1000
  const formattedMass = formatMass(molar * mw)
  const formattedMolar = mM >= 1 ? `${mM.toFixed(1)} mM` : `${(mM * 1000).toFixed(1)} µM`
  return { formattedMass, formattedMolar }
}

function EndpointResults({ endpoints }: Pick<LivePredictionResult, 'endpoints'>) {
  const groups = [
    { title: 'Continuous predictions', values: endpoints.regression, probability: false },
    { title: 'Binary probabilities', values: endpoints.binary, probability: true },
    { title: `HIV activity category · ${endpoints.category.label}`, values: endpoints.category.probabilities, probability: true },
  ]
  return (
    <details className="unified-endpoints">
      <summary>All 88 model outputs</summary>
      <p>38 regression values on their original dataset scales, 47 binary probabilities and 3 class probabilities. Research estimates only. Probabilities are uncalibrated.</p>
      {groups.map(group => (
        <details key={group.title}>
          <summary>{group.title}</summary>
          <table aria-label={group.title}>
            <thead><tr><th scope="col">Endpoint</th><th scope="col">{group.probability ? 'Probability' : 'Value'}</th></tr></thead>
            <tbody>
              {Object.entries(group.values).map(([key, value]) => (
                <tr key={key}>
                  <th scope="row">{key}</th>
                  <td>{group.probability ? `${fmt(100 * value, 3)}%` : Number(value.toPrecision(6)).toString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      ))}
    </details>
  )
}

function ExperimentalComparison({ result, record, onChange }: {
  result: LivePredictionResult
  record?: Measurement
  onChange: (line: number) => void
}) {
  if (!record) return (
    <div className="esol-reference">
      <h5>Experimental solubility unavailable</h5>
      <p>No matching structure in the 1,128 ESOL records. Absolute errors cannot be calculated.</p>
    </div>
  )

  const mass = result.metrics.mass
  const measured = 10 ** record.logS * mass
  const predicted = 10 ** result.predictions.fused * mass
  const error = Math.abs(record.logS - result.predictions.fused)
  return (
    <div className="esol-reference">
      {result.measurements.length > 1 && (
        <label>Multiple ESOL records match this structure. Choose a measurement.
          <select value={record.line} onChange={event => onChange(Number(event.target.value))}>
            {result.measurements.map(row => (
              <option key={row.line} value={row.line}>{row.name} · {fmt(row.logS)} logS</option>
            ))}
          </select>
        </label>
      )}
      <dl>
        <div>
          <dt>Experimental</dt>
          <dd>{fmt(record.logS)}<small>≈ {formatMass(measured)}</small></dd>
        </div>
        <div>
          <dt>Absolute error</dt>
          <dd>{fmt(error)}<small>≈ {formatMass(Math.abs(measured - predicted))} gap</small></dd>
        </div>
      </dl>
      <p><a href={`${result.measurementSource}#L${record.line}`} target="_blank" rel="noreferrer">ESOL · {record.name}</a></p>
      <p>The exported model was trained on all eligible rows. This comparison may include training data.</p>
    </div>
  )
}

function LiveSummary({ result, record, onChange }: {
  result: LivePredictionResult
  record?: Measurement
  onChange: (line: number) => void
}) {
  const { predictions, gates, metrics } = result
  const concentration = getFormattedConcentration(predictions.fused, metrics.mass)
  const names = ['1D Sequence', '2D Graph', '3D Geometry']

  return (
    <section className="live-summary" aria-label="Live prediction summary">
      <h4>TriBioNode Unified · ESOL</h4>
      <div className="live-score">
        <strong>{fmt(predictions.fused)}</strong> log₁₀(mol/L)
      </div>
      <p>Estimated solubility ≈ {concentration.formattedMass} <span className="molar-value">({concentration.formattedMolar})</span></p>
      <ExperimentalComparison result={result} record={record} onChange={onChange} />
      <table aria-label="Unified view gating weights">
        <thead>
          <tr>
            <th scope="col">View</th>
            <th scope="col">Gating weight</th>
          </tr>
        </thead>
        <tbody>
          {research.views.slice(0, 3).map((view, i) => (
            <tr key={view.key} style={{ '--view-color': view.color } as CSSProperties}>
              <th scope="row">{view.label}<small>{names[i]}</small></th>
              <td>
                {fmt(gates[i] * 100, 2)}%
                <div className="weight-track" aria-hidden="true">
                  <div style={{ width: `${gates[i] * 100}%` }} />
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>Weights show how the model combines views after cross-attention. Each property has a single joint prediction.</p>
    </section>
  )
}

export interface MoleculeIdentity {
  name: string
  formula?: string
  iupac?: string
  isKnown: boolean
}

const COMMON_MOLECULES: Record<string, { name: string; formula?: string; iupac?: string }> = {
  'O=Cc1ccc2c(c1)OCO2': { name: 'Piperonal' },
  'CC(=O)Oc1ccccc1C(=O)O': {
    name: 'Aspirin',
    formula: 'C9H8O4',
    iupac: '2-acetyloxybenzoic acid',
  },
  'CC(=O)Nc1ccc(O)cc1': {
    name: 'Paracetamol (Acetaminophen)',
    formula: 'C8H9NO2',
    iupac: 'N-(4-hydroxyphenyl)acetamide',
  },
  'Cn1cnc2c1c(=O)n(c(=O)n2C)C': {
    name: 'Caffeine',
    formula: 'C8H10N4O2',
    iupac: '1,3,7-trimethylpurine-2,6-dione',
  },
  'CC(C)Cc1ccc(cc1)C(C)C(=O)O': {
    name: 'Ibuprofen',
    formula: 'C13H18O2',
    iupac: '2-[4-(2-methylpropyl)phenyl]propanoic acid',
  },
  'CC1(C(N2C(S1)C(C2=O)NC(=O)Cc3ccccc3)C(=O)O)C': {
    name: 'Penicillin G',
    formula: 'C16H18N2O4S',
    iupac: '(2S,5R,6R)-3,3-dimethyl-7-oxo-6-[(2-phenylacetyl)amino]-4-thia-1-azabicyclo[3.2.0]heptane-2-carboxylic acid',
  },
  'CC(C)c1c(C(=O)Nc2ccccc2)c(c(-c3ccc(F)cc3)n1CC[C@@H](O)C[C@@H](O)CC(=O)O)-c4ccccc4': {
    name: 'Atorvastatin',
    formula: 'C33H35FN2O5',
    iupac: '(3R,5R)-7-[2-(4-fluorophenyl)-3-phenyl-4-(phenylcarbamoyl)-5-propan-2-ylpyrrol-1-yl]-3,5-dihydroxyheptanoic acid',
  },
  'CN(C)C(=N)NC(=N)N': {
    name: 'Metformin',
    formula: 'C4H11N5',
    iupac: '3-(diaminomethylidene)-1,1-dimethylguanidine',
  },
  'CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(C=C4)O': {
    name: 'Morphine',
    formula: 'C17H19NO3',
    iupac: '(4R,4aR,7S,7aR,12bS)-3-methyl-2,4,4a,7,7a,13-hexahydro-1H-4,12-methano[1]benzofuro[3,2-e]isoquinoline-7,9-diol',
  },
  'CC(=O)CC(c1ccccc1)c2c(O)c3ccccc3oc2=O': {
    name: 'Warfarin',
    formula: 'C19H16O4',
    iupac: '4-hydroxy-3-(3-oxo-1-phenylbutyl)chromen-2-one',
  },
  'COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1': {
    name: 'Omeprazole',
    formula: 'C17H19N3O3S',
    iupac: '6-methoxy-2-[(4-methoxy-3,5-dimethylpyridin-2-yl)methylsulfinyl]-1H-benzimidazole',
  },
  'CC1(C(N2C(S1)C(C2=O)NC(=O)C(c3ccc(O)cc3)N)C(=O)O)C': {
    name: 'Amoxicillin',
    formula: 'C16H19N3O5S',
    iupac: '(2S,5R,6R)-6-[[(2R)-2-amino-2-(4-hydroxyphenyl)acetyl]amino]-3,3-dimethyl-7-oxo-4-thia-1-azabicyclo[3.2.0]heptane-2-carboxylic acid',
  },
  'CN1CCCC1c2cccnc2': {
    name: 'Nicotine',
    formula: 'C10H14N2',
    iupac: '3-[(2S)-1-methylpyrrolidin-2-yl]pyridine',
  },
  'c1ccccc1': {
    name: 'Benzene',
    formula: 'C6H6',
    iupac: 'benzene',
  },
  'CCO': {
    name: 'Ethanol',
    formula: 'C2H6O',
    iupac: 'ethanol',
  },
}

const pubchemCache = new Map<string, MoleculeIdentity>()

async function resolveMoleculeIdentity(
  smiles: string,
  preferredName?: string,
  canonicalSmiles?: string
): Promise<MoleculeIdentity> {
  const clean = smiles.trim()
  if (!clean) {
    return { name: 'Custom Molecule', isKnown: false }
  }

  // 1. Check local dictionary
  if (COMMON_MOLECULES[clean]) {
    const entry = COMMON_MOLECULES[clean]
    return { name: entry.name, formula: entry.formula, iupac: entry.iupac, isKnown: true }
  }
  if (canonicalSmiles && COMMON_MOLECULES[canonicalSmiles]) {
    const entry = COMMON_MOLECULES[canonicalSmiles]
    return { name: entry.name, formula: entry.formula, iupac: entry.iupac, isKnown: true }
  }

  // 2. Check in-memory cache
  if (pubchemCache.has(clean)) {
    return pubchemCache.get(clean)!
  }

  const fallback: MoleculeIdentity = {
    name: preferredName || 'Custom Molecule',
    isKnown: Boolean(preferredName && preferredName !== 'Custom Molecule'),
  }

  // 3. Query PubChem PUG REST API
  try {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), 3500)
    const encoded = encodeURIComponent(clean)
    const url = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/${encoded}/property/Title,IUPACName,MolecularFormula/JSON`

    const resp = await fetch(url, { signal: controller.signal })
    clearTimeout(timer)

    if (resp.ok) {
      const data = await resp.json()
      const props = data?.PropertyTable?.Properties?.[0]
      if (props) {
        const resolved: MoleculeIdentity = {
          name: props.Title || preferredName || 'Custom Molecule',
          formula: props.MolecularFormula,
          iupac: props.IUPACName,
          isKnown: Boolean(props.Title),
        }
        pubchemCache.set(clean, resolved)
        if (canonicalSmiles) pubchemCache.set(canonicalSmiles, resolved)
        return resolved
      }
    }
  } catch {
    // Graceful fallback on network timeout or offline
  }

  return fallback
}

const quickSamples = [
  { name: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
  { name: 'Paracetamol', smiles: 'CC(=O)Nc1ccc(O)cc1' },
  { name: 'Caffeine', smiles: 'Cn1cnc2c1c(=O)n(c(=O)n2C)C' },
  { name: 'Piperonal', smiles: 'O=Cc1ccc2c(c1)OCO2' },
  { name: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(cc1)C(C)C(=O)O' },
  { name: 'Penicillin G', smiles: 'CC1(C(N2C(S1)C(C2=O)NC(=O)Cc3ccccc3)C(=O)O)C' },
  { name: 'Atorvastatin', smiles: 'CC(C)c1c(C(=O)Nc2ccccc2)c(c(-c3ccc(F)cc3)n1CC[C@@H](O)C[C@@H](O)CC(=O)O)-c4ccccc4' },
]

type Selection = Molecule | (LivePredictionResult & { name: string; record?: Measurement })

function MoleculeExplorer({ onSelected }: { onSelected: (record: Selection) => void }) {
  const [tab, setTab] = useState<'atlas' | 'live'>('atlas')
  const [query, setQuery] = useState('')
  const [selectedId, setSelectedId] = useState(heroMolecule.id)
  const [dimension, setDimension] = useState<'2d' | '3d'>('2d')
  const [status, setStatus] = useState('')
  const [replayCount, setReplayCount] = useState(0)

  // Live inference state
  const [liveSmiles, setLiveSmiles] = useState('')
  const [liveLoading, setLiveLoading] = useState(false)
  const [liveError, setLiveError] = useState<string | null>(null)
  const [liveResult, setLiveResult] = useState<LivePredictionResult | null>(null)
  const [measurementLine, setMeasurementLine] = useState<number>()
  const liveRecord = liveResult?.measurements.find(row => row.line === measurementLine) ?? liveResult?.measurements[0]
  const liveSmilesInput = useRef<HTMLInputElement>(null)
  const liveResults = useRef<HTMLDivElement>(null)
  const [liveIdentity, setLiveIdentity] = useState<MoleculeIdentity>({
    name: 'Aspirin',
    formula: 'C9H8O4',
    iupac: '2-acetyloxybenzoic acid',
    isKnown: true,
  })

  useEffect(() => {
    if (liveLoading) liveResults.current?.focus()
  }, [liveLoading])

  const filtered = matchingRecords(query)
  const molecule = filtered.find(r => r.id === selectedId) ?? filtered[0]


  useEffect(() => {
    if (tab === 'live' && liveResult) {
      onSelected({ ...liveResult, name: liveIdentity.name, record: liveRecord })
    } else if (tab === 'atlas' && molecule) {
      onSelected(molecule)
    }
  }, [liveIdentity.name, liveRecord, liveResult, molecule, onSelected, tab])

  function choose(record: Molecule) {
    setSelectedId(record.id)
    setStatus('')
    setReplayCount(c => c + 1)
  }

  function example(id: string) {
    const record = research.records.find(r => r.id === id)!
    setQuery('')
    choose(record)
  }

  async function copySmiles(textToCopy?: string) {
    const targetText = textToCopy || molecule?.smiles
    if (!targetText) return
    try {
      await navigator.clipboard.writeText(targetText)
      setStatus('SMILES copied to clipboard.')
    } catch {
      setStatus('Clipboard unavailable. Select the SMILES text below and copy it manually.')
    }
  }

  function download(live?: LivePredictionResult) {
    const data = live ? {
      modelSource: live.modelSource,
      smiles: live.smiles,
      canonicalSmiles: live.canonicalSmiles,
      unit: 'log10(mol/L)',
      predictions: live.predictions,
      endpoints: live.endpoints,
      geometryStatus: live.geometryStatus,
      experimental: liveRecord?.logS ?? null,
      absoluteErrors: liveRecord ? { fused: Math.abs(live.predictions.fused - liveRecord.logS) } : null,
      selectedLine: liveRecord?.line ?? null,
      measurements: live.measurements,
      measurementSource: live.measurementSource,
      evaluationNote: 'Final checkpoint fitted on all eligible rows. ESOL comparison may overlap training.',
      gatingWeights: Object.fromEntries(research.views.slice(0, 3).map((v, i) => [v.key, live.gates[i]])),
    } : resultExport(molecule)
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `tribionode-${live ? 'custom-live' : molecule.id}.json`
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    setStatus('Result exported as JSON.')
  }

  function reset() {
    setQuery('')
    setDimension('2d')
    choose(heroMolecule)
  }

  async function runLiveInference(smilesInput = liveSmiles, sampleName?: string) {
    const smilesToUse = smilesInput.trim()
    if (!smilesToUse || liveLoading) return

    setLiveSmiles(smilesToUse)
    setTab('live')
    setLiveLoading(true)
    setLiveError(null)
    setLiveResult(null)
    setStatus('Running multi-view model inference...')

    try {
      const [res, resolvedId] = await Promise.all([
        predictSmiles(smilesToUse),
        resolveMoleculeIdentity(smilesToUse, sampleName)
      ])

      let finalIdentity = resolvedId
      if (!finalIdentity.isKnown && res.canonicalSmiles) {
        finalIdentity = await resolveMoleculeIdentity(res.canonicalSmiles, sampleName, res.canonicalSmiles)
      }
      setLiveIdentity(finalIdentity)
      if (!res.conformer) setDimension('2d')
      setLiveResult(res)

      setMeasurementLine(undefined)
      setStatus('Prediction received from model.')
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Inference failed'
      setLiveError(msg)
      setStatus('Error running inference.')
    } finally {
      setLiveLoading(false)
    }
  }

  return <section id="explorer" className="section wrap" aria-labelledby="prediction-title">
    <h2 className="prediction-title" id="prediction-title">Molecular predictions</h2>

    <form
      className="prediction-form"
      aria-label="Predict a molecule"
      onSubmit={event => { event.preventDefault(); void runLiveInference() }}
    >
      <div className="prediction-entry">
        <label className="search-label" htmlFor="live-smiles-input">SMILES</label>
        <div className="live-input-row">
          <div className="live-input-field">
            <input
              id="live-smiles-input"
              ref={liveSmilesInput}
              type="text"
              className="live-smiles-input"
              value={liveSmiles}
              placeholder="e.g. CCO"
              onChange={event => setLiveSmiles(event.target.value)}
              autoCapitalize="none"
              autoComplete="off"
              autoCorrect="off"
              spellCheck={false}
              readOnly={liveLoading}
              required
              pattern={String.raw`.*\S.*`}
            />
            {liveSmiles && !liveLoading && (
              <button
                className="clear-smiles"
                type="button"
                aria-label="Clear SMILES"
                onClick={() => { setLiveSmiles(''); liveSmilesInput.current?.focus() }}
              >
                <Icon name="close" size={16} />
              </button>
            )}
          </div>
          <button className="button primary live-predict-btn" type="submit" disabled={liveLoading}>
            {liveLoading ? 'Predicting…' : 'Predict'} <Arrow />
          </button>
        </div>
      </div>
      <div className="live-samples" role="group" aria-label="Sample molecules">
        <span>Try a sample</span>
        {quickSamples.map(sample => (
          <button
            key={sample.name}
            className="live-sample-chip"
            type="button"
            disabled={liveLoading}
            onClick={() => void runLiveInference(sample.smiles, sample.name)}
          >
            {sample.name}
          </button>
        ))}
      </div>
    </form>

    <div className="explorer-top">
      <div className="explorer-mode-switch" role="group" aria-label="Prediction view">
        <button
          aria-pressed={tab === 'atlas'}
          onClick={() => setTab('atlas')}
        >
          <Icon name="molecule" size={16} /> Saved atlas
        </button>
        <button
          aria-pressed={tab === 'live'}
          onClick={() => setTab('live')}
        >
          <Icon name="sparkles" size={16} /> Live results
        </button>
      </div>
    </div>

    {tab === 'atlas' ? (
      <div className="explorer-shell">
        <aside className="explorer-sidebar" aria-label="Molecule selection">
          <div className="sidebar-top">
            <div className="small-heading"><h3>Evaluation set</h3><span>{research.meta.sampleCount}</span></div>
            <label className="search-label" htmlFor="molecule-search">Find a molecule</label>
            <div className="search-field">
              <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6" fill="none" stroke="currentColor" strokeWidth="1.6" /><path d="m15 15 5 5" stroke="currentColor" strokeWidth="1.6" /></svg>
              <input id="molecule-search" type="search" placeholder="SMILES or ESOL ID" value={query} onChange={e => { setQuery(e.target.value); setStatus('') }} />
            </div>
            <p role="status" className="micro search-count">{filtered.length} {filtered.length === 1 ? 'match' : 'matches'} in the saved evaluation</p>
            <p className="mini-label">Examples</p>
            <div className="example-buttons">{research.examples.map(e => <button key={e.id} onClick={() => example(e.id)}>{e.label}<Arrow /></button>)}</div>
          </div>
          <div className="molecule-list" role="group" aria-label="Evaluated molecules">{filtered.map(record => <button key={record.id} aria-pressed={record.id === molecule?.id} className={`molecule-option ${record.id === molecule?.id ? 'selected' : ''}`} onClick={() => choose(record)}><span><strong>{label(record)}</strong><span>{record.atoms} atoms · {record.rings} rings</span></span></button>)}{!filtered.length && <p className="empty-sidebar">No saved molecules match this search.</p>}</div>
          <button className="reset-button" onClick={reset}><Icon name="replay" />Reset explorer</button>
        </aside>

        <div className="explorer-detail" role="region" aria-label="Selected molecule results">
          {!molecule ? (
            <div className="empty-state">
              <Icon name="molecule" size={32} />
              <h3>Not present in this evaluation</h3>
              <p>"{query}" is not among the 113 Delaney ESOL benchmark molecules.</p>
              <div className="empty-state-actions">
                <button
                  className="button primary"
                  onClick={() => void runLiveInference(query)}
                  disabled={liveLoading}
                >
                  Predict this SMILES <Arrow />
                </button>
                <button className="button secondary" onClick={reset}>
                  Return to an example
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="molecule-heading">
                <div><p className="mini-label">Test observation / {String(molecule.ordinal).padStart(3, '0')}</p><h3>{label(molecule)} <span>Delaney ESOL</span></h3></div>
                <button className="button compact secondary" onClick={() => download()} aria-label="Download selected molecule result">Export result <Arrow down /></button>
              </div>
              <div className="molecule-stage">
                <div className="structure-panel">
                  <div className="structure-toolbar">
                    <span className="mini-label">Molecular structure</span>
                    <div className="structure-actions">
                      {dimension === '2d' && <button className="assemble-btn" onClick={() => setReplayCount(c => c + 1)} title="Replay molecular assembly animation" aria-label="Replay molecular assembly animation"><Icon name="replay" /> Replay assembly</button>}
                      <div className="segmented" role="group" aria-label="Structure display">
                        <button aria-pressed={dimension === '2d'} onClick={() => setDimension('2d')}>2D</button>
                        <button aria-pressed={dimension === '3d'} onClick={() => setDimension('3d')}>3D</button>
                      </div>
                    </div>
                  </div>
                  {dimension === '2d' ? (
                    <MolecularStructure2D key={molecule.id} structure={molecule.structure} name={label(molecule)} id={molecule.id} replayCount={replayCount} />
                  ) : (
                    <VisualBoundary key={`${molecule.id}-${replayCount}`}>
                      <Suspense fallback={<p className="viewer-loading" role="status">Loading conformer viewer…</p>}>
                        <ConformerViewer path={molecule.conformer} name={label(molecule)} />
                      </Suspense>
                    </VisualBoundary>
                  )}
                  <div className="structure-meta"><span>{molecule.atoms} heavy atoms</span><span>{molecule.rings} rings</span><span>{fmt(molecule.mass, 2)} g/mol</span></div>
                </div>
                <div className="observation-card">
                  <p className="mini-label">Experimental log solubility</p>
                  <strong>{fmt(molecule.target)}</strong>
                  <span className="unit">log₁₀(mol/L)</span>
                  <div className="observed-divider" />
                  <p className="mini-label">Fused prediction</p>
                  <span className="fused-value">{fmt(molecule.predictions.fused)}</span>
                  <span className="error-pill">Absolute error {fmt(absoluteError(molecule, 'fused'))}</span>
                  <p className="micro">Saved test observation.</p>
                </div>
              </div>
              <div className="smiles-box">
                <div className="small-heading"><span className="mini-label">Source SMILES</span><button onClick={() => copySmiles()} className="text-button" aria-label="Copy SMILES">Copy SMILES <Icon name="copy" /></button></div>
                <code>{molecule.smiles}</code>
              </div>
              <div className="prediction-cards">
                {research.views.map(view => (
                  <div key={view.key} style={{ '--view-color': view.color } as CSSProperties}>
                    <p>{view.label}<span>{view.name}</span></p>
                    <strong>{fmt(molecule.predictions[view.key])}</strong>
                    <span className="micro">Abs. error {fmt(absoluteError(molecule, view.key))}</span>
                  </div>
                ))}
              </div>
              <PredictionComparison molecule={molecule} />
              <Gating molecule={molecule} />
            </>
          )}
          <p className="interaction-status" role="status">{status}</p>
        </div>
      </div>
    ) : (
      <div className="explorer-shell live-results-shell">
        <div className="explorer-detail" ref={liveResults} tabIndex={-1} role="region" aria-label="Live inference results">
          {liveError && (
            <div className="live-error-box" role="alert">
              <span>{liveError}</span>
              <button
                type="button"
                className="button compact secondary"
                onClick={() => void runLiveInference()}
                disabled={liveLoading || !liveSmiles.trim()}
              >
                <Icon name="replay" size={14} /> Retry
              </button>
            </div>
          )}

          {liveLoading ? (
            <div className="empty-live-state">
              <p>Running prediction…</p>
            </div>
          ) : liveResult ? (
            <>
              <div className="molecule-heading">
                <div className="live-molecule-name">
                  <h3>{liveIdentity.name}</h3>
                  {liveIdentity.formula && <span className="formula-tag">{liveIdentity.formula}</span>}
                </div>
                <button
                  className="button compact secondary"
                  onClick={() => download(liveResult)}
                >
                  Export JSON <Icon name="download" size={16} />
                </button>
              </div>

              <p className="prediction-notice">TriBioNode Unified · 86 targets across 16 datasets. Saved atlas shows the earlier ESOL model.</p>

              <div className="molecule-stage">
                <div className="structure-panel">
                  <div className="structure-toolbar">
                    <span className="mini-label">Molecular structure</span>
                    <div className="structure-actions">
                      <div className="segmented" role="group" aria-label="Structure display">
                        <button aria-pressed={dimension === '2d'} onClick={() => setDimension('2d')}>2D</button>
                        <button disabled={!liveResult.conformer} aria-pressed={dimension === '3d'} onClick={() => setDimension('3d')}>3D</button>
                      </div>
                    </div>
                  </div>

                  {dimension === '2d' && liveResult.structureSvg ? (
                    <MolecularStructure2D
                      key={liveResult.canonicalSmiles}
                      structure={liveResult.structureSvg}
                      name={liveIdentity.name}
                      id="custom-live"
                    />
                  ) : dimension === '3d' && liveResult.conformer ? (
                    <VisualBoundary key={`live-conformer-${liveResult.canonicalSmiles}`}>
                      <Suspense fallback={<p className="viewer-loading" role="status">Loading conformer viewer…</p>}>
                        <ConformerViewer directGeometry={liveResult.conformer as Geometry} name={liveIdentity.name} />
                      </Suspense>
                    </VisualBoundary>
                  ) : (
                    <div style={{ padding: '36px 16px', textAlign: 'center', color: 'var(--text-2)' }}>
                      <p>Structure unavailable.</p>
                    </div>
                  )}

                  {liveResult.geometryStatus !== 'converged' && (
                    <p className="geometry-note">{liveResult.conformer
                      ? 'Approximate 3D geometry · MMFF94 reached its iteration limit.'
                      : '3D unavailable · Only sequence and graph features were used.'}</p>
                  )}
                  <div className="structure-meta">
                    <span>{liveResult.metrics.atoms} heavy atoms</span>
                    <span>{liveResult.metrics.rings} {liveResult.metrics.rings === 1 ? 'ring' : 'rings'}</span>
                    <span>{fmt(liveResult.metrics.mass, 2)} g/mol</span>
                    {liveResult.metrics.logP !== undefined && <span>LogP: {liveResult.metrics.logP}</span>}
                  </div>
                </div>

                <LiveSummary result={liveResult} record={liveRecord} onChange={setMeasurementLine} />
              </div>
              <EndpointResults endpoints={liveResult.endpoints} />

              <div className="smiles-box">
                <div className="small-heading">
                  <span className="mini-label">SMILES</span>
                  <button onClick={() => copySmiles(liveResult.smiles)} className="text-button" aria-label="Copy SMILES">
                    Copy <Icon name="copy" />
                  </button>
                </div>
                <code>{liveResult.smiles}</code>
              </div>

              <details className="prediction-details">
                <summary>Prediction details</summary>
                <dl>
                  <dt>Model source</dt>
                  <dd>{liveResult.modelSource}</dd>
                  <dt>Geometry</dt>
                  <dd>{liveResult.geometryStatus.replaceAll('_', ' ')}</dd>
                  {liveIdentity.iupac && <><dt>IUPAC name</dt><dd>{liveIdentity.iupac}</dd></>}
                </dl>
              </details>
            </>
          ) : !liveError && (
            <div className="empty-live-state">
              <p>No predictions yet.</p>
            </div>
          )}
          <p className="interaction-status" role="status">{status}</p>
        </div>
      </div>
    )}
  </section>
}

const architectureNotes = [
  { title: 'The molecule as a sequence', input: 'SMILES string', detail: 'Character embeddings and a Transformer encode SMILES. Trained from scratch; no pretrained ChemBERTa weights.', representation: '1D', symbol: 'C C ( O )', annotation: 'Character-level Transformer' },
  { title: 'The molecule as a connected structure', input: 'Atoms + bonds + BRICS motifs', detail: 'Atom messages, BRICS pooling and a motif Transformer encode structure. Computed ECFP4 features are unused.', representation: '2D', symbol: 'molecule', annotation: 'Atom + motif graph encoder' },
  { title: 'The molecule as spatial relationships', input: 'Conformer distance features', detail: 'Atom features and fixed RBF distances encode geometry. The coordinate-update branch does not affect predictions.', representation: '3D', symbol: 'geometry', annotation: 'Distance-based geometric encoder' },
]

function Architecture({ molecule }: { molecule: Selection }) {
  const target = 'target' in molecule ? molecule.target : molecule.record?.logS
  const name = 'ordinal' in molecule ? label(molecule) : molecule.name
  const [selected, setSelected] = useState(0)
  const live = 'endpoints' in molecule
  const notes = live ? [
    { ...architectureNotes[0], annotation: 'Frozen ChemBERTa', detail: 'The sequence encoder pools token representations from ChemBERTa and projects them to the shared feature space.' },
    { ...architectureNotes[1], annotation: 'Atom and motif graph', detail: 'Bond-weighted atom messages are pooled into BRICS fragments. A Transformer relates the fragments to one another.' },
    { ...architectureNotes[2], annotation: 'Spatial encoder', detail: 'The model refines coordinates and encodes local distances. When coordinates are unavailable the fusion layer masks this view.' },
  ] : architectureNotes
  const note = notes[selected]
  const view = research.views[selected]
  return <section id="architecture" className="section wrap"><SectionHeading title="Model architecture"><p>Select a view to inspect {live ? 'the unified encoder and its routing weight' : 'the saved ESOL model and its view prediction'}.</p></SectionHeading><div className="architecture-grid"><div className="architecture-diagram"><p className="mini-label diagram-caption">{live ? 'TriBioNode Unified' : 'Saved ESOL model'}</p><div className="encoder-row">{notes.map((item, i) => <button key={item.representation} aria-pressed={i === selected} onClick={() => setSelected(i)} style={{ '--view-color': research.views[i].color } as CSSProperties}><span className="encoder-number">0{i + 1} / {item.representation}</span><span className="encoder-symbol" aria-hidden="true">{item.symbol === "molecule" || item.symbol === "geometry" ? <Icon name={item.symbol} size={30} /> : item.symbol}</span><strong>{research.views[i].name}</strong><span>{item.annotation}</span></button>)}</div><div className="flow-connectors" aria-hidden="true"><span /><span /><span /></div>{live ? <><div className="contrastive-strip">Cross-modal attention</div><div className="flow-down" aria-hidden="true"><Arrow down /></div><div className="fusion-row"><div>View gating<span>Available views only</span></div><Arrow /><div>Residual predictor<span>86 targets</span></div></div><div className="flow-down" aria-hidden="true"><Arrow down /></div><div className="output-node">Unified output <span>88 values</span></div></> : <><div className="contrastive-strip"><span className="connection-dot" />Contrastive alignment <span className="micro">shared training objective</span></div><div className="flow-down" aria-hidden="true"><Arrow down /></div><div className="fusion-row"><div>Dynamic view gating<span>Weighted representation</span></div><span aria-hidden="true">+</span><div>Cross-modal Transformer<span>Interactions between views</span></div></div><div className="flow-down" aria-hidden="true"><Arrow down /></div><div className="output-node">Fused property prediction <span>log solubility</span><Arrow /></div></>}</div><div className="architecture-note" style={{ '--view-color': view.color } as CSSProperties}><p className="mini-label">View {selected + 1} / {note.representation} representation</p><h3>{note.title}</h3><p>{note.detail}</p><div className="input-label"><span className="mini-label">Input</span><span>{note.input}</span></div><div className="architecture-prediction"><p>Selected explorer molecule <strong>{name}</strong></p><span>{live ? `${fmt(molecule.gates[selected]*100,2)}%` : fmt(molecule.predictions[view.key])}<small>{live ? 'gating weight' : 'log₁₀(mol/L)'}</small></span><p className="micro">{live ? `Joint ESOL ${fmt(molecule.predictions.fused)}` : 'View-specific prediction'} · Experimental {target === undefined ? 'unavailable' : fmt(target)}</p></div></div></div><p className="footnote">{live ? 'The unified checkpoint outputs one joint prediction per endpoint. Routing weights do not measure confidence.' : 'All four prediction heads were jointly trained for this saved ESOL run.'}</p></section>
}

function ResearchResources() {
  const resources = [
    { name: 'Saved test predictions', detail: 'Fused predictions + per-molecule routing weights · CSV', path: 'tribionode_fused_predictions.csv', tag: '113 rows' },
    { name: 'Evaluation summary', detail: 'Four prediction heads · RMSE, MAE, R² · CSV', path: 'views_evaluation_summary.csv', tag: 'Measured' },
    { name: 'Source provenance', detail: 'Revision, SHA-256 checksums, and preparation method · JSON', path: 'provenance.json', tag: 'Traceable' },
  ]
  return <section id="research" className="section research-section"><div className="wrap"><SectionHeading title="Research resources"><p>Downloads and evaluation notes for the earlier ESOL model.</p></SectionHeading><div className="research-grid"><article className="research-story"><p className="mini-label">The research question</p><h3>Multi-view molecular learning</h3><p>TriBioNode v2 unites molecular sequence tokens, hierarchical atom–motif graphs, and 3D spatial conformer features. The exploratory notebook covers 16 datasets. The saved evaluation covers ESOL.</p><p>The fused head has the lowest RMSE among the jointly trained heads in this saved ESOL run. Broader performance claims require further evaluation.</p></article><article className="evidence-card"><p className="mini-label">How to read these results</p><h3>Evaluation notes</h3><ul><li><strong>Evaluation protocol</strong><span>The reconstructed 80/10/10 scaffold split matches all 113 saved test structures and measurements.</span></li><li><strong>A single saved run</strong><span>One saved run with {research.meta.sampleCount} observations; no seed variability or calibrated uncertainty established.</span></li><li><strong>Implementation limits</strong><span>Checkpoint storage is shared and coordinate updates do not affect predictions. Correct these before re-evaluation.</span></li><li><strong>Proposed work versus measured work</strong><span>Only the saved ESOL predictions support the measured metrics shown here.</span></li></ul></article></div><div className="resources-heading"><h3>Source downloads</h3><span className="mini-label">Download & reproduce</span></div><div className="resource-list">{resources.map(r => <a key={r.path} className="resource-link" href={asset(`downloads/${r.path}`)} download><span className="resource-icon" aria-hidden="true"><Icon name="download" size={22} /></span><span><strong>{r.name}</strong><small>{r.detail}</small></span><span className="resource-tag">{r.tag}</span><Arrow /></a>)}</div><details className="additional-resources"><summary>View-specific CSVs & manuscript draft <Icon name="plus" /></summary><div><p className="micro">Unvalidated manuscript draft. Additional tables and claims are not established by this saved evaluation; figure links refer to the source repository.</p><div className="download-chips">{research.views.slice(0, 3).map((v, i) => <a key={v.key} href={asset(`downloads/view${i + 1}_predictions_and_metrics.csv`)} download>{v.label} predictions <Icon name="download" /></a>)}<a href={asset('downloads/manuscript-draft.md')} download>Unvalidated manuscript draft <Icon name="download" /></a><a href={asset('downloads/TriBioNode_v2_Easy_English.pdf')} download>Easy English draft (PDF)</a><a href={asset('downloads/README.txt')} download>Artifact notes <Icon name="download" /></a></div></div></details><div className="provenance-line"><span className="status-badge"><span />Checked against saved artifacts</span><span>Source revision <code>{research.meta.sourceRevision?.slice(0, 7) ?? 'unavailable'}</code> · Molecular drawings: RDKit {research.meta.rdkitVersion}</span></div></div></section>
}

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false)
  const [logoPaused, setLogoPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  useEffect(() => {
    const preference = matchMedia('(prefers-reduced-motion: reduce)')
    const update = () => { if (preference.matches) setLogoPaused(true) }
    preference.addEventListener('change', update)
    return () => preference.removeEventListener('change', update)
  }, [])
  const [activeSection, setActiveSection] = useState('overview')
  const [scrolled, setScrolled] = useState(false)
  const menuButton = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    const initialSection = document.getElementById(window.location.hash.slice(1))
    initialSection?.scrollIntoView({ behavior: 'instant' })
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) if (entry.isIntersecting) setActiveSection(entry.target.id)
    }, { rootMargin: '-15% 0px -65% 0px' })
    document.querySelectorAll('main section[id]').forEach(section => observer.observe(section))
    return () => { observer.disconnect(); window.removeEventListener('scroll', onScroll) }
  }, [])
  const [selectedMolecule, setSelectedMolecule] = useState<Selection>(heroMolecule)
  const links = [['overview', 'Overview'], ['explorer', 'Molecules'], ['results', 'Results'], ['architecture', 'Architecture'], ['research', 'Resources']]
  return <>
    <a className="skip-link" href="#main">Skip to main content</a>
    <header className={`site-header ${scrolled ? 'scrolled' : ''}`} onKeyDown={event => {
      if (event.key === 'Escape' && menuOpen) { setMenuOpen(false); menuButton.current?.focus() }
    }}><div className="wrap header-inner"><Logo paused={logoPaused} /><button ref={menuButton} className="menu-button" aria-expanded={menuOpen} aria-controls="main-navigation" onClick={() => setMenuOpen(!menuOpen)}>{menuOpen ? 'Close menu' : 'Menu'}<Icon name={menuOpen ? "close" : "menu"} /></button><nav id="main-navigation" aria-label="Main navigation" className={menuOpen ? 'is-open' : ''}>{links.map(([id, name]) => <a key={id} href={`#${id}`} aria-current={activeSection === id ? 'location' : undefined} onClick={() => setMenuOpen(false)}>{name}</a>)}</nav><a className="header-action" href="#explorer">Predict a molecule <Arrow /></a></div></header>
    <main id="main"><ArchitectureFilm paused={logoPaused} setPaused={setLogoPaused} />
      <MoleculeExplorer onSelected={setSelectedMolecule} />
      <section id="results" className="section results-section"><div className="wrap"><SectionHeading title="Evaluation & Comprehensive Benchmarks"><p>Historical results for the earlier ESOL model. These scores do not evaluate the live Unified checkpoint.</p></SectionHeading><VisualBoundary><Suspense fallback={<div className="chart-loading" role="status">Loading measured result charts…</div>}><ResultsCharts /></Suspense></VisualBoundary><div className="results-caption"><span className="connection-dot" /><p>ESOL · log₁₀(mol/L) · Single saved run. See evaluation notes for limitations.</p></div></div></section>
      <Architecture molecule={selectedMolecule} />
      <ResearchResources />
    </main><footer className="site-footer"><div className="wrap footer-main"><div><Logo paused={logoPaused} /><p>Multi-view molecular property prediction.</p></div><div><span className="mini-label">Explore</span><a href="#explorer">Molecules</a><a href="#results">Measured results</a><a href="#architecture">Model architecture</a></div><div><span className="mini-label">Research snapshot</span><p>Delaney ESOL · {research.meta.sampleCount} test observations<br />For research and education.</p><a href={asset('downloads/provenance.json')} download>Download provenance <Icon name="download" /></a></div></div><div className="wrap footer-bottom"><span>TriBioNode / Molecular Research</span><a href="#overview">Back to top <Icon name="up" /></a></div></footer>
  </>
}
