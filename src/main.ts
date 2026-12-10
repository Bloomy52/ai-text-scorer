import './style.css'
import { countWords } from './engine/segment.ts'
import type { Analysis, Metric } from './engine/types.ts'
import type { FromWorker, Report, ReportRow, ToWorker } from './protocol.ts'
import { SAMPLE_AI, SAMPLE_HUMAN } from './samples.ts'

const MAX_CHARS = 100_000
// Set by the GitHub Pages build: no model choice, analysis waits for the enhanced model.
const ENHANCED_ONLY = import.meta.env.VITE_ENHANCED_ONLY === 'true'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const input = $<HTMLTextAreaElement>('text')
const analyzeButton = $<HTMLButtonElement>('analyze')
const status = $('status')
const sampleButtons = ['sample-human', 'sample-ai'].map((id) => $<HTMLButtonElement>(id))
const limitMessage = 'Text exceeds the 100,000-character limit. Shorten it before analyzing.'
const enhancedBox = $<HTMLInputElement>('enhanced')
if (ENHANCED_ONLY) {
  enhancedBox.checked = true
  $('enhanced-switch').hidden = true
}

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
const send = (m: ToWorker) => worker.postMessage(m)

let ready = false
let busy = false
let requestId = 0
let analysedText = ''
let report: Report | null = null
let enhancedReady = false
let enhancedBytes = 0

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: { className?: string; text?: string } = {},
  ...children: Node[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag)
  if (props.className) node.className = props.className
  if (props.text !== undefined) node.textContent = props.text
  node.append(...children)
  return node
}

const percent = (x: number) => `${Math.round(x * 100)}%`
const megabytes = (b: number) => `${(b / 1e6).toFixed(1)} MB`

function updateControls() {
  const words = countWords(input.value)
  $('count').textContent = `${words.toLocaleString()} ${words === 1 ? 'word' : 'words'}`
  const oversized = input.value.length > MAX_CHARS
  analyzeButton.disabled = !ready || busy || words === 0 || oversized
  for (const button of sampleButtons) button.disabled = busy
  if (oversized && ready && !busy) {
    status.textContent = limitMessage
    $('results').hidden = true
  } else if (status.textContent === limitMessage) status.textContent = ''
}

function analyze() {
  if (analyzeButton.disabled) return
  busy = true
  updateControls()
  status.textContent = 'Analysing…'
  analysedText = input.value
  send({ type: 'analyze', id: ++requestId, text: analysedText, enhanced: enhancedBox.checked && enhancedReady })
}

const VERDICTS = {
  'likely-ai': ['Likely AI-generated', 'The text has patterns that were common in AI writing and rare in human writing.'],
  'likely-human': ['Likely human-written', 'No strong AI patterns found. This does not rule out AI involvement.'],
  inconclusive: ['Inconclusive', 'The evidence does not support a call either way.'],
} as const

function render(result: Analysis) {
  const results = $('results')
  results.hidden = false
  results.dataset.verdict = result.verdict

  const [title, detail] = VERDICTS[result.verdict]
  $('verdict').textContent = title
  $('verdict-detail').textContent = detail
  const tooShort = result.words < 50
  $('score').textContent = tooShort ? '—' : String(Math.round(result.probability * 100))

  const meter = $('meter')
  const { human, ai } = result.thresholds
  meter.style.setProperty('--human-edge', `${human * 100}%`)
  meter.style.setProperty('--ai-edge', `${ai * 100}%`)
  meter.setAttribute(
    'aria-label',
    tooShort ? 'No score: text too short' : `Score ${Math.round(result.probability * 100)} out of 100`,
  )
  $('meter-needle').style.left = `${result.probability * 100}%`
  $('meter-needle').hidden = tooShort

  $('caveats').replaceChildren(...result.caveats.map((c) => el('li', { text: c })))

  $('engine-note').hidden = result.engine !== 'enhanced'
  renderFactors(result)
  renderPassages(result)
  renderMetrics(result.metrics)
  $('timing').textContent =
    `Analysed ${result.words.toLocaleString()} words in ${result.elapsedMs.toFixed(0)} ms ` +
    `on your device with the ${result.engine} model.`
}

function renderFactors(result: Analysis) {
  const max = Math.max(...result.factors.map((f) => Math.abs(f.weight)), 1e-6)
  const items = result.factors.map((f) => {
    const bar = el('span', { className: 'bar' })
    bar.style.width = `${Math.max(8, (Math.abs(f.weight) / max) * 100)}%`
    const li = el(
      'li',
      {},
      el('strong', { text: f.label }),
      el('p', { className: 'muted', text: f.help }),
    )
    if (f.value !== undefined) {
      li.append(el('p', { className: 'muted', text: `Yours: ${f.value} · typical human ${f.typicalHuman} · typical AI ${f.typicalAI}` }))
    }
    li.append(
      el('span', { className: `impact ${f.toward}` }, bar, document.createTextNode(f.toward === 'ai' ? 'toward AI' : 'toward human')),
    )
    return li
  })
  $('factors').replaceChildren(...(items.length ? items : [el('li', { text: 'Not enough text to attribute the score.' })]))
}

function renderPassages(result: Analysis) {
  const scored = result.segments.filter((s) => s.probability !== null)
  const card = $('passages-card')
  // With a single passage this would just repeat the overall score.
  card.hidden = scored.length < 2
  if (card.hidden) return
  $('passages-note').textContent =
    'Passages usually group several sentences. A long sentence can form its own passage. ' +
    'Passage scores are noticeably less reliable than the overall result.'
  const nodes: Node[] = []
  let at = 0
  for (const s of result.segments) {
    if (s.start > at) nodes.push(document.createTextNode(analysedText.slice(at, s.start)))
    const mark = el('mark', { text: analysedText.slice(s.start, s.end) })
    if (s.probability !== null) {
      if (s.level === 'strong') mark.className = 'hi'
      else if (s.level === 'weak') mark.className = 'mid'
      mark.title = `Passage score ${Math.round(s.probability * 100)}`
    }
    nodes.push(mark)
    at = s.end
  }
  nodes.push(document.createTextNode(analysedText.slice(at)))
  $('passages').replaceChildren(...nodes)
}

const num = (x: number) => (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(2))

function renderMetrics(metrics: Metric[]) {
  const groups = new Map<string, Metric[]>()
  for (const m of metrics) groups.set(m.group, [...(groups.get(m.group) ?? []), m])
  const open = new Set(
    Array.from(document.querySelectorAll<HTMLDetailsElement>('#metrics details[open]'), (d) => d.dataset.group),
  )
  const sections = [...groups].map(([group, items], i) => {
    const head = el('tr', {}, ...['Metric', 'Yours', 'Human', 'AI'].map((h) => el('th', { text: h })))
    const rows = items.map((m) => {
      const name = el('td', { text: m.label })
      name.title = m.help
      const range = ([lo, mid, hi]: [number, number, number]) =>
        el('td', { text: num(mid) }, el('small', { text: `${num(lo)}–${num(hi)}` }))
      return el('tr', {}, name, el('td', { text: num(m.value) }), range(m.human), range(m.ai))
    })
    const details = el(
      'details',
      {},
      el('summary', { text: group }),
      el('div', { className: 'table-scroll' }, el('table', {}, el('thead', {}, head), el('tbody', {}, ...rows))),
    )
    details.dataset.group = group
    details.open = open.has(group) || (!open.size && i === 0)
    return details
  })
  $('metrics').replaceChildren(...sections)
}

function renderReliability() {
  if (!report) return
  const rows: ReportRow[] = (enhancedBox.checked && report.enhanced) || report.core
  const head = el('tr', {}, ...['Test set', 'AI caught', 'Humans wrongly flagged', 'AUC'].map((h) => el('th', { text: h })))
  const body = rows.map((r) =>
    el(
      'tr',
      {},
      el('td', { text: r.set }, el('small', { text: `${r.nAI.toLocaleString()} AI · ${r.nHuman.toLocaleString()} human` })),
      el('td', { text: percent(r.detected) }),
      el('td', { text: `${(r.falsePositives * 100).toFixed(1)}%` }),
      el('td', { text: r.auc.toFixed(2) }),
    ),
  )
  $('reliability').replaceChildren(
    el('p', {
      className: 'muted',
      text: `Measured on text the ${enhancedBox.checked ? 'enhanced' : 'core'} model never saw during training. "AI caught" counts only confident "likely AI" verdicts. AUC: 1.0 is perfect, 0.5 is a coin flip.`,
    }),
    el('div', { className: 'table-scroll' }, el('table', {}, el('thead', {}, head), el('tbody', {}, ...body))),
  )
}

worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
  switch (data.type) {
    case 'ready':
      ready = !ENHANCED_ONLY
      report = data.report
      status.textContent = ''
      if (data.enhancedBytes) {
        enhancedBytes = data.enhancedBytes
        $('enhanced-row').hidden = false
        $('enhanced-note').textContent = `More accurate but slower. Downloads about ${megabytes(enhancedBytes)} once, still runs on your device.`
      }
      if (ENHANCED_ONLY) {
        if (data.enhancedBytes) {
          status.textContent = 'Loading model…'
          $('enhanced-note').textContent = `Downloading about ${megabytes(enhancedBytes)}. It runs on your device.`
          send({ type: 'load-enhanced' })
        } else status.textContent = 'Could not load the model. Reload the page to try again.'
      }
      renderReliability()
      updateControls()
      break
    case 'result':
      if (data.id !== requestId) return
      busy = false
      status.textContent = ''
      render(data.result)
      updateControls()
      $('results').scrollIntoView({ block: 'nearest', behavior: 'smooth' })
      break
    case 'enhanced-progress':
      $('enhanced-note').textContent = `Downloading ${megabytes(data.loaded)} of ${megabytes(data.total)}…`
      break
    case 'enhanced-ready':
      enhancedReady = true
      enhancedBox.disabled = false
      if (ENHANCED_ONLY) {
        ready = true
        status.textContent = ''
        $('enhanced-row').hidden = true
        updateControls()
      } else $('enhanced-note').textContent = 'Ready. Analyses now use the enhanced model.'
      renderReliability()
      break
    case 'error':
      if (data.scope === 'analyze' && data.id !== requestId) return
      if (data.scope === 'enhanced' && ENHANCED_ONLY) {
        $('enhanced-row').hidden = true
        status.textContent = `Could not load the model: ${data.message}. Reload the page to try again.`
      } else if (data.scope === 'enhanced') {
        enhancedBox.checked = false
        enhancedBox.disabled = false
        $('enhanced-note').textContent = `Could not load the enhanced model: ${data.message}`
        renderReliability()
      } else {
        busy = false
        status.textContent = `${data.scope === 'init' ? 'Could not load the model' : 'Analysis failed'}: ${data.message}`
        updateControls()
      }
  }
}
worker.onerror = (e) => {
  status.textContent = `The analysis worker failed to start. ${e.message}`
}

input.addEventListener('input', updateControls)
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) analyze()
})
analyzeButton.addEventListener('click', analyze)
enhancedBox.addEventListener('change', () => {
  if (enhancedBox.checked && !enhancedReady) {
    enhancedBox.disabled = true
    send({ type: 'load-enhanced' })
  }
  renderReliability()
})
const fill = (text: string) => {
  if (busy) return
  input.value = text
  updateControls()
  analyze()
}
$('sample-human').addEventListener('click', () => fill(SAMPLE_HUMAN))
$('sample-ai').addEventListener('click', () => fill(SAMPLE_AI))
$('clear').addEventListener('click', () => {
  input.value = ''
  requestId++
  busy = false
  status.textContent = ''
  $('results').hidden = true
  updateControls()
  input.focus()
})
updateControls()
