import './style.css'
import { countWords } from './engine/segment.ts'
import type { FromWorker, Report, ToWorker } from './protocol.ts'
import { renderReliability, renderResult } from './render.ts'
import { SAMPLE_AI, SAMPLE_HUMAN } from './samples.ts'

const MAX_CHARS = 100_000
// Set by the GitHub Pages build: no model choice, analysis waits for the enhanced model.
const ENHANCED_ONLY = import.meta.env.VITE_ENHANCED_ONLY === 'true'
// The PDF export is hidden by default so the result is never presented as a document
// to keep or show as evidence. Its code stays; build with VITE_SHOW_EXPORT=true to bring it back.
const SHOW_EXPORT = import.meta.env.VITE_SHOW_EXPORT === 'true'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const input = $<HTMLTextAreaElement>('text')
const analyzeButton = $<HTMLButtonElement>('analyze')
const status = $('status')
const sampleButtons = ['sample-human', 'sample-ai'].map((id) => $<HTMLButtonElement>(id))
const limitMessage = 'Text exceeds the 100,000-character limit. Shorten it before analysing.'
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

const megabytes = (b: number) => `${(b / 1e6).toFixed(1)} MB`

// Theme: dark by default, light when chosen. public/theme.js applies a saved choice before first paint.
const themeToggle = $<HTMLButtonElement>('theme-toggle')
function syncThemeToggle() {
  const light = document.documentElement.dataset.theme === 'light'
  themeToggle.textContent = light ? 'Dark mode' : 'Light mode'
  themeToggle.setAttribute('aria-label', light ? 'Switch to dark mode' : 'Switch to light mode')
}
themeToggle.addEventListener('click', () => {
  const light = document.documentElement.dataset.theme !== 'light'
  document.documentElement.dataset.theme = light ? 'light' : 'dark'
  try {
    if (light) localStorage.setItem('theme', 'light')
    else localStorage.removeItem('theme')
  } catch {}
  syncThemeToggle()
})
syncThemeToggle()

// Printing always uses the light theme, then puts the saved one back.
// Listening for the events also covers Cmd/Ctrl+P.
let themeBeforePrint: string | undefined
window.addEventListener('beforeprint', () => {
  themeBeforePrint = document.documentElement.dataset.theme
  document.documentElement.dataset.theme = 'light'
})
window.addEventListener('afterprint', () => {
  document.documentElement.dataset.theme = themeBeforePrint
})
// Result detail: "simple" shows the verdict, the text and the closing note; "detailed"
// adds the score ruler and the full breakdown. The choice is remembered.
function setView(view: 'simple' | 'detailed', save = true) {
  $('results').dataset.view = view
  $('view-simple').setAttribute('aria-pressed', String(view === 'simple'))
  $('view-detailed').setAttribute('aria-pressed', String(view === 'detailed'))
  if (save) {
    try {
      if (view === 'detailed') localStorage.setItem('view', 'detailed')
      else localStorage.removeItem('view')
    } catch {}
  }
}
let savedView: string | null = null
try {
  savedView = localStorage.getItem('view')
} catch {}
setView(savedView === 'detailed' ? 'detailed' : 'simple', false)
$('view-simple').addEventListener('click', () => setView('simple'))
$('view-detailed').addEventListener('click', () => setView('detailed'))

// "How reliable is this?" in the closing note opens the reliability section.
$('about-link').addEventListener('click', (e) => {
  e.preventDefault()
  const about = $<HTMLDetailsElement>('about')
  about.open = true
  about.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
  about.querySelector('summary')?.focus({ preventScroll: true })
})

$('export').hidden = !SHOW_EXPORT
$('export').addEventListener('click', () => window.print())

/** Switch between writing and result views. */
function show(view: 'compose' | 'results') {
  $('compose').hidden = view !== 'compose'
  $('results').hidden = view !== 'results'
}

function updateControls() {
  const words = countWords(input.value)
  $('count').textContent = `${words.toLocaleString()} ${words === 1 ? 'word' : 'words'}`
  const oversized = input.value.length > MAX_CHARS
  analyzeButton.disabled = !ready || busy || words === 0 || oversized
  // Samples are offered only on an empty page, so they never replace someone's own text.
  $('samples').hidden = input.value.trim() !== ''
  for (const button of sampleButtons) button.disabled = busy
  if (oversized && ready && !busy) status.textContent = limitMessage
  else if (status.textContent === limitMessage) status.textContent = ''
}

function analyze() {
  if (analyzeButton.disabled) return
  busy = true
  updateControls()
  status.textContent = 'Analysing…'
  analysedText = input.value
  send({ type: 'analyze', id: ++requestId, text: analysedText, enhanced: enhancedBox.checked && enhancedReady })
}

function showReliability() {
  if (!report) return
  const enhanced = enhancedBox.checked && !!report.enhanced
  renderReliability((enhanced && report.enhanced) || report.core, enhanced ? 'enhanced' : 'core')
}

worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
  switch (data.type) {
    case 'ready':
      ready = !ENHANCED_ONLY
      report = data.report
      status.textContent = ''
      if (data.enhancedBytes) {
        $('enhanced-row').hidden = false
        $('enhanced-note').textContent = `More accurate but slower. Downloads about ${megabytes(data.enhancedBytes)} once, and still runs on your device.`
      }
      if (ENHANCED_ONLY) {
        if (data.enhancedBytes) {
          status.textContent = 'Loading model…'
          $('enhanced-note').textContent = `Downloading about ${megabytes(data.enhancedBytes)}. It runs on your device.`
          send({ type: 'load-enhanced' })
        } else status.textContent = 'Could not load the model. Reload the page to try again.'
      }
      showReliability()
      updateControls()
      break
    case 'result':
      if (data.id !== requestId) return
      busy = false
      status.textContent = ''
      renderResult(data.result, analysedText, data.humanShare)
      updateControls()
      show('results')
      window.scrollTo({ top: 0 })
      $('verdict').focus({ preventScroll: true })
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
      showReliability()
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
        showReliability()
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

input.addEventListener('input', () => {
  // Editing makes a pending result stale; drop it rather than switch views mid-sentence.
  if (busy) {
    requestId++
    busy = false
    status.textContent = ''
  }
  updateControls()
})
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) analyze()
})
analyzeButton.addEventListener('click', analyze)
enhancedBox.addEventListener('change', () => {
  if (enhancedBox.checked && !enhancedReady) {
    enhancedBox.disabled = true
    send({ type: 'load-enhanced' })
  }
  showReliability()
})
const fill = (text: string) => {
  if (busy) return
  input.value = text
  updateControls()
  analyze()
}
$('sample-human').addEventListener('click', () => fill(SAMPLE_HUMAN))
$('sample-ai').addEventListener('click', () => fill(SAMPLE_AI))

function backToWriting(clear: boolean) {
  requestId++
  busy = false
  status.textContent = ''
  if (clear) input.value = ''
  $('timing').textContent = ''
  updateControls()
  show('compose')
  window.scrollTo({ top: 0 })
  input.focus()
}
$('clear').addEventListener('click', () => backToWriting(true))
$('edit').addEventListener('click', () => backToWriting(false))
$('new-text').addEventListener('click', () => backToWriting(true))
updateControls()
