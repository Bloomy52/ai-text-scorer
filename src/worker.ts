/**
 * All model loading and inference happens here, off the main thread. The only
 * network requests are GETs for the model files that ship with the site.
 */
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { analyze, type Enhanced } from './engine/analyze.ts'
import { CoreModel } from './engine/model.ts'
import type { EnhancedConfig } from './engine/neural.ts'
import { parseVocab } from './engine/wordpiece.ts'
import { type HumanRates, humanShare } from './odds.ts'
import type { FromWorker, Report, ToWorker } from './protocol.ts'

const post = (m: FromWorker) => postMessage(m)
const modelUrl = (path: string) => new URL(`../model/${path}`, self.location.href).href

async function get(url: string): Promise<Response> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`${res.status} while fetching ${url.split('/').pop()}`)
  return res
}

let core: CoreModel
let enhanced: Enhanced | null = null
let enhancedConfig: EnhancedConfig | null = null
let rates: HumanRates | null = null

async function init() {
  const [config, ngram, trees, reflm, report] = await Promise.all([
    get(modelUrl('core.json')).then((r) => r.json()),
    get(modelUrl('ngram.bin')).then((r) => r.arrayBuffer()),
    get(modelUrl('trees.bin')).then((r) => r.arrayBuffer()),
    get(modelUrl('reflm.bin')).then((r) => r.arrayBuffer()),
    get(modelUrl('report.json')).then((r) => r.json() as Promise<Report>),
  ])
  core = new CoreModel(config, ngram, trees, reflm)
  // Warm the JIT so the first real analysis is not an outlier.
  await analyze('The quick brown fox jumps over the lazy dog. '.repeat(30), core)
  enhancedConfig = await get(modelUrl('enhanced/config.json'))
    .then((r) => r.json())
    .catch(() => null)
  // Optional: without it the result page simply leaves out the human-rate strip.
  rates = await get(modelUrl('human_rates.json'))
    .then((r) => r.json() as Promise<HumanRates>)
    .catch(() => null)
  post({ type: 'ready', report, enhancedBytes: enhancedConfig?.transferBytes ?? null })
}

async function download(url: string, onChunk: (n: number) => void): Promise<Uint8Array> {
  const reader = (await get(url)).body!.getReader()
  const chunks: Uint8Array[] = []
  let size = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    size += value.length
    onChunk(value.length)
  }
  const out = new Uint8Array(size)
  let at = 0
  for (const c of chunks) {
    out.set(c, at)
    at += c.length
  }
  return out
}

async function loadEnhanced() {
  if (!enhancedConfig) throw new Error('not available')
  const total = enhancedConfig.bytes
  let loaded = 0
  const progress = (n: number) => {
    loaded += n
    post({ type: 'enhanced-progress', loaded: Math.min(loaded, total), total })
  }
  // The runtime is code-split so core-only visitors never download it.
  const [{ NeuralModel }, model, vocab] = await Promise.all([
    import('./engine/neural.ts'),
    download(modelUrl('enhanced/model.onnx'), progress),
    get(modelUrl('enhanced/vocab.txt')).then((r) => r.text()),
  ])
  const neural = await NeuralModel.create(model, parseVocab(vocab), wasmUrl)
  enhanced = {
    blend: enhancedConfig.blend,
    calibration: enhancedConfig.calibration,
    score: (t) => neural.score(t),
  }
  post({ type: 'enhanced-ready' })
}

const ready = init().catch((e: Error) => {
  post({ type: 'error', scope: 'init', message: e.message })
  throw e
})

addEventListener('message', async ({ data }: MessageEvent<ToWorker>) => {
  try {
    await ready
    if (data.type === 'load-enhanced') await loadEnhanced()
    else {
      const result = await analyze(data.text, core, data.enhanced && enhanced ? enhanced : undefined)
      const share = humanShare(rates, result.engine, result.words, result.probability * 100)
      post({ type: 'result', id: data.id, result, humanShare: share })
    }
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e)
    if (data.type === 'analyze') post({ type: 'error', scope: 'analyze', id: data.id, message })
    else post({ type: 'error', scope: 'enhanced', message })
  }
})
