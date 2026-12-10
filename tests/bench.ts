/**
 * Latency and memory benchmark of the shipped engine.  Run: npm run bench
 * Uses the same code and model files as the browser.
 */
import { readFileSync } from 'node:fs'
import { analyze } from '../src/engine/analyze.ts'
import { CoreModel } from '../src/engine/model.ts'
import { NeuralModel } from '../src/engine/neural.ts'
import { countWords } from '../src/engine/segment.ts'
import { parseVocab } from '../src/engine/wordpiece.ts'
import { SAMPLE_AI, SAMPLE_HUMAN } from '../src/samples.ts'

const dir = new URL('../public/model/', import.meta.url)
const bytes = (name: string) => new Uint8Array(readFileSync(new URL(name, dir)))
const json = (name: string) => JSON.parse(readFileSync(new URL(name, dir), 'utf8'))
const mb = () => process.memoryUsage().rss / 1e6

/** A text of exactly n words, varied by rotating the source. */
function textOf(n: number, rotate: number): string {
  const pool = `${SAMPLE_HUMAN}\n\n${SAMPLE_AI}`.split(/(?<=[.!?])\s+/)
  let out = ''
  for (let i = rotate; countWords(out) < n; i++) out += `${pool[i % pool.length]} `
  return out.trim().split(/\s+/).slice(0, n).join(' ')
}

async function time(label: string, runs: number, fn: (i: number) => Promise<unknown>) {
  const ms: number[] = []
  for (let i = 0; i < runs; i++) {
    const t = performance.now()
    await fn(i)
    ms.push(performance.now() - t)
  }
  const first = ms[0]
  ms.sort((a, b) => a - b)
  const at = (q: number) => ms[Math.min(ms.length - 1, Math.floor(q * ms.length))].toFixed(1)
  console.log(`${label.padEnd(28)} first ${first.toFixed(1).padStart(6)} ms   median ${at(0.5).padStart(6)} ms   p95 ${at(0.95).padStart(6)} ms`)
}

const before = mb()
let t = performance.now()
const core = new CoreModel(json('core.json'), bytes('ngram.bin').buffer, bytes('trees.bin').buffer, bytes('reflm.bin').buffer)
console.log(`core load ${(performance.now() - t).toFixed(1)} ms`)

for (const n of [250, 1000, 5000]) {
  const inputs = Array.from({ length: 40 }, (_, i) => textOf(n, i))
  await time(`core, ${n} words`, inputs.length, (i) => analyze(inputs[i], core))
}
console.log(`resident memory added by core engine: ${(mb() - before).toFixed(0)} MB`)

const withCore = mb()
t = performance.now()
const neural = await NeuralModel.create(bytes('enhanced/model.onnx'), parseVocab(readFileSync(new URL('enhanced/vocab.txt', dir), 'utf8')))
console.log(`\nenhanced load ${(performance.now() - t).toFixed(0)} ms`)
const config = json('enhanced/config.json')
const enhanced = { blend: config.blend, calibration: config.calibration, score: (s: string) => neural.score(s) }
for (const n of [250, 1000, 5000]) {
  const inputs = Array.from({ length: 15 }, (_, i) => textOf(n, i))
  await time(`enhanced, ${n} words`, inputs.length, (i) => analyze(inputs[i], core, enhanced))
}
console.log(`resident memory added by enhanced model: ${(mb() - withCore).toFixed(0)} MB`)
if (countWords(textOf(1000, 0)) < 900) throw new Error('benchmark text generator is broken')
