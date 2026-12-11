/**
 * Score the fresh benchmark (training/fresh/) with the exact analysis the site runs.
 *
 * For every seed with at least one usable AI output, the human continuation and
 * each AI text are cut to the same number of words (ending on a sentence where
 * possible), so length carries no signal. Each text gets a verdict from the core
 * and the enhanced engine.
 *
 * Writes training/artifacts/scores/fresh.json and prints caught / false-positive
 * rates by model, task and genre. Usage: node scripts/evaluate_fresh.ts [--core-only]
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { analyze, type Enhanced } from '../../src/engine/analyze.ts'
import { CoreModel } from '../../src/engine/model.ts'
import type { EnhancedConfig } from '../../src/engine/neural.ts'
import type { Verdict } from '../../src/engine/types.ts'
import { parseVocab } from '../../src/engine/wordpiece.ts'

const MIN_OK_WORDS = 100 // same cut-off as generate.py's status_of
const fresh = new URL('../fresh/', import.meta.url)
const models = new URL('../../public/model/', import.meta.url)
const readJsonl = (name: string) =>
  readFileSync(new URL(name, fresh), 'utf8')
    .split('\n')
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l))

if (!existsSync(new URL('generated.jsonl', fresh))) {
  console.error('No training/fresh/generated.jsonl yet; run scripts/generate.py first.')
  process.exit(1)
}

const buf = (name: string) => new Uint8Array(readFileSync(new URL(name, models))).buffer
const core = new CoreModel(
  JSON.parse(readFileSync(new URL('core.json', models), 'utf8')),
  buf('ngram.bin'),
  buf('trees.bin'),
  buf('reflm.bin'),
)

let enhanced: Enhanced | undefined
if (!process.argv.includes('--core-only')) {
  const { NeuralModel } = await import('../../src/engine/neural.ts')
  const cfg: EnhancedConfig = JSON.parse(readFileSync(new URL('enhanced/config.json', models), 'utf8'))
  const neural = await NeuralModel.create(
    new Uint8Array(readFileSync(new URL('enhanced/model.onnx', models))),
    parseVocab(readFileSync(new URL('enhanced/vocab.txt', models), 'utf8')),
  )
  enhanced = { blend: cfg.blend, calibration: cfg.calibration, score: (t) => neural.score(t) }
}

/** The first `n` words, extended to the end of the sentence if one ends within 40 more words. */
function cut(text: string, n: number): string {
  const spans = [...text.matchAll(/\S+/g)]
  if (spans.length <= n) return text.trim()
  let end = n - 1
  for (let i = end; i < Math.min(end + 40, spans.length); i++) {
    if (/[.!?]["'”’)]*$/.test(spans[i][0])) {
      end = i
      break
    }
  }
  return text.slice(0, spans[end].index + spans[end][0].length)
}

const wordCount = (t: string) => t.split(/\s+/).filter(Boolean).length
// Empty, truncated and refused outputs are all under MIN_OK_WORDS.
const usable = (t: string) => wordCount(t) >= MIN_OK_WORDS

const seeds = new Map(readJsonl('seeds.jsonl').map((s) => [s.id, s]))
const outputs = readJsonl('generated.jsonl').filter((g) => g.text && usable(g.text))

interface Row {
  seed: string
  genre: string
  label: 0 | 1
  model: string
  task: string
  words: number
  core: Verdict
  coreP: number
  enhanced?: Verdict
  enhancedP?: number
}
const rows: Row[] = []

async function score(text: string): Promise<Pick<Row, 'core' | 'coreP' | 'enhanced' | 'enhancedP'>> {
  const c = await analyze(text, core)
  if (!enhanced) return { core: c.verdict, coreP: c.probability }
  const e = await analyze(text, core, enhanced)
  return { core: c.verdict, coreP: c.probability, enhanced: e.verdict, enhancedP: e.probability }
}

// One target length per seed: the shortest of the human text and every usable
// output for it. The human text and all its AI texts are cut to that length.
const pairedSeeds = new Map<string, number>()
for (const g of outputs) {
  const human = seeds.get(g.seed)?.human ?? ''
  const n = Math.min(wordCount(human), wordCount(g.text))
  pairedSeeds.set(g.seed, Math.min(pairedSeeds.get(g.seed) ?? Infinity, n))
}
let done = 0
for (const [id, n] of pairedSeeds) {
  const s = seeds.get(id)
  const text = cut(s.human, n)
  rows.push({ seed: id, genre: s.genre, label: 0, model: 'human', task: 'human', words: wordCount(text), ...(await score(text)) })
  if (++done % 25 === 0) console.log(`scored ${done} human texts`)
}
for (const g of outputs) {
  const text = cut(g.text, pairedSeeds.get(g.seed) as number)
  rows.push({ seed: g.seed, genre: g.genre, label: 1, model: g.model, task: g.task, words: wordCount(text), ...(await score(text)) })
  if (++done % 25 === 0) console.log(`scored ${done} texts`)
}

mkdirSync(new URL('../artifacts/scores/', import.meta.url), { recursive: true })
writeFileSync(new URL('../artifacts/scores/fresh.json', import.meta.url), JSON.stringify(rows))

// ------------------------------------------------------------------ summary
function wilson(k: number, n: number): string {
  if (!n) return '–'
  const z = 1.96
  const p = k / n
  const d = 1 + (z * z) / n
  const c = (p + (z * z) / (2 * n)) / d
  const r = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d
  return `${(100 * Math.max(0, c - r)).toFixed(0)}–${(100 * Math.min(1, c + r)).toFixed(0)}%`
}
const pct = (k: number, n: number) => (n ? `${((100 * k) / n).toFixed(1)}%` : '–')

function table(title: string, key: (r: Row) => string) {
  for (const engine of enhanced ? (['core', 'enhanced'] as const) : (['core'] as const)) {
    console.log(`\n${title} — ${engine}`)
    console.log('  group'.padEnd(44), 'n'.padStart(5), '  likely AI (95% CI)'.padEnd(26), 'inconclusive', ' likely human')
    const groups = new Map<string, Row[]>()
    for (const r of rows) groups.set(key(r), [...(groups.get(key(r)) ?? []), r])
    for (const [k, rs] of [...groups].sort()) {
      const v = (x: Verdict) => rs.filter((r) => r[engine] === x).length
      const ai = v('likely-ai')
      console.log(
        `  ${k}`.padEnd(44),
        String(rs.length).padStart(5),
        `  ${pct(ai, rs.length).padStart(6)} (${wilson(ai, rs.length)})`.padEnd(26),
        pct(v('inconclusive'), rs.length).padStart(12),
        pct(v('likely-human'), rs.length).padStart(13),
      )
    }
  }
}

table('By source (human rows: "likely AI" is the false-positive rate)', (r) => `${r.model} / ${r.task}`)
table('By genre', (r) => `${r.label ? 'AI' : 'human'} / ${r.genre}`)
console.log(`\n${rows.length} texts scored; per-text results in training/artifacts/scores/fresh.json`)
