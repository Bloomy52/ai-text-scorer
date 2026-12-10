/**
 * Score the evaluation data with the shipped TypeScript engine.
 *
 *  - core_ts.json     raw score, normalized word count and language gate for non-training documents
 *  - passages.json    scores of passages inside mixed human+AI documents
 */
import { createReadStream, readFileSync, writeFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { looksEnglish, MIN_WORDS, scoringPassages } from '../../src/engine/analyze.ts'
import { CoreModel } from '../../src/engine/model.ts'
import { normalize } from '../../src/engine/normalize.ts'
import { countWords } from '../../src/engine/segment.ts'

const dir = new URL('../../public/model/', import.meta.url)
const buf = (name: string) => new Uint8Array(readFileSync(new URL(name, dir))).buffer
const model = new CoreModel(
  JSON.parse(readFileSync(new URL('core.json', dir), 'utf8')),
  buf('ngram.bin'),
  buf('trees.bin'),
  buf('reflm.bin'),
)

const scores: Record<number, { score: number; words: number; english: boolean }> = {}
const parallel = new Map<string, { human?: string; ai?: string }>()
let n = 0
const corpus = new URL('../artifacts/corpus.jsonl', import.meta.url)
for await (const line of createInterface({ input: createReadStream(corpus) })) {
  const d = JSON.parse(line)
  if (d.split === 'train' || d.split === 'lm') continue
  const text = normalize(d.text)
  scores[d.id] = { score: model.score(text), words: countWords(text), english: looksEnglish(text) }
  if (++n % 10000 === 0) console.log(`scored ${n}`)
  if (d.source === 'hape' && d.split === 'test') {
    const pair = parallel.get(d.group) ?? {}
    pair[d.label ? 'ai' : 'human'] ??= d.text
    parallel.set(d.group, pair)
  }
}
writeFileSync(new URL('../artifacts/scores/core_ts.json', import.meta.url), JSON.stringify(scores))

// Mixed documents: a human passage followed (or preceded) by an AI passage on
// the same topic. Measures whether passage scores can localise AI text.
const mixed: { label: number; words: number; score: number; doc: number }[] = []
let doc = 0
for (const { human, ai } of parallel.values()) {
  if (!human || !ai) continue
  const [first, second] = doc % 2 ? [ai, human] : [human, ai]
  const text = `${first}\n\n${second}`
  const parts = scoringPassages(text)
  for (const p of parts) {
    if (p.words < MIN_WORDS) continue
    const aiStart = doc % 2 ? 0 : first.length + 2
    const aiEnd = doc % 2 ? first.length : text.length
    const overlap = Math.max(0, Math.min(p.end, aiEnd) - Math.max(p.start, aiStart)) / (p.end - p.start)
    if (overlap > 0.2 && overlap < 0.8) continue // straddles the boundary
    mixed.push({ label: overlap >= 0.8 ? 1 : 0, words: p.words, score: model.score(p.normalized), doc })
  }
  doc++
}
writeFileSync(new URL('../artifacts/scores/passages.json', import.meta.url), JSON.stringify(mixed))
console.log(`scored ${n} documents; ${mixed.length} passages from ${doc} mixed documents`)
