/** Tests against the shipped model files. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { analyze, MIN_WORDS, passages, scoringPassages } from '../src/engine/analyze.ts'
import { wordBucket } from '../src/engine/explain.ts'
import { calibrate, CoreModel } from '../src/engine/model.ts'
import { ngramCounts } from '../src/engine/ngrams.ts'
import { windows } from '../src/engine/neural.ts'
import { countWords } from '../src/engine/segment.ts'
import { parseVocab, tokenize } from '../src/engine/wordpiece.ts'
import { SAMPLE_AI, SAMPLE_HUMAN } from '../src/samples.ts'

const dir = new URL('../public/model/', import.meta.url)
const buf = (n: string) => new Uint8Array(readFileSync(new URL(n, dir))).buffer
const core = new CoreModel(
  JSON.parse(readFileSync(new URL('core.json', dir), 'utf8')),
  buf('ngram.bin'),
  buf('trees.bin'),
  buf('reflm.bin'),
)

test('bundled samples are classified as labelled', async () => {
  assert.equal((await analyze(SAMPLE_AI, core)).verdict, 'likely-ai')
  assert.equal((await analyze(SAMPLE_HUMAN, core)).verdict, 'likely-human')
})

test('short text never receives a verdict', async () => {
  const r = await analyze('Delve into the rich tapestry of innovation today.', core)
  assert.equal(r.verdict, 'inconclusive')
  assert.deepEqual(r.factors, [])
  assert.ok(r.caveats.some((c) => c.includes(String(MIN_WORDS))))
})

test('non-English text is inconclusive', async () => {
  const r = await analyze('Der schnelle braune Fuchs springt über den faulen Hund und läuft weiter. '.repeat(10), core)
  assert.equal(r.verdict, 'inconclusive')
})

test('markdown formatting does not change the score', async () => {
  const marked = SAMPLE_AI.split('\n\n').map((p, i) => (i % 2 ? `- **${p.slice(0, 5)}**${p.slice(5)}` : `## ${p}`)).join('\n\n')
  const [a, b] = await Promise.all([analyze(SAMPLE_AI, core), analyze(marked, core)])
  assert.ok(Math.abs(a.probability - b.probability) < 0.05, `${a.probability} vs ${b.probability}`)
})

test('empty and hostile inputs do not throw', async () => {
  for (const text of ['', '   ', '\u0000\u0001', '🙂'.repeat(500), 'a'.repeat(20000), '<script>alert(1)</script>']) {
    const r = await analyze(text, core)
    assert.ok(Number.isFinite(r.probability))
  }
})

test('passages cover the text in order and are long enough to score', () => {
  const text = `${SAMPLE_HUMAN}\n\n${SAMPLE_AI}`
  const p = passages(text)
  assert.ok(p.length >= 3)
  for (let i = 0; i < p.length; i++) {
    assert.ok(p[i].words >= MIN_WORDS)
    if (i) assert.ok(p[i].start >= p[i - 1].end)
  }
  assert.equal(p.reduce((s, x) => s + x.words, 0), countWords(text))
})

test('calibration is monotonic in the model score', () => {
  for (const n of [60, 200, 600]) {
    let last = 0
    for (let s = -8; s <= 8; s += 0.5) {
      const p = calibrate(core.config.calibration, s, n)
      assert.ok(p >= last)
      last = p
    }
  }
})

test('explanation word buckets agree with the n-gram extractor', () => {
  const counts = ngramCounts('zyzzyva', core.config.ngram.bits)
  assert.ok(counts.has(wordBucket('zyzzyva', core.config.ngram.bits)))
})

test('token windows cover long input without slivers', () => {
  assert.deepEqual(windows(Array(10).fill(1)).map((w) => w.length), [10])
  assert.deepEqual(windows(Array(300).fill(1)).map((w) => w.length), [254])
  assert.deepEqual(windows(Array(600).fill(1)).map((w) => w.length), [254, 254, 92])
  assert.equal(windows(Array(10000).fill(1)).length, 8)
})

test('wordpiece splits into subwords', () => {
  const vocab = parseVocab(readFileSync(new URL('enhanced/vocab.txt', dir), 'utf8'))
  assert.deepEqual(tokenize('Hello, world!', vocab), [7592, 1010, 2088, 999])
})

test('passage scoring retains prose after fenced code and gates normalized length', () => {
  const prose = 'The book is on the table '.repeat(16).trim() + '.'
  const urls = 'https://example.com/path '.repeat(30).trim()
  const fence = '\x60\x60\x60\n' + 'code '.repeat(100) + '\n\x60\x60\x60'
  const text = [prose, fence, urls, prose].join('\n\n')
  const parts = scoringPassages(text)
  assert.equal(parts.length, 3)
  assert.equal(text.slice(parts[0].start, parts[0].end), prose)
  assert.equal(text.slice(parts[2].start, parts[2].end), prose)
  assert.equal(parts[1].words, 30)
  assert.deepEqual(scoringPassages([prose, urls].join('\n\n')), [])
})

test('format characters inside fence markers preserve both prose passages', async () => {
  const prose = 'The book is on the table '.repeat(16).trim() + '.'
  const plain = '\x60\x60\x60'
  const split = '\x60\x60\u200b\x60'
  for (const [open, close] of [[split, plain], [plain, split]]) {
    const text = [prose, open + '\ncode\n' + close, prose].join('\n\n')
    const result = await analyze(text, core)
    assert.equal(result.words, 192)
    assert.deepEqual(result.segments.map((s) => text.slice(s.start, s.end)), [prose, prose])
    assert.ok(result.segments.every((s) => s.probability !== null))
  }
})

test('scored passages get plain, non-repeating reasons', async () => {
  for (const sample of [SAMPLE_AI, SAMPLE_HUMAN]) {
    const r = await analyze(sample, core)
    for (const s of r.segments) {
      if (s.probability === null) {
        assert.deepEqual(s.reasons, [])
        continue
      }
      assert.ok(s.reasons.length > 0, 'a scored passage should have at least one reason')
      assert.equal(new Set(s.reasons.map((x) => x.text)).size, s.reasons.length)
      for (const x of s.reasons) assert.match(x.text, /^[A-Z].*\.$/)
      if (s.level === 'strong') assert.ok(s.reasons.some((x) => x.toward === 'ai'))
    }
  }
})
