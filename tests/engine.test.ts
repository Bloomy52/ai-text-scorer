import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { denseFeatures, FEATURES } from '../src/engine/features.ts'
import { ngramCounts } from '../src/engine/ngrams.ts'
import { inspectHiddenChars, normalize } from '../src/engine/normalize.ts'
import { describe, quoteList } from '../src/engine/reasons.ts'
import { bigramBits, parseRefLM, unigramBits } from '../src/engine/reflm.ts'
import { countWords, sentences } from '../src/engine/segment.ts'

const bin = readFileSync(new URL('../public/model/reflm.bin', import.meta.url))
const lm = parseRefLM(new Uint8Array(bin).buffer)

test('normalize removes markdown so chat formatting is not a signal', () => {
  const md = '## Title\n\n- **Bold** item with a [link](https://example.com)\n- `code` item'
  assert.equal(normalize(md), 'Title\nBold item with a link code item')
})

test('normalize undoes dataset tokenizer artefacts', () => {
  assert.equal(normalize("I do n't know , it 's fine ."), "I don't know, it's fine.")
})

test('normalize defeats zero-width and homoglyph evasion', () => {
  const evaded = 'The qu​ick brown fоx jumps over the lazy dog'
  assert.equal(normalize(evaded), 'The quick brown fox jumps over the lazy dog')
  assert.deepEqual(inspectHiddenChars(evaded), { invisible: 1, homoglyphs: 1 })
})

test('normalize leaves genuine Cyrillic text alone', () => {
  assert.equal(normalize('Привет, как дела сегодня?'), 'Привет, как дела сегодня?')
})

test('sentence offsets index into the original string', () => {
  const text = 'Dr. Smith arrived at 3 p.m. today. Was it late? Yes!\nNew line'
  const spans = sentences(text)
  for (const s of spans) assert.equal(text.slice(s.start, s.end), s.text)
  assert.equal(spans.at(-1)?.text, 'New line')
  assert.ok(spans[0].text.startsWith('Dr. Smith arrived'))
})

test('features are finite and complete for degenerate input', () => {
  for (const text of ['', 'a', '!!!', '12345', 'word '.repeat(3000)]) {
    const f = denseFeatures(normalize(text), lm)
    assert.equal(f.length, FEATURES.length)
    assert.ok(f.every(Number.isFinite), `non-finite feature for ${JSON.stringify(text.slice(0, 10))}`)
  }
})

test('feature ids are unique', () => {
  assert.equal(new Set(FEATURES.map((f) => f.id)).size, FEATURES.length)
})

test('hashing is deterministic and folding is consistent across table sizes', () => {
  const text = normalize('Folding a large table into a small one must agree with hashing directly.')
  const big = ngramCounts(text, 20)
  const folded = new Map<number, number>()
  for (const [k, v] of big) folded.set(k & 0xffff, (folded.get(k & 0xffff) ?? 0) + v)
  assert.deepEqual([...folded].sort(), [...ngramCounts(text, 16)].sort())
})

test('word counting', () => {
  assert.equal(countWords("It's a well-known fact: 3.5 isn't 4."), 7)
})

test('number abbreviations and ordinary sentence-final no split by context', () => {
  const text = 'Dr. Smith chose No. 7. We said no. Then we left!'
  assert.deepEqual(sentences(text).map((s) => s.text), [
    'Dr. Smith chose No. 7.', 'We said no.', 'Then we left!',
  ])
})

test('conditional character entropy uses only characters with successors', () => {
  const i = FEATURES.findIndex((f) => f.id === 'char_cond_entropy')
  assert.equal(denseFeatures('ab', lm)[i], 0)
  assert.equal(denseFeatures('abac', lm)[i], Math.fround(2 / 3))
})

test('a missing prefix unigram triggers backoff even if the bigram exists', () => {
  assert.equal(bigramBits(lm, 'quoth', 'the'), unigramBits(lm, 'the') + 1.3)
})

// Typical human writing varies sentence length more than AI writing (medians 8 and 4).
const SPREAD = { human: [4, 8, 12] as [number, number, number], ai: [2, 4, 6] as [number, number, number] }

test('a reason states what is true of the measurement', () => {
  assert.equal(describe('sent_len_sd', 3, SPREAD, 'ai', ''), 'The sentences are all about the same length.')
  assert.equal(describe('sent_len_sd', 9, SPREAD, 'human', ''), 'Short and long sentences are mixed.')
})

test('no reason when the measurement and its push disagree', () => {
  // Low spread is on the AI side; if the model pushed toward human anyway, say nothing.
  assert.equal(describe('sent_len_sd', 3, SPREAD, 'human', ''), null)
  assert.equal(describe('sent_len_sd', 9, SPREAD, 'ai', ''), null)
  assert.equal(describe('not_a_feature', 3, SPREAD, 'ai', ''), null)
})

test('reasons quote examples from the text', () => {
  const stats = { human: [0, 0.3, 0.8] as [number, number, number], ai: [0.2, 0.9, 1.6] as [number, number, number] }
  const text = 'Furthermore, it rained. Consequently, we stayed in. Furthermore, it was cold.'
  assert.equal(
    describe('transitions', 2, stats, 'ai', text),
    'It uses formal linking words such as “furthermore” and “consequently”.',
  )
  assert.equal(quoteList(['a', 'b', 'c', 'd']), '“a”, “b” and “c”')
  assert.equal(quoteList([]), '')
})
