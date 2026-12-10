/** Compare the TypeScript WordPiece tokenizer with Hugging Face's output. */
import { readFileSync } from 'node:fs'
import { parseVocab, tokenize } from '../../src/engine/wordpiece.ts'

const vocab = parseVocab(readFileSync(new URL('../../public/model/enhanced/vocab.txt', import.meta.url), 'utf8'))
const cases: { text: string; ids: number[] }[] = JSON.parse(
  readFileSync(new URL('../artifacts/tokenizer_parity.json', import.meta.url), 'utf8'),
)
let exact = 0
let tokens = 0
let wrong = 0
for (const c of cases) {
  const got = tokenize(c.text, vocab)
  const same = got.length === c.ids.length && got.every((v, i) => v === c.ids[i])
  if (same) exact++
  else {
    const i = got.findIndex((v, k) => v !== c.ids[k])
    if (wrong++ < 3) console.log({ at: i, got: got.slice(i, i + 5), want: c.ids.slice(i, i + 5), text: c.text.slice(0, 80) })
  }
  tokens += c.ids.length
}
console.log(`${exact}/${cases.length} documents tokenised identically (${tokens} tokens)`)
