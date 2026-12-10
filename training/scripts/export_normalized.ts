/** Write normalised text for every document, for the neural candidates. */
import { createReadStream, createWriteStream } from 'node:fs'
import { createInterface } from 'node:readline'
import { normalize } from '../../src/engine/normalize.ts'

const out = createWriteStream(new URL('../artifacts/normalized.jsonl', import.meta.url))
for await (const line of createInterface({ input: createReadStream(new URL('../artifacts/corpus.jsonl', import.meta.url)) })) {
  const d = JSON.parse(line)
  if (d.split !== 'lm') out.write(`${JSON.stringify({ id: d.id, text: normalize(d.text) })}\n`)
}
out.end()
