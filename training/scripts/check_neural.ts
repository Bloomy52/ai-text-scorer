/** Does onnxruntime-web (browser runtime) reproduce the Python scores? */
import { createReadStream, readFileSync, writeFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { NeuralModel } from '../../src/engine/neural.ts'
import { parseVocab } from '../../src/engine/wordpiece.ts'

const dir = new URL('../../public/model/enhanced/', import.meta.url)
const model = await NeuralModel.create(
  new Uint8Array(readFileSync(new URL('model.onnx', dir))),
  parseVocab(readFileSync(new URL('vocab.txt', dir), 'utf8')),
)
const out: Record<number, number> = {}
let i = 0
for await (const line of createInterface({ input: createReadStream(new URL('../artifacts/corpus.jsonl', import.meta.url)) })) {
  const d = JSON.parse(line)
  if (d.split !== 'test' || i++ % 60) continue
  const { normalize } = await import('../../src/engine/normalize.ts')
  out[d.id] = await model.score(normalize(d.text))
}
writeFileSync(new URL('../artifacts/scores/neural_ts.json', import.meta.url), JSON.stringify(out))
console.log(Object.keys(out).length, 'documents scored')
