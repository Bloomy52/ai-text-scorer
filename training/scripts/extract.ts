/**
 * Extract features with the exact code the browser runs.
 * Usage: node extract.ts <shard> <numShards>
 *
 * Writes per shard: ids (i32), dense (f32), indptr (i32), indices (i32), counts (u8).
 */
import { closeSync, createReadStream, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { denseFeatures, FEATURES } from '../../src/engine/features.ts'
import { ngramCounts } from '../../src/engine/ngrams.ts'
import { normalize } from '../../src/engine/normalize.ts'
import { parseRefLM } from '../../src/engine/reflm.ts'

/** Stored resolution; training folds these down to smaller tables. */
export const STORE_BITS = 20

const [shard, shards] = process.argv.slice(2).map(Number)
const dir = new URL('../artifacts/features/', import.meta.url)
mkdirSync(dir, { recursive: true })
const bin = readFileSync(new URL('../../public/model/reflm.bin', import.meta.url))
const lm = parseRefLM(new Uint8Array(bin).buffer)

const open = (name: string) => openSync(new URL(`${shard}.${name}`, dir), 'w')
const files = { ids: open('ids'), dense: open('dense'), lens: open('lens'), indices: open('indices'), counts: open('counts') }

let line_no = 0
let done = 0
const corpus = new URL('../artifacts/corpus.jsonl', import.meta.url)
for await (const line of createInterface({ input: createReadStream(corpus) })) {
  if (line_no++ % shards !== shard) continue
  const d = JSON.parse(line)
  if (d.split === 'lm') continue
  const text = normalize(d.text)
  const dense = denseFeatures(text, lm)
  const grams = ngramCounts(text, STORE_BITS)
  const indices = Int32Array.from(grams.keys())
  const counts = Uint8Array.from(grams.values(), (c) => Math.min(c, 255))
  writeSync(files.ids, new Uint8Array(Int32Array.of(d.id).buffer))
  writeSync(files.dense, new Uint8Array(dense.buffer))
  writeSync(files.lens, new Uint8Array(Int32Array.of(indices.length).buffer))
  writeSync(files.indices, new Uint8Array(indices.buffer))
  writeSync(files.counts, counts)
  done++
}
Object.values(files).forEach(closeSync)
if (shard === 0) {
  writeFileSync(new URL('meta.json', dir), JSON.stringify({ shards, storeBits: STORE_BITS, features: FEATURES.map((f) => f.id) }))
}
console.log(`shard ${shard}: ${done} documents`)
