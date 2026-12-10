/** Build the reference language model from the `lm` split of the corpus. */
import { createReadStream, writeFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { normalize } from '../../src/engine/normalize.ts'
import { EMPTY, SCALE, SLOTS, slotOf } from '../../src/engine/reflm.ts'
import { words } from '../../src/engine/segment.ts'

const uni = new Map<string, number>()
const bi = new Map<string, number>()
let nUni = 0
let nBi = 0
let docs = 0
const bump = (m: Map<string, number>, k: string) => m.set(k, (m.get(k) ?? 0) + 1)

const corpus = new URL('../artifacts/corpus.jsonl', import.meta.url)
for await (const line of createInterface({ input: createReadStream(corpus) })) {
  const d = JSON.parse(line)
  if (d.split !== 'lm') continue
  docs++
  const toks = words(normalize(d.text).toLowerCase())
  for (let i = 0; i < toks.length; i++) {
    bump(uni, toks[i])
    nUni++
    if (i) {
      bump(bi, `${toks[i - 1]} ${toks[i]}`)
      nBi++
    }
  }
}

const out = new Uint8Array(SLOTS * 4)
function fill(table: Map<string, number>, total: number, offset: number, keep: number) {
  const fps = out.subarray(offset, offset + SLOTS)
  const vals = out.subarray(offset + SLOTS, offset + 2 * SLOTS).fill(EMPTY)
  let placed = 0
  // Most frequent first: on collision the more frequent entry keeps the slot.
  for (const [key, count] of [...table].sort((a, b) => b[1] - a[1]).slice(0, keep)) {
    const { slot, fp } = slotOf(key)
    if (vals[slot] !== EMPTY) continue
    fps[slot] = fp
    vals[slot] = Math.min(EMPTY - 1, Math.round(-Math.log2(count / total) * SCALE))
    placed++
  }
  return placed
}
const placedUni = fill(uni, nUni, 0, 50000)
const placedBi = fill(bi, nBi, 2 * SLOTS, 50000)
writeFileSync(new URL('../../public/model/reflm.bin', import.meta.url), out)
console.log({ docs, tokens: nUni, vocabulary: uni.size, placedUni, placedBi, bytes: out.length })
