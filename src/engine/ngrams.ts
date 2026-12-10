/**
 * Hashed n-gram counts: character 3-5 grams plus word 1-2 grams, folded into
 * `2^bits` buckets. No vocabulary has to be shipped, only one weight per bucket.
 */
import { words } from './segment.ts'

const PRIME = 0x01000193
const CHAR_SEED = 0x811c9dc5
const WORD_SEED = 0x050c5d1f

export function ngramCounts(normalized: string, bits: number): Map<number, number> {
  const mask = (1 << bits) - 1
  const counts = new Map<number, number>()
  const add = (h: number) => {
    // Final avalanche so that low bits depend on all input bits.
    h ^= h >>> 15
    const k = h & mask
    counts.set(k, (counts.get(k) ?? 0) + 1)
  }

  const text = ` ${normalized.toLowerCase().replace(/\s+/g, ' ')} `
  const n = text.length
  for (let i = 0; i + 3 <= n; i++) {
    let h = CHAR_SEED
    const end = Math.min(i + 5, n)
    for (let j = i; j < end; j++) {
      h = Math.imul(h ^ text.charCodeAt(j), PRIME)
      if (j - i >= 2) add(h >>> 0)
    }
  }

  let prev = 0
  for (const w of words(text)) {
    let h = WORD_SEED
    for (let i = 0; i < w.length; i++) h = Math.imul(h ^ w.charCodeAt(i), PRIME)
    add(h >>> 0)
    if (prev) add((Math.imul(prev ^ 0x9e3779b9, PRIME) ^ h) >>> 0)
    prev = h >>> 0 || 1
  }
  return counts
}
