/**
 * Compact reference language model used to measure word predictability.
 *
 * Two fixed-size hash tables (unigrams and bigrams) holding the most frequent
 * entries of a human-written web corpus that is disjoint from the classifier's
 * training data. Each slot stores an 8-bit fingerprint, to reject most hash
 * collisions, and a quantised negative log2 probability.
 */
import { fnv1a } from './hash.ts'

export const SLOT_BITS = 16
export const SLOTS = 1 << SLOT_BITS
/** Table values are -log2(p) * SCALE; EMPTY marks an unused slot. */
export const SCALE = 8
export const EMPTY = 255

export interface RefLM {
  uniFp: Uint8Array
  uniVal: Uint8Array
  biFp: Uint8Array
  biVal: Uint8Array
}

export function slotOf(key: string): { slot: number; fp: number } {
  const h = fnv1a(key)
  return { slot: (h ^ (h >>> 16)) & (SLOTS - 1), fp: h >>> 24 }
}

export function parseRefLM(buffer: ArrayBuffer): RefLM {
  const part = (i: number) => new Uint8Array(buffer, i * SLOTS, SLOTS)
  return { uniFp: part(0), uniVal: part(1), biFp: part(2), biVal: part(3) }
}

function lookup(fps: Uint8Array, vals: Uint8Array, key: string): number | null {
  const { slot, fp } = slotOf(key)
  return vals[slot] !== EMPTY && fps[slot] === fp ? vals[slot] / SCALE : null
}

/** Surprisal assigned to words outside the table. */
const UNSEEN_BITS = 22
const BACKOFF_PENALTY = 1.3

export function unigramBits(lm: RefLM, w: string): number {
  return lookup(lm.uniFp, lm.uniVal, w) ?? UNSEEN_BITS
}

/** Surprisal of `w` given the previous word, backing off to the unigram. */
export function bigramBits(lm: RefLM, prev: string, w: string): number {
  const uni = unigramBits(lm, w)
  const joint = lookup(lm.biFp, lm.biVal, `${prev} ${w}`)
  const prefix = lookup(lm.uniFp, lm.uniVal, prev)
  if (joint === null || prefix === null) return uni + BACKOFF_PENALTY
  const cond = joint - prefix
  return Math.min(Math.max(cond, 0), uni + BACKOFF_PENALTY)
}
