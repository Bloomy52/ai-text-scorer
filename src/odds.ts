/**
 * How often human-written text scores this high: measured on held-out human
 * texts by training/scripts/calibrate.py (public/model/human_rates.json).
 */

/** Share of human texts scoring at least s, for s = 0..100, in parts per thousand. */
export interface RatePool {
  n: number
  perMille: number[]
}

/** One length bucket, matching the verdict thresholds. */
export interface RateBucket {
  maxWords: number
  /** Human texts from familiar sources. */
  familiar: RatePool
  /** Human texts from outside benchmarks. */
  outside: RatePool
}

export type HumanRates = Record<'core' | 'enhanced', RateBucket[]>

/** Out of 100 human-written texts, how many scored at least `score`, as a range over the two pools. */
export interface HumanShare {
  low: number
  high: number
}

export function humanShare(
  rates: HumanRates | null,
  engine: 'core' | 'enhanced',
  words: number,
  score: number,
): HumanShare | null {
  const buckets = rates?.[engine]
  if (!buckets?.length) return null
  const bucket = buckets.find((b) => words <= b.maxWords) ?? buckets[buckets.length - 1]
  const s = Math.min(100, Math.max(0, Math.round(score)))
  const a = bucket.familiar.perMille[s] / 10
  const b = bucket.outside.perMille[s] / 10
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null
  return { low: Math.min(a, b), high: Math.max(a, b) }
}

/** Whole numbers out of 100 for display: filled dots, outlined dots, and the phrase. */
export function shareInWords(share: HumanShare): { filled: number; outlined: number; phrase: string } {
  const lo = Math.round(share.low)
  const hi = Math.max(lo, Math.round(share.high))
  if (hi === 0) return { filled: 0, outlined: 0, phrase: 'fewer than 1' }
  const phrase = lo === hi ? `about ${lo}` : lo === 0 ? `up to ${hi}` : `${lo} to ${hi}`
  return { filled: lo, outlined: hi - lo, phrase }
}
