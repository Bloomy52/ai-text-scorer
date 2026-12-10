/**
 * Core model inference: a hashed n-gram linear score, combined with dense
 * linguistic features by gradient-boosted trees.
 */
import { denseFeatures } from './features.ts'
import { ngramCounts } from './ngrams.ts'
import { type RefLM, parseRefLM } from './reflm.ts'
import type { Thresholds } from './types.ts'

export interface Calibration {
  /** logit(p) = k0 + k1·s + k2·L + k3·s·L, with L = ln(words / 200). */
  k: [number, number, number, number]
  /** Verdict boundaries by length; the first bucket with words <= maxWords applies. */
  buckets: ({ maxWords: number } & Thresholds)[]
}

export interface CoreConfig {
  ngram: { bits: number; scale: number; bias: number }
  trees: { count: number; nodes: number }
  features: string[]
  stats: Record<string, { human: [number, number, number]; ai: [number, number, number] }>
  calibration: Calibration
}

export function calibrate(c: Calibration, score: number, words: number): number {
  const L = Math.log(Math.min(Math.max(words, 40), 800) / 200)
  const [k0, k1, k2, k3] = c.k
  return 1 / (1 + Math.exp(-(k0 + k1 * score + k2 * L + k3 * score * L)))
}

export function thresholdsFor(c: Calibration, words: number): Thresholds {
  const b = c.buckets.find((x) => words <= x.maxWords) ?? c.buckets[c.buckets.length - 1]
  return { human: b.human, ai: b.ai }
}

export class CoreModel {
  readonly config: CoreConfig
  readonly lm: RefLM
  private weights: Int8Array
  private value: Float32Array
  private roots: Int32Array
  private feature: Int8Array
  private right: Uint8Array

  constructor(config: CoreConfig, ngram: ArrayBuffer, trees: ArrayBuffer, reflm: ArrayBuffer) {
    this.config = config
    this.lm = parseRefLM(reflm)
    this.weights = new Int8Array(ngram)
    const { count, nodes } = config.trees
    if (this.weights.length !== 1 << config.ngram.bits || trees.byteLength !== nodes * 6 + count * 2) {
      throw new Error('model files do not match their configuration')
    }
    this.value = new Float32Array(trees, 0, nodes)
    const sizes = new Uint16Array(trees, nodes * 4, count)
    this.feature = new Int8Array(trees, nodes * 4 + count * 2, nodes)
    this.right = new Uint8Array(trees, nodes * 5 + count * 2, nodes)
    this.roots = new Int32Array(count)
    for (let i = 0, at = 0; i < count; i++) {
      this.roots[i] = at
      at += sizes[i]
    }
  }

  /** Weight of one hash bucket in log-odds. */
  bucketWeight(bucket: number): number {
    return this.weights[bucket] * this.config.ngram.scale
  }

  ngramScore(normalized: string): number {
    const counts = ngramCounts(normalized, this.config.ngram.bits)
    let dot = 0
    let norm = 0
    for (const [bucket, count] of counts) {
      const v = Math.log1p(count)
      dot += v * this.weights[bucket]
      norm += v * v
    }
    return (norm ? (dot / Math.sqrt(norm)) * this.config.ngram.scale : 0) + this.config.ngram.bias
  }

  /** Model input: [n-gram score, ...dense features]. */
  inputs(normalized: string): Float32Array {
    const dense = denseFeatures(normalized, this.lm)
    const x = new Float32Array(dense.length + 1)
    x[0] = this.ngramScore(normalized)
    x.set(dense, 1)
    return x
  }

  /** Raw (uncalibrated) log-odds from the tree ensemble. */
  evaluate(x: Float32Array): number {
    const { feature, value, right, roots } = this
    let sum = 0
    for (let t = 0; t < roots.length; t++) {
      let n = roots[t]
      while (feature[n] >= 0) n += x[feature[n]] <= value[n] ? 1 : right[n]
      sum += value[n]
    }
    return sum
  }

  score(normalized: string): number {
    return this.evaluate(this.inputs(normalized))
  }
}
