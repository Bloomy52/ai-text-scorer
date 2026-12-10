/**
 * Optional enhanced model: a 13.5M-parameter transformer (ELECTRA-small, int8)
 * whose score is blended with the core model. Loaded only on request.
 */
import * as ort from 'onnxruntime-web/wasm'
import type { Calibration } from './model.ts'
import { type Vocab, tokenize } from './wordpiece.ts'

export interface EnhancedConfig {
  /** Size of the model file. */
  bytes: number
  /** Compressed size of everything the enhanced mode downloads (runtime included). */
  transferBytes: number
  /** score = a·core + b·neural + c */
  blend: [number, number, number]
  calibration: Calibration
}

const WINDOW = 254
const MAX_WINDOWS = 8

/** Consecutive token windows; a final sliver is dropped (mirrors export_neural.py). */
export function windows(ids: number[]): number[][] {
  const out: number[][] = []
  const stop = Math.max(ids.length - Math.floor(WINDOW / 3), 1)
  for (let s = 0; s < stop && out.length < MAX_WINDOWS; s += WINDOW) out.push(ids.slice(s, s + WINDOW))
  return out
}

export class NeuralModel {
  private session: ort.InferenceSession
  private vocab: Vocab

  private constructor(session: ort.InferenceSession, vocab: Vocab) {
    this.session = session
    this.vocab = vocab
  }

  static async create(model: Uint8Array, vocab: Vocab, wasmUrl?: string): Promise<NeuralModel> {
    // GitHub Pages cannot send the headers that multi-threaded WASM requires.
    ort.env.wasm.numThreads = 1
    if (wasmUrl) ort.env.wasm.wasmPaths = { wasm: wasmUrl }
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] })
    return new NeuralModel(session, vocab)
  }

  /** Mean logit over the windows of the text. */
  async score(normalized: string): Promise<number> {
    const ids = tokenize(normalized, this.vocab, WINDOW * MAX_WINDOWS)
    const parts = windows(ids)
    let total = 0
    // One window per run: dynamic quantisation makes batched results depend on padding.
    for (const part of parts) {
      const seq = [this.vocab.cls, ...part, this.vocab.sep]
      const dims = [1, seq.length]
      const out = await this.session.run({
        input_ids: new ort.Tensor('int64', BigInt64Array.from(seq, BigInt), dims),
        attention_mask: new ort.Tensor('int64', new BigInt64Array(seq.length).fill(1n), dims),
      })
      total += (out.logit.data as Float32Array)[0]
    }
    return total / parts.length
  }
}
