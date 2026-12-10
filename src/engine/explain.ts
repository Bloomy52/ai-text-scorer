/**
 * Explanations by occlusion: replace one input with a neutral value, re-run the
 * model, and report how far the score moved. This describes the model's
 * behaviour on this text; it is not evidence about who wrote it.
 */
import { FEATURES } from './features.ts'
import { fnv1a } from './hash.ts'
import type { CoreModel } from './model.ts'
import { words } from './segment.ts'
import type { Factor, Metric } from './types.ts'

const fmt = (x: number) => (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(2))

/** Words whose own hash bucket pushes hardest in the given direction. */
function telltaleWords(model: CoreModel, text: string, direction: 1 | -1): string[] {
  const { bits } = model.config.ngram
  const scored = new Map<string, number>()
  for (const w of words(text.toLowerCase())) {
    if (w.length < 3 || scored.has(w)) continue
    scored.set(w, direction * model.bucketWeight(wordBucket(w, bits)))
  }
  return [...scored]
    .filter(([, v]) => v > 0.15)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5)
    .map(([w]) => w)
}

const WORD_SEED = 0x050c5d1f
/** Bucket of a single word; must hash exactly as ngramCounts does. */
export function wordBucket(w: string, bits: number): number {
  let h = fnv1a(w, WORD_SEED)
  h ^= h >>> 15
  return h & ((1 << bits) - 1)
}

export function explain(model: CoreModel, text: string, x: Float32Array, limit = 7): Factor[] {
  const base = model.evaluate(x)
  const probe = x.slice()
  const effects: { index: number; weight: number }[] = []
  for (let i = 0; i < x.length; i++) {
    if (i === 0) probe[0] = 0
    else {
      const s = model.config.stats[model.config.features[i - 1]]
      probe[i] = (s.human[1] + s.ai[1]) / 2
    }
    effects.push({ index: i, weight: base - model.evaluate(probe) })
    probe[i] = x[i]
  }
  return effects
    .filter((e) => Math.abs(e.weight) > 0.05)
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, limit)
    .map(({ index, weight }): Factor => {
      const toward = weight > 0 ? 'ai' : 'human'
      if (index === 0) {
        const examples = telltaleWords(model, text, weight > 0 ? 1 : -1)
        return {
          label: 'Wording and character patterns',
          help:
            `Short sequences of letters and words that the model associates with ${toward === 'ai' ? 'AI' : 'human'} writing.` +
            (examples.length ? ` Words here that lean that way: ${examples.join(', ')}.` : ''),
          toward,
          weight,
        }
      }
      const def = FEATURES[index - 1]
      const s = model.config.stats[def.id]
      return {
        label: def.label,
        help: def.help,
        toward,
        weight,
        value: fmt(x[index]),
        typicalHuman: fmt(s.human[1]),
        typicalAI: fmt(s.ai[1]),
      }
    })
}

export function metricsTable(model: CoreModel, x: Float32Array): Metric[] {
  return FEATURES.map((def, i) => ({
    ...def,
    value: x[i + 1],
    human: model.config.stats[def.id].human,
    ai: model.config.stats[def.id].ai,
  })).filter((m) => !m.id.startsWith('fw_'))
}
