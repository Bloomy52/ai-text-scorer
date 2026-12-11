/** The full analysis pipeline for one submitted text. */
import { explain, metricsTable } from './explain.ts'
import { type Calibration, type CoreModel, calibrate, thresholdsFor } from './model.ts'
import { inspectHiddenChars, maskFences, normalize } from './normalize.ts'
import { reasonsFor } from './reasons.ts'
import { countWords, sentences, words } from './segment.ts'
import type { Analysis, Segment, Verdict } from './types.ts'

export const MIN_WORDS = 50
const PASSAGE_WORDS = 90

export interface Enhanced {
  blend: [number, number, number]
  calibration: Calibration
  score(normalized: string): Promise<number>
}

/** Group consecutive sentences into passages of roughly PASSAGE_WORDS words. */
export function passages(text: string): { start: number; end: number; words: number }[] {
  const out: { start: number; end: number; words: number }[] = []
  let current: { start: number; end: number; words: number } | null = null
  for (const s of sentences(text)) {
    const n = countWords(s.text)
    if (!current) current = { start: s.start, end: s.end, words: n }
    else {
      current.end = s.end
      current.words += n
    }
    if (current.words >= PASSAGE_WORDS) {
      out.push(current)
      current = null
    }
  }
  if (current) {
    const last = out.at(-1)
    if (last && current.words < MIN_WORDS) {
      last.end = current.end
      last.words += current.words
    } else out.push(current)
  }
  return out
}

const COMMON_ENGLISH = new Set('the of and to a in is it that for was on with as be are this you i at have from or not by'.split(' '))

export function looksEnglish(normalized: string): boolean {
  const toks = words(normalized.toLowerCase())
  if (!toks.length) return false
  return toks.filter((w) => COMMON_ENGLISH.has(w)).length / toks.length > 0.15
}

/** Use the same passage eligibility rules for highlighting and evaluation. */
export function scoringPassages(raw: string) {
  const text = maskFences(raw)
  const parts = passages(text)
  if (parts.length < 2) return []
  const prepared = parts.map(({ start, end }) => {
    const normalized = normalize(text.slice(start, end))
    return { start, end, normalized, words: countWords(normalized) }
  })
  return prepared.filter((p) => p.words >= MIN_WORDS).length >= 2 ? prepared : []
}

export function verdictFor(c: Calibration, probability: number, nWords: number): Verdict {
  const t = thresholdsFor(c, nWords)
  if (nWords < MIN_WORDS) return 'inconclusive'
  if (probability >= t.ai) return 'likely-ai'
  return probability < t.human ? 'likely-human' : 'inconclusive'
}

export async function analyze(raw: string, core: CoreModel, enhanced?: Enhanced): Promise<Analysis> {
  const started = performance.now()
  const text = normalize(raw)
  const nWords = countWords(text)
  const x = core.inputs(text)
  const calibration = enhanced?.calibration ?? core.config.calibration

  const combine = async (normalized: string, coreScore: number) => {
    if (!enhanced) return coreScore
    const [a, b, c] = enhanced.blend
    return a * coreScore + b * (await enhanced.score(normalized)) + c
  }

  const probability = calibrate(calibration, await combine(text, core.evaluate(x)), nWords)
  let verdict = verdictFor(calibration, probability, nWords)

  const segments: Segment[] = []
  const parts = scoringPassages(raw)
  if (parts.length > 1) {
    for (const p of parts) {
      let prob: number | null = null
      let level: Segment['level'] = 'none'
      let reasons: Segment['reasons'] = []
      if (p.words >= MIN_WORDS) {
        const { normalized: slice, words: n } = p
        const px = core.inputs(slice)
        prob = calibrate(calibration, await combine(slice, core.evaluate(px)), n)
        const t = thresholdsFor(calibration, n)
        level = prob >= t.ai ? 'strong' : prob >= (t.ai + t.human) / 2 ? 'weak' : 'none'
        reasons = reasonsFor(core, slice, px)
      }
      segments.push({ start: p.start, end: p.end, probability: prob, level, reasons })
    }
  }

  const caveats: string[] = []
  if (nWords < MIN_WORDS) {
    caveats.push(`Only ${nWords} words. At least ${MIN_WORDS} are needed for a verdict.`)
  } else if (nWords < 150) {
    caveats.push('Short text: there is less evidence, so errors are more likely.')
  }
  if (!looksEnglish(text) && nWords >= 10) {
    caveats.push('This does not look like English prose. The model was only trained and tested on English.')
    verdict = 'inconclusive'
  }
  const hidden = inspectHiddenChars(raw)
  if (hidden.invisible > 2 || hidden.homoglyphs > 2) {
    caveats.push(
      `Found ${hidden.invisible} invisible and ${hidden.homoglyphs} look-alike characters, which can affect text analysis.`,
    )
  }
  const strong = segments.filter((s) => s.level === 'strong').length
  const plain = segments.filter((s) => s.probability !== null && s.level === 'none').length
  if (strong > 0 && plain > 0 && verdict !== 'inconclusive') {
    caveats.push('Passages disagree with each other, which can happen with mixed or edited text.')
  }

  return {
    words: nWords,
    verdict,
    probability,
    thresholds: thresholdsFor(calibration, nWords),
    caveats,
    engine: enhanced ? 'enhanced' : 'core',
    factors: nWords >= MIN_WORDS ? explain(core, text, x) : [],
    metrics: metricsTable(core, x),
    segments,
    elapsedMs: performance.now() - started,
  }
}
