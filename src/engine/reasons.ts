/**
 * Plain-language reasons for a passage score, for the margin notes.
 *
 * A reason states something true about the text: a measurement sits above or
 * below the midpoint between typical human and typical AI writing (the same
 * neutral point the explanation uses). The explanation decides which way it
 * pushed the score. A reason is only given when the two agree, so the wording
 * never contradicts the direction. Like the factors, reasons describe the core
 * model's behaviour on this text, not who wrote it.
 */
import { explain, telltaleWords } from './explain.ts'
import { ABSTRACT_NOUN, CONTRACTIONS, FEATURES, FIRST_PERSON, HEDGES, INTENSIFIERS, TRANSITIONS } from './features.ts'
import type { CoreModel } from './model.ts'
import { words } from './segment.ts'
import type { Reason } from './types.ts'

type Side = 'high' | 'low'
/** Wording for a measurement that is high or low; null means "not worth saying". */
type Phrase = (examples: string[], value: number) => string | null
interface Rule {
  high?: Phrase
  low?: Phrase
  /** Words from the text to quote as examples. */
  examples?: (text: string) => string[]
}

/** Everyday words that make poor examples of "wording common in AI text". */
const FILLER = new Set(
  ('that this with from have will would could should might there their they them then than what when which ' +
    'were been your into more some such very just also only other about these those after before while being ' +
    'does each most much many over even well here where who whom whose').split(' '),
)

/** “a”, “a” and “b”, or “a”, “b” and “c”. */
export function quoteList(items: string[]): string {
  const q = items.slice(0, 3).map((w) => `“${w}”`)
  return q.length < 2 ? (q[0] ?? '') : `${q.slice(0, -1).join(', ')} and ${q.at(-1)}`
}

function distinct(text: string, re: RegExp): string[] {
  const seen = new Set<string>()
  for (const m of text.toLowerCase().matchAll(re)) seen.add(m[0].replace(/’/g, "'"))
  return [...seen]
}

const fixed = (s: string): Phrase => () => s
const withExamples = (some: (list: string) => string, none: string): Phrase => (ex) =>
  ex.length ? some(quoteList(ex)) : none

const sentenceLength: Rule = {
  high: fixed('Short and long sentences are mixed.'),
  low: fixed('The sentences are all about the same length.'),
}
const vocabulary: Rule = { high: fixed('The vocabulary is varied.'), low: fixed('The same words come up often.') }
const predictability: Rule = {
  high: fixed('Its word choices are often unexpected.'),
  low: fixed('Its word choices are very predictable.'),
}
const repetition: Rule = { high: fixed('Some phrases or ideas are repeated.') }

const RULES: Record<string, Rule> = {
  sent_len_sd: sentenceLength,
  burstiness: sentenceLength,
  sent_len_delta: sentenceLength,
  short_sents: { high: fixed('It has some very short sentences.'), low: fixed('It has few very short sentences.') },
  transitions: {
    examples: (t) => distinct(t, TRANSITIONS),
    high: withExamples((l) => `It uses formal linking words such as ${l}.`, 'It uses many formal linking words.'),
    low: fixed('It uses few formal linking words.'),
  },
  contractions: {
    examples: (t) => distinct(t, CONTRACTIONS),
    high: withExamples((l) => `It uses contractions such as ${l}.`, 'It uses contractions.'),
    low: (_, v) => (v === 0 ? 'It has no contractions, such as “don’t” or “it’s”.' : 'It has few contractions.'),
  },
  pron_i: {
    examples: (t) => distinct(t, FIRST_PERSON),
    high: withExamples((l) => `It speaks in the first person (${l}).`, 'It speaks in the first person.'),
    low: (_, v) => (v === 0 ? 'It has no personal words such as “I” or “my”.' : 'It rarely uses personal words such as “I” or “my”.'),
  },
  pron_you: { high: fixed('It speaks to the reader as “you”.') },
  suffix_tion: {
    examples: (t) => words(t.toLowerCase()).filter((w) => w.length > 5 && ABSTRACT_NOUN.test(w)).filter((w, i, a) => a.indexOf(w) === i),
    high: withExamples((l) => `It has many abstract nouns, such as ${l}.`, 'It has many abstract nouns.'),
    low: fixed('It has few abstract nouns.'),
  },
  hedges: {
    examples: (t) => distinct(t, HEDGES),
    high: withExamples((l) => `It uses a lot of cautious wording, such as ${l}.`, 'It uses a lot of cautious wording.'),
  },
  intensifiers: {
    examples: (t) => distinct(t, INTENSIFIERS),
    high: withExamples((l) => `It uses casual intensifiers such as ${l}.`, 'It uses casual intensifiers.'),
  },
  opener_rep: { high: fixed('Several sentences start the same way.') },
  opener_diversity: { high: fixed('Its sentences start in varied ways.'), low: fixed('Many sentences start with the same word.') },
  rep_trigram: repetition,
  rep_4gram: repetition,
  adj_overlap: { high: fixed('Neighbouring sentences repeat each other’s words.') },
  max_overlap: { high: fixed('Some sentences restate each other.') },
  mattr: vocabulary,
  hapax: vocabulary,
  word_len: { high: fixed('It uses many long words.'), low: fixed('Its words are mostly short.') },
  long_words: { high: fixed('It uses many long words.'), low: fixed('Its words are mostly short.') },
  short_words: { high: fixed('Its words are mostly short.'), low: fixed('It uses many long words.') },
  uni_surprisal: predictability,
  bi_surprisal: predictability,
  common_words: { high: fixed('Its word choices are very predictable.'), low: fixed('It uses many uncommon words.') },
  rare_words: { high: fixed('It uses rare words, names or typos.') },
  p_comma: { high: fixed('It uses a lot of commas.'), low: fixed('It uses few commas.') },
  p_semi: { high: fixed('It uses semicolons.') },
  p_colon: { high: fixed('It uses colons.') },
  p_dash: { high: fixed('It uses dashes.') },
  p_paren: { high: fixed('It uses brackets.') },
  p_exclaim: { high: fixed('It uses exclamation marks.') },
  p_question: { high: fixed('It asks questions.') },
  lower_i: { high: fixed('It writes “i” in lower case.') },
  lower_start: { high: fixed('Some sentences start with a lower-case letter.') },
}

/**
 * The reason for one measurement, or null when there is nothing plain to say
 * or when the measurement sits on the other side of the neutral point from the
 * direction it pushed the score.
 */
export function describe(
  id: string,
  value: number,
  stats: { human: [number, number, number]; ai: [number, number, number] },
  toward: 'ai' | 'human',
  text: string,
): string | null {
  const rule = RULES[id]
  if (!rule) return null
  const mid = (stats.human[1] + stats.ai[1]) / 2
  if (value === mid || stats.human[1] === stats.ai[1]) return null
  const side: Side = value > mid ? 'high' : 'low'
  const aiSide: Side = stats.ai[1] > stats.human[1] ? 'high' : 'low'
  if ((side === aiSide) !== (toward === 'ai')) return null
  const phrase = rule[side]
  return phrase ? phrase(rule.examples?.(text) ?? [], value) : null
}

/** Inputs worth probing: the n-gram score and every feature that has wording. */
const PROBED = [0, ...FEATURES.flatMap((d, i) => (RULES[d.id] ? [i + 1] : []))]

/** Reasons for one passage, strongest first, without repeats. */
export function reasonsFor(model: CoreModel, text: string, x: Float32Array, limit = 4): Reason[] {
  const out: Reason[] = []
  const seen = new Set<string>()
  for (const f of explain(model, text, x, 10, PROBED)) {
    let reason: string | null
    if (f.id === 'ngram') {
      const examples = telltaleWords(model, text, f.toward === 'ai' ? 1 : -1, 20).filter((w) => w.length > 3 && !FILLER.has(w))
      const kind = f.toward === 'ai' ? 'AI text' : 'human writing'
      reason = examples.length
        ? `Some of its words are common in ${kind}, such as ${quoteList(examples)}.`
        : `Its wording is common in ${kind}.`
    } else {
      const i = FEATURES.findIndex((d) => d.id === f.id)
      reason = describe(f.id, x[i + 1], model.config.stats[f.id], f.toward, text)
    }
    if (reason && !seen.has(reason)) {
      seen.add(reason)
      out.push({ text: reason, toward: f.toward })
      if (out.length >= limit) break
    }
  }
  return out
}
