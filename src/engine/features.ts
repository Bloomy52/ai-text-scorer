/**
 * Dense linguistic features. Every feature is a rate, ratio or fixed-window
 * statistic so that it does not simply encode document length.
 *
 * The weights are learned from data; nothing here decides on its own what
 * "looks like AI".
 */
import { type RefLM, bigramBits, unigramBits } from './reflm.ts'
import { sentences, words } from './segment.ts'

export type FeatureGroup =
  | 'Predictability'
  | 'Information & compression'
  | 'Vocabulary'
  | 'Sentence structure'
  | 'Repetition'
  | 'Punctuation & typography'
  | 'Word choice'

export interface FeatureDef {
  id: string
  label: string
  group: FeatureGroup
  /** Plain-language description shown in the UI. */
  help: string
}

const FUNCTION_WORDS = [
  'the', 'of', 'and', 'to', 'a', 'in', 'that', 'is', 'it', 'for', 'was', 'with',
  'as', 'be', 'on', 'not', 'this', 'which', 'or', 'but', 'so', 'just', 'very',
  'can', 'will', 'would', 'by', 'these', 'also', 'than',
]

export const TRANSITIONS = /\b(however|moreover|furthermore|additionally|consequently|therefore|thus|overall|ultimately|notably|importantly|in conclusion|in summary|in addition|on the other hand|as a result|for example|for instance)\b/g
export const HEDGES = /\b(may|might|could|perhaps|possibly|likely|generally|typically|often|usually|arguably|somewhat|seems?|appears?|tends? to)\b/g
export const INTENSIFIERS = /\b(very|really|so|totally|absolutely|literally|extremely|pretty|quite|super|definitely)\b/g
export const CONTRACTIONS = /\b\w+(n't|'re|'ve|'ll|'m|'d)\b|\b(it|that|there|he|she|what)'s\b/g
export const FIRST_PERSON = /\b(i|me|my|mine|myself)\b/g
export const ABSTRACT_NOUN = /(tion|ment|ness|ity)s?$/

const f = (id: string, label: string, group: FeatureGroup, help: string): FeatureDef =>
  ({ id, label, group, help })

export const FEATURES: FeatureDef[] = [
  f('uni_surprisal', 'Mean word surprisal', 'Predictability', 'How unexpected each word is, in bits, under a reference model of human web writing.'),
  f('uni_surprisal_sd', 'Surprisal variation', 'Predictability', 'Spread of word surprisal. Human writing tends to mix very common and very unusual words.'),
  f('bi_surprisal', 'Mean in-context surprisal', 'Predictability', 'How unexpected each word is given the word before it.'),
  f('bi_surprisal_sd', 'In-context surprisal variation', 'Predictability', 'Burstiness of predictability from word to word.'),
  f('rare_words', 'Rare word share', 'Predictability', 'Share of words that are very rare in the reference corpus (includes typos and names).'),
  f('common_words', 'Common word share', 'Predictability', 'Share of words drawn from the most frequent part of the language.'),
  f('sent_surprisal_sd', 'Sentence-to-sentence predictability swing', 'Predictability', 'How much average predictability changes between sentences.'),

  f('char_entropy', 'Character entropy', 'Information & compression', 'Shannon entropy of characters in bits.'),
  f('char_cond_entropy', 'Conditional character entropy', 'Information & compression', 'Uncertainty about the next character given the previous one.'),
  f('lz_ratio', 'Compression complexity', 'Information & compression', 'Number of distinct phrases an LZ77 compressor needs per 100 characters. Lower means more redundant.'),
  f('word_entropy', 'Word entropy', 'Information & compression', 'How evenly the vocabulary is spread over 100-word windows (0–1).'),

  f('mattr', 'Lexical diversity', 'Vocabulary', 'Share of distinct words in a sliding 50-word window.'),
  f('hapax', 'One-off words', 'Vocabulary', 'Share of words that appear only once within 100-word windows.'),
  f('yule_k', "Yule's K", 'Vocabulary', 'Classic stylometric measure of vocabulary repetition.'),
  f('word_len', 'Mean word length', 'Vocabulary', 'Average characters per word.'),
  f('word_len_sd', 'Word length variation', 'Vocabulary', 'Standard deviation of word length.'),
  f('long_words', 'Long word share', 'Vocabulary', 'Words with seven or more characters.'),
  f('short_words', 'Short word share', 'Vocabulary', 'Words with three or fewer characters.'),

  f('sent_len', 'Mean sentence length', 'Sentence structure', 'Average words per sentence.'),
  f('sent_len_sd', 'Sentence length spread', 'Sentence structure', 'Standard deviation of sentence length.'),
  f('burstiness', 'Burstiness', 'Sentence structure', 'Sentence length variation relative to the mean.'),
  f('sent_len_delta', 'Rhythm variation', 'Sentence structure', 'Typical length change from one sentence to the next, relative to the mean.'),
  f('short_sents', 'Very short sentences', 'Sentence structure', 'Share of sentences under 8 words.'),
  f('long_sents', 'Very long sentences', 'Sentence structure', 'Share of sentences over 30 words.'),

  f('rep_trigram', 'Repeated 3-word phrases', 'Repetition', 'Share of three-word sequences that recur within 200-word windows.'),
  f('rep_4gram', 'Repeated 4-word phrases', 'Repetition', 'Share of four-word sequences that recur within 200-word windows.'),
  f('adj_overlap', 'Neighbouring sentence overlap', 'Repetition', 'Shared content words between consecutive sentences.'),
  f('max_overlap', 'Restated ideas', 'Repetition', 'How closely each sentence echoes its most similar other sentence.'),
  f('opener_rep', 'Repeated sentence openers', 'Repetition', 'Share of sentences that start with the same two words as another.'),
  f('opener_diversity', 'Opener diversity', 'Repetition', 'Distinct first words relative to number of sentences.'),

  f('p_comma', 'Commas', 'Punctuation & typography', 'Per 100 words.'),
  f('p_semi', 'Semicolons', 'Punctuation & typography', 'Per 100 words.'),
  f('p_colon', 'Colons', 'Punctuation & typography', 'Per 100 words.'),
  f('p_dash', 'Dashes', 'Punctuation & typography', 'Per 100 words.'),
  f('p_paren', 'Parentheses', 'Punctuation & typography', 'Per 100 words.'),
  f('p_exclaim', 'Exclamation marks', 'Punctuation & typography', 'Per 100 words.'),
  f('p_question', 'Question marks', 'Punctuation & typography', 'Per 100 words.'),
  f('p_quote', 'Double quotes', 'Punctuation & typography', 'Per 100 words.'),
  f('p_ellipsis', 'Ellipses', 'Punctuation & typography', 'Per 100 words.'),
  f('p_multi', 'Stacked punctuation', 'Punctuation & typography', 'Runs like "!!" or "?!" per 100 words.'),
  f('digits', 'Digits', 'Punctuation & typography', 'Share of characters that are digits.'),
  f('uppercase', 'Capital letters', 'Punctuation & typography', 'Share of letters that are capitals.'),
  f('allcaps', 'ALL-CAPS words', 'Punctuation & typography', 'Per 100 words.'),
  f('lower_start', 'Lower-case sentence starts', 'Punctuation & typography', 'Share of sentences beginning with a lower-case letter.'),
  f('lower_i', 'Lower-case "i"', 'Punctuation & typography', 'Standalone lower-case "i" per 100 words.'),

  f('pron_i', 'First person singular', 'Word choice', 'I, me, my — per 100 words.'),
  f('pron_we', 'First person plural', 'Word choice', 'We, us, our — per 100 words.'),
  f('pron_you', 'Second person', 'Word choice', 'You, your — per 100 words.'),
  f('pron_they', 'Third person', 'Word choice', 'He, she, they — per 100 words.'),
  f('contractions', 'Contractions', 'Word choice', "Words like don't or it's, per 100 words."),
  f('transitions', 'Formal transitions', 'Word choice', 'Connectives like "however" or "moreover", per 100 words.'),
  f('hedges', 'Hedging', 'Word choice', 'Words like "may", "often" or "generally", per 100 words.'),
  f('intensifiers', 'Intensifiers', 'Word choice', 'Words like "very" or "really", per 100 words.'),
  f('suffix_ly', '-ly adverbs', 'Word choice', 'Per 100 words.'),
  f('suffix_tion', 'Nominalisations', 'Word choice', 'Words ending in -tion, -ment, -ness or -ity, per 100 words.'),
  f('suffix_ing', '-ing forms', 'Word choice', 'Per 100 words.'),
  ...FUNCTION_WORDS.map((w) => f(`fw_${w}`, `"${w}"`, 'Word choice', `Uses of "${w}" per 100 words.`)),
]

const mean = (a: number[]) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0)
const sd = (a: number[]) => {
  const m = mean(a)
  return Math.sqrt(mean(a.map((x) => (x - m) ** 2)))
}

/** Average `fn` over consecutive windows; a short tail is ignored. */
function windowed<T>(items: T[], size: number, fn: (w: T[]) => number): number {
  if (items.length <= size) return fn(items)
  const values: number[] = []
  for (let i = 0; i + size <= items.length; i += size) values.push(fn(items.slice(i, i + size)))
  return mean(values)
}

function counts(items: Iterable<string>): Map<string, number> {
  const m = new Map<string, number>()
  for (const x of items) m.set(x, (m.get(x) ?? 0) + 1)
  return m
}

function entropy(m: Map<string, number>, total: number): number {
  let h = 0
  for (const c of m.values()) h -= (c / total) * Math.log2(c / total)
  return h
}

/** Phrases per 100 characters in a greedy LZ77 parse. */
function lzPhrases(s: string): number {
  const last = new Map<string, number[]>()
  const index = (i: number) => {
    if (i + 3 > s.length) return
    const key = s.slice(i, i + 3)
    const list = last.get(key)
    if (list) list.push(i)
    else last.set(key, [i])
  }
  let phrases = 0
  for (let i = 0; i < s.length; ) {
    let best = 0
    const candidates = last.get(s.slice(i, i + 3))
    if (candidates) {
      // Most recent 32 candidates are enough for a stable estimate.
      for (let c = candidates.length - 1; c >= 0 && c >= candidates.length - 32; c--) {
        const j = candidates[c]
        let len = 3
        while (i + len < s.length && s[j + len] === s[i + len]) len++
        if (len > best) best = len
      }
    }
    const step = best >= 3 ? best : 1
    for (let k = 0; k < step; k++) index(i + k)
    i += step
    phrases++
  }
  return (phrases / Math.max(s.length, 1)) * 100
}

function repeatedShare(tokens: string[], n: number): number {
  if (tokens.length < n + 1) return 0
  const grams: string[] = []
  for (let i = 0; i + n <= tokens.length; i++) grams.push(tokens.slice(i, i + n).join(' '))
  const c = counts(grams)
  let repeated = 0
  for (const v of c.values()) if (v > 1) repeated += v
  return repeated / grams.length
}

function jaccard(a: Set<string>, b: Set<string>): number {
  if (!a.size || !b.size) return 0
  let inter = 0
  for (const x of a) if (b.has(x)) inter++
  return inter / (a.size + b.size - inter)
}

const STOP = new Set([...FUNCTION_WORDS, 'are', 'were', 'an', 'at', 'from', 'have', 'has', 'had', 'i', 'you', 'he', 'she', 'we', 'they', 'their', 'its', 'if', 'about', 'there', 'what', 'when', 'all', 'been', 'more'])

/** @param text normalised text (see normalize.ts) */
export function denseFeatures(text: string, lm: RefLM): Float32Array {
  const raw = words(text)
  const toks = raw.map((w) => w.toLowerCase())
  const n = Math.max(toks.length, 1)
  const sents = sentences(text)
  const sentToks = sents.map((s) => words(s.text.toLowerCase())).filter((s) => s.length > 0)
  const nSent = Math.max(sentToks.length, 1)
  const sentLens = sentToks.map((s) => s.length)
  const meanSent = mean(sentLens) || 1
  const per100 = (c: number) => (c / n) * 100
  const matches = (re: RegExp, s = text) => s.match(re)?.length ?? 0
  const lower = text.toLowerCase()

  // Predictability
  const uni = toks.map((w) => unigramBits(lm, w))
  const bi = toks.slice(1).map((w, i) => bigramBits(lm, toks[i], w))
  const sentSurprisal = sentToks
    .filter((s) => s.length >= 4)
    .map((s) => mean(s.map((w) => unigramBits(lm, w))))

  const wordLens = toks.map((w) => w.length)
  const letters = matches(/\p{L}/gu)

  // Sentence overlap on content words
  const contentSets = sentToks.map((s) => new Set(s.filter((w) => w.length > 2 && !STOP.has(w))))
  const adj = contentSets.slice(1).map((s, i) => jaccard(s, contentSets[i]))
  const capped = contentSets.slice(0, 60)
  const maxSim = capped.map((s, i) => {
    let best = 0
    for (let j = 0; j < capped.length; j++) if (j !== i) best = Math.max(best, jaccard(s, capped[j]))
    return best
  })
  const openers = counts(sentToks.map((s) => s.slice(0, 2).join(' ')))
  let repOpen = 0
  for (const v of openers.values()) if (v > 1) repOpen += v

  const chars = Array.from(lower)
  const charH = windowed(chars, 1000, (w) => entropy(counts(w), w.length || 1))
  const charCondH = windowed(chars, 1000, (w) => {
    const pairs: string[] = []
    for (let i = 0; i + 1 < w.length; i++) pairs.push(w[i] + w[i + 1])
    if (!pairs.length) return 0
    return Math.max(0, entropy(counts(pairs), pairs.length) - entropy(counts(w.slice(0, -1)), pairs.length))
  })

  const pronoun = (re: RegExp) => per100(matches(re, lower))
  const tokenCounts = counts(toks)

  const values: number[] = [
    mean(uni),
    sd(uni),
    mean(bi),
    sd(bi),
    uni.filter((x) => x > 17).length / n,
    uni.filter((x) => x < 9).length / n,
    sd(sentSurprisal),

    charH,
    charCondH,
    windowed(chars, 1000, (w) => lzPhrases(w.join(''))),
    windowed(toks, 100, (w) => (w.length > 1 ? entropy(counts(w), w.length) / Math.log2(w.length) : 1)),

    windowed(toks, 50, (w) => new Set(w).size / Math.max(w.length, 1)),
    windowed(toks, 100, (w) => [...counts(w).values()].filter((v) => v === 1).length / Math.max(w.length, 1)),
    windowed(toks, 100, (w) => {
      let s2 = 0
      for (const v of counts(w).values()) s2 += v * v
      const len = Math.max(w.length, 1)
      return (10000 * (s2 - len)) / (len * len)
    }),
    mean(wordLens),
    sd(wordLens),
    wordLens.filter((l) => l >= 7).length / n,
    wordLens.filter((l) => l <= 3).length / n,

    meanSent,
    sd(sentLens),
    sd(sentLens) / meanSent,
    mean(sentLens.slice(1).map((l, i) => Math.abs(l - sentLens[i]))) / meanSent,
    sentLens.filter((l) => l < 8).length / nSent,
    sentLens.filter((l) => l > 30).length / nSent,

    windowed(toks, 200, (w) => repeatedShare(w, 3)),
    windowed(toks, 200, (w) => repeatedShare(w, 4)),
    mean(adj),
    mean(maxSim),
    repOpen / nSent,
    new Set(sentToks.map((s) => s[0])).size / nSent,

    per100(matches(/,/g)),
    per100(matches(/;/g)),
    per100(matches(/:/g)),
    per100(matches(/—/g)),
    per100(matches(/\(/g)),
    per100(matches(/!/g)),
    per100(matches(/\?/g)),
    per100(matches(/"/g)),
    per100(matches(/\.\.\./g)),
    per100(matches(/[!?]{2,}/g)),
    matches(/\d/g) / Math.max(text.length, 1),
    matches(/\p{Lu}/gu) / Math.max(letters, 1),
    per100(raw.filter((w) => w.length > 1 && /^\p{Lu}+$/u.test(w)).length),
    sents.filter((s) => /^\p{Ll}/u.test(s.text)).length / nSent,
    per100(raw.filter((w) => w === 'i').length),

    pronoun(FIRST_PERSON),
    pronoun(/\b(we|us|our|ours)\b/g),
    pronoun(/\b(you|your|yours|yourself)\b/g),
    pronoun(/\b(he|she|they|him|her|them|his|their)\b/g),
    pronoun(CONTRACTIONS),
    pronoun(TRANSITIONS),
    pronoun(HEDGES),
    pronoun(INTENSIFIERS),
    per100(toks.filter((w) => w.length > 4 && w.endsWith('ly')).length),
    per100(toks.filter((w) => w.length > 5 && ABSTRACT_NOUN.test(w)).length),
    per100(toks.filter((w) => w.length > 5 && w.endsWith('ing')).length),
    ...FUNCTION_WORDS.map((w) => per100(tokenCounts.get(w) ?? 0)),
  ]

  if (values.length !== FEATURES.length) {
    throw new Error(`feature count mismatch: ${values.length} vs ${FEATURES.length}`)
  }
  return Float32Array.from(values, (v) => (Number.isFinite(v) ? v : 0))
}
