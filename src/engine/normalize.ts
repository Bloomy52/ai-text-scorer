/**
 * Text normalisation shared by the browser and the training pipeline.
 *
 * The goal is to erase differences that reveal *where a text came from* rather
 * than *who wrote it*: markdown from chat interfaces, tokenizer artefacts in
 * research datasets, typographic quote styles, and invisible/homoglyph
 * characters used to evade detectors. Any change here requires retraining.
 */

/** Cyrillic and Greek letters that are visually identical to Latin ones. */
const HOMOGLYPHS: Record<string, string> = {
  а: 'a', е: 'e', о: 'o', р: 'p', с: 'c', у: 'y', х: 'x', і: 'i', ј: 'j', ѕ: 's',
  А: 'A', В: 'B', Е: 'E', К: 'K', М: 'M', Н: 'H', О: 'O', Р: 'P', С: 'C', Т: 'T',
  Х: 'X', І: 'I', Ѕ: 'S', Ј: 'J', ԁ: 'd', ɡ: 'g', ո: 'n', ս: 'u',
  Α: 'A', Β: 'B', Ε: 'E', Ζ: 'Z', Η: 'H', Ι: 'I', Κ: 'K', Μ: 'M', Ν: 'N', Ο: 'O',
  Ρ: 'P', Τ: 'T', Υ: 'Y', Χ: 'X', ο: 'o', ν: 'v',
}
const HOMOGLYPH_RE = new RegExp(`[${Object.keys(HOMOGLYPHS).join('')}]`, 'g')

export interface HiddenCharReport {
  invisible: number
  homoglyphs: number
}

/** Count evasion-style characters so the UI can mention them. */
export function inspectHiddenChars(raw: string): HiddenCharReport {
  const invisible = raw.match(/[​-‏⁠-⁤﻿­]/g)?.length ?? 0
  // Only count look-alikes that sit directly next to a Latin letter.
  let homoglyphs = 0
  for (const m of raw.matchAll(HOMOGLYPH_RE)) {
    const i = m.index
    if (/[A-Za-z]/.test(raw[i - 1] ?? '') || /[A-Za-z]/.test(raw[i + 1] ?? '')) homoglyphs++
  }
  return { invisible, homoglyphs }
}

// Format characters are stripped by normalize, so allow them inside raw markers.
const FENCE_RE = /[｀\x60](?:\p{Cf}*[｀\x60]){2}[\s\S]*?(?:[｀\x60](?:\p{Cf}*[｀\x60]){2}|$)/gu

/** Mask fenced blocks without changing the offsets used for highlighting. */
export function maskFences(raw: string): string {
  return raw.replace(FENCE_RE, (block) => block.replace(/[^\r\n]/g, ' '))
}

export function normalize(raw: string): string {
  let t = raw.normalize('NFKC').replace(/\p{Cf}/gu, '')

  // Map homoglyphs only in predominantly Latin text.
  const latin = t.match(/[A-Za-z]/g)?.length ?? 0
  const other = t.match(HOMOGLYPH_RE)?.length ?? 0
  if (other > 0 && latin > other * 3) t = t.replace(HOMOGLYPH_RE, (c) => HOMOGLYPHS[c])

  t = t.replace(/\r\n?/g, '\n')

  // Markdown
  t = t.replace(/```[\s\S]*?(```|$)/g, ' ')
  t = t.replace(/!?\[([^\]\n]{0,300})\]\([^)\n]{0,500}\)/g, '$1')
  t = t.replace(/^[ \t]*(?:\|[ \t]*)?:?---[-:| \t]*$/gm, '') // table rules, hr
  t = t.replace(/^[ \t]{0,6}(#{1,6}|>+|[-*+•‣◦▪]|\d{1,3}[.)])[ \t]+/gm, '')
  t = t.replace(/\*\*|__|~~|`/g, '')
  t = t.replace(/(^|[\s("])[*_]([^\s*_][^*_\n]{0,200}?)[*_](?=[\s.,;:!?)"]|$)/gm, '$1$2')
  t = t.replace(/[ \t]+|\|/g, (run, offset: number, text: string) => {
    if (run === '|') return ' '
    return text[offset - 1] === '|' || text[offset + run.length] === '|' ? '' : run
  })
  t = t.replace(/\b(?:https?:\/\/|www\.)\S+/gi, 'URL')

  // Typography
  t = t
    .replace(/``|''/g, '"')
    .replace(/[‘’‚‛′`´]/g, "'")
    .replace(/[“”„‟″«»]/g, '"')
    .replace(/…/g, '...')
    .replace(/[‒–—―]|(?<= )-{1,3}(?= )|--+/g, ' — ')

  // Tokenizer artefacts ("do n't", "word ,", "( x )")
  t = t
    .replace(/(\w) n't\b/g, "$1n't")
    .replace(/(\w) '(s|re|ve|ll|d|m)\b/gi, "$1'$2")
    .replace(/[ \t]+([,.;:!?%)\]](?=\s|$|["')\]]))?/g, (run, punctuation) => punctuation ?? run)
    .replace(/([([])[ \t]+/g, '$1')

  // Whitespace: keep paragraph breaks, collapse everything else.
  t = t
    .replace(/[^\S\n]+/g, ' ')
    .replace(/ ?\n ?/g, '\n')
    .replace(/\n{2,}/g, '\u0000')
    .replace(/\n/g, ' ')
    .replace(/\u0000/g, '\n')
    .replace(/ {2,}/g, ' ')

  return t.trim()
}
