/** Word and sentence segmentation. */

const WORD_RE = /[\p{L}\p{N}]+(?:['’\-.][\p{L}\p{N}]+)*/gu

export function words(text: string): string[] {
  return text.match(WORD_RE) ?? []
}

export function countWords(text: string): number {
  return words(text).length
}

const ABBREVIATIONS = new Set([
  'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'e.g', 'i.e',
  'fig', 'al', 'vol', 'inc', 'ltd', 'co', 'u.s', 'u.k', 'approx', 'dept',
])

export interface Span {
  start: number
  end: number
  text: string
}

/**
 * Split text into sentences, keeping offsets into the input so the UI can
 * highlight the original. Boundaries: terminal punctuation followed by
 * whitespace, or a line break.
 */
export function sentences(text: string): Span[] {
  const out: Span[] = []
  const boundary = /([.!?]+["'”’)\]]*)|\n+/g
  let start = 0
  const push = (end: number) => {
    let s = start
    let e = end
    while (s < e && /\s/.test(text[s])) s++
    while (e > s && /\s/.test(text[e - 1])) e--
    if (e > s) out.push({ start: s, end: e, text: text.slice(s, e) })
    start = end
  }
  for (const m of text.matchAll(boundary)) {
    const end = m.index + m[0].length
    if (m[1] && end < text.length && !/\s/.test(text[end])) continue
    if (m[1]?.startsWith('.')) {
      const before = /(\S+)$/.exec(text.slice(Math.max(0, m.index - 12), m.index))?.[1]?.toLowerCase()
      if (before === 'no' && m[1] === '.' && /^\s*[0-9]/.test(text.slice(end))) continue
      // Abbreviations and single initials do not end a sentence.
      if (before && (ABBREVIATIONS.has(before) || /^[a-z]$/.test(before))) continue
    }
    push(end)
  }
  push(text.length)
  return out
}
