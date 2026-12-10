/**
 * BERT-style (uncased) WordPiece tokenizer. Verified against the Hugging Face
 * implementation by training/scripts/export_neural.py.
 */
export interface Vocab {
  ids: Map<string, number>
  cls: number
  sep: number
  unk: number
}

export function parseVocab(txt: string): Vocab {
  const ids = new Map<string, number>()
  txt.split('\n').forEach((token, i) => {
    if (token) ids.set(token, i)
  })
  return { ids, cls: ids.get('[CLS]')!, sep: ids.get('[SEP]')!, unk: ids.get('[UNK]')! }
}

const CJK = /[㐀-䶿一-鿿豈-﫿]/g
// BERT treats all non-alphanumeric ASCII as punctuation, plus Unicode P*.
const PUNCT = /([!-/:-@[-`{-~]|\p{P})/u

export function tokenize(text: string, vocab: Vocab, limit = Infinity): number[] {
  const cleaned = text
    .replace(/[\u0000�]|(?![\t\n\r])\p{Cc}/gu, '')
    .replace(CJK, ' $& ')
    .toLowerCase()
    .normalize('NFD')
    .replace(/\p{Mn}/gu, '')

  const out: number[] = []
  for (const chunk of cleaned.split(/\s+/)) {
    if (!chunk) continue
    for (const word of chunk.split(PUNCT)) {
      if (!word) continue
      if (word.length > 100) {
        out.push(vocab.unk)
        continue
      }
      const pieces: number[] = []
      let start = 0
      while (start < word.length) {
        let end = word.length
        let id: number | undefined
        while (end > start) {
          id = vocab.ids.get((start ? '##' : '') + word.slice(start, end))
          if (id !== undefined) break
          end--
        }
        if (id === undefined) break
        pieces.push(id)
        start = end
      }
      if (start < word.length) out.push(vocab.unk)
      else out.push(...pieces)
    }
    if (out.length >= limit) break
  }
  return out.length > limit ? out.slice(0, limit) : out
}
