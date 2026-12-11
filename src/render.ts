import { MIN_WORDS } from './engine/analyze.ts'
import type { Analysis, Factor, Metric, Segment, Verdict } from './engine/types.ts'
import { type HumanShare, shareInWords } from './odds.ts'
import type { ReportRow } from './protocol.ts'

const $ = (id: string) => document.getElementById(id) as HTMLElement

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: { className?: string; text?: string } = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag)
  if (props.className) node.className = props.className
  if (props.text !== undefined) node.textContent = props.text
  node.append(...children)
  return node
}

const pct = (x: number) => `${x * 100}%`

/** Headline sentence, with the score set inside it. */
function headline(verdict: Verdict, score: number | null): (Node | string)[] {
  if (score === null) return ['Too short to call.']
  const n = el('span', { className: 'score', text: String(score) })
  if (verdict === 'likely-ai') return ['At ', n, ', this reads like AI writing.']
  if (verdict === 'likely-human') return ['At ', n, ', this reads like human writing.']
  return ['At ', n, ', it could go either way.']
}

/** Plain sentence, bold caution, plain sentence. The tool speaks as one model's reading, never as a finding. */
function detail(verdict: Verdict, tooShort: boolean): [string, string, string] {
  if (tooShort) return [`Below ${MIN_WORDS} words there isn't enough evidence for a verdict. `, 'Add more text', ' for a reading you can rely on.']
  const opening = "This is one model's reading of your text. "
  if (verdict === 'likely-ai') {
    return [
      `${opening}It found patterns that were common in AI writing and rare in human writing. `,
      "That's a likeness, not a finding about who wrote it.",
      '',
    ]
  }
  if (verdict === 'likely-human') {
    return [`${opening}It found no strong AI patterns. `, "That can't prove who wrote it either, and it doesn't rule out AI help.", '']
  }
  return [
    `${opening}Some patterns lean toward AI writing and others toward human writing, and neither is strong enough for a call. `,
    "That's common for human writing, and it isn't evidence of anything.",
    '',
  ]
}

/**
 * Out of 100 human-written texts, how many scored at least this high: filled
 * dots for the lower measured rate, outlined dots for the rest of the range.
 * Shown where a student is likely to worry: "likely AI" and inconclusive.
 */
function renderOdds(result: Analysis, share: HumanShare | null, tooShort: boolean): boolean {
  const show = !!share && !tooShort && result.verdict !== 'likely-human'
  $('odds').hidden = !show
  if (!show || !share) return false
  const { filled, outlined, phrase } = shareInWords(share)
  $('odds-title').textContent = `Out of 100 human-written texts in our tests, ${phrase} scored at least this high`
  const dots = $('odds-dots')
  dots.setAttribute('aria-label', `${phrase[0].toUpperCase()}${phrase.slice(1)} out of 100 human-written texts in our tests scored at least this high.`)
  dots.replaceChildren(
    ...Array.from({ length: 100 }, (_, i) => el('i', { className: i < filled ? 'hit' : i < filled + outlined ? 'maybe' : '' })),
  )
  $('odds-key').hidden = filled + outlined === 0
  $('odds-key-maybe').hidden = outlined === 0
  return true
}

export function renderResult(result: Analysis, text: string, share: HumanShare | null) {
  const tooShort = result.words < MIN_WORDS
  const score = tooShort ? null : Math.round(result.probability * 100)

  const results = $('results')
  results.dataset.verdict = tooShort ? 'too-short' : result.verdict
  $('verdict').replaceChildren(...headline(result.verdict, score))
  const [a, b, c] = detail(result.verdict, tooShort)
  $('verdict-detail').replaceChildren(a, el('strong', { text: b }), c)
  $('caveats').replaceChildren(...result.caveats.map((t) => el('li', { text: t })))

  const meter = $('meter')
  meter.style.setProperty('--human-edge', pct(result.thresholds.human))
  meter.style.setProperty('--ai-edge', pct(result.thresholds.ai))
  meter.style.setProperty('--score', pct(result.probability))
  meter.setAttribute('aria-label', score === null ? 'No score: text too short' : `Score ${score} out of 100`)
  $('meter-marker').hidden = score === null
  // With the dot strip showing, the ruler only appears in the detailed view.
  $('ruler').classList.toggle('detail-only', renderOdds(result, share, tooShort))

  $('word-total').textContent = `${result.words.toLocaleString()} ${result.words === 1 ? 'word' : 'words'}`
  $('engine-note').hidden = result.engine !== 'enhanced'
  const date = new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })
  $('print-meta').textContent = `Analysed ${date} · ${$('word-total').textContent} · ${result.engine} model`
  renderPassages(result.segments, text, result.engine)
  renderFactors(result.factors)
  renderMetrics(result.metrics)
  $('timing').textContent =
    `Analysed ${result.words.toLocaleString()} words in ${result.elapsedMs.toFixed(0)} ms on your device with the ${result.engine} model.`
}

/**
 * Offsets of paragraph breaks, found in one pass. Any run of whitespace that
 * contains a line break starts a new paragraph, whether or not a blank line
 * separates them; whitespace before the first word is ignored.
 */
function paragraphBreaks(text: string): number[] {
  const out: number[] = []
  let i = text.length - text.trimStart().length
  while (i < text.length) {
    if (text[i] === '\n') {
      out.push(i)
      while (i < text.length && /\s/.test(text[i])) i++
    } else i++
  }
  return out
}

/** Where a passage sits, in paragraphs, for its margin note. */
function locate(text: string, segments: Segment[]): string[] {
  const offsets = paragraphBreaks(text)
  const breaks = (upTo: number) => offsets.filter((o) => o < upTo).length
  const spans = segments.map((s) => [breaks(s.start) + 1, breaks(text.slice(0, s.end).trimEnd().length) + 1] as const)
  return spans.map(([from, to], i) => {
    if (from !== to) return `Paragraphs ${from}–${to}`
    const shared = spans.some(([f, t], j) => j !== i && f <= from && t >= from)
    return shared ? `Part of paragraph ${from}` : `Paragraph ${from}`
  })
}

function note(where: string, s: Segment): string {
  const plural = where.startsWith('Paragraphs')
  if (s.probability === null) return `${where} ${plural ? 'are' : 'is'} too short to score.`
  if (s.level === 'strong') return `${where} ${plural ? 'lean' : 'leans'} AI.`
  if (s.level === 'weak') return `${where} ${plural ? 'lean' : 'leans'} slightly AI.`
  return `${where} ${plural ? 'show' : 'shows'} no clear AI signal.`
}

/** A passage as marks split at paragraph breaks, so blank lines stay unhighlighted. */
function marks(part: string, s: Segment): (Node | string)[] {
  const lean = s.probability !== null && s.level !== 'none'
  return part.split(/(\n+)/).map((chunk) => {
    if (!chunk || /^\n+$/.test(chunk)) return chunk
    const m = el('mark', { className: lean ? 'lean' : '', text: chunk })
    if (lean) m.style.setProperty('--p', String(s.probability))
    return m
  })
}

/**
 * The reasons beside a passage: for one that leans AI, up to two reasons
 * toward AI and one pulling the other way; otherwise up to two toward human.
 */
function reasonLines(s: Segment, lean: boolean): HTMLElement[] {
  const ai = s.reasons.filter((r) => r.toward === 'ai')
  const human = s.reasons.filter((r) => r.toward === 'human')
  if (!lean) return human.slice(0, 2).map((r) => el('span', { className: 'why', text: r.text }))
  const lines = ai.slice(0, 2).map((r) => el('span', { className: 'why', text: r.text }))
  if (human[0]) {
    const t = human[0].text
    lines.push(el('span', { className: 'why pull', text: `Pulling the other way: ${t[0].toLowerCase()}${t.slice(1)}` }))
  }
  return lines
}

function renderPassages(segments: Segment[], text: string, engine: Analysis['engine']) {
  const scored = segments.filter((s) => s.probability !== null)
  // With one passage the margin would only repeat the overall score.
  if (scored.length < 2) {
    $('passages').replaceChildren(el('div', { className: 'row' }, el('div', { className: 'text', text: text.trim() })))
    $('passages-note').textContent = "There aren't enough scorable passages to show separate passage scores."
    return
  }
  const where = locate(text, segments)
  const rows = segments.map((s, i) => {
    const next = segments[i + 1]
    // Keep any stray text between or after passages with the passage before it.
    const tail = text.slice(s.end, next ? next.start : text.length)
    const body = el('div', { className: 'text' }, ...marks(text.slice(s.start, s.end), s), tail.trim() ? tail : '')
    const lean = s.probability !== null && s.level !== 'none'
    const margin = el(
      'p',
      { className: lean ? 'margin lean' : 'margin' },
      el('b', { text: s.probability === null ? '–' : String(Math.round(s.probability * 100)) }),
      el('span', { className: 'note', text: note(where[i], s) }),
      ...reasonLines(s, lean),
    )
    return el('div', { className: 'row' }, body, margin)
  })
  const lead = text.slice(0, segments[0]?.start ?? 0)
  if (lead.trim()) rows[0]?.firstElementChild?.prepend(lead)
  $('passages').replaceChildren(...rows)
  $('passages-note').textContent =
    'Deeper highlight means a passage leans harder toward AI. Passage scores are noticeably less reliable than the overall one.' +
    (engine === 'enhanced' ? " The reasons come from the core model's measurements; the enhanced score also uses a neural network." : '')
}

function renderFactors(factors: Factor[]) {
  if (!factors.length) {
    $('factors').replaceChildren(el('li', { className: 'lede', text: 'Not enough text to attribute the score.' }))
    return
  }
  const max = Math.max(...factors.map((f) => Math.abs(f.weight)), 1e-6)
  $('factors').replaceChildren(
    ...factors.map((f) => {
      const text = el('div', {}, el('span', { className: 'f-label', text: f.label }), el('p', { className: 'f-help', text: f.help }))
      if (f.value !== undefined) {
        text.append(el('p', { className: 'f-values', text: `Yours ${f.value}, typical human ${f.typicalHuman}, typical AI ${f.typicalAI}` }))
      }
      const bar = el('span', { className: 'f-bar' })
      bar.style.setProperty('--w', pct((Math.abs(f.weight) / max) * 0.5))
      const scale = el('div', { className: 'f-scale' }, bar, el('span', { className: 'visually-hidden', text: f.toward === 'ai' ? 'Toward AI' : 'Toward human' }))
      return el('li', { className: `factor f-${f.toward}` }, text, scale)
    }),
  )
}

const num = (x: number) => (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(2))

function rangeRow(m: Metric): HTMLElement {
  const lo = Math.min(m.human[0], m.ai[0], m.value)
  const hi = Math.max(m.human[2], m.ai[2], m.value)
  const pad = (hi - lo) * 0.08 || 1
  const pos = (x: number) => (x - lo + pad) / (hi - lo + 2 * pad)
  const band = (className: string, [from, , to]: [number, number, number]) => {
    const b = el('span', { className: `r-band ${className}` })
    b.style.left = pct(pos(from))
    b.style.width = pct(pos(to) - pos(from))
    return b
  }
  const you = el('span', { className: 'r-you' })
  you.style.left = pct(pos(m.value))
  const track = el('div', { className: 'r-track' }, band('r-h', m.human), band('r-a', m.ai), you)
  track.setAttribute('role', 'img')
  track.setAttribute(
    'aria-label',
    `Yours ${num(m.value)}. Typical human ${num(m.human[0])} to ${num(m.human[2])}. Typical AI ${num(m.ai[0])} to ${num(m.ai[2])}.`,
  )
  return el(
    'div',
    { className: 'range' },
    el('span', { className: 'r-label', text: m.label }),
    track,
    el('span', { className: 'r-val', text: num(m.value) }),
    el('p', { className: 'r-help', text: m.help }),
  )
}

function renderMetrics(metrics: Metric[]) {
  const groups = new Map<string, Metric[]>()
  for (const m of metrics) groups.set(m.group, [...(groups.get(m.group) ?? []), m])
  const open = new Set(Array.from(document.querySelectorAll<HTMLDetailsElement>('#metrics details[open]'), (d) => d.dataset.group))
  $('metrics').replaceChildren(
    ...[...groups].map(([group, items], i) => {
      const d = el('details', { className: 'group' }, el('summary', { text: group }), ...items.map(rangeRow))
      d.dataset.group = group
      d.open = open.has(group) || (!open.size && i === 0)
      return d
    }),
  )
}

export function renderReliability(rows: ReportRow[], model: 'core' | 'enhanced') {
  const head = el('tr', {}, ...['Test set', 'AI caught', 'Humans wrongly flagged', 'AUC'].map((h) => el('th', { text: h })))
  const body = rows.map((r) =>
    el(
      'tr',
      {},
      el('td', { text: r.set }, el('small', { text: `${r.nAI.toLocaleString()} AI and ${r.nHuman.toLocaleString()} human documents` })),
      el('td', { text: `${Math.round(r.detected * 100)}%` }),
      el('td', { text: `${(r.falsePositives * 100).toFixed(1)}%` }),
      el('td', { text: r.auc.toFixed(2) }),
    ),
  )
  $('reliability').replaceChildren(
    el('p', {
      className: 'soft',
      text: `Measured on text the ${model} model never saw during training. "AI caught" counts only confident "likely AI" verdicts. AUC: 1.0 is perfect, 0.5 is a coin flip.`,
    }),
    el('div', { className: 'table-scroll' }, el('table', {}, el('thead', {}, head), el('tbody', {}, ...body))),
  )
}
