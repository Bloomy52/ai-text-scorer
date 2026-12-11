export type Verdict = 'likely-ai' | 'likely-human' | 'inconclusive'

export interface Factor {
  /** Feature id, or 'ngram' for the wording and character pattern score. */
  id: string
  label: string
  help: string
  /** Which way this signal pushed the score. */
  toward: 'ai' | 'human'
  /** Change in log-odds attributable to the signal (positive = AI). */
  weight: number
  /** Formatted observed value and typical values, when meaningful. */
  value?: string
  typicalHuman?: string
  typicalAI?: string
}

export interface Metric {
  id: string
  label: string
  help: string
  group: string
  value: number
  /** 10th, 50th and 90th percentiles in the training data. */
  human: [number, number, number]
  ai: [number, number, number]
}

export interface Segment {
  /** Offsets into the submitted text. */
  start: number
  end: number
  /** Calibrated probability for this passage, or null if too short to score. */
  probability: number | null
  level: 'strong' | 'weak' | 'none'
  /** Plain-language reasons for the passage score, strongest first. They describe the core model. */
  reasons: Reason[]
}

export interface Reason {
  text: string
  toward: 'ai' | 'human'
}

export interface Thresholds {
  human: number
  ai: number
}

export interface Analysis {
  words: number
  verdict: Verdict
  /** Calibrated probability that the text is AI-generated (balanced prior). */
  probability: number
  /**
   * Verdict boundaries for a text of this length: below `human` is "likely
   * human", at or above `ai` is "likely AI", in between is inconclusive.
   */
  thresholds: Thresholds
  /** Reasons the result is weaker than usual. */
  caveats: string[]
  /** Which engine produced the score. */
  engine: 'core' | 'enhanced'
  factors: Factor[]
  metrics: Metric[]
  segments: Segment[]
  elapsedMs: number
}
