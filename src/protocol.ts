import type { Analysis } from './engine/types.ts'
import type { HumanShare } from './odds.ts'

/** One row of the measured-accuracy table, produced by training/scripts. */
export interface ReportRow {
  set: string
  nHuman: number
  nAI: number
  auc: number
  /** Share of AI documents labelled "likely AI". */
  detected: number
  /** Share of human documents wrongly labelled "likely AI". */
  falsePositives: number
}

export interface Report {
  core: ReportRow[]
  enhanced?: ReportRow[]
}

export type ToWorker =
  | { type: 'analyze'; id: number; text: string; enhanced: boolean }
  | { type: 'load-enhanced' }

export type FromWorker =
  | { type: 'ready'; report: Report; enhancedBytes: number | null }
  | { type: 'result'; id: number; result: Analysis; humanShare: HumanShare | null }
  | { type: 'enhanced-progress'; loaded: number; total: number }
  | { type: 'enhanced-ready' }
  | { type: 'error'; message: string; scope: 'init' | 'enhanced' }
  | { type: 'error'; message: string; scope: 'analyze'; id: number }
