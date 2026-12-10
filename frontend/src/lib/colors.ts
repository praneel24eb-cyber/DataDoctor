/**
 * One colour per meaning, everywhere (brief D1/D3, D5): bucket badges, chart series and table chips.
 * Status hues are for state only; categorical series use CHART_PALETTE in fixed order.
 */

export const BUCKETS = ['auto_flag', 'llm_judge', 'human_queue', 'auto_clear'] as const
export type Bucket = (typeof BUCKETS)[number]

export const BUCKET_COLORS: Record<string, string> = {
  auto_flag: '#C0392B',
  llm_judge: '#2F6FB5',
  human_queue: '#D9822B',
  auto_clear: '#2E8B57',
  too_rare_to_score: '#9AA5B1',
  test_split: '#9AA5B1',
}

/** Darker steps of the same hues for text on white/tints (WCAG AA). */
export const BUCKET_TEXT_COLORS: Record<string, string> = {
  auto_flag: '#A93226',
  llm_judge: '#22578F',
  human_queue: '#9A5414',
  auto_clear: '#23704A',
  too_rare_to_score: '#5B6672',
  test_split: '#5B6672',
}

export const BUCKET_LABELS: Record<string, string> = {
  auto_flag: 'Auto-flagged',
  llm_judge: 'LLM judge',
  human_queue: 'Human review',
  auto_clear: 'Auto-cleared',
  too_rare_to_score: 'Too rare to score',
  test_split: 'Test split',
}

export const BUCKET_HELP: Record<string, string> = {
  auto_flag: 'The detection views agree strongly that the label looks wrong.',
  llm_judge: 'The views disagree, so the LLM judge was asked (within the call budget).',
  human_queue: 'Above the review threshold but not clear-cut: waits for a person.',
  auto_clear: 'The views agree the label looks fine.',
  too_rare_to_score: 'Its class has fewer than 2 training rows, so it was not scored.',
  test_split: 'Test rows are not scored; they are kept for evaluation.',
}

export const DECISION_STATUS_COLORS: Record<string, string> = {
  unreviewed: '#9AA5B1',
  confirmed: '#2E8B57',
  changed: '#2F6FB5',
  dismissed: '#9AA5B1',
  skipped: '#9AA5B1',
}

export const DECISION_STATUS_TEXT: Record<string, string> = {
  unreviewed: '#5B6672',
  confirmed: '#23704A',
  changed: '#22578F',
  dismissed: '#5B6672',
  skipped: '#5B6672',
}

export const DECISION_STATUS_LABELS: Record<string, string> = {
  unreviewed: 'Unreviewed',
  confirmed: 'Confirmed',
  changed: 'Label changed',
  dismissed: 'Dismissed',
  skipped: 'Skipped',
}

export const HYGIENE_LABELS: Record<string, string> = {
  exact_dup: 'Exact duplicate',
  near_dup: 'Near duplicate',
  cross_split_leak: 'Train/test leak',
  label_conflict: 'Label conflict',
}

/** Hygiene issue colours: flag-like for leaks and conflicts, neutral steps for duplicates. */
export const HYGIENE_COLORS: Record<string, string> = {
  exact_dup: '#0B2A5B',
  near_dup: '#6FA3D9',
  cross_split_leak: '#C0392B',
  label_conflict: '#D9822B',
}

/** Categorical order (brief D3); never cycled: series beyond the palette fold into "Other". */
export const CHART_PALETTE = ['#0B2A5B', '#2F6FB5', '#6FA3D9', '#2E8B57', '#D9822B', '#C0392B', '#9AA5B1'] as const
export const OTHER_COLOR = '#9AA5B1'
export const MAX_CATEGORIES = 6

/** Stable colour per class name, by its index in the run's class list. Up to 7 classes each get a
 * palette colour; with more, the first 6 keep theirs and the rest share the "Other" grey. */
export function classColor(classNames: readonly string[], name: string): string {
  const i = classNames.indexOf(name)
  if (i < 0) return OTHER_COLOR
  if (classNames.length <= CHART_PALETTE.length) return CHART_PALETTE[i]
  return i < MAX_CATEGORIES ? CHART_PALETTE[i] : OTHER_COLOR
}

export function bucketColor(bucket: string): string {
  return BUCKET_COLORS[bucket] ?? OTHER_COLOR
}

export function bucketLabel(bucket: string): string {
  return BUCKET_LABELS[bucket] ?? bucket.replace(/_/g, ' ')
}
