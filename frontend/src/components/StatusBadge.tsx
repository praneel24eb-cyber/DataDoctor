import {
  BUCKET_COLORS,
  BUCKET_TEXT_COLORS,
  DECISION_STATUS_COLORS,
  DECISION_STATUS_LABELS,
  DECISION_STATUS_TEXT,
  HYGIENE_LABELS,
  bucketLabel,
} from '../lib/colors'

export type BadgeKind = 'bucket' | 'decision' | 'hygiene' | 'neutral'

/** A pill chip. The colour always repeats a text label, so meaning is never carried by colour alone. */
export function StatusBadge({ kind, value, label }: { kind: BadgeKind; value: string; label?: string }) {
  let text = label
  let dot = '#9AA5B1'
  let ink = '#5B6672'
  if (kind === 'bucket') {
    text ??= bucketLabel(value)
    dot = BUCKET_COLORS[value] ?? dot
    ink = BUCKET_TEXT_COLORS[value] ?? ink
  } else if (kind === 'decision') {
    text ??= DECISION_STATUS_LABELS[value] ?? value
    dot = DECISION_STATUS_COLORS[value] ?? dot
    ink = DECISION_STATUS_TEXT[value] ?? ink
  } else if (kind === 'hygiene') {
    text ??= HYGIENE_LABELS[value] ?? value.replace(/_/g, ' ')
    dot = value === 'cross_split_leak' ? '#C0392B' : value === 'label_conflict' ? '#D9822B' : '#2F6FB5'
    ink = value === 'cross_split_leak' ? '#A93226' : value === 'label_conflict' ? '#9A5414' : '#22578F'
  } else {
    text ??= value
  }
  return (
    <span
      data-testid="status-badge"
      data-kind={kind}
      data-value={value}
      className="inline-flex items-center gap-1.5 rounded-full border border-line bg-white px-2.5 py-0.5 text-xs font-medium whitespace-nowrap"
      style={{ color: ink }}
    >
      <span aria-hidden="true" className="h-2 w-2 rounded-full" style={{ background: dot }} />
      {text}
    </span>
  )
}
