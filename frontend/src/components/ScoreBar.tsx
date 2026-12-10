import { fmtScore } from '../lib/format'

/** In-cell progress bar for a percentile in [0, 1] (brief D1). The number is always printed beside it. */
export function ScoreBar({ value, color = '#2F6FB5' }: { value: number | null | undefined; color?: string }) {
  if (value === null || value === undefined) return <span className="text-muted">–</span>
  return (
    <span className="flex items-center gap-2" title={`Suspicion percentile ${fmtScore(value)}`}>
      <span aria-hidden="true" className="h-1.5 w-16 overflow-hidden rounded-full bg-subtle">
        <span className="block h-full rounded-full" style={{ width: `${Math.round(value * 100)}%`, background: color }} />
      </span>
      <span className="tabular w-9 text-right">{fmtScore(value)}</span>
    </span>
  )
}
