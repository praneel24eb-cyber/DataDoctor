import type { ReactNode } from 'react'
import { InfoTooltip } from './InfoTooltip'
import { cx } from './cx'

export interface KpiCardProps {
  label: string
  value: ReactNode
  note?: ReactNode
  info?: ReactNode
  /** An estimate is marked as such, always (Real-Use rule). */
  estimate?: boolean
  tone?: 'default' | 'flag' | 'human' | 'llm' | 'clear'
}

const TONE: Record<NonNullable<KpiCardProps['tone']>, string> = {
  default: 'bg-line-strong',
  flag: 'bg-flag',
  human: 'bg-human',
  llm: 'bg-llm',
  clear: 'bg-clear',
}

export function KpiCard({ label, value, note, info, estimate, tone = 'default' }: KpiCardProps) {
  return (
    <div className="rounded-card border border-line bg-card p-5 shadow-card" data-testid="kpi-card">
      <div className="flex items-center gap-1.5 text-[13px] text-muted">
        <span aria-hidden="true" className={cx('h-2 w-2 rounded-full', TONE[tone])} />
        <span>{label}</span>
        {estimate ? <span className="rounded bg-subtle px-1.5 text-[11px] font-medium text-muted">estimate</span> : null}
        {info ? <InfoTooltip text={info} label={`About ${label}`} /> : null}
      </div>
      <div className="tabular mt-1 text-[30px] leading-9 font-semibold text-navy">{value}</div>
      {note ? <div className="mt-1 text-xs text-muted">{note}</div> : null}
    </div>
  )
}

export function KpiRow({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-2 gap-4 lg:grid-cols-4 xl:grid-cols-4">{children}</div>
}
