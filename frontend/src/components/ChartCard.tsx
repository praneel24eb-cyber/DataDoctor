import { Table2, BarChart3 } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { Button } from './Button'
import { InfoTooltip } from './InfoTooltip'

export interface TableAlt {
  columns: string[]
  rows: (string | number | null)[][]
}

/**
 * A white card with a title, an optional info tooltip, a caption saying what the chart shows (brief D5),
 * and a text-table alternative of the same data (brief C8).
 */
export function ChartCard({
  title, info, caption, table, children, actions, className,
}: {
  title: string
  info?: ReactNode
  caption: ReactNode
  table?: TableAlt
  children: ReactNode
  actions?: ReactNode
  className?: string
}) {
  const [asTable, setAsTable] = useState(false)
  const id = useId()
  return (
    <section aria-labelledby={id} className={`rounded-card border border-line bg-card p-5 shadow-card ${className ?? ''}`}>
      <div className="mb-2 flex items-center justify-between gap-2">
        <h2 id={id} className="flex items-center gap-1.5 text-[15px] font-semibold text-ink">
          {title}
          {info ? <InfoTooltip text={info} label={`About ${title}`} /> : null}
        </h2>
        <div className="flex items-center gap-2">
          {actions}
          {table ? (
            <Button size="sm" variant="ghost" aria-pressed={asTable} onClick={() => setAsTable((v) => !v)}>
              {asTable ? <BarChart3 size={14} aria-hidden="true" /> : <Table2 size={14} aria-hidden="true" />}
              {asTable ? 'View as chart' : 'View as table'}
            </Button>
          ) : null}
        </div>
      </div>
      {asTable && table ? (
        <div className="max-h-72 overflow-auto rounded-button border border-line">
          <table className="w-full text-left text-[13px]">
            <caption className="sr-only">{title}</caption>
            <thead className="sticky top-0 bg-subtle">
              <tr>
                {table.columns.map((c) => (
                  <th key={c} scope="col" className="border-b border-line px-3 py-1.5 font-medium text-muted">{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {table.rows.map((r, i) => (
                <tr key={i} className="border-b border-line last:border-b-0">
                  {r.map((v, j) => (
                    <td key={j} className="tabular px-3 py-1.5">{v ?? '–'}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        children
      )}
      <p className="mt-2 text-xs text-muted">{caption}</p>
    </section>
  )
}
