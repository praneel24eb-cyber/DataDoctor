import { X } from 'lucide-react'
import { useState, useEffect } from 'react'
import { BUCKETS, bucketLabel, DECISION_STATUS_LABELS } from '../lib/colors'
import { useFilters } from '../state/filters'
import { Button } from './Button'

const field = 'rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink'

/** Global filters (brief A4): class, split, bucket, suspicion range, decision status, text search. All live in the URL. */
export function FilterBar({ classNames, show = ['class', 'split', 'bucket', 'decision', 'u', 'q'] }: { classNames: string[]; show?: string[] }) {
  const { filters, setFilter, clear, active } = useFilters()
  const [q, setQ] = useState(filters.q ?? '')
  useEffect(() => setQ(filters.q ?? ''), [filters.q])
  // Debounced search (brief C6).
  useEffect(() => {
    if (q === (filters.q ?? '')) return
    const t = setTimeout(() => setFilter('q', q.trim() || null), 300)
    return () => clearTimeout(t)
  }, [q, filters.q, setFilter])
  const has = (k: string) => show.includes(k)
  return (
    <form role="search" aria-label="Filters" onSubmit={(e) => e.preventDefault()} className="flex flex-wrap items-end gap-3 rounded-card border border-line bg-card p-3 shadow-card">
      {has('class') ? (
        <label className="flex flex-col gap-1 text-xs text-muted">
          Class
          <select className={field} value={filters.class ?? ''} onChange={(e) => setFilter('class', e.target.value || null)}>
            <option value="">All classes</option>
            {classNames.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
      ) : null}
      {has('split') ? (
        <label className="flex flex-col gap-1 text-xs text-muted">
          Split
          <select className={field} value={filters.split ?? ''} onChange={(e) => setFilter('split', e.target.value || null)}>
            <option value="">Train and test</option>
            <option value="train">Train</option>
            <option value="test">Test</option>
          </select>
        </label>
      ) : null}
      {has('bucket') ? (
        <label className="flex flex-col gap-1 text-xs text-muted">
          Route bucket
          <select className={field} value={filters.bucket ?? ''} onChange={(e) => setFilter('bucket', e.target.value || null)}>
            <option value="">All buckets</option>
            {BUCKETS.map((b) => <option key={b} value={b}>{bucketLabel(b)}</option>)}
          </select>
        </label>
      ) : null}
      {has('decision') ? (
        <label className="flex flex-col gap-1 text-xs text-muted">
          Decision status
          <select className={field} value={filters.decision ?? ''} onChange={(e) => setFilter('decision', e.target.value || null)}>
            <option value="">Any status</option>
            {Object.entries(DECISION_STATUS_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
      ) : null}
      {has('u') ? (
        <label className="flex flex-col gap-1 text-xs text-muted">
          Minimum suspicion
          <select className={field} value={filters.min_u ?? ''} onChange={(e) => setFilter('min_u', e.target.value || null)}>
            <option value="">Any</option>
            {['0.5', '0.7', '0.8', '0.9', '0.95'].map((v) => <option key={v} value={v}>{v} or higher</option>)}
          </select>
        </label>
      ) : null}
      {has('q') ? (
        <label className="flex min-w-48 flex-1 flex-col gap-1 text-xs text-muted">
          Search text or id
          <input className={field} type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Words in the text, or a sample id" />
        </label>
      ) : null}
      {active ? (
        <Button size="sm" variant="ghost" onClick={clear}>
          <X size={14} aria-hidden="true" /> Clear filters
        </Button>
      ) : null}
    </form>
  )
}
