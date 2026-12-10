import type { ColumnDef } from '@tanstack/react-table'
import { useMemo } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import type { S } from '../api/client'
import { useAddDecision, useQueue } from '../api/hooks'
import { RowId } from '../components/RowId'
import { MockLlmBadge } from '../components/Banners'
import { Button } from '../components/Button'
import { DataTable } from '../components/DataTable'
import { FilterBar } from '../components/FilterBar'
import { PageHeader } from '../components/PageHeader'
import { ScoreBar } from '../components/ScoreBar'
import { StatusBadge } from '../components/StatusBadge'
import { useDataset } from '../layouts/dataset'
import { BUCKETS, bucketLabel } from '../lib/colors'
import { fmtInt, fmtScore, truncate } from '../lib/format'
import { FILTER_KEYS, useFilters, useUrlParam } from '../state/filters'
import { useUi } from '../state/ui'

const PAGE_SIZE = 50
const SORTABLE = ['fused_score', 'u_rrf', 'suggestion_confidence', 'sample_id', 'given_label_name', 'route_bucket', 'decision_status']

/** The query-string part that follows a user into the inspector, so Previous/Next follow the queue order. */
export function queueContext(search: string): string {
  const p = new URLSearchParams(search)
  const keep = new URLSearchParams()
  for (const k of [...FILTER_KEYS, 'sort', 'order']) {
    const v = p.get(k)
    if (v) keep.set(k, v)
  }
  const s = keep.toString()
  return s ? `?${s}` : ''
}

export default function ReviewQueue() {
  const { ds, summary } = useDataset()
  const { search } = useLocation()
  const nav = useNavigate()
  const { filters, setFilter } = useFilters()
  const [pageStr, setPage] = useUrlParam('page', '1')
  const [sort, setSort] = useUrlParam('sort', '')
  const [order, setOrder] = useUrlParam('order', 'desc')
  const page = Math.max(1, Number(pageStr) || 1)
  const reviewer = useUi((s) => s.reviewer)
  const decide = useAddDecision(ds)
  const q = useQueue(ds, { ...filters, page, page_size: PAGE_SIZE, sort: sort || undefined, order })
  const ctx = queueContext(search)
  const counts = q.data?.bucket_counts ?? {}
  const total = Object.values(counts).reduce((a, b) => a + b, 0)
  const status = q.data?.status_counts ?? {}
  const reviewed = (q.data?.total ?? 0) - (status.unreviewed ?? 0)

  const pendingFor = decide.isPending ? decide.variables?.sample_id : undefined
  const columns = useMemo<ColumnDef<S['QueueItem']>[]>(
    () => [
      { id: 'sample_id', header: 'Id', cell: (c) => <RowId sourceId={c.row.original.source_id} sampleId={c.row.original.sample_id} /> },
      {
        id: 'text', header: 'Text',
        cell: (c) => (
          <Link to={`/d/${encodeURIComponent(ds)}/inspector/${c.row.original.sample_id}${ctx}`} className="line-clamp-2 min-w-[300px] max-w-[520px] py-1 text-ink hover:text-navy hover:underline" onClick={(e) => e.stopPropagation()}>
            {truncate(c.row.original.text, 160)}
          </Link>
        ),
      },
      { id: 'given_label_name', header: 'Given label', cell: (c) => c.row.original.given_label_name },
      {
        id: 'suggested', header: 'Suggested',
        cell: (c) => {
          const i = c.row.original
          if (!i.suggested_label_name || i.suggested_label_name === i.given_label_name) return <span className="text-muted">same</span>
          return (
            <span>
              {i.suggested_label_name}{' '}
              <span className="text-xs text-muted">{i.suggestion_source === 'llm' ? (i.llm_source === 'mock' ? 'mock LLM' : 'LLM') : 'probe'}</span>
            </span>
          )
        },
      },
      { id: 'suggestion_confidence', header: 'Confidence', cell: (c) => <span className="tabular">{fmtScore(c.row.original.suggestion_confidence)}</span> },
      { id: 'u_rrf', header: 'Suspicion', cell: (c) => <ScoreBar value={c.row.original.u_rrf} /> },
      { id: 'route_bucket', header: 'Bucket', cell: (c) => <StatusBadge kind="bucket" value={c.row.original.route_bucket} /> },
      {
        id: 'hygiene', header: 'Hygiene',
        cell: (c) => (
          <span className="flex flex-wrap gap-1">
            {c.row.original.hygiene_issues?.map((h) => <StatusBadge key={h} kind="hygiene" value={h} />)}
          </span>
        ),
      },
      { id: 'decision_status', header: 'Status', cell: (c) => <StatusBadge kind="decision" value={c.row.original.decision_status} /> },
      {
        id: 'actions', header: 'Actions',
        cell: (c) => {
          const i = c.row.original
          const can = !!i.suggested_label_name && i.suggested_label_name !== i.given_label_name
          const act = (decision: S['DecisionIn']['decision']) => (e: React.MouseEvent) => {
            e.stopPropagation()
            if (pendingFor === i.sample_id) return // one click is one decision: ignore a second click while it is saving
            decide.mutate({ sample_id: i.sample_id, decision, reviewer: reviewer || null })
          }
          return (
            <span className="flex gap-1.5">
              <Button size="sm" variant="secondary" aria-label={`Confirm label of sample ${i.sample_id}`} disabled={pendingFor === i.sample_id} onClick={act('confirm_original')}>Confirm</Button>
              <Button size="sm" variant="primary" disabled={!can || pendingFor === i.sample_id} aria-label={`Accept suggestion for sample ${i.sample_id}`} onClick={act('accept_suggestion')}>Accept</Button>
              <Button size="sm" variant="ghost" aria-label={`Skip sample ${i.sample_id}`} disabled={pendingFor === i.sample_id} onClick={act('skip')}>Skip</Button>
            </span>
          )
        },
      },
    ],
    [ds, ctx, decide, reviewer, pendingFor],
  )
  const hasMock = q.data?.items.some((i) => i.llm_source === 'mock')

  async function nextUnreviewed() {
    // Position is relative to the first row of the current view; jump to the first unreviewed row in this order.
    const first = q.data?.items[0]
    if (!first) return
    const params = new URLSearchParams(ctx)
    params.set('decision', 'unreviewed')
    nav(`/d/${encodeURIComponent(ds)}/inspector?${params.toString()}`)
  }

  return (
    <>
      <PageHeader
        title="Review Queue"
        description="Rows ranked by how likely their label is wrong. Confirm, accept the suggestion, or open a row for the full evidence."
        actions={
          <>
            {hasMock ? <MockLlmBadge /> : null}
            <Button variant="primary" onClick={nextUnreviewed} disabled={(status.unreviewed ?? 0) === 0}>Next unreviewed</Button>
          </>
        }
      />
      <div className="mb-4"><FilterBar classNames={summary.class_names} show={['class', 'decision', 'u', 'q']} /></div>
      <div role="tablist" aria-label="Route bucket" className="mb-3 flex flex-wrap gap-1 border-b border-line">
        {[{ key: '', label: 'All', n: total }, ...BUCKETS.map((b) => ({ key: b as string, label: bucketLabel(b), n: counts[b] ?? 0 }))].map((t) => {
          const active = (filters.bucket ?? '') === t.key
          return (
            <button key={t.key || 'all'} role="tab" aria-selected={active} onClick={() => { setFilter('bucket', t.key || null) }}
              className={`-mb-px border-b-2 px-4 py-2 text-sm font-medium ${active ? 'border-navy text-navy' : 'border-transparent text-muted hover:text-ink'}`}>
              {t.label} <span className="tabular ml-1 text-xs text-muted">{fmtInt(t.n)}</span>
            </button>
          )
        })}
      </div>
      <p className="mb-2 text-[13px] text-muted" data-testid="queue-progress">
        {fmtInt(reviewed)} of {fmtInt(q.data?.total ?? 0)} rows in this view have a decision.
      </p>
      <DataTable
        caption="Review queue"
        columns={columns}
        data={q.data?.items ?? []}
        rowId={(r) => String(r.sample_id)}
        total={q.data?.total ?? 0}
        page={page}
        pageSize={PAGE_SIZE}
        onPage={(p) => setPage(String(p))}
        sort={sort || 'fused_score'}
        order={(sort ? order : 'desc') as 'asc' | 'desc'}
        sortable={SORTABLE}
        onSort={(id, o) => { setSort(id); setOrder(o); setPage('1') }}
        loading={q.isPending}
        fetching={q.isFetching}
        onRowClick={(r) => nav(`/d/${encodeURIComponent(ds)}/inspector/${r.sample_id}${ctx}`)}
      />
    </>
  )
}
