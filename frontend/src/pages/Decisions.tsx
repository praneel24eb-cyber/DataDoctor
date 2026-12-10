import type { ColumnDef } from '@tanstack/react-table'
import { useMemo } from 'react'
import { Link } from 'react-router-dom'
import type { S } from '../api/client'
import { useDecisions } from '../api/hooks'
import { RowId } from '../components/RowId'
import { Button } from '../components/Button'
import { DataTable } from '../components/DataTable'
import { EmptyState } from '../components/EmptyState'
import { KpiCard, KpiRow } from '../components/KpiCard'
import { PageHeader } from '../components/PageHeader'
import { useDataset } from '../layouts/dataset'
import { fmtDateTime, fmtInt, fmtPct, humanize } from '../lib/format'
import { useUrlParam } from '../state/filters'

const PAGE_SIZE = 50
const KINDS = ['confirm_original', 'accept_suggestion', 'custom_label', 'dismiss', 'skip']

export default function Decisions() {
  const { ds } = useDataset()
  const [pageStr, setPage] = useUrlParam('page', '1')
  const [kind, setKind] = useUrlParam('kind', '')
  const [reviewer, setReviewer] = useUrlParam('reviewer', '')
  const [sid, setSid] = useUrlParam('sample', '')
  const page = Math.max(1, Number(pageStr) || 1)
  const q = useDecisions(ds, { page, page_size: PAGE_SIZE, decision: kind || undefined, reviewer: reviewer || undefined, sample_id: sid || undefined, order: 'desc' })
  const sum = (q.data?.summary ?? {}) as Record<string, any>
  const by = (sum.by_decision ?? {}) as Record<string, number>
  const accepted = Number(sum.accepted_suggestions ?? 0)
  const acceptedLlm = Number(sum.accepted_llm_suggestions ?? 0)

  const columns = useMemo<ColumnDef<S['DecisionRecord']>[]>(
    () => [
      { id: 'decision_id', header: 'Id', cell: (c) => <span className="tabular text-muted">{c.row.original.decision_id}</span> },
      { id: 'sample_id', header: 'Sample', cell: (c) => <Link className="text-blue hover:underline" to={`/d/${encodeURIComponent(ds)}/inspector/${c.row.original.sample_id}`}><RowId sourceId={c.row.original.source_id} sampleId={c.row.original.sample_id} /></Link> },
      { id: 'decision', header: 'Decision', cell: (c) => humanize(c.row.original.decision) },
      { id: 'original', header: 'Original label', cell: (c) => c.row.original.original_label_name ?? c.row.original.original_label },
      { id: 'final', header: 'Final label', cell: (c) => c.row.original.final_label_name ?? <span className="text-muted">unchanged</span> },
      { id: 'source', header: 'Suggestion source', cell: (c) => c.row.original.suggestion_source ?? '–' },
      { id: 'reviewer', header: 'Reviewer', cell: (c) => c.row.original.reviewer ?? '–' },
      { id: 'note', header: 'Note', cell: (c) => c.row.original.note ?? '' },
      { id: 'created_at', header: 'Time', cell: (c) => <span className="tabular">{fmtDateTime(c.row.original.created_at)}</span> },
      {
        id: 'redecide', header: '',
        cell: (c) => (
          <Link to={`/d/${encodeURIComponent(ds)}/inspector/${c.row.original.sample_id}`} aria-label={`Re-decide sample ${c.row.original.sample_id}`}>
            <Button size="sm" variant="ghost">Re-decide</Button>
          </Link>
        ),
      },
    ],
    [ds],
  )

  return (
    <>
      <PageHeader title="Decisions and History" description="Every decision made on this audit, newest first. The log is append-only: re-deciding adds a new entry and keeps the old one." />
      <KpiRow>
        <KpiCard label="Total decisions" value={fmtInt(sum.total ?? 0)} note={`${fmtInt(sum.samples_decided ?? 0)} rows decided`} />
        <KpiCard label="Labels changed" tone="llm" value={fmtInt(sum.labels_changed ?? 0)} />
        <KpiCard label="Confirmed" tone="clear" value={fmtInt(by.confirm_original ?? 0)} />
        <KpiCard label="Dismissed / skipped" value={`${fmtInt(by.dismiss ?? 0)} / ${fmtInt(by.skip ?? 0)}`} note={accepted ? `${fmtPct(accepted ? acceptedLlm / accepted : 0, 0)} of accepted suggestions came from the LLM` : undefined} />
      </KpiRow>
      <div className="mt-6 mb-3 flex flex-wrap items-end gap-3 rounded-card border border-line bg-card p-3 shadow-card" role="search" aria-label="Decision filters">
        <label className="flex flex-col gap-1 text-xs text-muted">Decision
          <select className="rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink" value={kind} onChange={(e) => { setKind(e.target.value); setPage('1') }}>
            <option value="">Any decision</option>
            {KINDS.map((k) => <option key={k} value={k}>{humanize(k)}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-muted">Reviewer
          <select className="rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink" value={reviewer} onChange={(e) => { setReviewer(e.target.value); setPage('1') }}>
            <option value="">Anyone</option>
            {((sum.reviewers as string[] | undefined) ?? []).map((r) => <option key={r} value={r}>{r}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-muted">Sample id
          <input className="w-28 rounded-button border border-line-strong px-2.5 py-1.5 text-[13px] text-ink" inputMode="numeric" value={sid} onChange={(e) => { setSid(e.target.value.replace(/\D/g, '')); setPage('1') }} />
        </label>
      </div>
      <DataTable
        caption="Decision log"
        columns={columns}
        data={q.data?.items ?? []}
        rowId={(r) => String(r.decision_id)}
        total={q.data?.total ?? 0}
        page={page}
        pageSize={PAGE_SIZE}
        onPage={(p) => setPage(String(p))}
        loading={q.isPending}
        fetching={q.isFetching}
        empty={<EmptyState title="No decisions yet" action={<Link to={`/d/${encodeURIComponent(ds)}/queue`}><Button variant="primary">Open the Review Queue</Button></Link>}>Decisions you make in the Review Queue or the Sample Inspector appear here.</EmptyState>}
      />
    </>
  )
}
