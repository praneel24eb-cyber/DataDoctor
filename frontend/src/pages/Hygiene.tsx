import type { ColumnDef } from '@tanstack/react-table'
import { useMemo } from 'react'
import { Link } from 'react-router-dom'
import type { S } from '../api/client'
import { useHygieneGroup, useHygieneIssues, useHygieneSummary } from '../api/hooks'
import { Chart } from '../charts/LazyChart'
import { hygieneSplitOption } from '../charts/options2'
import { Callout } from '../components/Banners'
import { Card, SectionTitle } from '../components/Card'
import { ChartCard } from '../components/ChartCard'
import { DataTable } from '../components/DataTable'
import { KpiCard, KpiRow } from '../components/KpiCard'
import { RowId } from '../components/RowId'
import { PageHeader } from '../components/PageHeader'
import { QueryBoundary } from '../components/QueryBoundary'
import { ChartSkeleton, KpiRowSkeleton } from '../components/Skeleton'
import { StatusBadge } from '../components/StatusBadge'
import { useDataset } from '../layouts/dataset'
import { HYGIENE_COLORS, HYGIENE_LABELS } from '../lib/colors'
import { fmtInt, fmtPct, fmtScore, truncate } from '../lib/format'
import { useUrlParam } from '../state/filters'

const PAGE_SIZE = 25
const select = 'rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink'

export default function Hygiene() {
  const { ds, summary } = useDataset()
  const [issue, setIssue] = useUrlParam('issue', '')
  const [split, setSplit] = useUrlParam('hsplit', '')
  const [pageStr, setPage] = useUrlParam('page', '1')
  const [sort, setSort] = useUrlParam('sort', '')
  const [order, setOrder] = useUrlParam('order', 'desc')
  const [group, setGroup] = useUrlParam('group', '')
  const page = Math.max(1, Number(pageStr) || 1)
  const sum = useHygieneSummary(ds)
  const issues = useHygieneIssues(ds, { issue: issue || undefined, split: split || undefined, page, page_size: PAGE_SIZE, sort: sort || undefined, order })
  const groupId = group === '' ? null : Number(group)
  const grp = useHygieneGroup(ds, Number.isFinite(groupId as number) ? groupId : null)
  const labelled = sum.data?.labelled ?? true
  const audited = summary.kind === 'audit'

  const columns = useMemo<ColumnDef<S['HygieneIssue']>[]>(() => {
    const sample = (id: number, sourceId?: string | null) =>
      audited ? (
        <Link className="text-blue hover:underline" to={`/d/${encodeURIComponent(ds)}/inspector/${id}`} onClick={(e) => e.stopPropagation()}>
          <RowId sourceId={sourceId} sampleId={id} />
        </Link>
      ) : (
        <RowId sourceId={sourceId} sampleId={id} />
      )
    const cols: ColumnDef<S['HygieneIssue']>[] = [
      { id: 'issue', header: 'Finding', cell: (c) => <StatusBadge kind="hygiene" value={c.row.original.issue} /> },
      {
        id: 'samples',
        header: 'Samples',
        cell: (c) => (
          <span className="tabular">
            {sample(c.row.original.sample_id_i, c.row.original.source_id_i)} / {sample(c.row.original.sample_id_j, c.row.original.source_id_j)}
          </span>
        ),
      },
      { id: 'splits', header: 'Splits', cell: (c) => `${c.row.original.split_i} / ${c.row.original.split_j}` },
    ]
    if (labelled) {
      cols.push({
        id: 'labels',
        header: 'Labels',
        cell: (c) =>
          c.row.original.label_name_i === c.row.original.label_name_j ? (
            c.row.original.label_name_i
          ) : (
            <span className="font-medium text-human-text">
              {c.row.original.label_name_i} vs {c.row.original.label_name_j}
            </span>
          ),
      })
    }
    cols.push(
      { id: 'similarity', header: 'Similarity', cell: (c) => <span className="tabular">{fmtScore(c.row.original.similarity, 3)}</span> },
      { id: 'detection', header: 'Detected by', cell: (c) => c.row.original.detection },
      { id: 'text', header: 'Text', cell: (c) => <span title={c.row.original.text_i}>{truncate(c.row.original.text_i, 70)}</span> },
      {
        id: 'group',
        header: 'Group',
        cell: (c) =>
          c.row.original.group_id >= 0 && c.row.original.issue === 'exact_dup' ? (
            <button className="text-blue hover:underline" onClick={() => setGroup(String(c.row.original.group_id))}>
              #{c.row.original.group_id}
            </button>
          ) : (
            <span className="text-muted">–</span>
          ),
      },
    )
    return cols
  }, [ds, labelled, setGroup, audited])

  return (
    <>
      <PageHeader title="Data Hygiene" description="Duplicates, train/test leaks and conflicting labels. These are recommendations: nothing is changed unless you choose it at export." />
      <QueryBoundary query={sum} skeleton={<KpiRowSkeleton />}>
        {(h) => {
          const issueKeys = Object.keys(h.counts)
          const affectedShare = summary.n_rows ? h.samples_affected / summary.n_rows : 0
          return (
            <div className="space-y-6">
              <KpiRow>
                <KpiCard label="Exact duplicate pairs" value={fmtInt(h.counts.exact_dup ?? 0)} note={`${fmtInt(h.n_exact_groups)} groups`} />
                <KpiCard label="Near-duplicate pairs" value={fmtInt(h.counts.near_dup ?? 0)} />
                <KpiCard label="Train/test leaks" tone="flag" value={fmtInt(h.counts.cross_split_leak ?? 0)} note="a test row also appears in training" />
                {h.labelled ? (
                  <KpiCard label="Label conflicts" tone="human" value={fmtInt(h.counts.label_conflict ?? 0)} note="same text, different labels" />
                ) : (
                  <KpiCard label="Rows affected" value={fmtPct(affectedShare)} note={`${fmtInt(h.samples_affected)} rows`} />
                )}
              </KpiRow>
              <p className="text-[13px] text-muted">
                {fmtInt(h.samples_affected)} rows ({fmtPct(affectedShare)} of the dataset) are involved in at least one finding.
              </p>
              {(h.counts.cross_split_leak ?? 0) > 0 ? (
                <Callout tone="warn" title="Test data also appears in training">
                  Accuracy measured on this test split will look better than it should. Consider removing the test copies when you export.
                </Callout>
              ) : null}
              {(h.counts.label_conflict ?? 0) > 0 ? <Callout tone="info">Review the label conflicts first: the same text carries different labels, so at least one is wrong.</Callout> : null}
              <ChartCard
                title="Findings per split"
                caption="Pairs of rows with each finding, by the split they touch."
                table={{ columns: ['Split', 'Finding', 'Pairs'], rows: h.per_split.map((r) => [String(r.split), HYGIENE_LABELS[String(r.issue)] ?? String(r.issue), Number(r.pairs)]) }}
              >
                <Chart height={240} ariaLabel="Stacked bar chart of hygiene findings per split" option={hygieneSplitOption(h.per_split as any, issueKeys, HYGIENE_LABELS, HYGIENE_COLORS)} />
              </ChartCard>
              <Card>
                <SectionTitle>All findings</SectionTitle>
                <div className="mb-3 flex flex-wrap items-end gap-3" role="search" aria-label="Hygiene filters">
                  <label className="flex flex-col gap-1 text-xs text-muted">
                    Finding
                    <select
                      className={select}
                      value={issue}
                      onChange={(e) => {
                        setIssue(e.target.value)
                        setPage('1')
                      }}
                    >
                      <option value="">All findings</option>
                      {issueKeys.map((k) => (
                        <option key={k} value={k}>
                          {HYGIENE_LABELS[k] ?? k}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="flex flex-col gap-1 text-xs text-muted">
                    Split
                    <select
                      className={select}
                      value={split}
                      onChange={(e) => {
                        setSplit(e.target.value)
                        setPage('1')
                      }}
                    >
                      <option value="">Any split</option>
                      <option value="train">Train</option>
                      <option value="test">Test</option>
                    </select>
                  </label>
                </div>
                <DataTable
                  caption="Hygiene findings"
                  columns={columns}
                  data={issues.data?.items ?? []}
                  rowId={(r) => `${r.issue}-${r.sample_id_i}-${r.sample_id_j}`}
                  total={issues.data?.total ?? 0}
                  page={page}
                  pageSize={PAGE_SIZE}
                  onPage={(p) => setPage(String(p))}
                  sort={sort || 'similarity'}
                  order={(sort ? order : 'desc') as 'asc' | 'desc'}
                  sortable={['similarity', 'issue', 'sample_id_i', 'sample_id_j']}
                  onSort={(id, o) => {
                    setSort(id)
                    setOrder(o)
                    setPage('1')
                  }}
                  loading={issues.isPending}
                  fetching={issues.isFetching}
                />
              </Card>
              {groupId !== null ? (
                <Card>
                  <div className="mb-2 flex items-center justify-between">
                    <SectionTitle>Duplicate group #{groupId}</SectionTitle>
                    <button className="text-[13px] text-blue hover:underline" onClick={() => setGroup('')}>
                      Close
                    </button>
                  </div>
                  <QueryBoundary query={grp} skeleton={<ChartSkeleton height={100} />}>
                    {(g) => {
                      const labels = new Set(g.members.map((m) => String(m.label_name)))
                      return (
                        <div className="grid gap-3 md:grid-cols-2" data-testid="dup-group">
                          {g.members.map((m) => (
                            <div key={String(m.sample_id)} className={`rounded-button border p-3 text-sm ${labels.size > 1 ? 'border-human' : 'border-line'}`}>
                              <div className="mb-1 flex items-center gap-2">
                                <span className="font-medium">{m.source_id ? `Row ${String(m.source_id)} · ` : ''}Sample {String(m.sample_id)}</span>
                                <span className="text-xs text-muted">{String(m.split)}</span>
                                {m.label_name ? <span className={labels.size > 1 ? 'font-medium text-human-text' : 'text-muted'}>{String(m.label_name)}</span> : null}
                              </div>
                              <p>{String(m.text)}</p>
                            </div>
                          ))}
                        </div>
                      )
                    }}
                  </QueryBoundary>
                </Card>
              ) : null}
            </div>
          )
        }}
      </QueryBoundary>
    </>
  )
}
