import { ArrowLeft, ArrowRight, SkipForward } from 'lucide-react'
import { useEffect, useMemo } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { useQueue, useQueuePosition, useSample } from '../api/hooks'
import { Chart } from '../charts/LazyChart'
import { Callout, MockLlmBadge } from '../components/Banners'
import { LlmOriginBadge } from '../components/LiveJudging'
import { Button } from '../components/Button'
import { Card, SectionTitle } from '../components/Card'
import { ChartCard } from '../components/ChartCard'
import { DecisionButtons } from '../components/DecisionButtons'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { QueryBoundary } from '../components/QueryBoundary'
import { Skeleton } from '../components/Skeleton'
import { StatusBadge } from '../components/StatusBadge'
import { useDataset } from '../layouts/dataset'
import { classColor } from '../lib/colors'
import { fmtDateTime, fmtInt, fmtScore } from '../lib/format'
import { FILTER_KEYS } from '../state/filters'
import { queueContext } from './ReviewQueue'

function viewOption(views: { title: string; percentile?: number | null }[], fused: number | null | undefined) {
  const rows = [...views.map((v) => ({ name: v.title, value: v.percentile ?? 0 })), { name: 'Fused suspicion', value: fused ?? 0 }]
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: (v: number) => v.toFixed(2) },
    xAxis: { type: 'value', min: 0, max: 1, name: 'Suspicion percentile (1 = most likely wrong)', nameLocation: 'middle', nameGap: 28 },
    yAxis: { type: 'category', data: rows.map((r) => r.name), inverse: true, axisLabel: { width: 190, overflow: 'truncate' } },
    grid: { left: 8, top: 8, bottom: 36, right: 24 },
    series: [{ type: 'bar', data: rows.map((r, i) => ({ value: r.value, itemStyle: { color: i === rows.length - 1 ? '#0B2A5B' : '#6FA3D9' } })), barMaxWidth: 22, itemStyle: { borderRadius: [0, 4, 4, 0] } }],
  }
}

export default function Inspector() {
  const { ds, summary, mode } = useDataset()
  const { sampleId } = useParams()
  const { search } = useLocation()
  const nav = useNavigate()
  const id = sampleId ? Number(sampleId) : null
  const ctx = queueContext(search)
  const base = `/d/${encodeURIComponent(ds)}/inspector`

  const params = useMemo(() => {
    const p = new URLSearchParams(search)
    const out: Record<string, string> = {}
    for (const k of [...FILTER_KEYS, 'sort', 'order']) if (p.get(k)) out[k] = p.get(k)!
    return out
  }, [search])

  // No sample chosen: open the first row of the queue in the current order.
  const first = useQueue(ds, { ...params, page: 1, page_size: 1 })
  useEffect(() => {
    if (id === null && first.data?.items[0]) nav(`${base}/${first.data.items[0].sample_id}${ctx}`, { replace: true })
  }, [id, first.data, nav, base, ctx])

  const q = useSample(ds, id)
  const pos = useQueuePosition(ds, id, params)

  if (id === null) {
    return first.isSuccess && !first.data.items.length ? (
      <EmptyState title="No rows to inspect">No rows match the current filters. Clear them in the Review Queue.</EmptyState>
    ) : <Skeleton className="h-64 w-full" />
  }
  const go = (to: number | null | undefined) => to != null && nav(`${base}/${to}${ctx}`)
  const p = pos.data
  return (
    <>
      <PageHeader
        title={`Sample ${id}`}
        description="The full evidence for one row, and your decision."
        actions={
          <>
            <Button variant="secondary" disabled={!p?.prev_id && p?.prev_id !== 0} onClick={() => go(p?.prev_id)} aria-label="Previous sample in the queue">
              <ArrowLeft size={16} aria-hidden="true" /> Previous
            </Button>
            <span className="tabular text-[13px] text-muted" data-testid="queue-position">
              {p?.index != null ? `${fmtInt(p.index + 1)} of ${fmtInt(p.total)}` : p ? `not in this view (${fmtInt(p.total)} rows)` : ''}
            </span>
            <Button variant="secondary" disabled={p?.next_id == null} onClick={() => go(p?.next_id)} aria-label="Next sample in the queue">
              Next <ArrowRight size={16} aria-hidden="true" />
            </Button>
            <Button variant="primary" disabled={p?.next_unreviewed_id == null} onClick={() => go(p?.next_unreviewed_id)}>
              <SkipForward size={16} aria-hidden="true" /> Next unreviewed
            </Button>
          </>
        }
      />
      <p className="-mt-3 mb-4 text-[13px]"><Link className="text-blue hover:underline" to={`/d/${encodeURIComponent(ds)}/queue${ctx}`}>Back to the Review Queue</Link></p>
      <QueryBoundary query={q} skeleton={<Skeleton className="h-96 w-full" />}>
        {(s) => {
          const shownSuggestion = s.suggested_label_name && s.suggested_label_name !== s.given_label_name
          return (
            <div className="grid gap-6 lg:grid-cols-5">
              <div className="space-y-6 lg:col-span-3">
                <Card>
                  <div className="mb-3 flex flex-wrap items-center gap-2">
                    <StatusBadge kind="bucket" value={s.route_bucket} />
                    <StatusBadge kind="decision" value={s.decision_status} />
                    <span className="text-xs text-muted" data-testid="inspector-ids">{s.split} split · {s.source_id ? `row ${s.source_id} · ` : ''}sample {s.sample_id}{s.source_row != null ? ` · source row ${s.source_row}` : ''}</span>
                    {s.hygiene.map((h, i) => <StatusBadge key={i} kind="hygiene" value={String(h.issue)} />)}
                  </div>
                  <p data-testid="sample-text" className="text-[15px] leading-relaxed whitespace-pre-wrap">{s.text}</p>
                </Card>

                <Card>
                  <SectionTitle>Why was this flagged?</SectionTitle>
                  <ul data-testid="why-flagged" className="list-disc space-y-1.5 pl-5 text-sm">
                    {s.why_flagged.map((w) => <li key={w}>{w}</li>)}
                  </ul>
                </Card>

                <Card>
                  <SectionTitle>Labels</SectionTitle>
                  <dl className="grid grid-cols-2 gap-4 text-sm md:grid-cols-3">
                    <div><dt className="text-muted">Given label</dt><dd className="mt-0.5 flex items-center gap-2 text-lg font-semibold"><span aria-hidden="true" className="inline-block h-3 w-3 rounded-full" style={{ background: classColor(summary.class_names, s.given_label_name) }} />{s.given_label_name}</dd></div>
                    <div>
                      <dt className="text-muted">Suggested label</dt>
                      <dd className="mt-0.5 text-lg font-semibold">{shownSuggestion ? s.suggested_label_name : 'same as given'}</dd>
                      {shownSuggestion ? <dd className="text-xs text-muted">from the {s.suggestion_source === 'llm' ? (s.llm_source === 'mock' ? 'mock LLM' : 'LLM judge') : 'out-of-fold probe'}, confidence {fmtScore(s.suggestion_confidence)}</dd> : null}
                    </div>
                    {s.final_label_name ? <div><dt className="text-muted">Your decision</dt><dd className="mt-0.5 text-lg font-semibold">{s.final_label_name}</dd></div> : null}
                    {mode === 'benchmark' && s.true_label_name ? (
                      <div data-testid="truth-panel"><dt className="text-muted">True label (benchmark)</dt><dd className="mt-0.5 text-lg font-semibold">{s.true_label_name}</dd>
                        <dd className="text-xs text-muted">{s.is_noisy ? 'The given label is wrong.' : 'The given label is correct.'}</dd></div>
                    ) : null}
                  </dl>
                  {s.llm_source !== 'none' ? (
                    <div className="mt-4 rounded-button border border-line bg-subtle p-3 text-sm">
                      <div className="mb-1 flex flex-wrap items-center gap-2">
                        <span className="font-medium">LLM judge</span>
                        {s.llm_source === 'mock' || s.llm_origin === 'mock' ? <MockLlmBadge /> : <LlmOriginBadge origin={s.llm_origin ?? 'live'} model={s.llm_model_id} at={s.llm_answered_at} />}
                        <span className="text-xs text-muted">suggests {s.llm_suggested_label_name ?? 'no label'}{s.llm_confidence != null ? `, confidence ${fmtScore(s.llm_confidence)}` : ''}</span>
                      </div>
                      <p className="text-ink">{s.llm_rationale || 'No rationale was returned.'}</p>
                    </div>
                  ) : null}
                </Card>

                <ChartCard title="Evidence from each view" caption="Percentile of this row in each detection view (higher = more suspicious), and the fused percentile used for ranking."
                  table={{ columns: ['View', 'Percentile', 'Explanation'], rows: [...s.views.map((v) => [v.title, fmtScore(v.percentile), v.explanation]), ['Fused suspicion', fmtScore(s.u_rrf), '']] }}>
                  <Chart height={220} ariaLabel="Bar chart of suspicion percentile per view" option={viewOption(s.views, s.u_rrf)} />
                  <ul className="mt-2 space-y-1 text-[13px] text-muted">
                    {s.views.map((v) => <li key={v.view}><span className="font-medium text-ink">{v.title}:</span> {v.explanation}</li>)}
                  </ul>
                </ChartCard>
              </div>

              <div className="space-y-6 lg:col-span-2">
                <Card>
                  <SectionTitle>Your decision</SectionTitle>
                  <DecisionButtons ds={ds} sample={s} classNames={summary.class_names} onSaved={() => { if (p?.next_unreviewed_id != null && s.decision_status === 'unreviewed') { /* stay: the reviewer moves on explicitly */ } }} />
                </Card>
                <Card>
                  <SectionTitle>Nearest neighbours</SectionTitle>
                  {s.neighbours.length === 0 ? <p className="text-sm text-muted">No neighbour data was saved for this row.</p> : (
                    <>
                      <p className="mb-2 text-[13px] text-muted">
                        {s.neighbours.filter((n) => n.label_name === s.given_label_name).length} of {s.neighbours.length} neighbours share the given label.
                      </p>
                      <ul className="divide-y divide-line" data-testid="neighbours">
                        {s.neighbours.map((n) => (
                          <li key={n.sample_id} className="py-2 text-[13px]">
                            <div className="flex items-center justify-between gap-2">
                              <Link className="font-medium text-blue hover:underline" to={`${base}/${n.sample_id}${ctx}`}>Sample {n.sample_id}</Link>
                              <span className="flex items-center gap-2">
                                <span className={n.label_name === s.given_label_name ? 'text-clear-text' : 'text-flag-text'}>{n.label_name === s.given_label_name ? 'same label' : n.label_name}</span>
                                <span className="tabular text-muted">sim {fmtScore(n.similarity)}</span>
                              </span>
                            </div>
                            <p className="mt-0.5 text-muted">{n.text}</p>
                          </li>
                        ))}
                      </ul>
                    </>
                  )}
                </Card>
                {s.hygiene.length ? (
                  <Card>
                    <SectionTitle>Hygiene relationships</SectionTitle>
                    <ul className="space-y-2 text-[13px]">
                      {s.hygiene.map((h, i) => (
                        <li key={i}>
                          <StatusBadge kind="hygiene" value={String(h.issue)} />{' '}
                          with <Link className="text-blue hover:underline" to={`${base}/${h.other_sample_id}${ctx}`}>sample {String(h.other_sample_id)}</Link>
                          {' '}({String(h.other_split)}{h.other_label_name ? `, labelled ${String(h.other_label_name)}` : ''}), similarity {fmtScore(Number(h.similarity), 3)}
                        </li>
                      ))}
                    </ul>
                  </Card>
                ) : null}
                <Card>
                  <SectionTitle>Decision history</SectionTitle>
                  {s.history.length === 0 ? <p className="text-sm text-muted">No decisions yet for this row.</p> : (
                    <ol className="space-y-2 text-[13px]" data-testid="history">
                      {s.history.map((h) => (
                        <li key={String(h.decision_id)} className="border-l-2 border-line pl-3">
                          <div className="font-medium">{String(h.decision).replace(/_/g, ' ')}{h.final_label_name ? `: ${String(h.final_label_name)}` : ''}</div>
                          <div className="text-muted">{fmtDateTime(String(h.created_at))}{h.reviewer ? ` · ${String(h.reviewer)}` : ''}{h.note ? ` · ${String(h.note)}` : ''}</div>
                        </li>
                      ))}
                    </ol>
                  )}
                </Card>
                {s.llm_source === 'mock' ? <Callout tone="info">The LLM rationale shown here comes from the mock client (a placeholder), not from a real model.</Callout> : null}
              </div>
            </div>
          )
        }}
      </QueryBoundary>
    </>
  )
}
