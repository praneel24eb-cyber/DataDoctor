import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { useJob, useLivePlan, useLlmOutcomes, useLlmUsage, useProviders, useReferencePool, useRoutingScatter, useRoutingSummary, useStartLive } from '../api/hooks'
import { Chart } from '../charts/LazyChart'
import { bucketNoiseOption, routingScatterOption, sankeyOption } from '../charts/options2'
import { Callout, MockLlmBadge } from '../components/Banners'
import { Button } from '../components/Button'
import { LiveJudging, type LiveStatus } from '../components/LiveJudging'
import { Card, SectionTitle } from '../components/Card'
import { ChartCard } from '../components/ChartCard'
import { KpiCard, KpiRow } from '../components/KpiCard'
import { PageHeader } from '../components/PageHeader'
import { QueryBoundary } from '../components/QueryBoundary'
import { ChartSkeleton } from '../components/Skeleton'
import { useDataset } from '../layouts/dataset'
import { BUCKETS, bucketLabel } from '../lib/colors'
import { fmtInt, fmtPct, fmtUsd } from '../lib/format'
import { GLOSSARY } from '../lib/glossary'

const PREBUILT_NOTE =
  'This is a prebuilt demo run with no uploaded file, so it cannot be re-run with a live LLM judge. Upload your own file on Data Intake to try one.'

/** A running (or finished) live judging job: progress, rate, ETA and every answer as it arrives. */
export function LiveJob({ jobId }: { jobId: string }) {
  const [polling, setPolling] = useState(true)
  const job = useJob(jobId, polling)
  const j = job.data
  const running = !j || j.status === 'queued' || j.status === 'running'
  useEffect(() => {
    if (j && !running) setPolling(false)
  }, [j, running])
  return (
    <div className="mt-3 space-y-3" data-testid="live-job" data-status={j?.status ?? 'starting'}>
      <p className="text-[13px]" aria-live="polite">{j ? j.message : 'Starting…'}</p>
      <LiveJudging live={j?.live as LiveStatus | null | undefined} />
      {j?.status === 'failed' ? <Callout tone="error" title="The live run could not finish">{j.error ?? 'Something went wrong.'}</Callout> : null}
      {j?.status === 'complete' ? (
        <Link className="text-blue underline" to={`/d/${encodeURIComponent(j.run_id ?? j.job_id)}/routing`}>
          Open the finished run
        </Link>
      ) : null}
    </div>
  )
}

function LivePanel({ ds, prebuilt }: { ds: string; prebuilt: boolean }) {
  const providers = useProviders()
  const [provider, setProvider] = useState('')
  const [confirm, setConfirm] = useState(false)
  const plan = useLivePlan(ds, prebuilt ? null : provider || null)
  const start = useStartLive(ds)
  const live = providers.data?.items.filter((p) => p.live) ?? []
  return (
    <Card>
      <SectionTitle>Run the LLM judge live (optional)</SectionTitle>
      <p className="mb-3 text-sm text-muted">
        The demo uses an offline placeholder. A live provider receives the text of the routed rows. Groq is free on its free plan but rate-limited (the run waits out per-minute limits and stops cleanly at the daily one; a re-run continues from saved answers). Nothing is sent without your confirmation.
      </p>
      <label className="block text-xs text-muted">
        Provider
        <select
          className="mt-1 block rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink disabled:cursor-not-allowed disabled:bg-subtle disabled:text-muted"
          disabled={prebuilt}
          title={prebuilt ? PREBUILT_NOTE : undefined}
          aria-describedby={prebuilt ? 'live-prebuilt-note' : undefined}
          value={provider}
          onChange={(e) => {
            setProvider(e.target.value)
            setConfirm(false)
          }}
        >
          <option value="">Choose a provider</option>
          {live.map((p) => (
            <option key={p.provider} value={p.provider}>
              {p.provider}
              {p.available ? '' : ' (not set up)'}
            </option>
          ))}
        </select>
      </label>
      {prebuilt ? (
        <p id="live-prebuilt-note" className="mt-3 text-[13px] text-muted" data-testid="live-prebuilt-note">{PREBUILT_NOTE}</p>
      ) : null}
      {provider && !prebuilt ? (
        <div className="mt-3 text-sm" data-testid="live-plan">
          {plan.isPending ? (
            'Planning…'
          ) : plan.isError ? (
            <span className="text-flag-text">{(plan.error as Error).message}</span>
          ) : (
            <>
              <p>{plan.data.message}</p>
              {plan.data.day_warning ? <div className="mt-2"><Callout tone="warn">{plan.data.day_warning}</Callout></div> : null}
              {plan.data.available ? (
                <>
                  <label className="mt-3 flex items-start gap-2">
                    <input type="checkbox" className="mt-1 accent-[#0B2A5B]" checked={confirm} onChange={(e) => setConfirm(e.target.checked)} />
                    <span>
                      I confirm: send the text of up to {fmtInt(plan.data.planned_calls)} rows to {provider} ({fmtInt(plan.data.planned_calls)} live calls).
                    </span>
                  </label>
                  <Button
                    className="mt-3"
                    variant="primary"
                    disabled={!confirm || start.isPending}
                    onClick={() => start.mutate({ provider: provider as 'groq' | 'gemini', confirm_live: true })}
                  >
                    Run live
                  </Button>
                  {start.data ? (
                    <>
                      <p className="mt-2 text-[13px]">
                        Started. Progress is shown here; it is also in{' '}
                        <Link className="text-blue underline" to={`/intake?job=${start.data.job_id}`}>
                          Data Intake
                        </Link>
                        .
                      </p>
                      <LiveJob jobId={start.data.job_id} />
                    </>
                  ) : null}
                  {start.isError ? (
                    <p role="alert" className="mt-2 text-flag-text">
                      {(start.error as Error).message}
                    </p>
                  ) : null}
                </>
              ) : null}
            </>
          )}
        </div>
      ) : null}
    </Card>
  )
}

export default function Routing() {
  const { ds, mode, summary } = useDataset()
  const r = useRoutingSummary(ds)
  const scatter = useRoutingScatter(ds)
  const usage = useLlmUsage(ds)
  const outcomes = useLlmOutcomes(ds)
  const pool = useReferencePool(ds)
  return (
    <>
      <PageHeader
        title="Routing and Triage"
        description="Each scored row is sent to one place: flagged outright, asked of the LLM judge, held for a person, or cleared."
        actions={r.data?.mock_llm ? <MockLlmBadge /> : null}
      />
      <QueryBoundary query={r} skeleton={<ChartSkeleton />}>
        {(s) => (
          <div className="space-y-6">
            <KpiRow>
              <KpiCard
                label="LLM calls used"
                tone="llm"
                value={`${fmtInt(s.llm_calls_used)} of ${fmtInt(s.n_scored)}`}
                note={`${fmtPct(s.llm_share, 1)} of scored rows; sending every row would take ${fmtInt(s.send_all_calls)} calls`}
              />
              <KpiCard label="Budget cap" value={fmtPct(s.budget_cap_fraction, 1)} note="most rows the LLM may judge" info="The LLM judge is limited to this share of scored rows; the router picks the rows where the views disagree most." />
              <KpiCard label="Router mode" value={String(s.router_mode ?? '–').replace(/_/g, ' ')} info={GLOSSARY.router.text} />
              <KpiCard label="Estimated noise rate" estimate value={fmtPct((s.thresholds.eta_hat as number | undefined) ?? null)} info={GLOSSARY.estimated_noise.text} />
            </KpiRow>
            {s.llm_disabled_reason ? (
              <Callout tone="warn" title="LLM judge not used">
                {s.llm_disabled_reason}
              </Callout>
            ) : null}
            <div className="grid gap-6 lg:grid-cols-2">
              <ChartCard
                title="Where the rows went"
                caption="Training rows by route, and what the LLM judge did with the rows it saw."
                table={{ columns: ['From', 'To', 'Rows'], rows: (s.sankey.links as any[]).map((l) => [bucketLabel(l.source), bucketLabel(l.target), l.value]) }}
              >
                <Chart height={300} ariaLabel="Sankey diagram of rows by route" option={sankeyOption(s.sankey.nodes as any, s.sankey.links as any)} />
              </ChartCard>
              <Card>
                <SectionTitle>Router settings</SectionTitle>
                <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm" data-testid="router-config">
                  {(
                    [
                      ['Auto-flag when every view is at or above', s.thresholds.tau_high],
                      ['Auto-clear when every view is at or below', s.thresholds.tau_low],
                      ['LLM candidates need a fused percentile of', s.thresholds.min_u_rrf],
                      ['Views must disagree by at least', s.thresholds.spread_delta],
                      ['Candidates found', s.thresholds.n_candidates],
                      ['Rows routed to the LLM', s.thresholds.n_routed],
                    ] as [string, unknown][]
                  ).map(([k, v]) => (
                    <div key={k} className="contents">
                      <dt className="text-muted">{k}</dt>
                      <dd className="tabular text-right font-medium">{typeof v === 'number' ? (Number.isInteger(v) ? fmtInt(v) : v.toFixed(2)) : '–'}</dd>
                    </div>
                  ))}
                </dl>
                <p className="mt-3 text-xs text-muted">
                  View thresholds are percentiles in [0, 1], set from the estimated noise rate. The router mode and call budget are settings of the audit; changing them needs a re-run.
                </p>
              </Card>
            </div>
            <QueryBoundary query={scatter} skeleton={<ChartSkeleton />}>
              {(sc) => (
                <ChartCard
                  title="V1 against V2"
                  caption={`Each point is a row: percentile in the self-confidence view against the neighbour-disagreement view; colour is the route.${sc.sampled ? ' A sample is shown; every flagged point is included.' : ''}`}
                  table={{ columns: ['Bucket', 'Rows shown'], rows: BUCKETS.map((b) => [bucketLabel(b), sc.points.filter((p) => p.route_bucket === b).length]) }}
                >
                  <Chart height={340} ariaLabel="Scatter of V1 against V2 percentiles by route bucket" option={routingScatterOption(sc.points as any, [...BUCKETS])} />
                </ChartCard>
              )}
            </QueryBoundary>
            {mode === 'benchmark' && s.per_bucket_true_noise_rate ? (
              <ChartCard
                title="True noise rate per bucket (benchmark)"
                caption="Share of rows in each bucket whose given label really is wrong. A good router puts most errors in the flagged buckets and few in the cleared one."
                table={{ columns: ['Bucket', 'Share wrong'], rows: Object.entries(s.per_bucket_true_noise_rate).map(([k, v]) => [bucketLabel(k), fmtPct(v)]) }}
              >
                <Chart height={260} ariaLabel="Bar chart of true noise rate per bucket" option={bucketNoiseOption(s.per_bucket_true_noise_rate)} />
              </ChartCard>
            ) : null}
          </div>
        )}
      </QueryBoundary>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card>
          <SectionTitle>LLM judge</SectionTitle>
          <QueryBoundary query={usage} skeleton={<ChartSkeleton height={120} />}>
            {(u) => (
              <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm" data-testid="llm-usage">
                {[
                  ['Provider', u.mock ? 'Mock LLM (placeholder)' : (u.provider ?? 'none')],
                  ['Model', u.model_id ?? '–'],
                  ['Calls', fmtInt(u.usage.calls as number)],
                  ['Cache hits', fmtInt(u.usage.cache_hits as number)],
                  ['Parse errors', fmtInt(u.parse_errors)],
                  ['Tokens in / out', `${fmtInt(u.usage.input_tokens as number)} / ${fmtInt(u.usage.output_tokens as number)}`],
                  ['Virtual cost', fmtUsd(u.usage.virtual_cost_usd as number)],
                ].map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt className="text-muted">{k}</dt>
                    <dd className="tabular text-right font-medium">{v}</dd>
                  </div>
                ))}
              </dl>
            )}
          </QueryBoundary>
          <QueryBoundary query={outcomes} skeleton={<ChartSkeleton height={60} />}>
            {(o) => (
              <p className="mt-3 text-sm text-muted">
                Of {fmtInt(o.judged)} rows judged: {fmtInt(o.confirmed_given)} kept the given label, {fmtInt(o.suggested_change)} got a different suggestion, {fmtInt(o.no_answer)} had no usable answer.
              </p>
            )}
          </QueryBoundary>
          <QueryBoundary query={pool} skeleton={null}>
            {(p) =>
              p.degraded ? (
                <div className="mt-3">
                  <Callout tone="warn" title="Reference pool degraded">
                    At least one class has no trusted example row, so the judge ran with {p.effective_prompt_mode ?? 'a reduced'} prompt.
                    {p.routed_to_human_queue ? ' Its rows were sent to the human queue instead.' : ''}
                  </Callout>
                </div>
              ) : null
            }
          </QueryBoundary>
        </Card>
        <LivePanel ds={ds} prebuilt={summary.prebuilt} />
      </div>
    </>
  )
}
