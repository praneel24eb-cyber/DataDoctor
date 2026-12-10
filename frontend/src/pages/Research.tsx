import { FlaskConical } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useBenchmarkManifests, useBenchmarkOverview, useBenchmarkTable } from '../api/hooks'
import { Chart } from '../charts/LazyChart'
import { lineBySeriesOption, noiseEstimationOption } from '../charts/options2'
import { Callout } from '../components/Banners'
import { Card, SectionTitle } from '../components/Card'
import { ChartCard } from '../components/ChartCard'
import { EmptyState } from '../components/EmptyState'
import { PageHeader } from '../components/PageHeader'
import { Skeleton } from '../components/Skeleton'
import { fmtInt } from '../lib/format'
import { useUi } from '../state/ui'

type Row = Record<string, any>
const select = 'rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink'
const METRICS = ['auroc', 'auprc', 'precision_at_5pct', 'recall_at_5pct', 'f1_at_estimated_noise_rate']
const METRIC_LABELS: Record<string, string> = {
  auroc: 'AUROC',
  auprc: 'AUPRC',
  precision_at_5pct: 'Precision at 5%',
  recall_at_5pct: 'Recall at 5%',
  f1_at_estimated_noise_rate: 'F1 at the estimated noise rate',
}
const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const f3 = (v: unknown) => (num(v) === null ? '–' : (v as number).toFixed(3))

function Unavailable({ reason }: { reason?: string | null }) {
  return (
    <EmptyState icon={<FlaskConical size={28} />} title="Results not available yet">
      {reason ?? 'The benchmark output for this section has not been produced yet.'}
    </EmptyState>
  )
}

function uniq(rows: Row[], key: string): string[] {
  return [...new Set(rows.map((r) => String(r[key])))].filter((v) => v !== 'undefined')
}

function MainResults({ rows }: { rows: Row[] }) {
  const [metric, setMetric] = useState('auroc')
  const [dataset, setDataset] = useState('')
  const datasets = uniq(rows, 'dataset')
  const ds = dataset || datasets[0]
  const sub = rows.filter((r) => r.metric === metric && r.dataset === ds)
  const conds = [...new Set(sub.map((r) => `${r.noise_type} ${r.noise_rate}`))]
  const methods = uniq(sub, 'method')
  const cell = (m: string, c: string) => sub.find((r) => r.method === m && `${r.noise_type} ${r.noise_rate}` === c)
  const best = (c: string) => Math.max(...methods.map((m) => num(cell(m, c)?.mean) ?? -Infinity))
  return (
    <Card>
      <SectionTitle>Main results</SectionTitle>
      <div className="mb-3 flex flex-wrap gap-3">
        <label className="flex flex-col gap-1 text-xs text-muted">Metric
          <select className={select} value={metric} onChange={(e) => setMetric(e.target.value)}>
            {METRICS.map((m) => <option key={m} value={m}>{METRIC_LABELS[m] ?? m}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-muted">Dataset
          <select className={select} value={ds} onChange={(e) => setDataset(e.target.value)}>
            {datasets.map((d) => <option key={d} value={d}>{d}</option>)}
          </select>
        </label>
      </div>
      {sub.length === 0 ? <p className="text-sm text-muted">No rows for this metric.</p> : (
        <div className="overflow-auto rounded-button border border-line">
          <table className="w-full text-left text-[13px]" data-testid="main-results">
            <caption className="sr-only">Mean {METRIC_LABELS[metric] ?? metric} by method and noise condition, with 95% interval</caption>
            <thead className="bg-subtle"><tr><th scope="col" className="px-3 py-2 font-medium text-muted">Method</th>{conds.map((c) => <th key={c} scope="col" className="px-3 py-2 font-medium whitespace-nowrap text-muted">{c}</th>)}</tr></thead>
            <tbody>
              {methods.map((m) => (
                <tr key={m} className="border-t border-line">
                  <th scope="row" className="px-3 py-1.5 font-medium">{m}</th>
                  {conds.map((c) => {
                    const r = cell(m, c)
                    const isBest = r && num(r.mean) === best(c)
                    return (
                      <td key={c} className={`tabular px-3 py-1.5 ${isBest ? 'bg-[#EAF0F8] font-semibold text-navy' : ''}`}>
                        {f3(r?.mean)} <span className="text-xs font-normal text-muted">[{f3(r?.ci_low)}, {f3(r?.ci_high)}]</span>
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="mt-2 text-xs text-muted">Mean over seeds with a 95% interval in brackets. The best value in each column is highlighted. With few seeds the intervals are wide.</p>
    </Card>
  )
}

function DetectionByNoise({ rows }: { rows: Row[] }) {
  const [metric, setMetric] = useState('auroc')
  const [noiseType, setNoiseType] = useState('')
  const sub0 = rows.filter((r) => r.metric === metric)
  const types = uniq(sub0, 'noise_type')
  const nt = noiseType || types[0]
  const sub = sub0.filter((r) => r.noise_type === nt)
  const methods = uniq(sub, 'method')
  const series = methods.map((m) => ({ name: m, points: sub.filter((r) => r.method === m && num(r.mean) !== null).sort((a, b) => a.noise_rate - b.noise_rate).map((r) => [r.noise_rate, r.mean] as [number, number]) }))
  return (
    <ChartCard title="Detection quality against noise rate" caption="Mean over seeds, one line per method, for one noise type."
      table={{ columns: ['Method', 'Noise rate', METRIC_LABELS[metric] ?? metric], rows: series.flatMap((s) => s.points.map((p) => [s.name, p[0], p[1].toFixed(3)])) }}
      actions={
        <>
          <select aria-label="Metric" className={select} value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map((m) => <option key={m} value={m}>{METRIC_LABELS[m] ?? m}</option>)}</select>
          <select aria-label="Noise type" className={select} value={nt} onChange={(e) => setNoiseType(e.target.value)}>{types.map((t) => <option key={t} value={t}>{t}</option>)}</select>
        </>
      }>
      {series.length ? <Chart height={320} ariaLabel="Line chart of detection quality against noise rate" option={lineBySeriesOption(series, 'Noise rate', METRIC_LABELS[metric] ?? metric)} /> : <p className="text-sm text-muted">No rows.</p>}
    </ChartCard>
  )
}

function FusionAblation({ rows }: { rows: Row[] }) {
  const sub = rows.filter((r) => r.metric === 'auroc' && /^(v\d|rrf)/.test(String(r.method)))
  const methods = uniq(sub, 'method')
  const mean = (m: string) => {
    const v = sub.filter((r) => r.method === m).map((r) => num(r.mean)).filter((x): x is number => x !== null)
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null
  }
  const data = methods.map((m) => ({ m, v: mean(m) })).filter((d) => d.v !== null) as { m: string; v: number }[]
  if (!data.length) return <Unavailable reason="No single-view or fused methods were found in these results." />
  return (
    <ChartCard title="Fusion ablation" caption="AUROC averaged over all noise conditions: single views against the fused scores."
      table={{ columns: ['Method', 'Mean AUROC'], rows: data.map((d) => [d.m, d.v.toFixed(3)]) }}>
      <Chart height={280} ariaLabel="Bar chart of mean AUROC per method"
        option={{ tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } }, xAxis: { type: 'category', data: data.map((d) => d.m), name: 'Method', nameLocation: 'middle', nameGap: 34, axisLabel: { rotate: 20 } }, yAxis: { type: 'value', name: 'AUROC', min: 0.5, max: 1 }, grid: { bottom: 46 }, series: [{ type: 'bar', data: data.map((d) => d.v), itemStyle: { color: '#2F6FB5' } }] }} />
    </ChartCard>
  )
}

function Significance({ rows }: { rows: Row[] }) {
  if (!rows.length) return <Unavailable reason="The paired tests were not produced for these results." />
  const cols = ['dataset', 'metric', 'method', 'mean_difference', 'ci_low', 'ci_high', 'wins', 'losses', 'p_holm']
  return (
    <Card>
      <SectionTitle>Significance against each baseline</SectionTitle>
      <div className="max-h-96 overflow-auto rounded-button border border-line">
        <table className="w-full text-left text-[13px]" data-testid="significance">
          <caption className="sr-only">Paired comparisons of DataDoctor against each baseline</caption>
          <thead className="sticky top-0 bg-subtle"><tr>{cols.map((c) => <th key={c} scope="col" className="px-3 py-2 font-medium whitespace-nowrap text-muted">{c.replace(/_/g, ' ')}</th>)}</tr></thead>
          <tbody>{rows.map((r, i) => <tr key={i} className="border-t border-line">{cols.map((c) => <td key={c} className="tabular px-3 py-1.5">{typeof r[c] === 'number' && !Number.isInteger(r[c]) ? r[c].toFixed(3) : String(r[c] ?? '–')}</td>)}</tr>)}</tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-muted">Mean difference is DataDoctor minus the baseline, paired by seed within each condition; wins and losses count seeds. The adjusted p-value (Holm) corrects for many comparisons. With only a few seeds, small p-values are not reachable, so read the direction and the interval, not just the p-value. The result describes these datasets and noise types, not data in general.</p>
    </Card>
  )
}

export default function Research() {
  const preferred = useUi((s) => s.preferredMode)
  const overview = useBenchmarkOverview()
  const summary = useBenchmarkTable('summary')
  const sig = useBenchmarkTable('significance')
  const est = useBenchmarkTable('noise-estimation')
  const manifests = useBenchmarkManifests()
  const [showManifest, setShowManifest] = useState(false)
  const sumRows = useMemo(() => (summary.data?.items ?? []) as Row[], [summary.data])
  const real = useMemo(() => sumRows.filter((r) => r.benchmark_kind && r.benchmark_kind !== 'synthetic'), [sumRows])

  if (preferred === 'real-use') {
    return (
      <>
        <PageHeader title="Research Results" />
        <Callout tone="info">Research results use ground-truth labels, so they are shown in Benchmark view only. Switch the view on a Benchmark dataset to see them.</Callout>
      </>
    )
  }
  return (
    <>
      <PageHeader title="Research Results" description="The benchmark experiments behind DataDoctor: how well each method finds wrong labels when the truth is known." />
      {overview.isPending ? <Skeleton className="h-40 w-full" /> : !overview.data?.available ? (
        <Unavailable reason={overview.data?.reason} />
      ) : (
        <div className="space-y-6">
          <Card>
            <SectionTitle>Experiment overview</SectionTitle>
            <dl className="grid grid-cols-2 gap-4 text-sm md:grid-cols-5" data-testid="bench-overview">
              {[['Datasets', overview.data.datasets.join(', ')], ['Noise types', overview.data.noise_types.join(', ')], ['Noise rates', overview.data.noise_rates.map((r) => `${Math.round(r * 100)}%`).join(', ')], ['Seeds', overview.data.seeds.join(', ')], ['Experiment cells', fmtInt(overview.data.n_cells)]].map(([k, v]) => (
                <div key={k}><dt className="text-muted">{k}</dt><dd className="font-medium">{v || '–'}</dd></div>
              ))}
            </dl>
            <button className="mt-3 text-[13px] text-blue hover:underline" onClick={() => setShowManifest((s) => !s)} aria-expanded={showManifest}>{showManifest ? 'Hide' : 'Show'} the run manifest</button>
            {showManifest ? <pre className="mt-2 max-h-72 overflow-auto rounded-button bg-subtle p-3 text-xs">{JSON.stringify(manifests.data?.grid ?? manifests.data ?? {}, null, 2)}</pre> : null}
          </Card>
          {summary.data?.available ? (
            <>
              <MainResults rows={sumRows} />
              <DetectionByNoise rows={sumRows} />
              <FusionAblation rows={sumRows} />
            </>
          ) : <Unavailable reason={summary.data?.reason} />}
          <Card>
            <SectionTitle>Real-noise results</SectionTitle>
            {real.length ? <p className="text-sm">{real.length} rows of real-noise results were found; see the main results table.</p> : <p className="text-sm text-muted">Results not available yet: no real-noise runs (for example CIFAR-10N) were found in this output.</p>}
          </Card>
          {est.data?.available && est.data.items.length ? (
            <ChartCard title="Noise-rate estimation quality" caption="Estimated against true noise rate for each experiment cell. Points on the dashed line are perfect estimates."
              table={{ columns: ['Noise type', 'True', 'Estimated'], rows: (est.data.items as Row[]).map((r) => [r.noise_type, r.eta_true, num(r.eta_hat)?.toFixed(3) ?? null]) }}>
              <Chart height={300} ariaLabel="Scatter of estimated against true noise rate" option={noiseEstimationOption((est.data.items as Row[]).filter((r) => num(r.eta_hat) !== null && num(r.eta_true) !== null).map((r) => ({ est: r.eta_hat, truth: r.eta_true, noise_type: String(r.noise_type) })))} />
            </ChartCard>
          ) : <Unavailable reason={est.data?.reason} />}
          <Significance rows={(sig.data?.items ?? []) as Row[]} />
        </div>
      )}
    </>
  )
}
