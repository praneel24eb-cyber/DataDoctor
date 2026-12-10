import { Callout } from '../components/Banners'
import { Card } from '../components/Card'
import { KpiCard, KpiRow } from '../components/KpiCard'
import { PageHeader } from '../components/PageHeader'
import { ChartCard } from '../components/ChartCard'
import { Chart } from '../charts/LazyChart'
import { useBudget } from '../api/hooks'
import { useDataset } from '../layouts/dataset'
import { GLOSSARY } from '../lib/glossary'
import { fmtInt, fmtPct } from '../lib/format'
import { useUrlParam } from '../state/filters'
import { QueryBoundary } from '../components/QueryBoundary'
import { ChartSkeleton } from '../components/Skeleton'
import type { S } from '../api/client'

function curveOption(b: S['Budget']) {
  const pts = b.points
  const pct = (v: number) => `${Math.round(v * 100)}%`
  const series: any[] = [
    {
      name: 'Accept DataDoctor\'s suggestions', type: 'line', data: pts.map((p) => [p.fraction, p.accuracy_accept_suggestions]), itemStyle: { color: '#2F6FB5' }, lineStyle: { color: '#2F6FB5' }, symbolSize: 7,
      markLine: { symbol: 'none', lineStyle: { color: '#D9822B', type: 'dashed' }, label: { formatter: `Selected: ${pct(b.fraction)}`, color: '#9A5414' }, data: [{ xAxis: b.fraction }] },
    },
  ]
  if (pts.some((p) => p.accuracy_oracle_fix != null)) {
    series.push({ name: 'Fix with the true labels (benchmark)', type: 'line', data: pts.map((p) => [p.fraction, p.accuracy_oracle_fix]), itemStyle: { color: '#0B2A5B' }, lineStyle: { color: '#0B2A5B', type: 'dotted' }, symbolSize: 6 })
  }
  const ys = pts.flatMap((p) => [p.accuracy_accept_suggestions, p.accuracy_oracle_fix]).filter((v): v is number => v != null)
  const lo = Math.max(0, Math.floor((Math.min(...ys) - 0.03) * 20) / 20)
  return {
    legend: { data: series.map((s) => s.name) },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => fmtPct(v) },
    xAxis: { type: 'value', min: 0, max: 0.2, name: 'Share of training rows reviewed', nameLocation: 'middle', nameGap: 30, axisLabel: { formatter: pct } },
    yAxis: { type: 'value', min: lo, max: Math.min(1, Math.ceil((Math.max(...ys) + 0.02) * 20) / 20), name: 'Accuracy', axisLabel: { formatter: pct } },
    grid: { bottom: 28 },
    series,
  }
}

export default function Budget() {
  const { ds, mode } = useDataset()
  const [f, setF] = useUrlParam('f', '0.05')
  const fraction = Math.min(0.2, Math.max(0.01, Number(f) || 0.05))
  const q = useBudget(ds, fraction)
  return (
    <>
      <PageHeader title="Budget and Impact" description="If you review only the most suspicious rows, how many errors would you find, and how much would a model trained on the fixed labels improve?" />
      <Card className="mb-6">
        <label className="block text-sm font-medium" htmlFor="budget-slider">Share of training rows to review: <span className="tabular text-navy" data-testid="budget-value">{Math.round(fraction * 100)}%</span></label>
        <input id="budget-slider" type="range" min={1} max={20} step={1} value={Math.round(fraction * 100)} onChange={(e) => setF((Number(e.target.value) / 100).toFixed(2))}
          aria-valuetext={`${Math.round(fraction * 100)} percent`} className="mt-2 w-full accent-[#0B2A5B]" />
        <div className="flex justify-between text-xs text-muted"><span>1%</span><span>20%</span></div>
      </Card>
      <QueryBoundary query={q} skeleton={<ChartSkeleton />}>
        {(b) => (
          <div className="space-y-6" data-testid="budget-body">
            <KpiRow>
              <KpiCard label="Rows to review" value={fmtInt(b.k)} note={`of ${fmtInt(b.n_scored)} scored rows`} />
              {mode === 'benchmark' && b.errors_found != null ? (
                <>
                  <KpiCard label="Errors found" tone="flag" value={fmtInt(b.errors_found)} note="counted against the true labels" />
                  <KpiCard label="Precision" value={fmtPct(b.precision, 0)} note="share of reviewed rows that were wrong" />
                  <KpiCard label="Recall" value={fmtPct(b.recall, 0)} note="share of all wrong labels found" />
                </>
              ) : (
                <KpiCard label="Estimated errors found" estimate tone="flag" value={`about ${fmtInt(Math.round(b.estimated_errors_found))}`} info={b.estimate_note} note="no ground truth: an estimate" />
              )}
            </KpiRow>
            {mode !== 'benchmark' ? <Callout tone="info">{b.estimate_note}</Callout> : null}
            {b.curve_available ? (
              <ChartCard title="Accuracy after fixing the top-ranked labels" info={GLOSSARY.review_budget.text}
                caption={`${b.wording ?? ''}. A linear model is retrained after replacing the labels of the reviewed rows with DataDoctor's suggestion${mode === 'benchmark' ? ' (or the true label)' : ''}.`}
                table={{ columns: ['Reviewed', 'Rows', 'Accuracy (accept suggestions)', ...(b.points.some((p) => p.accuracy_oracle_fix != null) ? ['Accuracy (true labels)'] : [])],
                  rows: b.points.map((p) => [fmtPct(p.fraction, 0), p.k, fmtPct(p.accuracy_accept_suggestions), ...(b.points.some((x) => x.accuracy_oracle_fix != null) ? [fmtPct(p.accuracy_oracle_fix)] : [])]) }}>
                <Chart height={300} ariaLabel="Line chart of model accuracy against review budget" option={curveOption(b)} />
                {b.baseline_accuracy != null && b.accuracy_at_fraction != null ? (
                  <p className="mt-2 text-sm" data-testid="budget-summary">
                    At {Math.round(b.fraction * 100)}%: accuracy {fmtPct(b.accuracy_at_fraction)} compared with {fmtPct(b.baseline_accuracy)} with no review.
                    {b.evaluation === 'holdout_from_your_labels' ? ' This holdout is taken from your own labels, which may contain errors, so treat the change as indicative.' : ''}
                  </p>
                ) : null}
              </ChartCard>
            ) : (
              <Callout tone="info" title="No retrain curve">{b.curve_reason}</Callout>
            )}
          </div>
        )}
      </QueryBoundary>
    </>
  )
}
