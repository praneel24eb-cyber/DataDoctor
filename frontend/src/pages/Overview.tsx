import { Chart } from '../charts/LazyChart'
import { bucketCompositionOption, confusionOption, labelBarOption, scoreHistogramOption, suspectedRateOption } from '../charts/options'
import { useConfusions, useDistributions } from '../api/hooks'
import { Callout, MockLlmBadge } from '../components/Banners'
import { Card, SectionTitle } from '../components/Card'
import { ChartCard } from '../components/ChartCard'
import { FilterBar } from '../components/FilterBar'
import { KpiCard, KpiRow } from '../components/KpiCard'
import { PageHeader } from '../components/PageHeader'
import { QueryBoundary } from '../components/QueryBoundary'
import { ChartSkeleton } from '../components/Skeleton'
import { useDataset } from '../layouts/dataset'
import { GLOSSARY } from '../lib/glossary'
import { bucketLabel } from '../lib/colors'
import { fmtInt, fmtPct, fmtScore } from '../lib/format'
import { useFilters } from '../state/filters'

type BucketRow = { bucket: string; count: number; share: number }

const INPUT_MODE_LABELS = { text: 'Text', tabular: 'Tabular', text_tabular: 'Text + tabular' } as const

export default function Overview() {
  const { ds, summary: s, mode } = useDataset()
  const { filters } = useFilters()
  const dist = useDistributions(ds, filters)
  const conf = useConfusions(ds, filters)
  const flaggedDone = s.review.flagged ? (s.review.flagged_reviewed ?? 0) / s.review.flagged : 0
  // The development-data warning is already shown as the page banner.
  const shownWarnings = s.warnings.filter((w) => !(s.dev_data && w.startsWith('Development data')))
  const bench = mode === 'benchmark' && s.true_noise_rate !== null && s.true_noise_rate !== undefined
  return (
    <>
      <PageHeader title="Overview" description="What the audit found in this dataset, in one page." actions={<>
        <span className="mr-2 rounded-full bg-subtle px-3 py-1 text-xs font-medium text-ink" data-testid="input-mode">Mode: {INPUT_MODE_LABELS[s.input_mode ?? 'text']}</span>
        {s.llm.mock && s.llm.judged ? <MockLlmBadge /> : null}
      </>} />
      <div className="mb-4">
        <FilterBar classNames={s.class_names} />
      </div>
      {shownWarnings.length ? (
        <div className="mb-4 space-y-2">
          {shownWarnings.map((w) => <Callout key={w} tone="warn">{w}</Callout>)}
        </div>
      ) : null}
      <KpiRow>
        <KpiCard label="Samples" value={fmtInt(s.n_rows)} note={`${fmtInt(s.n_train)} train · ${fmtInt(s.n_test)} test`} />
        <KpiCard label="Classes" value={fmtInt(s.n_classes)} note={s.class_names.join(', ')} />
        <KpiCard label="Estimated noise rate" estimate value={fmtPct(s.estimated_noise_rate)} tone="flag" info={GLOSSARY.estimated_noise.text}
          note={s.estimated_errors != null ? `about ${fmtInt(s.estimated_errors)} wrong labels` : undefined} />
        <KpiCard label="Review progress" value={fmtPct(flaggedDone, 0)} note={`${fmtInt(s.review.flagged_reviewed ?? 0)} of ${fmtInt(s.review.flagged ?? 0)} flagged rows`} />
        <KpiCard label={bucketLabel('auto_flag')} tone="flag" value={fmtInt(s.bucket_counts.auto_flag ?? 0)} info={GLOSSARY.auto_flag.text} />
        <KpiCard label={bucketLabel('llm_judge')} tone="llm" value={fmtInt(s.bucket_counts.llm_judge ?? 0)} info={GLOSSARY.llm_judge.text} note={s.llm.mock ? 'mock LLM (placeholder)' : undefined} />
        <KpiCard label={bucketLabel('human_queue')} tone="human" value={fmtInt(s.bucket_counts.human_queue ?? 0)} info={GLOSSARY.human_queue.text} />
        <KpiCard label={bucketLabel('auto_clear')} tone="clear" value={fmtInt(s.bucket_counts.auto_clear ?? 0)} info={GLOSSARY.auto_clear.text} />
      </KpiRow>

      {bench ? (
        <Card className="mt-6">
          <SectionTitle>Benchmark check: estimate against the truth</SectionTitle>
          <dl data-testid="oracle-strip" className="grid grid-cols-2 gap-4 text-sm md:grid-cols-6">
            {[
              ['True noise rate', fmtPct(s.true_noise_rate)],
              ['Estimated noise rate', fmtPct(s.estimated_noise_rate)],
              ['Absolute error', s.estimated_noise_rate != null ? `${((Math.abs(s.estimated_noise_rate - (s.true_noise_rate ?? 0))) * 100).toFixed(1)} pts` : '–'],
              ['AUROC', fmtScore(s.oracle_metrics?.auroc as number | undefined, 3)],
              ['AUPRC', fmtScore(s.oracle_metrics?.auprc as number | undefined, 3)],
              ['Precision at 5%', fmtPct(s.oracle_metrics?.precision_at_5pct as number | undefined, 0)],
            ].map(([k, v]) => (
              <div key={k}>
                <dt className="text-muted">{k}</dt>
                <dd className="tabular text-xl font-semibold text-navy">{v}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-2 text-xs text-muted">Computed from the injected noise. Not available on your own data, where the true labels are unknown.</p>
        </Card>
      ) : null}

      {s.insights.length ? (
        <Card className="mt-6">
          <SectionTitle>Key findings</SectionTitle>
          <ul className="list-disc space-y-1 pl-5 text-sm">{s.insights.map((i) => <li key={i}>{i}</li>)}</ul>
        </Card>
      ) : null}

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <QueryBoundary query={dist} skeleton={<ChartSkeleton />}>
          {(d) => (
            <>
              <ChartCard title="Label distribution" caption={`Rows per given label, with the suspected errors in each. ${d.suspected_definition}`}
                table={{ columns: ['Label', 'Rows', 'Suspected', 'Suspected share'], rows: d.labels.map((l) => [l.label, l.count, l.suspected, fmtPct(l.suspected_rate)]) }}>
                <Chart ariaLabel="Bar chart of rows and suspected errors per label" option={labelBarOption(d.labels)} />
              </ChartCard>
              <ChartCard title="Suspected error rate per class" info={GLOSSARY.suspected.text}
                caption="Share of each class that is suspected to be mislabelled. An estimate from the fused ranking, not a count of verified errors."
                table={{ columns: ['Class', 'Suspected share', 'Suspected', 'Rows'], rows: d.labels.map((l) => [l.label, fmtPct(l.suspected_rate), l.suspected, l.count]) }}>
                <Chart ariaLabel="Horizontal bar chart of suspected error share per class" option={suspectedRateOption(d.labels)} />
              </ChartCard>
              <ChartCard title="Suspicion score distribution" info={GLOSSARY.suspicion.text}
                caption={d.score_histogram.caption}
                table={{ columns: ['From', 'To', 'Rows'], rows: d.score_histogram.counts.map((c, i) => [fmtScore(d.score_histogram.edges[i]), fmtScore(d.score_histogram.edges[i + 1]), c]) }}>
                <Chart ariaLabel="Histogram of suspicion percentiles" option={scoreHistogramOption(d.score_histogram.edges, d.score_histogram.counts, (d.thresholds.min_u_rrf as number | undefined) ?? null)} />
              </ChartCard>
              <ChartCard title="Route bucket composition" caption="Where each scored training row was sent. Counts and shares of training rows."
                table={{ columns: ['Bucket', 'Rows', 'Share'], rows: (d.bucket_composition as BucketRow[]).map((b) => [bucketLabel(b.bucket), b.count, fmtPct(b.share)]) }}>
                <Chart height={200} ariaLabel="Stacked bar of rows per route bucket" option={bucketCompositionOption(d.bucket_composition as BucketRow[])} />
              </ChartCard>
            </>
          )}
        </QueryBoundary>
        <QueryBoundary query={conf} skeleton={<ChartSkeleton />}>
          {(c) => (
            <ChartCard title="Given label to suggested label" className="lg:col-span-2" caption={c.definition}
              table={{ columns: ['Given label', ...c.labels], rows: c.matrix.map((row, i) => [c.labels[i], ...row]) }}>
              <Chart height={300} ariaLabel="Heatmap of given versus suggested labels among suspected rows" option={confusionOption(c.labels, c.matrix)} />
            </ChartCard>
          )}
        </QueryBoundary>
      </div>
    </>
  )
}
