import { useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { useEmbeddingMap } from '../api/hooks'
import { Chart } from '../charts/LazyChart'
import { embeddingMapOption } from '../charts/options2'
import { Callout } from '../components/Banners'
import { ChartCard } from '../components/ChartCard'
import { FilterBar } from '../components/FilterBar'
import { PageHeader } from '../components/PageHeader'
import { QueryBoundary } from '../components/QueryBoundary'
import { ChartSkeleton } from '../components/Skeleton'
import { useDataset } from '../layouts/dataset'
import { classColor } from '../lib/colors'
import { fmtInt } from '../lib/format'
import { filterQuery, useFilters } from '../state/filters'

export default function EmbeddingMap() {
  const { ds, summary } = useDataset()
  const nav = useNavigate()
  const { filters } = useFilters()
  const q = useEmbeddingMap(ds, filters)
  const names = summary.class_names
  const colorOf = useMemo(() => (c: string) => classColor(names, c), [names])
  const ctx = filterQuery(new URLSearchParams(filters as Record<string, string>))
  const option = useMemo(() => (q.data ? embeddingMapOption(names, q.data.points, colorOf) : null), [q.data, names, colorOf])
  return (
    <>
      <PageHeader
        title="Embedding Map"
        description="Every row placed by meaning: rows with similar text sit close together. Rows outlined in red were flagged. Click one to open it."
      />
      <div className="mb-4">
        <FilterBar classNames={names} show={['class', 'bucket', 'decision', 'u']} />
      </div>
      <QueryBoundary query={q} skeleton={<ChartSkeleton height={560} />}>
        {(m) => (
          <>
            {m.sampled ? (
              <div className="mb-3">
                <Callout tone="info">
                  Showing {fmtInt(m.returned)} of {fmtInt(m.total)} points. Every flagged point is included; the rest is a proportional sample per class.
                </Callout>
              </div>
            ) : null}
            <ChartCard
              title="Map of the dataset"
              info={`Two-dimensional layout (${m.method ?? 'projection'}) of the first embedding model. Distances are only meaningful locally.`}
              caption="Colour = given label. Red outline = flagged by the auto-flag or LLM-judge route; larger outlines mean a higher fused suspicion score. A point whose colour sits inside another class's cluster is a likely mislabel."
              table={{
                columns: ['Sample', 'Given label', 'Bucket', 'Fused score'],
                rows: m.points.filter((p) => p.flagged).slice(0, 200).map((p) => [p.sample_id, p.label_name, p.route_bucket, p.fused_score != null ? p.fused_score.toFixed(3) : null]),
              }}
            >
              {option ? (
                <Chart
                  height={560}
                  ariaLabel="Scatter plot of all rows by embedding position"
                  option={option}
                  onClick={(p) => p?.value?.[2] != null && nav(`/d/${encodeURIComponent(ds)}/inspector/${p.value[2]}${ctx}`)}
                />
              ) : null}
            </ChartCard>
            <p className="mt-2 text-[13px] text-muted">The table view lists the flagged points (up to 200).</p>
          </>
        )}
      </QueryBoundary>
    </>
  )
}
