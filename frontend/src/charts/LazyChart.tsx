import { lazy, Suspense } from 'react'
import { ChartSkeleton } from '../components/Skeleton'
import type { EChartProps } from './EChart'

// ECharts is a separate chunk, loaded only when a page first draws a chart (brief C6).
const EChart = lazy(() => import('./EChart'))

export function Chart(props: EChartProps) {
  return (
    <Suspense fallback={<ChartSkeleton height={props.height ?? 280} />}>
      <EChart {...props} />
    </Suspense>
  )
}
