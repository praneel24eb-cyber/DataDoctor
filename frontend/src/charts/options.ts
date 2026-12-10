import type { EChartsCoreOption } from 'echarts/core'
import { BUCKET_COLORS, bucketLabel } from '../lib/colors'
import { fmtInt, fmtPct } from '../lib/format'

type Opt = EChartsCoreOption

/** Vertical bars for category counts, optionally with a second "suspected" series overlaid. */
export function labelBarOption(labels: { label: string; count: number; suspected: number }[]): Opt {
  return {
    legend: { data: ['Rows', 'Suspected errors (estimate)'] },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    xAxis: { type: 'category', data: labels.map((l) => l.label), name: 'Given label', nameLocation: 'middle', nameGap: 30 },
    yAxis: { type: 'value', name: 'Rows', nameLocation: 'middle', nameGap: 44 },
    grid: { bottom: 28 },
    series: [
      { name: 'Rows', type: 'bar', data: labels.map((l) => l.count), itemStyle: { color: '#0B2A5B' } },
      { name: 'Suspected errors (estimate)', type: 'bar', data: labels.map((l) => l.suspected), itemStyle: { color: '#C0392B' } },
    ],
  }
}

/** Horizontal bars: share of each class that is suspected. */
export function suspectedRateOption(labels: { label: string; suspected_rate: number; suspected: number; count: number }[]): Opt {
  const sorted = [...labels].sort((a, b) => a.suspected_rate - b.suspected_rate)
  return {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (p: any) => {
        const l = sorted[p[0].dataIndex]
        return `${l.label}<br/>${fmtPct(l.suspected_rate)} suspected (${fmtInt(l.suspected)} of ${fmtInt(l.count)})`
      },
    },
    xAxis: { type: 'value', name: 'Share of the class suspected', axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` } },
    yAxis: { type: 'category', data: sorted.map((l) => l.label) },
    grid: { left: 8, top: 12 },
    series: [{ type: 'bar', data: sorted.map((l) => l.suspected_rate), itemStyle: { color: '#C0392B', borderRadius: [0, 4, 4, 0] } }],
  }
}

/** Histogram of fused suspicion percentiles with the LLM-candidate threshold marked. */
export function scoreHistogramOption(edges: number[], counts: number[], minURrf: number | null): Opt {
  const mids = counts.map((_, i) => (edges[i] + edges[i + 1]) / 2)
  return {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (p: any) => `Percentile ${edges[p[0].dataIndex].toFixed(2)} to ${edges[p[0].dataIndex + 1].toFixed(2)}<br/>${fmtInt(p[0].value[1])} rows`,
    },
    xAxis: { type: 'value', min: 0, max: 1, name: 'Suspicion percentile (1 = most likely wrong)', nameLocation: 'middle', nameGap: 30 },
    yAxis: { type: 'value', name: 'Rows', nameLocation: 'middle', nameGap: 44 },
    grid: { bottom: 28 },
    series: [
      {
        type: 'bar',
        barWidth: '92%',
        data: mids.map((m, i) => [m, counts[i]]),
        itemStyle: { color: '#2F6FB5' },
        markLine:
          minURrf === null
            ? undefined
            : {
                symbol: 'none',
                lineStyle: { color: '#D9822B', type: 'dashed', width: 2 },
                label: { formatter: `LLM candidates from ${minURrf.toFixed(2)}`, color: '#9A5414', fontSize: 12 },
                data: [{ xAxis: minURrf }],
              },
      },
    ],
  }
}

/** Route bucket composition as one stacked horizontal bar with direct labels. */
export function bucketCompositionOption(rows: { bucket: string; count: number; share: number }[]): Opt {
  return {
    legend: { data: rows.map((r) => bucketLabel(r.bucket)) },
    tooltip: { trigger: 'item', formatter: (p: any) => `${p.seriesName}: ${fmtInt(p.value)} rows (${fmtPct(rows[p.seriesIndex].share)})` },
    xAxis: { type: 'value', max: rows.reduce((a, r) => a + r.count, 0), name: 'Training rows' },
    yAxis: { type: 'category', data: ['Rows'], show: false },
    grid: { top: 40, bottom: 24 },
    series: rows.map((r) => ({
      name: bucketLabel(r.bucket),
      type: 'bar',
      stack: 'b',
      data: [r.count],
      itemStyle: { color: BUCKET_COLORS[r.bucket] ?? '#9AA5B1', borderColor: '#FFFFFF', borderWidth: 2, borderRadius: 0 },
      barWidth: 44,
      label: { show: r.share > 0.06, formatter: fmtPct(r.share, 0), color: '#FFFFFF', fontWeight: 600 },
    })),
  }
}

const HEAT_RAMP = ['#F1F4F8', '#6FA3D9', '#0B2A5B']
const DARK_INK = '#1F2937'
const lin = (c: number) => (c / 255 <= 0.03928 ? c / 255 / 12.92 : ((c / 255 + 0.055) / 1.055) ** 2.4)
const luminance = (rgb: number[]) => 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
const hex = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16))
const contrast = (a: number, b: number) => (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)

/** Label colour for a heatmap cell at position t (0..1) on the ramp: white on dark cells, dark ink on light ones. */
export function heatLabelColor(t: number): string {
  const x = Math.min(Math.max(t, 0), 1) * (HEAT_RAMP.length - 1)
  const k = Math.min(Math.floor(x), HEAT_RAMP.length - 2)
  const a = hex(HEAT_RAMP[k]), b = hex(HEAT_RAMP[k + 1])
  const cell = luminance(a.map((v, i) => v + (b[i] - v) * (x - k)))
  return contrast(1, cell) >= contrast(luminance(hex(DARK_INK)), cell) ? '#FFFFFF' : DARK_INK
}

/** Given -> suggested heatmap among suspected rows. */
export function confusionOption(labels: string[], matrix: number[][]): Opt {
  const max = Math.max(1, ...matrix.flat())
  const data: { value: [number, number, number]; label: { color: string } }[] = []
  matrix.forEach((row, i) => row.forEach((v, j) => data.push({ value: [j, i, v], label: { color: heatLabelColor(v / max) } })))
  return {
    tooltip: { formatter: (p: any) => `Labelled '${labels[p.value[1]]}', looks like '${labels[p.value[0]]}': ${fmtInt(p.value[2])} rows` },
    xAxis: { type: 'category', data: labels, name: 'Suggested label', nameLocation: 'middle', nameGap: 30, splitArea: { show: false } },
    yAxis: { type: 'category', data: labels, name: 'Given label', nameLocation: 'middle', nameGap: 72, inverse: true },
    visualMap: { min: 0, max, show: false, inRange: { color: HEAT_RAMP } },
    grid: { left: 36, right: 16, top: 12, bottom: 36 },
    series: [{ type: 'heatmap', data, label: { show: true, formatter: (p: any) => (p.value[2] ? fmtInt(p.value[2]) : ''), color: DARK_INK }, itemStyle: { borderColor: '#FFFFFF', borderWidth: 2 } }],
  }
}
