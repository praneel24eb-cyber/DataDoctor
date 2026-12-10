import type { EChartsCoreOption } from 'echarts/core'
import { BUCKET_COLORS, bucketLabel } from '../lib/colors'
import { fmtInt, fmtPct } from '../lib/format'

type Opt = EChartsCoreOption

/** Embedding map: points coloured by given label; flagged points outlined in red and sized by fused score. */
export function embeddingMapOption(
  classNames: string[],
  points: { sample_id: number; x: number; y: number; label_name: string; fused_score?: number | null; flagged: boolean }[],
  colorOf: (name: string) => string,
): Opt {
  const normal = classNames.map((c) => ({
    name: c,
    type: 'scatter',
    large: points.length > 5000,
    symbolSize: 5,
    itemStyle: { color: colorOf(c), opacity: 0.65 },
    data: points.filter((p) => !p.flagged && p.label_name === c).map((p) => [p.x, p.y, p.sample_id, p.fused_score ?? 0, p.label_name]),
  }))
  const flagged = points.filter((p) => p.flagged)
  return {
    legend: { data: [...classNames, 'Flagged (auto-flag or LLM judge)'] },
    tooltip: { formatter: (p: any) => `Sample ${p.value[2]}<br/>Given label: ${p.value[4]}<br/>Click to open it` },
    xAxis: { type: 'value', scale: true, splitLine: { show: false } },
    yAxis: { type: 'value', scale: true },
    grid: { bottom: 28, left: 8 },
    series: [
      ...normal,
      {
        name: 'Flagged (auto-flag or LLM judge)',
        type: 'scatter',
        z: 5,
        symbolSize: (v: number[]) => 9 + 14 * Math.min(1, Math.max(0, v[3])),
        itemStyle: { color: 'rgba(192,57,43,0.10)', borderColor: '#C0392B', borderWidth: 2 },
        data: flagged.map((p) => [p.x, p.y, p.sample_id, p.fused_score ?? 0, p.label_name]),
      },
    ],
  }
}

/** Sankey of rows through the router and the LLM judge. */
export function sankeyOption(nodes: { name: string }[], links: { source: string; target: string; value: number }[]): Opt {
  const color = (n: string) =>
    BUCKET_COLORS[n] ??
    (n === 'LLM suggests change' ? '#C0392B' : n === 'LLM confirms label' ? '#2E8B57' : n === 'LLM gave no answer' ? '#9AA5B1' : '#0B2A5B')
  return {
    tooltip: {
      trigger: 'item',
      formatter: (p: any) =>
        p.dataType === 'edge' ? `${bucketLabel(p.data.source)} to ${bucketLabel(p.data.target)}: ${fmtInt(p.data.value)}` : `${bucketLabel(p.name)}: ${fmtInt(p.value)}`,
    },
    series: [
      {
        type: 'sankey',
        left: 8,
        right: 130,
        top: 12,
        bottom: 12,
        nodeWidth: 16,
        nodeGap: 14,
        emphasis: { focus: 'adjacency' },
        data: nodes.map((n) => ({ name: n.name, itemStyle: { color: color(n.name) } })),
        links: links.map((l) => ({ ...l })),
        lineStyle: { color: 'source', opacity: 0.3, curveness: 0.5 },
        label: { color: '#1F2937', fontSize: 12, formatter: (p: any) => bucketLabel(p.name) },
      },
    ],
  }
}

/** V1 against V2 percentiles coloured by route bucket (the router's decision space). */
export function routingScatterOption(points: { x: number; y: number; sample_id: number; route_bucket: string }[], buckets: string[]): Opt {
  return {
    legend: { data: buckets.map(bucketLabel) },
    tooltip: { formatter: (p: any) => `Sample ${p.value[2]}<br/>V1 ${p.value[0].toFixed(2)}, V2 ${p.value[1].toFixed(2)}` },
    xAxis: { type: 'value', min: 0, max: 1, name: 'V1 self-confidence percentile', nameLocation: 'middle', nameGap: 30, splitLine: { show: false } },
    yAxis: { type: 'value', min: 0, max: 1, name: 'V2 neighbour-disagreement percentile', nameLocation: 'middle', nameGap: 44 },
    grid: { bottom: 28 },
    series: buckets.map((b) => ({
      name: bucketLabel(b),
      type: 'scatter',
      symbolSize: b === 'auto_flag' || b === 'llm_judge' ? 8 : 5,
      large: points.length > 5000,
      itemStyle: { color: BUCKET_COLORS[b], opacity: b === 'auto_clear' ? 0.35 : 0.8 },
      data: points.filter((p) => p.route_bucket === b).map((p) => [p.x, p.y, p.sample_id]),
    })),
  }
}

/** Per-bucket true noise rate (benchmark only). */
export function bucketNoiseOption(rates: Record<string, number | null>): Opt {
  const keys = Object.keys(rates).filter((k) => rates[k] !== null)
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: (v: number) => fmtPct(v) },
    xAxis: { type: 'category', data: keys.map(bucketLabel), name: 'Route bucket', nameLocation: 'middle', nameGap: 30 },
    yAxis: { type: 'value', min: 0, max: 1, name: 'Share with a wrong label', nameLocation: 'middle', nameGap: 46, axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` } },
    grid: { bottom: 28 },
    series: [
      {
        type: 'bar',
        data: keys.map((k) => ({ value: rates[k], itemStyle: { color: BUCKET_COLORS[k] } })),
        label: { show: true, position: 'top', formatter: (p: any) => fmtPct(p.value, 0) },
      },
    ],
  }
}

/** Stacked bars of hygiene findings per split. */
export function hygieneSplitOption(
  rows: { split: string; issue: string; pairs: number }[],
  issues: string[],
  names: Record<string, string>,
  colors: Record<string, string>,
): Opt {
  const splits = [...new Set(rows.map((r) => r.split))]
  return {
    legend: { data: issues.map((i) => names[i] ?? i) },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    xAxis: { type: 'category', data: splits, name: 'Split', nameLocation: 'middle', nameGap: 30 },
    yAxis: { type: 'value', name: 'Pairs', nameLocation: 'middle', nameGap: 44 },
    grid: { bottom: 28 },
    series: issues.map((i) => ({
      name: names[i] ?? i,
      type: 'bar',
      stack: 'h',
      itemStyle: { color: colors[i], borderColor: '#FFFFFF', borderWidth: 1 },
      data: splits.map((s) => rows.find((r) => r.split === s && r.issue === i)?.pairs ?? 0),
    })),
  }
}

/** Line chart of a metric against noise rate (research results). */
export function lineBySeriesOption(
  series: { name: string; points: [number, number][] }[],
  xName: string,
  yName: string,
): Opt {
  return {
    legend: { data: series.map((s) => s.name) },
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => v.toFixed(3) },
    xAxis: { type: 'value', name: xName, nameLocation: 'middle', nameGap: 30, scale: true },
    yAxis: { type: 'value', name: yName, nameLocation: 'middle', nameGap: 46, scale: true },
    grid: { bottom: 28 },
    series: series.map((s) => ({ name: s.name, type: 'line', data: s.points, symbolSize: 6 })),
  }
}

/** Estimated against true noise rate, with the identity line. */
export function noiseEstimationOption(points: { est: number; truth: number; noise_type: string }[]): Opt {
  const types = [...new Set(points.map((p) => p.noise_type))]
  const hi = Math.max(0.05, ...points.flatMap((p) => [p.est, p.truth]))
  return {
    legend: { data: [...types, 'Perfect estimate'] },
    tooltip: { formatter: (p: any) => (p.seriesName === 'Perfect estimate' ? '' : `${p.seriesName}<br/>true ${fmtPct(p.value[0])}, estimated ${fmtPct(p.value[1])}`) },
    xAxis: { type: 'value', min: 0, max: hi, name: 'True noise rate', nameLocation: 'middle', nameGap: 30, axisLabel: { formatter: (v: number) => fmtPct(v, 0) } },
    yAxis: { type: 'value', min: 0, max: hi, name: 'Estimated noise rate', nameLocation: 'middle', nameGap: 46, axisLabel: { formatter: (v: number) => fmtPct(v, 0) } },
    grid: { bottom: 28 },
    series: [
      ...types.map((t) => ({ name: t, type: 'scatter', symbolSize: 9, data: points.filter((p) => p.noise_type === t).map((p) => [p.truth, p.est]) })),
      { name: 'Perfect estimate', type: 'line', data: [[0, 0], [hi, hi]], showSymbol: false, lineStyle: { color: '#9AA5B1', type: 'dashed', width: 1.5 }, silent: true },
    ],
  }
}
