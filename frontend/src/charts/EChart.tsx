import { useEffect, useRef } from 'react'
import type { EChartsCoreOption, ECharts } from 'echarts/core'
import { THEME_NAME } from './theme'
import { echarts } from './echartsCore'

export interface EChartProps {
  option: EChartsCoreOption
  height?: number
  /** Accessible name; the "view as table" toggle on ChartCard is the text alternative. */
  ariaLabel: string
  onClick?: (params: any) => void
}

/** A thin wrapper around one ECharts instance: resizes with its box, disposes on unmount. */
export default function EChart({ option, height = 280, ariaLabel, onClick }: EChartProps) {
  const ref = useRef<HTMLDivElement>(null)
  const chart = useRef<ECharts | null>(null)
  const click = useRef(onClick)
  click.current = onClick

  useEffect(() => {
    if (!ref.current) return
    const instance = echarts.init(ref.current, THEME_NAME, { renderer: 'canvas' })
    chart.current = instance
    ;(ref.current as any).__echarts = instance // lets the end-to-end tests find a point's pixel position
    instance.on('click', (p) => click.current?.(p))
    const ro = new ResizeObserver(() => instance.resize())
    ro.observe(ref.current)
    return () => {
      ro.disconnect()
      instance.dispose()
      chart.current = null
    }
  }, [])

  useEffect(() => {
    chart.current?.setOption({ animation: false, ...option }, { notMerge: true })
  }, [option])

  return <div ref={ref} role="img" aria-label={ariaLabel} style={{ height, width: '100%' }} />
}
