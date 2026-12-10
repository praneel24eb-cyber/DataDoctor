import * as echarts from 'echarts/core'
import { BarChart, HeatmapChart, LineChart, SankeyChart, ScatterChart } from 'echarts/charts'
import {
  DatasetComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { THEME_NAME, echartsTheme } from './theme'

echarts.use([
  BarChart, LineChart, ScatterChart, HeatmapChart, SankeyChart,
  GridComponent, TooltipComponent, LegendComponent, VisualMapComponent, MarkLineComponent, MarkAreaComponent, DatasetComponent,
  CanvasRenderer,
])
echarts.registerTheme(THEME_NAME, echartsTheme)

export { echarts }
