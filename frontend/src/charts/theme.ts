import { CHART_PALETTE } from '../lib/colors'

/** The one ECharts theme for every chart (brief D1): white, light horizontal grid only, grey 12 px labels. */
export const THEME_NAME = 'datadoctor'

const axisCommon = {
  axisLine: { show: true, lineStyle: { color: '#CBD3DE' } },
  axisTick: { show: false },
  axisLabel: { color: '#5F6773', fontSize: 12 },
  nameTextStyle: { color: '#5F6773', fontSize: 12 },
  splitLine: { show: false },
}

export const echartsTheme = {
  color: [...CHART_PALETTE],
  backgroundColor: '#FFFFFF',
  textStyle: { fontFamily: "Inter, 'Source Sans 3', system-ui, sans-serif", color: '#1F2937', fontSize: 12 },
  title: { textStyle: { color: '#1F2937', fontSize: 13 } },
  legend: { textStyle: { color: '#5F6773', fontSize: 12 }, icon: 'roundRect', itemWidth: 12, itemHeight: 8, top: 0 },
  grid: { left: 36, right: 16, top: 36, bottom: 8, containLabel: true },
  categoryAxis: { ...axisCommon },
  valueAxis: { ...axisCommon, axisLine: { show: false }, splitLine: { show: true, lineStyle: { color: '#EEF1F5' } } },
  logAxis: { ...axisCommon },
  timeAxis: { ...axisCommon },
  line: { lineStyle: { width: 2 }, symbolSize: 6 },
  bar: { barMaxWidth: 36, itemStyle: { borderRadius: [4, 4, 0, 0] } },
  tooltip: {
    backgroundColor: '#FFFFFF',
    borderColor: '#E3E8EF',
    borderWidth: 1,
    textStyle: { color: '#1F2937', fontSize: 12 },
    extraCssText: 'box-shadow:0 4px 12px rgba(16,24,40,.12);border-radius:8px;',
  },
}
