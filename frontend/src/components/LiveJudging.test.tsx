import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { confusionOption, heatLabelColor } from '../charts/options'
import { LiveJudging, LlmOriginBadge, type LiveStatus } from './LiveJudging'

const base: LiveStatus = {
  provider: 'groq', model_id: 'openai/gpt-oss-120b', routed: 40, planned_calls: 30, calls_done: 12, cached_answers: 3, answers_total: 15,
  input_tokens: 9000, output_tokens: 1500, rate_limit_waits: 2, calls_per_minute: 24.5, eta_seconds: 150, stopped: null, not_judged: 0, finished: false,
  answers: [
    { sample_id: 1, source_id: 'row-A', text: 'Stocks fall', given_label: 'sports', verdict: 'business', confidence: 0.9, rationale: 'It is about markets.', origin: 'live', answered_at: '2026-12-10T10:00:00+00:00' },
    { sample_id: 2, source_id: null, text: 'Team wins', given_label: 'sports', verdict: 'sports', confidence: 0.8, rationale: 'Clearly sport.', origin: 'cached', answered_at: '2026-12-09T10:00:00+00:00' },
  ],
}

describe('LiveJudging', () => {
  it('shows calls done of planned, tokens, rate and ETA', () => {
    render(<LiveJudging live={base} />)
    expect(screen.getByTestId('live-calls')).toHaveTextContent('12 of 30 calls done')
    expect(screen.getByTestId('live-calls')).toHaveTextContent('3 answers reused')
    expect(screen.getByTestId('live-tokens')).toHaveTextContent('10,500')
    expect(screen.getByTestId('live-rate')).toHaveTextContent('24.5 calls/min')
    expect(screen.getByTestId('live-eta')).toHaveTextContent('2 min 30 s')
    expect(screen.getByRole('progressbar', { name: 'Live calls' })).toHaveAttribute('aria-valuenow', '40')
  })

  it('lists each answer with verdict, rationale and origin, newest first', () => {
    render(<LiveJudging live={base} />)
    const rows = screen.getAllByTestId('live-answer')
    expect(rows).toHaveLength(2)
    expect(rows[0]).toHaveTextContent('Row 2') // newest (last received) on top; no source id falls back to the row number
    expect(rows[1]).toHaveTextContent('row-A')
    expect(rows[1]).toHaveTextContent('judge says business (0.90)')
    expect(rows[1]).toHaveTextContent('It is about markets.')
    expect(within(rows[1]).getByTestId('llm-origin-badge')).toHaveAttribute('data-origin', 'live')
    expect(within(rows[0]).getByTestId('llm-origin-badge')).toHaveAttribute('data-origin', 'cached')
  })

  it('explains a clean stop at the daily limit and shows done when finished', () => {
    render(<LiveJudging live={{ ...base, finished: true, stopped: 'daily_limit', not_judged: 18, eta_seconds: 0 }} />)
    expect(screen.getByTestId('live-stopped')).toHaveTextContent(/daily limit.*18 row\(s\) were not judged/)
    expect(screen.getByTestId('live-eta')).toHaveTextContent('done')
  })

  it('renders nothing without live status', () => {
    const { container } = render(<LiveJudging live={null} />)
    expect(container).toBeEmptyDOMElement()
  })
})

describe('LlmOriginBadge', () => {
  it('names the model and time for a live answer', () => {
    render(<LlmOriginBadge origin="live" model="openai/gpt-oss-120b" at="2026-12-10T10:00:00+00:00" />)
    const b = screen.getByTestId('llm-origin-badge')
    expect(b).toHaveTextContent(/^Live · openai\/gpt-oss-120b · /)
    expect(b).toHaveAttribute('data-origin', 'live')
  })
  it('marks a saved answer as cached', () => {
    render(<LlmOriginBadge origin="cached" model="m" at="2026-12-09T10:00:00+00:00" />)
    expect(screen.getByTestId('llm-origin-badge')).toHaveTextContent(/^Cached answer · m/)
  })
  it('marks the mock as a placeholder', () => {
    render(<LlmOriginBadge origin="mock" />)
    expect(screen.getByTestId('mock-llm-badge')).toHaveTextContent('Mock LLM (placeholder)')
  })
})

describe('Heatmap cell labels', () => {
  it('uses white text on dark cells and dark ink on light ones', () => {
    expect(heatLabelColor(1)).toBe('#FFFFFF')
    expect(heatLabelColor(0.85)).toBe('#FFFFFF')
    expect(heatLabelColor(0)).toBe('#1F2937')
    expect(heatLabelColor(0.15)).toBe('#1F2937')
  })
  it('sets the label colour per cell in the chart option', () => {
    const opt: any = confusionOption(['a', 'b'], [[100, 2], [1, 40]])
    const cells = opt.series[0].data as { value: number[]; label: { color: string } }[]
    const color = (v: number) => cells.find((c) => c.value[2] === v)!.label.color
    expect(color(100)).toBe('#FFFFFF')
    expect(color(1)).toBe('#1F2937')
    expect(opt.tooltip.formatter({ value: [1, 0, 2] })).toContain('2 rows')
  })
})
