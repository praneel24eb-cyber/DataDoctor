import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import { http, HttpResponse } from 'msw'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { server } from '../mocks/server'
import { LiveJob } from './Routing'

const job = (status: string, live: Record<string, unknown> | null) => ({
  job_id: 'j1', kind: 'live_llm', title: 'Live groq judge', status, stage: 'llm', fraction: 0.5, message: 'Asking the LLM judge (groq)',
  stages: [], completed_stages: [], error: null, run_id: status === 'complete' ? 'run-2' : null, reused: false, cache_stats: {}, info: {}, version: 1, live,
})
const live = { provider: 'groq', model_id: 'm', routed: 10, planned_calls: 10, calls_done: 4, cached_answers: 0, answers_total: 4, input_tokens: 800, output_tokens: 200,
  rate_limit_waits: 0, calls_per_minute: 20, eta_seconds: 18, stopped: null, not_judged: 0, finished: false,
  answers: [{ sample_id: 5, source_id: 'r5', text: 't', given_label: 'a', verdict: 'b', confidence: 0.7, rationale: 'because', origin: 'live', answered_at: '2026-12-10T10:00:00+00:00' }] }

describe('Routing: live judging progress', () => {
  it('shows progress and rows while running, then links to the finished run', async () => {
    let calls = 0
    server.use(http.get('/api/audits/j1', () => HttpResponse.json(++calls < 3 ? job('running', live) : job('complete', { ...live, calls_done: 10, answers_total: 10, finished: true, eta_seconds: 0 }))))
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter>
          <LiveJob jobId="j1" />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(await screen.findByTestId('live-calls')).toHaveTextContent('4 of 10 calls done')
    expect(screen.getByTestId('live-answer')).toHaveTextContent('because')
    await waitFor(() => expect(screen.getByTestId('live-calls')).toHaveTextContent('10 of 10 calls done'), { timeout: 8000 })
    expect(await screen.findByRole('link', { name: 'Open the finished run' })).toHaveAttribute('href', '/d/run-2/routing')
  })
})
