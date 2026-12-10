import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { http, HttpResponse } from 'msw'
import type { ReactNode } from 'react'
import { describe, expect, it } from 'vitest'
import { server } from '../mocks/server'
import { useAddDecision } from './hooks'

describe('useAddDecision', () => {
  it('sends a request id with each decision, and a different one for the next click', async () => {
    const ids: string[] = []
    server.use(
      http.post('/api/:ds/decisions', async ({ request }) => {
        const body = (await request.json()) as { request_id?: string; sample_id: number }
        ids.push(String(body.request_id))
        return HttpResponse.json({ decision_id: ids.length, sample_id: body.sample_id, decision: 'skip', original_label: 0, created_at: 'now' })
      }),
    )
    const qc = new QueryClient({ defaultOptions: { mutations: { retry: false } } })
    const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={qc}>{children}</QueryClientProvider>
    const { result } = renderHook(() => useAddDecision('d'), { wrapper })
    await act(async () => { result.current.mutate({ sample_id: 3, decision: 'skip' }) })
    await waitFor(() => expect(ids).toHaveLength(1))
    await act(async () => { result.current.mutate({ sample_id: 3, decision: 'skip' }) })
    await waitFor(() => expect(ids).toHaveLength(2))
    expect(ids[0]).toMatch(/\S{8,}/)
    expect(ids[0]).not.toBe(ids[1])
    // an explicit id (a deliberate retry of the same click) is passed through unchanged
    await act(async () => { result.current.mutate({ sample_id: 3, decision: 'skip', request_id: 'same-click' }) })
    await act(async () => { result.current.mutate({ sample_id: 3, decision: 'skip', request_id: 'same-click' }) })
    await waitFor(() => expect(ids.filter((i) => i === 'same-click')).toHaveLength(2))
  })
})
