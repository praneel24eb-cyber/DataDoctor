import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { server } from '../mocks/server'
import Intake from './Intake'

const providers = {
  items: [
    { provider: 'mock', live: false, available: true, reason: '', model_id: null, max_rpm: null, key_name: null, key_source: null },
    { provider: 'groq', live: true, available: true, reason: '', model_id: 'm', max_rpm: 30, key_name: 'GROQ_API_KEY', key_source: 'environment' },
  ],
}

async function openWithLiveGroq(validate: Record<string, unknown>) {
  server.use(
    http.get('/api/llm/providers', () => HttpResponse.json(providers)),
    http.post('/api/datasets/:id/validate', async () => {
      const base = (await import('../mocks/fixtures/dev_synthetic.json')).default.validate as Record<string, any>
      return HttpResponse.json({ ...base, ...validate, llm: { ...base.llm, provider: 'groq', live: true, available: true, ...(validate.llm as object) } })
    }),
  )
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <Intake />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  await userEvent.upload(screen.getByTestId('file-input'), new File(['text,label\nhello,a\n'], 'x.csv', { type: 'text/csv' }))
  await screen.findByText(/3\. Options/)
  await userEvent.selectOptions(screen.getByLabelText('LLM judge'), 'groq')
}

describe('Intake: the live-call confirmation', () => {
  it('is never shown with a blank or dash call count when the file cannot be audited', async () => {
    await openWithLiveGroq({ can_audit: false, blocking_reason: 'Only 1 class.', llm: { max_calls: null }, plan: null })
    const box = await screen.findByTestId('live-confirm')
    await waitFor(() => expect(box).toHaveTextContent(/cannot be audited/i))
    expect(document.body.textContent).not.toMatch(/up to\s*[–-]\s*live calls/)
    expect(screen.queryByRole('checkbox', { name: /I confirm/ })).toBeNull()
  })

  it('shows the confirmation with the real number when the file is auditable', async () => {
    await openWithLiveGroq({ can_audit: true, llm: { max_calls: 12, message: 'At most 12 live groq calls.' } })
    await screen.findByRole('checkbox', { name: /I confirm: make up to 12 live calls to groq/ })
  })

  it('treats a zero or missing cap as nothing to confirm, never as a dash', async () => {
    await openWithLiveGroq({ can_audit: true, llm: { max_calls: 0 } })
    const box = await screen.findByTestId('live-confirm')
    await waitFor(() => expect(box).toHaveTextContent(/nothing to confirm/i))
    expect(document.body.textContent).not.toMatch(/up to\s*[–-]\s*live calls/)
  })
})
