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
    await screen.findByRole('checkbox', { name: /I confirm: send the text of up to 12 rows to groq/ })
  })

  it('treats a zero or missing cap as nothing to confirm, never as a dash', async () => {
    await openWithLiveGroq({ can_audit: true, llm: { max_calls: 0 } })
    const box = await screen.findByTestId('live-confirm')
    await waitFor(() => expect(box).toHaveTextContent(/nothing to confirm/i))
    expect(document.body.textContent).not.toMatch(/up to\s*[–-]\s*live calls/)
  })
})

async function renderIntake(opts: { validate?: Record<string, unknown>; suggestion?: Record<string, unknown>; onValidate?: (body: any) => void; providers?: typeof providers }) {
  server.use(
    http.get('/api/llm/providers', () => HttpResponse.json(opts.providers ?? providers)),
    http.post('/api/datasets/upload', async () => {
      const base = (await import('../mocks/fixtures/dev_synthetic.json')).default.upload as Record<string, any>
      return HttpResponse.json({ ...base, suggestion: { ...base.suggestion, ...opts.suggestion } })
    }),
    http.post('/api/datasets/:id/validate', async ({ request }) => {
      opts.onValidate?.(await request.json())
      const base = (await import('../mocks/fixtures/dev_synthetic.json')).default.validate as Record<string, any>
      return HttpResponse.json({ ...base, ...opts.validate, validation: { ...base.validation, ...(opts.validate?.validation as object) } })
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
  await userEvent.upload(screen.getByTestId('file-input'), new File(['a,b\n1,2\n'], 'x.csv', { type: 'text/csv' }))
  await screen.findByText(/3\. Options/)
}

describe('Intake: modes, label variants and files that cannot be audited', () => {
  it('labels the detected mode and hides the text column in tabular mode', async () => {
    await renderIntake({ suggestion: { mode: 'tabular', text_col: null, feature_cols: ['a', 'b'], excluded_columns: { c: 'constant' } } })
    expect(await screen.findByTestId('mode-label')).toHaveTextContent('Mode: Tabular')
    expect(screen.queryByText('Text column')).toBeNull()
    expect(screen.getByTestId('feature-list')).toHaveTextContent(/Features used: a, b/)
  })

  it('shows merged label spellings and lets the user undo the merge', async () => {
    const bodies: any[] = []
    await renderIntake({
      onValidate: (b) => bodies.push(b),
      validate: { validation: { label_variants: [{ canonical: 'Positive', variants: [{ value: 'Positive', count: 5 }, { value: 'positive ', count: 2 }] }], label_variants_merged: true } },
    })
    const panel = await screen.findByTestId('label-variants')
    expect(panel).toHaveTextContent('Positive')
    expect(panel).toHaveTextContent('"positive " (2)')
    await userEvent.click(screen.getByRole('checkbox', { name: /Treat these spellings as one label/ }))
    await waitFor(() => expect(bodies.some((b) => b.mapping.merge_label_variants === false)).toBe(true))
  })

  it('explains a file with no label and offers a data-quality scan that says it is not label-error detection', async () => {
    server.use(
      http.post('/api/datasets/:id/quality-scan', () =>
        HttpResponse.json({
          dataset_id: 'd', file_name: 'x.csv', n_rows: 500, n_columns: 5, n_findings: 1, notes: [],
          disclaimer: 'This is a data-quality scan, not label-error detection.',
          profile: [{ column: 'year', type: 'constant', flags: ['constant'], missing_pct: 0, unique: 1 }],
          findings: [{ row: 210, id: 'District_210', check: 'outlier', reason: 'cropland_area_ha = 43.78 is 3.9 robust SDs above the median 24.6.' }],
          summary: { rows_flagged: 1, duplicates: 0, near_duplicates: 0, outlier_rows: 1, multivariate_outlier_rows: 0, sign_anomaly_rows: 0, range_anomaly_rows: 0, constant_columns: ['year'], id_columns: ['district_id'] },
          annotated_url: '/a.csv', report_url: '/r.html',
        }),
      ),
    )
    await renderIntake({
      validate: { can_audit: false, blocking_reason: 'No label column was found, so labels cannot be audited.', validation: { blocking_code: 'no_label', quality_scan_available: true } },
    })
    expect(await screen.findByText(/No label column was found/)).toBeInTheDocument()
    await userEvent.click(await screen.findByTestId('quality-scan-button'))
    const result = await screen.findByTestId('quality-result')
    expect(result).toHaveTextContent(/not label-error detection/i)
    expect(result).toHaveTextContent('District_210')
    expect(result).toHaveTextContent(/Constant columns.*year/)
  })
})

describe('Intake: live Groq wording', () => {
  it('describes the free plan, keeps the confirmation with the real N, and warns when the run will not fit in a day', async () => {
    await openWithLiveGroq({
      can_audit: true,
      llm: { max_calls: 400, message: "Groq (live). Free on Groq's free plan; rate-limited. Sends the text of up to 400 row(s) to Groq.", day_warning: 'This run will not fit in one day on the free plan.' },
    })
    const box = await screen.findByTestId('live-confirm')
    await waitFor(() => expect(box).toHaveTextContent(/Free on Groq's free plan; rate-limited/))
    expect(screen.getByTestId('live-day-warning')).toHaveTextContent(/will not fit in one day/)
    expect(screen.getByRole('checkbox', { name: /I confirm: send the text of up to 400 rows to groq/ })).toBeInTheDocument()
    expect(document.body.textContent).not.toMatch(/real money|\(live, paid\)/)
  })
})

describe('Intake: which rows the LLM sees, and the provider preselect', () => {
  const evidence = { available: true, source: 'paper_results.md', disagreement: { precision: 0.3323, recall: 0.0114 }, top_b: { precision: 0.7199, recall: 0.0137 } }
  const offProviders = { items: [providers.items[0], { ...providers.items[1], available: false, reason: 'Set GROQ_API_KEY to enable Groq.' }] }

  it('defaults uploads to the most suspicious queue rows and sends that choice with the settings', async () => {
    const bodies: any[] = []
    await renderIntake({ onValidate: (b) => bodies.push(b) })
    const select = (await screen.findByLabelText('Which rows the LLM sees')) as HTMLSelectElement
    expect(select.value).toBe('top_b')
    expect(screen.getByRole('option', { name: 'Most suspicious rows in the review queue, up to the LLM budget' })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: 'Only rows where the detection views disagree' })).toBeInTheDocument()
    await waitFor(() => expect(bodies.some((b) => b.settings.llm_selection === 'top_b')).toBe(true))
    await userEvent.selectOptions(select, 'disagreement')
    await waitFor(() => expect(bodies.some((b) => b.settings.llm_selection === 'disagreement')).toBe(true))
    expect(screen.getByTestId('llm-selection-note')).toHaveTextContent(/only sees the few rows where the detection views disagree/)
  })

  it('shows the paper numbers in the tooltip only when the report supplies them', async () => {
    server.use(http.get('/api/llm/routing-evidence', () => HttpResponse.json(evidence)))
    await renderIntake({})
    await userEvent.hover(await screen.findByRole('button', { name: 'About choosing the rows the LLM sees' }))
    const tip = await screen.findAllByText(/Top-B selection had higher precision than disagreement/)
    expect(tip[0]).toHaveTextContent('paper_results.md section 6')
    expect(tip[0]).toHaveTextContent('Top-B 0.72 vs disagreement 0.33')
  })

  it('leaves the numbers out when the report is absent', async () => {
    await renderIntake({})
    await userEvent.hover(await screen.findByRole('button', { name: 'About choosing the rows the LLM sees' }))
    const tip = await screen.findAllByText(/Top-B selection had higher precision than disagreement/)
    expect(tip[0].textContent).not.toMatch(/\d\.\d\d/)
  })

  it('preselects Groq when it is set up, and the confirmation is still required with the real N', async () => {
    await renderIntake({ validate: { can_audit: true, llm: { provider: 'groq', live: true, available: true, max_calls: 7, message: 'Groq live.' } } })
    await waitFor(() => expect((screen.getByLabelText('LLM judge') as HTMLSelectElement).value).toBe('groq'))
    const box = await screen.findByRole('checkbox', { name: /I confirm: send the text of up to 7 rows to groq/ })
    expect(box).not.toBeChecked()
    expect(screen.getByRole('button', { name: 'Run audit' })).toBeDisabled()
    await userEvent.click(box)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Run audit' })).toBeEnabled())
  })

  it('preselects Mock and says why when Groq is not set up, and keeps a later manual choice', async () => {
    await renderIntake({ providers: offProviders })
    const sel = screen.getByLabelText('LLM judge') as HTMLSelectElement
    expect(sel.value).toBe('mock')
    expect(await screen.findByTestId('groq-preselect-note')).toHaveTextContent(/Mock LLM is preselected because Groq is not set up: Set GROQ_API_KEY to enable Groq\./)
    await userEvent.selectOptions(sel, 'none')
    await new Promise((r) => setTimeout(r, 50))
    expect(sel.value).toBe('none')
    expect(screen.queryByTestId('groq-preselect-note')).toBeNull()
  })
})
