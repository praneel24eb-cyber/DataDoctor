import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { DecisionButtons } from './DecisionButtons'
import { KpiCard } from './KpiCard'
import { StatusBadge } from './StatusBadge'

describe('StatusBadge', () => {
  it('always shows a text label, not only a colour', () => {
    render(<><StatusBadge kind="bucket" value="auto_flag" /><StatusBadge kind="decision" value="unreviewed" /></>)
    expect(screen.getByText('Auto-flagged')).toBeInTheDocument()
    expect(screen.getByText('Unreviewed')).toBeInTheDocument()
  })
})

describe('KpiCard', () => {
  it('shows label, value and note, and marks an estimate as an estimate', () => {
    render(<KpiCard label="Estimated noise rate" value="31.5%" note="about 76 wrong labels" estimate />)
    expect(screen.getByText('Estimated noise rate')).toBeInTheDocument()
    expect(screen.getByText('31.5%')).toBeInTheDocument()
    expect(screen.getByText('estimate')).toBeInTheDocument()
    expect(screen.getByText('about 76 wrong labels')).toBeInTheDocument()
  })
})

function wrap(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>)
}
const sample = { sample_id: 82, given_label_name: 'sport', suggested_label: 1, suggested_label_name: 'finance' }

describe('DecisionButtons', () => {
  it('offers the suggestion by name and saves a decision', async () => {
    let saved = 0
    wrap(<DecisionButtons ds="dev_synthetic" sample={sample as any} classNames={['finance', 'health', 'sport', 'travel']} onSaved={() => { saved += 1 }} />)
    await userEvent.click(screen.getByRole('button', { name: /Accept suggestion: finance/ }))
    await waitFor(() => expect(saved).toBe(1))
  })
  it('disables accept when there is no different suggestion, but keeps confirm available', () => {
    wrap(<DecisionButtons ds="dev_synthetic" sample={{ ...sample, suggested_label: null, suggested_label_name: null } as any} classNames={['finance', 'sport']} />)
    expect(screen.getByRole('button', { name: /^Accept suggestion$/ })).toBeDisabled()
    expect(screen.getByRole('button', { name: /Confirm original label/ })).toBeEnabled()
    expect(screen.getByRole('button', { name: /Use this label/ })).toBeDisabled()
  })
})
