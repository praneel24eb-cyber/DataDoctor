import { FlaskConical, Info, ShieldCheck, TriangleAlert } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Mode } from '../lib/mode'
import { InfoTooltip } from './InfoTooltip'
import { GLOSSARY } from '../lib/glossary'

/** The thin strip under the top bar stating what the current mode shows (brief A3, D1). */
export function ModeBanner({ mode }: { mode: Mode }) {
  if (mode === 'real-use') {
    return (
      <div role="note" data-testid="mode-banner" data-mode="real-use" className="flex items-center gap-2 border-b border-line bg-[#EEF2F8] px-6 py-2 text-[13px] text-navy">
        <ShieldCheck size={16} aria-hidden="true" />
        Ground truth is hidden. All noise figures are estimates.
      </div>
    )
  }
  return (
    <div role="note" data-testid="mode-banner" data-mode="benchmark" className="flex items-center gap-2 border-b border-line bg-[#ECF1F2] px-6 py-2 text-[13px] text-teal-grey">
      <FlaskConical size={16} aria-hidden="true" />
      Benchmark mode: results use the known true labels.
    </div>
  )
}

/** Shown on every page of the synthetic development demo (plan P7). */
export function DevDataBanner({ text = 'Development data (synthetic)' }: { text?: string }) {
  return (
    <div role="note" data-testid="dev-data-banner" className="flex items-center gap-2 border-b border-[#EBD3AE] bg-[#FBF3E6] px-6 py-2 text-[13px] font-medium text-human-text">
      <TriangleAlert size={16} aria-hidden="true" />
      {text}: generated texts with injected label noise. These are not real results.
    </div>
  )
}

/** Marks every rationale that comes from the mock client. */
export function MockLlmBadge({ className }: { className?: string }) {
  return (
    <span
      data-testid="mock-llm-badge"
      className={`inline-flex items-center gap-1 rounded-full border border-[#EBD3AE] bg-[#FBF3E6] px-2.5 py-0.5 text-xs font-medium text-human-text ${className ?? ''}`}
    >
      Mock LLM (placeholder)
      <InfoTooltip text={GLOSSARY.mock_llm.text} label="About the mock LLM" />
    </span>
  )
}

export function Callout({ tone = 'info', title, children }: { tone?: 'info' | 'warn' | 'error'; title?: string; children: ReactNode }) {
  const styles = {
    info: 'border-line bg-white text-ink',
    warn: 'border-[#EBD3AE] bg-[#FBF3E6] text-ink',
    error: 'border-[#E8C3BE] bg-[#FBEFED] text-ink',
  }[tone]
  return (
    <div role={tone === 'error' ? 'alert' : 'note'} className={`flex gap-3 rounded-card border p-4 text-sm ${styles}`}>
      <span aria-hidden="true" className="mt-0.5 text-muted">
        {tone === 'info' ? <Info size={18} /> : <TriangleAlert size={18} />}
      </span>
      <div>
        {title ? <div className="font-semibold">{title}</div> : null}
        <div>{children}</div>
      </div>
    </div>
  )
}
