import * as Tooltip from '@radix-ui/react-tooltip'
import { Link } from 'react-router-dom'
import { useUi } from '../state/ui'
import { fmtDateTime, shortHash } from '../lib/format'
import type { Mode } from '../lib/mode'
import { InfoTooltip } from '../components/InfoTooltip'
import type { S } from '../api/client'

/** Project name, dataset, fingerprint, mode badge and switch, run time and reviewer name (brief A2, A3). */
export function TopBar({ summary, mode }: { summary?: S['Summary']; mode?: Mode }) {
  const reviewer = useUi((s) => s.reviewer)
  const setReviewer = useUi((s) => s.setReviewer)
  const preferred = useUi((s) => s.preferredMode)
  const setPreferred = useUi((s) => s.setPreferredMode)
  const canSwitch = summary?.mode === 'benchmark'
  return (
    <header className="flex min-h-14 flex-wrap items-center gap-x-6 gap-y-2 border-b border-line bg-card px-6 py-2">
      <div className="min-w-0 flex-1">
        {summary ? (
          <div className="flex flex-wrap items-baseline gap-x-3 text-sm">
            <Link to={`/d/${encodeURIComponent(summary.ds)}/overview`} className="truncate font-semibold text-navy hover:underline" data-testid="dataset-name">
              {summary.dataset_name}
            </Link>
            <span className="tabular text-xs text-muted" title={summary.fingerprint ?? undefined}>
              fingerprint {shortHash(summary.fingerprint)}
            </span>
            <span className="text-xs text-muted">run {fmtDateTime(summary.created_at)}</span>
          </div>
        ) : (
          <span className="text-sm text-muted">No dataset open</span>
        )}
      </div>
      <div className="flex items-center gap-3">
        {mode ? (
        <span
          data-testid="mode-badge"
          className={`rounded-full px-3 py-1 text-xs font-semibold ${mode === 'real-use' ? 'bg-[#E3EAF5] text-navy' : 'bg-[#DDE8EA] text-teal-grey'}`}
        >
          {mode === 'real-use' ? 'Real-Use' : 'Benchmark'}
        </span>
        ) : null}
        {canSwitch ? (
          <Tooltip.Provider delayDuration={150}>
            <div role="group" aria-label="View mode" className="flex rounded-button border border-line-strong p-0.5 text-[13px]">
              {(['benchmark', 'real-use'] as const).map((m) => (
                <Tooltip.Root key={m}>
                  <Tooltip.Trigger asChild>
                    <button
                      type="button"
                      aria-pressed={preferred === m}
                      onClick={() => setPreferred(m)}
                      className={`rounded-md px-3 py-1 font-medium ${preferred === m ? 'bg-navy text-white' : 'text-ink hover:bg-subtle'}`}
                    >
                      {m === 'real-use' ? 'Real-Use view' : 'Benchmark view'}
                    </button>
                  </Tooltip.Trigger>
                  <Tooltip.Portal>
                    <Tooltip.Content sideOffset={6} className="z-50 max-w-xs rounded-button border border-line bg-white px-3 py-2 text-[13px] shadow-md">
                      {m === 'real-use'
                        ? 'Shows only what you would see on your own data: true labels and oracle metrics are hidden by the server.'
                        : 'Also shows the known true labels, the real noise rate and detection quality of this benchmark.'}
                    </Tooltip.Content>
                  </Tooltip.Portal>
                </Tooltip.Root>
              ))}
            </div>
          </Tooltip.Provider>
        ) : null}
        <label className="flex items-center gap-2 text-xs text-muted">
          Reviewer
          <input
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
            placeholder="Your name"
            maxLength={60}
            className="w-32 rounded-button border border-line-strong px-2 py-1 text-[13px] text-ink"
          />
          <InfoTooltip text="Saved with each decision you make. Stored only in this browser and in the run's review log." label="About the reviewer name" />
        </label>
      </div>
    </header>
  )
}
