import { fmtInt, fmtSeconds } from '../lib/format'
import { MockLlmBadge } from './Banners'

export interface LiveAnswer {
  sample_id: number
  source_id?: string | null
  text: string
  given_label: string
  verdict: string | null
  confidence: number
  rationale: string
  origin: 'live' | 'cached' | 'mock' | string
  answered_at: string
}

export interface LiveStatus {
  provider: string
  model_id?: string | null
  routed: number
  planned_calls: number
  calls_done: number
  cached_answers: number
  answers_total: number
  input_tokens: number
  output_tokens: number
  rate_limit_waits: number
  calls_per_minute: number
  eta_seconds: number
  stopped?: string | null
  not_judged: number
  finished: boolean
  answers: LiveAnswer[]
}

export function fmtWhen(iso?: string | null): string {
  if (!iso) return ''
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString()
}

/** Where an LLM answer came from: a fresh live call (model and time), a saved earlier answer, or the offline mock. */
export function LlmOriginBadge({ origin, model, at }: { origin?: string | null; model?: string | null; at?: string | null }) {
  if (origin === 'mock') return <MockLlmBadge />
  if (origin === 'live' || origin === 'cached') {
    const live = origin === 'live'
    return (
      <span
        data-testid="llm-origin-badge"
        data-origin={origin}
        className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${live ? 'border-[#B9D7C5] bg-[#EAF5EE] text-[#1F6B3A]' : 'border-line bg-subtle text-muted'}`}
      >
        {live ? 'Live' : 'Cached answer'}
        {model ? ` · ${model}` : ''}
        {at ? ` · ${fmtWhen(at)}` : ''}
      </span>
    )
  }
  return <span className="text-xs text-muted" data-testid="llm-origin-badge" data-origin="unknown">LLM judge</span>
}

/** Live status of a judging run: calls done of planned, tokens, rate, ETA, and each answer as it arrives. */
export function LiveJudging({ live }: { live: LiveStatus | null | undefined }) {
  if (!live) return null
  const planned = Math.max(live.planned_calls, 0)
  const pct = planned ? Math.min(100, Math.round((live.calls_done / planned) * 100)) : live.finished ? 100 : 0
  const answers = [...(live.answers ?? [])].reverse()
  return (
    <section data-testid="live-judging" aria-label="Live LLM judging" className="rounded-button border border-line bg-subtle p-3 text-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-medium">
          LLM judge · {live.provider}
          {live.model_id ? <span className="ml-2 text-xs font-normal text-muted">{live.model_id}</span> : null}
        </div>
        <div className="tabular text-[13px]" data-testid="live-calls">
          {fmtInt(live.calls_done)} of {fmtInt(planned)} calls done
          {live.cached_answers ? ` · ${fmtInt(live.cached_answers)} answers reused from earlier` : ''}
        </div>
      </div>
      <div role="progressbar" aria-label="Live calls" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} className="mt-2 h-2 overflow-hidden rounded-full bg-white">
        <div className="h-full rounded-full bg-navy" style={{ width: `${pct}%` }} />
      </div>
      <dl className="tabular mt-2 grid grid-cols-2 gap-x-6 gap-y-1 text-[13px] md:grid-cols-4">
        <div><dt className="text-muted">Tokens used</dt><dd data-testid="live-tokens">{fmtInt(live.input_tokens + live.output_tokens)}</dd></div>
        <div><dt className="text-muted">Rate</dt><dd data-testid="live-rate">{live.calls_per_minute ? `${live.calls_per_minute.toFixed(1)} calls/min` : '–'}</dd></div>
        <div><dt className="text-muted">Time left</dt><dd data-testid="live-eta">{live.finished ? 'done' : live.eta_seconds > 0 ? fmtSeconds(live.eta_seconds) : '–'}</dd></div>
        <div><dt className="text-muted">Waits for the rate limit</dt><dd>{fmtInt(live.rate_limit_waits)}</dd></div>
      </dl>
      {live.stopped ? (
        <p role="status" data-testid="live-stopped" className="mt-2 font-medium text-human-text">
          {live.stopped === 'daily_limit' ? "Stopped: Groq's daily limit on the free plan was reached." : 'Stopped: the provider kept refusing calls.'}{' '}
          {fmtInt(live.not_judged)} row(s) were not judged and stay in the review queue; run it again later and it continues from the saved answers.
        </p>
      ) : null}
      <div className="mt-3">
        <div className="mb-1 text-xs font-medium uppercase tracking-wide text-muted">LLM-judge bucket · {fmtInt(live.answers_total)} of {fmtInt(live.routed)} rows judged</div>
        {answers.length ? (
          <ul data-testid="live-answers" className="max-h-72 space-y-2 overflow-auto">
            {answers.map((a) => (
              <li key={a.sample_id} className="rounded-button border border-line bg-white p-2" data-testid="live-answer">
                <div className="flex flex-wrap items-center gap-x-2 text-[13px]">
                  <span className="font-medium">{a.source_id ?? `Row ${a.sample_id}`}</span>
                  <span className="text-muted">labelled “{a.given_label}”</span>
                  <span>→ judge says <strong>{a.verdict ?? 'no label'}</strong> ({a.confidence.toFixed(2)})</span>
                  <LlmOriginBadge origin={a.origin} model={live.model_id} at={a.answered_at} />
                </div>
                <p className="mt-0.5 truncate text-xs text-muted" title={a.text}>{a.text}</p>
                <p className="mt-0.5 text-[13px]">{a.rationale}</p>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-[13px] text-muted">Waiting for the first answer…</p>
        )}
      </div>
    </section>
  )
}
