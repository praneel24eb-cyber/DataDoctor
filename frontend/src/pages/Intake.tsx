import { CheckCircle2, FileUp, TriangleAlert, XCircle } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import type { S } from '../api/client'
import { downloadUrl, errorMessage } from '../api/client'
import { useCancelJob, useJob, useProviders, useQualityScan, useRoutingEvidence, useStartAudit, useUpload, useValidate } from '../api/hooks'
import { Callout } from '../components/Banners'
import { Button } from '../components/Button'
import { Card, SectionTitle } from '../components/Card'
import { InfoTooltip } from '../components/InfoTooltip'
import { LiveJudging, type LiveStatus } from '../components/LiveJudging'
import { PageHeader } from '../components/PageHeader'
import { Stepper } from '../components/Stepper'
import { fmtInt, fmtSeconds } from '../lib/format'
import { classColor } from '../lib/colors'
import { useUi } from '../state/ui'

const ACCEPT = '.csv,.tsv,.txt,.json,.jsonl,.xlsx,.parquet,.zip'
const FORMAT_HINT = 'CSV, TSV, JSON or JSON Lines, Excel (.xlsx), Parquet, fastText or tab-separated .txt, or a .zip of folders named by label. Up to 1 GB.'
const select = 'mt-1 block w-full rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink'
const NONE = ''
type InputMode = 'text' | 'tabular' | 'text_tabular'
export const MODE_LABELS: Record<InputMode, string> = { text: 'Text', tabular: 'Tabular', text_tabular: 'Text + tabular' }

function ColumnSelect({ label, value, onChange, columns, optional, help }: { label: string; value: string; onChange: (v: string) => void; columns: string[]; optional?: boolean; help?: string }) {
  return (
    <label className="block text-xs text-muted">
      {label}
      <select className={select} value={value} onChange={(e) => onChange(e.target.value)}>
        {optional ? <option value={NONE}>None</option> : <option value={NONE}>Choose a column</option>}
        {columns.map((c) => (
          <option key={c} value={c}>
            {c}
          </option>
        ))}
      </select>
      {help ? <span className="mt-0.5 block">{help}</span> : null}
    </label>
  )
}

/** Progress of one audit job: stepper, elapsed time, cache hits, cancel, and a link to the results. */
export function JobProgress({ jobId }: { jobId: string }) {
  const [live, setLive] = useState(true)
  const job = useJob(jobId, live)
  const cancel = useCancelJob()
  const data = job.data
  useEffect(() => {
    if (data && !['queued', 'running'].includes(data.status)) setLive(false)
  }, [data])
  if (job.isPending) return <p className="text-sm text-muted">Looking up the audit…</p>
  if (job.isError) return <Callout tone="error" title="Could not find this audit">{errorMessage(job.error)}</Callout>
  const j = data!
  const running = j.status === 'queued' || j.status === 'running'
  const pct = Math.round(j.fraction * 100)
  const cache = j.cache_stats as Record<string, any>
  return (
    <div data-testid="job-progress" data-status={j.status} className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="font-medium">{j.title}</div>
          <div className="text-[13px] text-muted" aria-live="polite">{j.message || (running ? 'Starting…' : '')}</div>
        </div>
        {running ? (
          <Button variant="danger" size="sm" disabled={cancel.isPending} onClick={() => cancel.mutate(jobId)}>
            Cancel audit
          </Button>
        ) : null}
      </div>
      <div
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-label="Audit progress"
        className="h-2.5 w-full overflow-hidden rounded-full bg-subtle"
      >
        <div className={`h-full rounded-full ${j.status === 'failed' ? 'bg-flag' : 'bg-navy'}`} style={{ width: `${pct}%` }} />
      </div>
      <p className="tabular text-[13px] text-muted">
        {pct}%
        {cache && Object.keys(cache).length ? ` · embeddings from cache: ${fmtInt(Number(cache.cached_rows ?? cache.cache_hits ?? 0))} rows` : ''}
        {j.reused ? ' · reused an identical earlier audit' : ''}
      </p>
      <Stepper stages={j.stages} completed={j.completed_stages} current={j.stage} failed={j.status === 'failed'} />
      <LiveJudging live={j.live as LiveStatus | null | undefined} />
      {j.status === 'complete' ? (
        <div className="flex items-center gap-3">
          <CheckCircle2 className="text-clear" aria-hidden="true" />
          <Link to={`/d/${encodeURIComponent(j.run_id ?? j.job_id)}/overview`}>
            <Button variant="primary">Open the results</Button>
          </Link>
        </div>
      ) : null}
      {j.status === 'failed' ? <Callout tone="error" title="The audit could not finish">{j.error ?? 'Something went wrong.'}</Callout> : null}
      {j.status === 'cancelled' ? <Callout tone="info">The audit was cancelled. Nothing was saved from it.</Callout> : null}
      {j.status === 'interrupted' ? <Callout tone="warn" title="The audit was interrupted">The server stopped while it was running. Start it again; finished embedding work is reused.</Callout> : null}
    </div>
  )
}

/** Tooltip for the row-selection option; the numbers come from the paper report when it is present, never typed here. */
export function selectionHelp(ev?: S['RoutingEvidence']): string {
  const base = 'At equal size, Top-B selection had higher precision than disagreement in our experiments (paper_results.md section 6).'
  if (!ev?.available || !ev.disagreement || !ev.top_b) return base
  return `${base} Precision: Top-B ${ev.top_b.precision.toFixed(2)} vs disagreement ${ev.disagreement.precision.toFixed(2)}; recall: ${ev.top_b.recall.toFixed(3)} vs ${ev.disagreement.recall.toFixed(3)}.`
}

export default function Intake() {
  const [params, setParams] = useSearchParams()
  const jobId = params.get('job')
  const upload = useUpload()
  const validate = useValidate()
  const start = useStartAudit()
  const providers = useProviders()
  const preferred = useUi((s) => s.preferredMode)
  const fileInput = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const [header, setHeader] = useState<'auto' | 'yes' | 'no'>('auto')
  const [mapping, setMapping] = useState({ text_col: NONE, label_col: NONE, split_col: NONE, id_col: NONE, true_label_col: NONE })
  const [join, setJoin] = useState(false)
  const [mode, setMode] = useState<InputMode>('text')
  const [mergeVariants, setMergeVariants] = useState(true)
  const quality = useQualityScan()
  const [settings, setSettings] = useState<S['SettingsIn']>({ mode: 'real-use', profile: 'english', llm_provider: 'mock', llm_selection: 'top_b', degraded_reference_policy: 'noref', budget_cap_fraction: 0.02, quick: false })
  const [confirmLive, setConfirmLive] = useState(false)
  const [providerTouched, setProviderTouched] = useState(false)
  const evidence = useRoutingEvidence()
  const up = upload.data
  const v = validate.data

  function onFile(file: File | undefined, hdr = header) {
    if (!file) return
    setMapping({ text_col: NONE, label_col: NONE, split_col: NONE, id_col: NONE, true_label_col: NONE })
    setJoin(false)
    setMode('text')
    setMergeVariants(true)
    quality.reset()
    validate.reset()
    upload.mutate(
      { file, header: hdr },
      {
        onSuccess: (u) => {
          const s = u.suggestion as Record<string, any>
          setMapping({ text_col: s.text_col ?? NONE, label_col: s.label_col ?? NONE, split_col: s.split_col ?? NONE, id_col: s.id_col ?? NONE, true_label_col: NONE })
          setMode(s.mode === 'tabular' ? 'tabular' : 'text')
        },
      },
    )
  }

  const body = useMemo(() => {
    const sug = (up?.suggestion ?? {}) as Record<string, any>
    const m: S['MappingIn'] = {
      text_col: mapping.text_col || null,
      label_col: mapping.label_col || null,
      split_col: mapping.split_col || null,
      id_col: mapping.id_col || null,
      true_label_col: settings.mode === 'benchmark' ? mapping.true_label_col || null : null,
      text_join: join && sug.text_join ? sug.text_join : null,
      mode,
      merge_label_variants: mergeVariants,
    }
    return { mapping: m, settings: { ...settings, mode: mapping.true_label_col && settings.mode === 'benchmark' ? 'benchmark' : settings.mode }, header: header === 'auto' ? null : header === 'yes' }
  }, [mapping, settings, join, header, up, mode, mergeVariants])

  // Validate whenever the mapping or settings change (debounced), so the report is always current.
  useEffect(() => {
    if (!up) return
    const t = setTimeout(() => validate.mutate({ id: up.dataset_id, body }), 250)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [up?.dataset_id, JSON.stringify(body)])

  // Preselect Groq when it is set up (the confirmation below is still required); otherwise stay on Mock and say why.
  const groqStatus = providers.data?.items.find((p) => p.provider === 'groq')
  useEffect(() => {
    if (!providers.data || providerTouched) return
    setSettings((s) => (s.llm_provider === (groqStatus?.available ? 'groq' : 'mock') ? s : { ...s, llm_provider: groqStatus?.available ? 'groq' : 'mock' }))
  }, [providers.data, providerTouched, groqStatus?.available])

  const columns = up?.columns.map((c) => c.name) ?? []
  const sug = (up?.suggestion ?? {}) as Record<string, any>
  const liveProvider = settings.llm_provider === 'groq' || settings.llm_provider === 'gemini'
  const providerStatus = providers.data?.items.find((p) => p.provider === settings.llm_provider)
  // The confirmation is only shown (and only needed) when the file is auditable and the call cap is a real number above zero.
  const liveCalls = v?.llm?.max_calls
  const hasLiveCalls = !!v?.can_audit && typeof liveCalls === 'number' && Number.isFinite(liveCalls) && liveCalls > 0
  const llmBlocked = liveProvider && (!providerStatus?.available || (hasLiveCalls && !confirmLive))
  const canRun = !!v?.can_audit && !llmBlocked && !start.isPending

  function run(hygieneOnly: boolean) {
    if (!up) return
    start.mutate(
      { dataset_id: up.dataset_id, ...body, hygiene_only: hygieneOnly, confirm_live: liveProvider && confirmLive },
      { onSuccess: (j) => setParams({ job: j.job_id }) },
    )
  }

  return (
    <>
      <PageHeader title="Data Intake" description="Bring your own labelled text file. Everything stays on this computer." />
      {jobId ? (
        <Card className="mb-6">
          <SectionTitle>Audit in progress</SectionTitle>
          <JobProgress jobId={jobId} />
          <div className="mt-4">
            <Button variant="ghost" size="sm" onClick={() => setParams({})}>
              Audit another file
            </Button>
          </div>
        </Card>
      ) : null}

      <div className={jobId ? 'hidden' : ''}>
        <Card className="mb-6">
          <SectionTitle>1. Choose a file</SectionTitle>
          <div
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); onFile(e.dataTransfer.files[0]) }}
            className={`flex flex-col items-center gap-2 rounded-card border-2 border-dashed px-6 py-10 text-center ${drag ? 'border-navy bg-[#F3F6FB]' : 'border-line-strong'}`}
          >
            <FileUp aria-hidden="true" className="text-muted" />
            <p className="text-sm">Drag a file here, or</p>
            <input ref={fileInput} type="file" accept={ACCEPT} className="sr-only" aria-label="Choose a file to audit" data-testid="file-input" onChange={(e) => onFile(e.target.files?.[0])} />
            <Button variant="primary" onClick={() => fileInput.current?.click()} disabled={upload.isPending}>
              {upload.isPending ? 'Reading the file…' : 'Choose a file'}
            </Button>
            <p className="max-w-lg text-xs text-muted">{FORMAT_HINT}</p>
          </div>
          {upload.isError ? <div className="mt-3"><Callout tone="error" title="This file could not be read">{errorMessage(upload.error)}</Callout></div> : null}
        </Card>

        {up ? (
          <>
            <Card className="mb-6">
              <SectionTitle>2. Check the columns</SectionTitle>
              <p className="mb-3 text-sm text-muted" data-testid="upload-summary">
                {up.file_name}: {fmtInt(up.n_rows)} rows, format {up.format}{up.encoding ? `, ${up.encoding}` : ''}.
                {(up.details as any)?.header === false ? ' No header row was detected, so columns are named by position.' : ''}
              </p>
              {up.warnings.map((w) => (
                <div key={w} className="mb-2"><Callout tone="warn">{w}</Callout></div>
              ))}
              {['csv', 'tsv'].includes(up.format) ? (
                <label className="mb-4 block max-w-xs text-xs text-muted">
                  First row is a header
                  <select className={select} value={header} onChange={(e) => { const h = e.target.value as 'auto' | 'yes' | 'no'; setHeader(h) }} aria-label="Header row">
                    <option value="auto">Detect automatically</option>
                    <option value="yes">Yes, the first row holds column names</option>
                    <option value="no">No, the first row is data</option>
                  </select>
                </label>
              ) : null}
              <div className="mb-4 flex flex-wrap items-end gap-4">
                <label className="block max-w-xs text-xs text-muted">
                  How to read the rows
                  <select className={select} value={mode} aria-label="Input mode" data-testid="mode-select" onChange={(e) => setMode(e.target.value as InputMode)}>
                    <option value="text">Text (a text column and a label)</option>
                    <option value="tabular" disabled={!(sug.feature_cols?.length)}>Tabular (feature columns and a label)</option>
                    <option value="text_tabular" disabled={!(sug.feature_cols?.length)}>Text + tabular (text with extra feature columns)</option>
                  </select>
                </label>
                <span className="rounded-full bg-subtle px-3 py-1 text-xs font-medium text-ink" data-testid="mode-label">Mode: {MODE_LABELS[mode]}</span>
              </div>
              <div className="grid gap-4 md:grid-cols-3">
                {mode !== 'tabular' ? <ColumnSelect label="Text column" value={mapping.text_col} onChange={(x) => setMapping({ ...mapping, text_col: x })} columns={columns} help={sug.reasons?.text_col} /> : null}
                <ColumnSelect label="Label column" value={mapping.label_col} onChange={(x) => setMapping({ ...mapping, label_col: x })} columns={columns} optional help={sug.reasons?.label_col ?? 'Without labels only a hygiene scan is possible.'} />
                <ColumnSelect label="Split column (optional)" value={mapping.split_col} onChange={(x) => setMapping({ ...mapping, split_col: x })} columns={columns} optional help="Marks rows as train or test." />
                <ColumnSelect label="Id column (optional)" value={mapping.id_col} onChange={(x) => setMapping({ ...mapping, id_col: x })} columns={columns} optional />
                {preferred === 'benchmark' || settings.mode === 'benchmark' ? (
                  <ColumnSelect label="True-label column (benchmark only)" value={mapping.true_label_col} onChange={(x) => { setMapping({ ...mapping, true_label_col: x }); setSettings({ ...settings, mode: x ? 'benchmark' : 'real-use' }) }} columns={columns} optional help="Only if you know the clean labels. Turns on Benchmark mode." />
                ) : null}
              </div>
              {mode !== 'text' && sug.feature_cols?.length ? (
                <div className="mt-4 text-[13px]" data-testid="feature-list">
                  <p>Features used: {(v?.validation as any)?.feature_cols?.length ? (v!.validation as any).feature_cols.join(', ') : (sug.feature_cols as string[]).join(', ')}.</p>
                  {Object.keys(sug.excluded_columns ?? {}).length ? (
                    <p className="mt-1 text-muted">Left out: {Object.entries(sug.excluded_columns as Record<string, string>).map(([c, why]) => `${c} (${why})`).join('; ')}.</p>
                  ) : null}
                  {((v?.validation as any)?.feature_notes as string[] | undefined)?.map((n) => <p key={n} className="mt-1 text-muted">{n}</p>)}
                </div>
              ) : null}
              {sug.text_join ? (
                <label className="mt-4 flex items-start gap-2 text-sm">
                  <input type="checkbox" className="mt-1 accent-[#0B2A5B]" checked={join} onChange={(e) => setJoin(e.target.checked)} />
                  <span>Join {(sug.text_join as string[]).join(' + ')} as the text. {sug.reasons?.text_join}</span>
                </label>
              ) : null}
              <div className="mt-5 overflow-auto rounded-button border border-line">
                <table className="w-full text-left text-[13px]" data-testid="preview-table">
                  <caption className="sr-only">First rows of the file</caption>
                  <thead className="bg-subtle">
                    <tr>{up.preview.columns.map((c) => <th key={c} scope="col" className="border-b border-line px-3 py-1.5 font-medium text-muted">{c}</th>)}</tr>
                  </thead>
                  <tbody>
                    {up.preview.rows.slice(0, 100).map((r, i) => (
                      <tr key={i} className="border-b border-line last:border-b-0">
                        {up.preview.columns.map((c) => <td key={c} className="max-w-md truncate px-3 py-1.5">{String((r as any)[c] ?? '')}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>

            <Card className="mb-6">
              <SectionTitle>3. Options</SectionTitle>
              <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
                <label className="block text-xs text-muted">Language
                  <select className={select} value={settings.profile} onChange={(e) => setSettings({ ...settings, profile: e.target.value as 'english' | 'multilingual' })}>
                    <option value="english">English</option>
                    <option value="multilingual">Other languages (multilingual model)</option>
                  </select>
                </label>
                <label className="block text-xs text-muted">LLM judge
                  <select className={select} value={settings.llm_provider} onChange={(e) => { setProviderTouched(true); setSettings({ ...settings, llm_provider: e.target.value as S['SettingsIn']['llm_provider'] }); setConfirmLive(false) }}>
                    <option value="mock">Mock LLM (placeholder, offline)</option>
                    <option value="none">No LLM</option>
                    <option value="groq">Groq (live, free plan, rate-limited)</option>
                    <option value="gemini">Gemini (live)</option>
                  </select>
                </label>
                <div className="block text-xs text-muted">
                  <span className="inline-flex items-center gap-1">
                    <label htmlFor="llm-selection">Which rows the LLM sees</label>
                    <InfoTooltip label="About choosing the rows the LLM sees" text={selectionHelp(evidence.data)} />
                  </span>
                  <select id="llm-selection" className={select} value={settings.llm_selection ?? 'top_b'} disabled={settings.llm_provider === 'none'} onChange={(e) => setSettings({ ...settings, llm_selection: e.target.value as 'top_b' | 'disagreement' })}>
                    <option value="top_b">Most suspicious rows in the review queue, up to the LLM budget</option>
                    <option value="disagreement">Only rows where the detection views disagree</option>
                  </select>
                </div>
                <label className="block text-xs text-muted">When the example pool is incomplete
                  <select className={select} value={settings.degraded_reference_policy} onChange={(e) => setSettings({ ...settings, degraded_reference_policy: e.target.value as 'noref' | 'human_queue' })}>
                    <option value="noref">Ask the LLM without examples</option>
                    <option value="human_queue">Send those rows to a person</option>
                  </select>
                </label>
              </div>
              <p className="mt-3 text-[13px] text-muted" data-testid="llm-selection-note">
                {settings.llm_selection === 'disagreement'
                  ? `The LLM judge only sees the few rows where the detection views disagree, up to ${Math.round((settings.budget_cap_fraction ?? 0.02) * 100)}% of rows.`
                  : `The LLM judge sees the most suspicious rows of the review queue, up to ${Math.round((settings.budget_cap_fraction ?? 0.02) * 100)}% of rows (the LLM budget).`}
              </p>
              {!providerTouched && providers.data && !groqStatus?.available && settings.llm_provider === 'mock' ? (
                <p className="mt-2 text-[13px] text-muted" data-testid="groq-preselect-note">
                  Mock LLM is preselected because Groq is not set up{groqStatus?.reason ? `: ${groqStatus.reason}` : ''}
                </p>
              ) : null}
              {liveProvider ? (
                <div className="mt-3 rounded-button border border-[#EBD3AE] bg-[#FBF3E6] p-3 text-sm" data-testid="live-confirm">
                  {providerStatus && !providerStatus.available ? (
                    <p className="text-human-text">{providerStatus.reason}</p>
                  ) : !v ? (
                    <p>Live calls are only offered once the file has been checked below.</p>
                  ) : !v.can_audit ? (
                    <p>This file cannot be audited for label errors, so no live calls would be made. See the explanation in step 4.</p>
                  ) : !hasLiveCalls ? (
                    <p>With these settings no rows would be sent to {settings.llm_provider}, so there is nothing to confirm.</p>
                  ) : (
                    <>
                      <p>{v.llm?.message ?? 'A live provider receives the text of the rows it judges.'}</p>
                      {v.llm?.day_warning ? <p className="mt-2 font-medium text-human-text" data-testid="live-day-warning">{v.llm.day_warning}</p> : null}
                      <label className="mt-2 flex items-start gap-2">
                        <input type="checkbox" className="mt-1 accent-[#0B2A5B]" checked={confirmLive} onChange={(e) => setConfirmLive(e.target.checked)} />
                        <span>I confirm: send the text of up to {fmtInt(liveCalls)} rows to {settings.llm_provider} ({fmtInt(liveCalls)} live calls).</span>
                      </label>
                    </>
                  )}
                </div>
              ) : null}
            </Card>

            <Card className="mb-6">
              <SectionTitle>4. Check and run</SectionTitle>
              {validate.isPending && !v ? <p className="text-sm text-muted">Checking the file…</p> : null}
              {validate.isError ? <Callout tone="error" title="Cannot check this file">{errorMessage(validate.error)}</Callout> : null}
              {v ? <ValidationReport v={v} onQuick={(q) => setSettings({ ...settings, quick: q })} quick={!!settings.quick} mergeVariants={mergeVariants} onMerge={setMergeVariants} /> : null}
              <div className="mt-4 flex flex-wrap items-center gap-3">
                <Button variant="primary" disabled={!canRun} onClick={() => run(false)}>Run audit</Button>
                {v && !v.can_audit && v.hygiene_only_available ? (
                  <Button variant="secondary" onClick={() => run(true)} disabled={start.isPending}>Scan for duplicates only</Button>
                ) : null}
                {v && !v.can_audit && (v.validation as any).quality_scan_available ? (
                  <Button variant="secondary" onClick={() => up && quality.mutate(up.dataset_id)} disabled={quality.isPending} data-testid="quality-scan-button">
                    {quality.isPending ? 'Scanning…' : 'Run a data-quality scan'}
                  </Button>
                ) : null}
                {v?.existing_run ? <span className="text-[13px] text-muted">An identical audit already exists; running it again reuses it.</span> : null}
              </div>
              {start.isError ? <div className="mt-3"><Callout tone="error">{errorMessage(start.error)}</Callout></div> : null}
              {quality.isError ? <div className="mt-3"><Callout tone="error" title="The scan could not run">{errorMessage(quality.error)}</Callout></div> : null}
            </Card>
            {quality.data ? <QualityScanResult q={quality.data} /> : null}
          </>
        ) : null}
      </div>
    </>
  )
}

function ValidationReport({ v, quick, onQuick, mergeVariants, onMerge }: { v: S['ValidateOut']; quick: boolean; onQuick: (q: boolean) => void; mergeVariants: boolean; onMerge: (m: boolean) => void }) {
  const val = v.validation as Record<string, any>
  const plan = v.plan as Record<string, any> | null
  const names = v.class_balance.map((c) => String(c.label))
  const total = v.class_balance.reduce((a, c) => a + Number(c.count), 0) || 1
  const issues: string[] = []
  if (val.dropped_empty_text) issues.push(`${val.dropped_empty_text} rows have no text and will be left out.`)
  if (val.dropped_missing_label) issues.push(`${val.dropped_missing_label} rows have no label and will be left out.`)
  if (val.duplicate_ids) issues.push(`${val.duplicate_ids} duplicate ids.`)
  if (val.long_texts) issues.push(`${val.long_texts} texts are longer than ${val.max_tokens} tokens and will be truncated for embedding.`)
  for (const w of (val.warnings as string[] | undefined) ?? []) if (!issues.includes(w)) issues.push(w)
  return (
    <div className="space-y-4" data-testid="validation-report">
      {v.can_audit ? (
        <p className="flex items-center gap-2 text-sm"><CheckCircle2 size={18} className="text-clear" aria-hidden="true" /> Ready: {fmtInt(val.rows_kept)} of {fmtInt(val.rows_read)} rows, {fmtInt(val.n_classes)} classes.</p>
      ) : (
        <Callout tone="error" title="This file cannot be audited yet">{v.blocking_reason}</Callout>
      )}
      {issues.map((w) => (
        <div key={w} className="flex items-start gap-2 rounded-button border border-[#EBD3AE] bg-[#FBF3E6] p-3 text-sm"><TriangleAlert size={16} className="mt-0.5 text-human-text" aria-hidden="true" /> {w}</div>
      ))}
      {(val.label_variants ?? []).length ? (
        <div className="rounded-button border border-line bg-subtle p-3 text-sm" data-testid="label-variants">
          <p className="font-medium">Some labels differ only by capital letters or spaces</p>
          <ul className="mt-1 text-[13px]">
            {(val.label_variants as { canonical: string; variants: { value: string; count: number }[] }[]).map((g) => (
              <li key={g.canonical}>
                <span className="font-medium">{g.canonical}</span> ← {g.variants.map((x) => `"${x.value}" (${fmtInt(x.count)})`).join(', ')}
              </li>
            ))}
          </ul>
          <label className="mt-2 flex items-start gap-2">
            <input type="checkbox" className="mt-1 accent-[#0B2A5B]" checked={mergeVariants} onChange={(e) => onMerge(e.target.checked)} />
            <span>Treat these spellings as one label (untick to keep them separate).</span>
          </label>
        </div>
      ) : null}
      {val.suggest_multilingual || val.language?.suggest_multilingual ? <Callout tone="info">Much of the text does not look English. Choose "Other languages" in the options above for better results.</Callout> : null}
      {Object.keys(val.rare_classes ?? {}).length ? <Callout tone="warn" title="Very small classes">{Object.entries(val.rare_classes).map(([k, n]) => `${k} (${n} rows)`).join(', ')} are too small to score; their rows stay unscored.</Callout> : null}
      {v.class_balance.length ? (
        <div>
          <div className="mb-1 text-sm font-medium">Class balance</div>
          <div className="flex h-4 overflow-hidden rounded-full" role="img" aria-label={`Class balance: ${v.class_balance.map((c) => `${c.label} ${c.count}`).join(', ')}`}>
            {v.class_balance.map((c) => <div key={String(c.label)} style={{ width: `${(Number(c.count) / total) * 100}%`, background: classColor(names, String(c.label)), borderRight: '2px solid #fff' }} />)}
          </div>
          <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[13px]">
            {v.class_balance.map((c) => <li key={String(c.label)} className="flex items-center gap-1.5"><span aria-hidden="true" className="h-2.5 w-2.5 rounded-full" style={{ background: classColor(names, String(c.label)) }} />{String(c.label)} <span className="tabular text-muted">{fmtInt(Number(c.count))}</span></li>)}
          </ul>
        </div>
      ) : null}
      {plan ? (
        <div className="rounded-button border border-line bg-subtle p-3 text-sm" data-testid="audit-plan">
          <p>{plan.message}</p>
          <p className="mt-1 text-[13px] text-muted">Estimated time at most {fmtSeconds(plan.estimated_seconds)}.</p>
          {plan.needs_choice ? (
            <label className="mt-2 flex items-start gap-2">
              <input type="checkbox" className="mt-1 accent-[#0B2A5B]" checked={quick} onChange={(e) => onQuick(e.target.checked)} />
              <span>Quick audit: use a stratified sample of {fmtInt(plan.quick_rows)} rows.</span>
            </label>
          ) : null}
        </div>
      ) : null}
      {v.llm ? <p className="text-[13px] text-muted">{v.llm.message}</p> : null}
      {!v.can_audit ? <XCircle className="hidden" /> : null}
    </div>
  )
}

function QualityScanResult({ q }: { q: S['QualityScanOut'] }) {
  const sm = q.summary as Record<string, any>
  return (
    <div data-testid="quality-result">
    <Card className="mb-6">
      <SectionTitle>Data-quality scan</SectionTitle>
      <Callout tone="info" title="This is not label-error detection">{q.disclaimer}</Callout>
      <ul className="mt-3 text-sm">
        <li>{fmtInt(sm.rows_flagged)} of {fmtInt(q.n_rows)} rows flagged.</li>
        <li>{fmtInt(sm.duplicates)} exact duplicates, {fmtInt(sm.near_duplicates)} near-duplicates.</li>
        <li>{fmtInt(sm.outlier_rows)} outlier rows, {fmtInt(sm.multivariate_outlier_rows)} unusual combinations, {fmtInt(sm.sign_anomaly_rows)} sign anomalies, {fmtInt(sm.range_anomaly_rows)} range anomalies.</li>
        {(sm.constant_columns as string[]).length ? <li>Constant columns (no information): {(sm.constant_columns as string[]).join(', ')}.</li> : null}
        {(sm.id_columns as string[]).length ? <li>ID columns (left out of the checks): {(sm.id_columns as string[]).join(', ')}.</li> : null}
      </ul>
      <div className="mt-4 overflow-auto rounded-button border border-line">
        <table className="w-full text-left text-[13px]">
          <caption className="sr-only">Column profile</caption>
          <thead className="bg-subtle"><tr>{['Column', 'Type', 'Missing', 'Unique', 'Flags'].map((h) => <th key={h} scope="col" className="border-b border-line px-3 py-1.5 font-medium text-muted">{h}</th>)}</tr></thead>
          <tbody>
            {q.profile.map((p) => (
              <tr key={String(p.column)} className="border-b border-line last:border-b-0">
                <td className="px-3 py-1.5">{String(p.column)}</td><td className="px-3 py-1.5">{String(p.type)}</td>
                <td className="px-3 py-1.5 tabular">{String(p.missing_pct)}%</td><td className="px-3 py-1.5 tabular">{fmtInt(Number(p.unique))}</td>
                <td className="px-3 py-1.5">{(p.flags as string[]).join(', ') || '-'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-4 overflow-auto rounded-button border border-line">
        <table className="w-full text-left text-[13px]" data-testid="quality-findings">
          <caption className="sr-only">Flagged rows</caption>
          <thead className="bg-subtle"><tr>{['Row', 'Id', 'Check', 'Why'].map((h) => <th key={h} scope="col" className="border-b border-line px-3 py-1.5 font-medium text-muted">{h}</th>)}</tr></thead>
          <tbody>
            {q.findings.slice(0, 50).map((f, i) => (
              <tr key={i} className="border-b border-line last:border-b-0">
                <td className="px-3 py-1.5 tabular">{String(f.row)}</td><td className="px-3 py-1.5">{String(f.id)}</td>
                <td className="px-3 py-1.5">{String(f.check).replace(/_/g, ' ')}</td><td className="px-3 py-1.5">{String(f.reason)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {q.n_findings > 50 ? <p className="mt-2 text-[13px] text-muted">Showing 50 of {fmtInt(q.n_findings)} findings; the annotated file has all of them.</p> : null}
      <div className="mt-4 flex flex-wrap gap-3">
        <a href={downloadUrl(q.annotated_url)} download><Button variant="secondary">Download annotated CSV</Button></a>
        <a href={downloadUrl(q.report_url)} target="_blank" rel="noreferrer"><Button variant="secondary">Open the HTML report</Button></a>
      </div>
      <p className="mt-2 text-[13px] text-muted">Your original file is not changed; the annotated copy adds one dq_ column per check and the reasons.</p>
    </Card>
    </div>
  )
}
