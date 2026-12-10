import { Download, FileText } from 'lucide-react'
import { useState } from 'react'
import { downloadUrl } from '../api/client'
import type { S } from '../api/client'
import { useExport, useExportPreview, useFiles, useReport } from '../api/hooks'
import { Callout } from '../components/Banners'
import { Button } from '../components/Button'
import { Card, SectionTitle } from '../components/Card'
import { KpiCard, KpiRow } from '../components/KpiCard'
import { PageHeader } from '../components/PageHeader'
import { QueryBoundary } from '../components/QueryBoundary'
import { Skeleton } from '../components/Skeleton'
import { useDataset } from '../layouts/dataset'
import { fmtBytes, fmtInt } from '../lib/format'

type Policy = S['ExportIn']['policy']
const POLICIES: { value: NonNullable<Policy>; title: string; text: string }[] = [
  { value: 'reviewed_only', title: 'Reviewed only (recommended)', text: 'Only labels you decided change. Nothing is changed automatically.' },
  { value: 'reviewed_plus_llm_accepted', title: 'Reviewed, plus the LLM judge\'s suggestions', text: 'Also applies the LLM judge\'s different label on rows it judged. Your own decisions always win.' },
  { value: 'reviewed_plus_auto_flag', title: 'Reviewed, plus auto-flagged suggestions', text: 'Also applies the suggested label on auto-flagged rows. Your own decisions always win.' },
]

export default function ExportPage() {
  const { ds, summary, mode } = useDataset()
  const [policy, setPolicy] = useState<NonNullable<Policy>>('reviewed_only')
  const [dropDup, setDropDup] = useState(false)
  const [dropLeak, setDropLeak] = useState(false)
  const body: S['ExportIn'] = { policy, drop_exact_duplicates: dropDup, drop_test_leakage: dropLeak }
  const isAudit = summary.kind === 'audit'
  const preview = useExportPreview(ds, body)
  const files = useFiles(ds)
  const doExport = useExport(ds)
  const report = useReport(ds)
  const remaining = (summary.review.flagged ?? 0) - (summary.review.flagged_reviewed ?? 0)
  const q = { policy, drop_exact_duplicates: dropDup, drop_test_leakage: dropLeak }
  const links = [
    { name: 'Corrected dataset (CSV)', href: downloadUrl(`/api/${encodeURIComponent(ds)}/export`, { ...q, format: 'csv' }) },
    { name: 'Corrected dataset (your input\'s own format)', href: downloadUrl(`/api/${encodeURIComponent(ds)}/export`, { ...q, format: 'input' }) },
    { name: 'Corrected dataset (Parquet)', href: downloadUrl(`/api/${encodeURIComponent(ds)}/export`, { ...q, format: 'parquet' }) },
  ]
  const fileHref = (name: string) => downloadUrl(`/api/${encodeURIComponent(ds)}/files/${name}`)

  return (
    <>
      <PageHeader title="Export and Reports" description="Download the corrected dataset, the audit log and a report you can share. Your original file is never changed." />
      {!isAudit ? (
        <Callout tone="info" title="Hygiene-only scan">There are no labels to correct. The hygiene table and the report are available below.</Callout>
      ) : (
        <div className="grid gap-6 lg:grid-cols-5">
          <div className="space-y-6 lg:col-span-3">
            <Card>
              <SectionTitle>What to change</SectionTitle>
              <fieldset>
                <legend className="sr-only">Export policy</legend>
                <div className="space-y-3">
                  {POLICIES.map((p) => (
                    <label key={p.value} className="flex cursor-pointer gap-3 rounded-button border border-line p-3 has-[:checked]:border-navy has-[:checked]:bg-[#F3F6FB]">
                      <input type="radio" name="policy" className="mt-1 accent-[#0B2A5B]" checked={policy === p.value} onChange={() => setPolicy(p.value)} />
                      <span><span className="block font-medium">{p.title}</span><span className="text-[13px] text-muted">{p.text}</span></span>
                    </label>
                  ))}
                </div>
              </fieldset>
              <fieldset className="mt-4 space-y-2">
                <legend className="mb-1 text-sm font-medium">Also remove (optional)</legend>
                <label className="flex items-center gap-2 text-sm"><input type="checkbox" className="accent-[#0B2A5B]" checked={dropDup} onChange={(e) => setDropDup(e.target.checked)} /> Later exact duplicates within a split (the first copy is kept)</label>
                <label className="flex items-center gap-2 text-sm"><input type="checkbox" className="accent-[#0B2A5B]" checked={dropLeak} onChange={(e) => setDropLeak(e.target.checked)} /> Test rows that duplicate a training row</label>
              </fieldset>
            </Card>
            <Card>
              <SectionTitle>Preview</SectionTitle>
              <QueryBoundary query={preview} skeleton={<Skeleton className="h-40 w-full" />}>
                {(p) => (
                  <div className="space-y-4" data-testid="export-preview">
                    <KpiRow>
                      <KpiCard label="Rows exported" value={fmtInt(p.rows_exported)} note={`of ${fmtInt(p.rows_in_run)}`} />
                      <KpiCard label="Labels changed" tone="llm" value={fmtInt(p.rows_changed)} note={Object.entries(p.changed_by_source).map(([k, v]) => `${v} ${k.replace(/_/g, ' ')}`).join(', ') || 'none yet'} />
                      <KpiCard label="Rows removed" value={fmtInt(p.rows_dropped)} />
                      <KpiCard label="Unreviewed flagged rows" tone="human" value={fmtInt(Math.max(0, remaining))} />
                    </KpiRow>
                    {remaining > 0 ? <Callout tone="warn">{fmtInt(remaining)} flagged rows have no decision yet. Under the chosen policy they keep their original label unless it applies automatically.</Callout> : null}
                    {p.mock_llm_suggestions_applied ? <Callout tone="warn" title="Mock LLM (placeholder)">This policy applies suggestions from the mock LLM. They are placeholders, not real judgements.</Callout> : null}
                    <table className="w-full text-left text-[13px]">
                      <caption className="sr-only">Label distribution before and after</caption>
                      <thead><tr className="text-muted"><th className="py-1 font-medium">Label</th><th className="py-1 text-right font-medium">Before</th><th className="py-1 text-right font-medium">After</th><th className="py-1 text-right font-medium">Change</th></tr></thead>
                      <tbody>
                        {p.label_distribution.map((r) => (
                          <tr key={String(r.label)} className="border-t border-line">
                            <td className="py-1">{String(r.label)}</td>
                            <td className="tabular py-1 text-right">{fmtInt(Number(r.before))}</td>
                            <td className="tabular py-1 text-right">{fmtInt(Number(r.after))}</td>
                            <td className="tabular py-1 text-right text-muted">{Number(r.delta) > 0 ? '+' : ''}{fmtInt(Number(r.delta))}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </QueryBoundary>
            </Card>
          </div>
          <div className="space-y-6 lg:col-span-2">
            <Card>
              <SectionTitle>Download</SectionTitle>
              <p className="mb-3 text-[13px] text-muted">Each download writes the files for the settings on the left, then sends one of them.</p>
              <ul className="space-y-2">
                {links.map((l) => (
                  <li key={l.name}>
                    <a href={l.href} download className="inline-flex w-full items-center gap-2 rounded-button border border-navy px-4 py-2 text-sm font-medium text-navy hover:bg-subtle">
                      <Download size={16} aria-hidden="true" /> {l.name}
                    </a>
                  </li>
                ))}
              </ul>
              <Button className="mt-3 w-full" variant="secondary" onClick={() => doExport.mutate(body)} disabled={doExport.isPending}>
                Write all export files
              </Button>
              {doExport.data?.warnings.map((w) => <p key={w} className="mt-2 text-[13px] text-human-text">{w}</p>)}
            </Card>
          </div>
        </div>
      )}
      <Card className="mt-6">
        <SectionTitle>Reports and files</SectionTitle>
        <div className="mb-3 flex flex-wrap gap-2">
          <Button variant="primary" onClick={() => report.mutate()} disabled={report.isPending}><FileText size={16} aria-hidden="true" /> Build audit report</Button>
          {report.data ? (
            <>
              <a className="inline-flex items-center rounded-button border border-navy px-4 py-2 text-sm font-medium text-navy hover:bg-subtle" href={downloadUrl(report.data.html_url)} target="_blank" rel="noreferrer">Open report (HTML)</a>
              <a className="inline-flex items-center rounded-button border border-navy px-4 py-2 text-sm font-medium text-navy hover:bg-subtle" href={downloadUrl(report.data.md_url)} download>Download report (Markdown)</a>
            </>
          ) : null}
        </div>
        {mode === 'real-use' && summary.mode === 'benchmark' ? <p className="mb-3 text-[13px] text-muted">In the Real-Use view the report leaves out every ground-truth figure.</p> : null}
        <QueryBoundary query={files} skeleton={<Skeleton className="h-16 w-full" />}>
          {(list) => list.length === 0 ? <p className="text-sm text-muted">No files yet. Write the export files or build the report.</p> : (
            <ul className="divide-y divide-line text-sm" data-testid="file-list">
              {list.map((f) => (
                <li key={f.name} className="flex items-center justify-between py-2">
                  <a className="text-blue hover:underline" href={fileHref(f.name)} download={!f.name.endsWith('.html')}>{f.name}</a>
                  <span className="tabular text-muted">{fmtBytes(f.size)}</span>
                </li>
              ))}
            </ul>
          )}
        </QueryBoundary>
      </Card>
    </>
  )
}
