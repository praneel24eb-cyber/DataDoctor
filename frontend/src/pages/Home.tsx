import { Play, RotateCcw, UploadCloud } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { useConfig, useResetDemo, useSessions } from '../api/hooks'
import { Button } from '../components/Button'
import { Card, SectionTitle } from '../components/Card'
import { EmptyState } from '../components/EmptyState'
import { QueryBoundary } from '../components/QueryBoundary'
import { Skeleton } from '../components/Skeleton'
import { fmtDateTime, fmtInt } from '../lib/format'
import { PageHeader } from '../components/PageHeader'
import { PipelineDiagram } from '../components/PipelineDiagram'

const STEPS = [
  { n: 1, title: 'Upload', text: 'Bring any CSV, spreadsheet or text file with a text column and a label column.' },
  { n: 2, title: 'Detect', text: 'Three independent checks rank every label by how likely it is to be wrong.' },
  { n: 3, title: 'Review and export', text: 'Look at the suspects, accept or change labels, and export a corrected dataset.' },
]

export default function Home() {
  const config = useConfig()
  const sessions = useSessions()
  const reset = useResetDemo()
  const nav = useNavigate()
  const demos = config.data?.demos ?? []
  const main = demos.find((d) => d.is_default) ?? demos[0]
  return (
    <>
      <PageHeader
        title="Find the labels in your data that are probably wrong"
        description="DataDoctor checks every label in a text dataset with three independent methods, asks an LLM only about the unclear cases, and leaves the final decision to you."
      />
      <Card className="mb-6">
        <div className="flex flex-wrap items-center gap-3">
          {config.isPending ? (
            <Skeleton className="h-10 w-48" />
          ) : main ? (
            <Button variant="primary" onClick={() => nav(`/d/${encodeURIComponent(main.ds)}/overview`)}>
              <Play size={16} aria-hidden="true" /> Load demo audit
            </Button>
          ) : null}
          <Link to="/intake">
            <Button variant="secondary">
              <UploadCloud size={16} aria-hidden="true" /> Upload my dataset
            </Button>
          </Link>
        </div>
        {main ? (
          <p className="mt-3 text-sm text-muted" data-testid="demo-description">
            {main.title}: {fmtInt(main.n_rows)} rows.{' '}
            {main.dev_data ? 'This is generated development data, not a real benchmark result.' : 'A prebuilt audit you can explore offline.'}
          </p>
        ) : config.isSuccess ? (
          <p className="mt-3 text-sm text-muted">No prebuilt demo was found on this machine. Upload a file to run your own audit.</p>
        ) : null}
      </Card>

      <section aria-label="How it works" className="mb-6 grid gap-4 md:grid-cols-3">
        {STEPS.map((s) => (
          <div key={s.n} className="rounded-card border border-line bg-card p-5 shadow-card">
            <div className="flex items-center gap-2">
              <span className="flex h-6 w-6 items-center justify-center rounded-full bg-navy text-xs font-semibold text-white">{s.n}</span>
              <h2 className="text-base font-semibold">{s.title}</h2>
            </div>
            <p className="mt-2 text-sm text-muted">{s.text}</p>
          </div>
        ))}
      </section>

      <Card className="mb-6">
        <SectionTitle>The pipeline</SectionTitle>
        <PipelineDiagram />
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <SectionTitle>Recent sessions</SectionTitle>
          <QueryBoundary query={sessions} skeleton={<Skeleton className="h-24 w-full" />}>
            {(page) =>
              page.items.length === 0 ? (
                <EmptyState title="No sessions yet">Audits you run on your own files appear here, so you can resume them.</EmptyState>
              ) : (
                <ul className="divide-y divide-line">
                  {page.items.map((s) => (
                    <li key={s.ds} className="flex items-center justify-between gap-3 py-2.5">
                      <div className="min-w-0">
                        <div className="truncate text-sm font-medium">{s.file_name ?? s.dataset_name}</div>
                        <div className="text-xs text-muted">
                          {fmtDateTime(s.created_at)} · {fmtInt(s.n_rows)} rows · {s.kind === 'audit' ? `${s.n_classes} classes` : 'hygiene scan'}
                        </div>
                      </div>
                      <Link to={`/d/${encodeURIComponent(s.ds)}/overview`}>
                        <Button size="sm" variant="secondary">Resume</Button>
                      </Link>
                    </li>
                  ))}
                </ul>
              )
            }
          </QueryBoundary>
        </Card>
        <Card>
          <SectionTitle>Demo datasets</SectionTitle>
          {demos.length === 0 ? (
            <p className="text-sm text-muted">None found.</p>
          ) : (
            <ul className="divide-y divide-line">
              {demos.map((d) => (
                <li key={d.ds} className="flex items-center justify-between gap-3 py-2.5">
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium">{d.title}</div>
                    <div className="text-xs text-muted">{fmtInt(d.n_rows)} rows{d.dev_data ? ' · development data (synthetic)' : ''}</div>
                  </div>
                  <div className="flex gap-2">
                    <Link to={`/d/${encodeURIComponent(d.ds)}/overview`}>
                      <Button size="sm" variant="secondary">Open</Button>
                    </Link>
                    <Button size="sm" variant="ghost" aria-label={`Reset ${d.title}`} title="Clear the review decisions made on this demo" onClick={() => reset.mutate(d.ds)} disabled={reset.isPending}>
                      <RotateCcw size={14} aria-hidden="true" /> Reset
                    </Button>
                  </div>
                </li>
              ))}
            </ul>
          )}
          <p className="mt-3 text-xs text-muted">DataDoctor {config.data?.version ?? ''}. Everything runs on this computer; no data is uploaded anywhere.</p>
        </Card>
      </div>
    </>
  )
}
