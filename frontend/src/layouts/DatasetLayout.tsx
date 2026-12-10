import { useEffect } from 'react'
import { Navigate, Outlet, useLocation, useParams } from 'react-router-dom'
import { useSummary } from '../api/hooks'
import { ApiError } from '../api/client'
import { Callout, DevDataBanner, ModeBanner } from '../components/Banners'
import { Button } from '../components/Button'
import { EmptyState } from '../components/EmptyState'
import { KpiRowSkeleton } from '../components/Skeleton'
import { effectiveMode } from '../lib/mode'
import { useUi } from '../state/ui'
import { Link } from 'react-router-dom'
import { Shell } from './Shell'

/** Wraps every /d/:ds/... page: loads the run summary once, shows the banners, hands it down as outlet context. */
export function DatasetLayout() {
  const { ds = '' } = useParams()
  const { pathname } = useLocation()
  const preferred = useUi((s) => s.preferredMode)
  const setLastDs = useUi((s) => s.setLastDs)
  const q = useSummary(ds)
  const summary = q.data
  const mode = effectiveMode(summary?.mode, preferred)

  useEffect(() => {
    if (summary) setLastDs(ds)
  }, [summary, ds, setLastDs])

  if (pathname === `/d/${encodeURIComponent(ds)}` || pathname === `/d/${encodeURIComponent(ds)}/`) {
    return <Navigate to={`/d/${encodeURIComponent(ds)}/overview`} replace />
  }

  let body
  if (q.isPending) body = <KpiRowSkeleton />
  else if (q.isError) {
    const notFound = q.error instanceof ApiError && q.error.status === 404
    body = (
      <EmptyState
        title={notFound ? 'This dataset is not available' : 'Could not open this dataset'}
        action={
          <Link to="/">
            <Button variant="primary">Go to Home</Button>
          </Link>
        }
      >
        {(q.error as Error).message}
      </EmptyState>
    )
  } else {
    body = (
      <>
        {summary!.kind !== 'audit' ? (
          <div className="mb-4">
            <Callout tone="info" title="Hygiene-only scan">
              This file had no labels, so only Data Hygiene and Export are available.
            </Callout>
          </div>
        ) : null}
        <Outlet context={{ ds, summary: summary!, mode }} />
      </>
    )
  }
  return (
    <Shell summary={summary} mode={mode} banners={summary?.dev_data ? <DevDataBanner text={summary.banner ?? undefined} /> : null}>
      {body}
    </Shell>
  )
}

/** Pages that are not about one dataset. `modeAware` shows the mode strip (Research Results only). */
export function PlainLayout({ children, modeAware = false }: { children: React.ReactNode; modeAware?: boolean }) {
  const preferred = useUi((s) => s.preferredMode)
  return <Shell mode={modeAware ? preferred : undefined}>{children}</Shell>
}

export { ModeBanner }
