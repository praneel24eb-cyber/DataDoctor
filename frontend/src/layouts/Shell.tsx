import type { ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import type { S } from '../api/client'
import { ModeBanner } from '../components/Banners'
import { ErrorBoundary } from '../components/ErrorBoundary'
import { Toaster } from '../components/Toaster'
import type { Mode } from '../lib/mode'
import { Sidebar } from './Sidebar'
import { TopBar } from './TopBar'

/** Sidebar, top bar, banners and a content area up to 1400 px wide (brief D1). */
export function Shell({ summary, mode, banners, children }: { summary?: S['Summary']; mode?: Mode; banners?: ReactNode; children: ReactNode }) {
  const { pathname } = useLocation()
  return (
    <div className="flex h-full">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:m-2 focus:rounded-button focus:bg-white focus:px-3 focus:py-2">
        Skip to content
      </a>
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar summary={summary} mode={mode} />
        {mode ? <ModeBanner mode={mode} /> : null}
        {banners}
        <main id="main" tabIndex={0} className="flex-1 overflow-y-auto px-6 py-6 focus-visible:outline-offset-[-3px]">
          <div className="mx-auto max-w-[1400px]">
            <ErrorBoundary resetKey={pathname}>{children}</ErrorBoundary>
          </div>
        </main>
      </div>
      <Toaster />
    </div>
  )
}
