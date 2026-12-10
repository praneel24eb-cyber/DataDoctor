import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Mode } from '../lib/mode'

export type Density = 'compact' | 'comfortable'

interface UiState {
  /** View preference for Benchmark runs. A Real-Use run is always shown as Real-Use. */
  preferredMode: Mode
  reviewer: string
  density: Density
  /** The dataset last opened, so sidebar links keep working outside a dataset page. */
  lastDs: string | null
  setLastDs: (ds: string | null) => void
  setPreferredMode: (mode: Mode) => void
  setReviewer: (name: string) => void
  setDensity: (d: Density) => void
}

/** UI preferences kept in local storage (brief A8). Filters and selection live in the URL. */
export const useUi = create<UiState>()(
  persist(
    (set) => ({
      preferredMode: 'benchmark',
      reviewer: '',
      density: 'compact',
      lastDs: null,
      setLastDs: (lastDs) => set({ lastDs }),
      setPreferredMode: (preferredMode) => set({ preferredMode }),
      setReviewer: (reviewer) => set({ reviewer: reviewer.slice(0, 60) }),
      setDensity: (density) => set({ density }),
    }),
    { name: 'datadoctor-ui', version: 1 },
  ),
)

/**
 * The view (Real-Use or Benchmark) lives in the URL as `?mode=real-use` (brief A8), so it survives a reload
 * and can be shared. Called once before the first render, so no request is made in the wrong view.
 */
export function initModeFromUrl(search: string = window.location.search): void {
  const m = new URLSearchParams(search).get('mode')
  if (m === 'real-use' || m === 'benchmark') useUi.setState({ preferredMode: m })
}
