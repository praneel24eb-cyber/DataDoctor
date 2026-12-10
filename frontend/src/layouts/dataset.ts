import { useOutletContext, useParams } from 'react-router-dom'
import type { S } from '../api/client'
import { effectiveMode, type Mode } from '../lib/mode'
import { useUi } from '../state/ui'

export interface DatasetContext {
  ds: string
  summary: S['Summary']
  /** The mode the user sees: Real-Use whenever the run is Real-Use or the user chose the Real-Use view. */
  mode: Mode
}

export function useDataset(): DatasetContext {
  return useOutletContext<DatasetContext>()
}

export function useDsParam(): string | undefined {
  return useParams().ds
}

export function useViewMode(runMode: Mode | null | undefined): Mode {
  const preferred = useUi((s) => s.preferredMode)
  return effectiveMode(runMode, preferred)
}
