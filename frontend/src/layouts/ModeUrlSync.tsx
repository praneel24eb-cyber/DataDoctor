import { useEffect } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useUi } from '../state/ui'

/** Keeps `?mode=real-use` in the address bar in step with the chosen view (Benchmark is the default and leaves no parameter). */
export function ModeUrlSync() {
  const [params, setParams] = useSearchParams()
  const mode = useUi((s) => s.preferredMode)
  useEffect(() => {
    const want = mode === 'real-use' ? 'real-use' : null
    if (params.get('mode') === want) return
    const next = new URLSearchParams(params)
    if (want) next.set('mode', want)
    else next.delete('mode')
    setParams(next, { replace: true })
  }, [mode, params, setParams])
  return null
}
