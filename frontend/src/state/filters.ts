import { useCallback, useMemo } from 'react'
import { useSearchParams } from 'react-router-dom'

/** Global filters (brief A4). They live in the URL query string (A8) and carry across pages. */
export const FILTER_KEYS = ['class', 'split', 'bucket', 'decision', 'min_u', 'max_u', 'q'] as const
export type FilterKey = (typeof FILTER_KEYS)[number]
export type Filters = Partial<Record<FilterKey, string>>

export function readFilters(params: URLSearchParams): Filters {
  const out: Filters = {}
  for (const k of FILTER_KEYS) {
    const v = params.get(k)
    if (v) out[k] = v
  }
  return out
}

/** The filter part of a query string, for links that keep the user's filters. */
export function filterQuery(params: URLSearchParams): string {
  const keep = new URLSearchParams()
  for (const k of FILTER_KEYS) {
    const v = params.get(k)
    if (v) keep.set(k, v)
  }
  const s = keep.toString()
  return s ? `?${s}` : ''
}

export function useFilters() {
  const [params, setParams] = useSearchParams()
  const filters = useMemo(() => readFilters(params), [params])
  const setFilter = useCallback(
    (key: FilterKey, value: string | null) => {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev)
          if (value) next.set(key, value)
          else next.delete(key)
          next.delete('page')
          return next
        },
        { replace: true },
      )
    },
    [setParams],
  )
  const clear = useCallback(() => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        for (const k of FILTER_KEYS) next.delete(k)
        next.delete('page')
        return next
      },
      { replace: true },
    )
  }, [setParams])
  const active = Object.keys(filters).length > 0
  return { filters, setFilter, clear, active }
}

/** Any other URL-held value (tab, page, sort, order, selection). */
export function useUrlParam(key: string, fallback = ''): [string, (v: string | null, replace?: boolean) => void] {
  const [params, setParams] = useSearchParams()
  const value = params.get(key) ?? fallback
  const set = useCallback(
    (v: string | null, replace = true) =>
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev)
          if (v === null || v === '') next.delete(key)
          else next.set(key, v)
          return next
        },
        { replace },
      ),
    [key, setParams],
  )
  return [value, set]
}
