import type { components } from './types'
import { MODE_HEADER } from '../lib/mode'
import { useUi } from '../state/ui'

export type S = components['schemas']

/** A failed API call, with a message that is safe to show to the user. */
export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
    this.name = 'ApiError'
  }
}

export const OFFLINE_MESSAGE =
  'Cannot reach the DataDoctor server. Check that `datadoctor serve` is still running, then try again.'

type QueryValue = string | number | boolean | null | undefined
export type Query = Record<string, QueryValue>

export function buildUrl(path: string, query?: Query): string {
  const params = new URLSearchParams()
  for (const [k, v] of Object.entries(query ?? {})) {
    if (v !== undefined && v !== null && v !== '') params.set(k, String(v))
  }
  const qs = params.toString()
  return qs ? `${path}?${qs}` : path
}

/** Headers every request carries: the Real-Use view preference, so the server strips ground truth. */
export function modeHeaders(): Record<string, string> {
  return useUi.getState().preferredMode === 'real-use' ? { [MODE_HEADER]: 'real-use' } : {}
}

function friendly(status: number, detail: unknown): string {
  if (typeof detail === 'string' && detail.trim()) return detail
  if (status === 404) return 'This item was not found. It may have been removed; go back to Home and pick a dataset.'
  if (status >= 500) return 'Something went wrong on the DataDoctor server. The details are in the server log.'
  return 'The request could not be completed.'
}

export async function request<T>(
  path: string,
  opts: { method?: string; query?: Query; body?: unknown; form?: FormData; signal?: AbortSignal } = {},
): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json', ...modeHeaders() }
  let body: BodyInit | undefined
  if (opts.form) body = opts.form
  else if (opts.body !== undefined) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(opts.body)
  }
  let res: Response
  try {
    res = await fetch(buildUrl(path, opts.query), { method: opts.method ?? 'GET', headers, body, signal: opts.signal })
  } catch (err) {
    if ((err as Error)?.name === 'AbortError') throw err
    throw new ApiError(0, OFFLINE_MESSAGE)
  }
  const text = await res.text()
  let data: unknown = null
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = text
    }
  }
  if (!res.ok) {
    const detail = data && typeof data === 'object' ? (data as { detail?: unknown }).detail : undefined
    throw new ApiError(res.status, friendly(res.status, detail))
  }
  return data as T
}

/** A same-origin URL for a file download, carrying the Real-Use view flag. */
export function downloadUrl(path: string, query?: Query): string {
  const mode = useUi.getState().preferredMode === 'real-use' ? { mode: 'real-use' } : {}
  return buildUrl(path, { ...query, ...mode })
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message
  return 'Something unexpected happened. Reload the page; if it keeps happening, check the server log.'
}
