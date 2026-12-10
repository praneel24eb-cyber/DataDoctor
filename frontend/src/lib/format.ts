/** Number and text formatters (tabular, locale-stable). */

const intFmt = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 })

export function fmtInt(value: number | null | undefined): string {
  return value === null || value === undefined || Number.isNaN(value) ? '–' : intFmt.format(Math.round(value))
}

/** 0.1234 -> "12.3%". */
export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '–'
  return `${(value * 100).toFixed(digits)}%`
}

/** A score or percentile in [0, 1]: "0.91". */
export function fmtScore(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '–'
  return value.toFixed(digits)
}

export function fmtUsd(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '–'
  return value < 0.01 && value > 0 ? '< $0.01' : `$${value.toFixed(2)}`
}

export function fmtBytes(n: number | null | undefined): string {
  if (n === null || n === undefined) return '–'
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / (1024 * 1024)).toFixed(1)} MB`
}

export function fmtSeconds(s: number | null | undefined): string {
  if (s === null || s === undefined || Number.isNaN(s)) return '–'
  if (s < 60) return `${Math.max(0, Math.round(s))} s`
  const m = Math.floor(s / 60)
  const r = Math.round(s - m * 60)
  return r ? `${m} min ${r} s` : `${m} min`
}

/** ISO timestamp -> "2026-12-10 12:23" (local time). */
export function fmtDateTime(iso: string | null | undefined): string {
  if (!iso) return '–'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return '–'
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

export function shortHash(hash: string | null | undefined, n = 8): string {
  return hash ? hash.slice(0, n) : '–'
}

export function truncate(text: string, n: number): string {
  return text.length <= n ? text : `${text.slice(0, n - 1)}…`
}

/** "human_queue" -> "Human queue". */
export function humanize(key: string): string {
  const s = key.replace(/_/g, ' ').trim()
  return s.charAt(0).toUpperCase() + s.slice(1)
}
