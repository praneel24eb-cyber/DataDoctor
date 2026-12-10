/**
 * Mode gating. The server is the real guard (it strips ground truth from every Real-Use
 * response); these helpers decide what the UI offers and form the second line of defence.
 */

export type Mode = 'real-use' | 'benchmark'
export const MODE_HEADER = 'x-datadoctor-mode'

export const FORBIDDEN_KEYS = new Set([
  'true_label', 'true_label_name', 'true_label_id', 'is_noisy', 'clean_label', 'noisy', 'oracle_fix', 'injected_noise',
  'true_noise_rate', 'measured_noise_rate', 'errors_found', 'precision', 'recall', 'f1', 'auroc', 'auprc',
  'per_bucket_true_noise_rate', 'true_error_rate', 'has_ground_truth', 'eta_true',
])
export const FORBIDDEN_PREFIXES = ['true_', 'oracle', 'is_noisy', 'precision_', 'recall_', 'noise_rate_', 'auroc', 'auprc', 'eta_true', 'f1_']

export function isForbiddenKey(key: string): boolean {
  return FORBIDDEN_KEYS.has(key) || FORBIDDEN_PREFIXES.some((p) => key.startsWith(p)) || key.includes('oracle')
}

/** Remove every ground-truth / oracle key at any depth (mirror of the server's strip_ground_truth). */
export function stripGroundTruth<T>(value: T): T {
  if (Array.isArray(value)) return value.map((v) => stripGroundTruth(v)) as T
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (!isForbiddenKey(k)) out[k] = stripGroundTruth(v)
    }
    return out as T
  }
  return value
}

/** Paths of forbidden keys in a payload (empty = clean). Used by tests and the dev-mode guard. */
export function findGroundTruth(value: unknown, path = ''): string[] {
  if (Array.isArray(value)) return value.flatMap((v, i) => findGroundTruth(v, `${path}[${i}]`))
  if (value && typeof value === 'object') {
    return Object.entries(value as Record<string, unknown>).flatMap(([k, v]) => [
      ...(isForbiddenKey(k) ? [`${path}.${k}`] : []),
      ...findGroundTruth(v, `${path}.${k}`),
    ])
  }
  return []
}

/**
 * The mode the user sees. A Real-Use run is always Real-Use; a Benchmark run is shown in the
 * mode the user prefers. A client can always ask for less (Real-Use), never for more.
 */
export function effectiveMode(runMode: Mode | null | undefined, preferred: Mode): Mode {
  if (runMode === 'real-use') return 'real-use'
  return preferred
}

export function canSwitchMode(runMode: Mode | null | undefined): boolean {
  return runMode === 'benchmark'
}

/** Pages and widgets that only make sense with ground truth. */
export function showsGroundTruth(mode: Mode): boolean {
  return mode === 'benchmark'
}
