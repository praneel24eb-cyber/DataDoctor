/** TanStack Query hooks: the single data layer of the app (brief C2). */
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { request, type Query, type S } from './client'
import { useUi } from '../state/ui'
import type { Filters } from '../state/filters'
import { toast } from '../state/toast'

const enc = encodeURIComponent

/** The view mode is part of every key, so switching to Real-Use never shows cached Benchmark data. */
function useModeKey() {
  return useUi((s) => s.preferredMode)
}

function useGet<T>(key: readonly unknown[], path: string | null, query?: Query, opts: { keepPrevious?: boolean; refetchMs?: number } = {}) {
  const mode = useModeKey()
  return useQuery<T>({
    queryKey: [mode, ...key, query ?? {}],
    queryFn: ({ signal }) => request<T>(path as string, { query, signal }),
    enabled: path !== null,
    placeholderData: opts.keepPrevious ? keepPreviousData : undefined,
    refetchInterval: opts.refetchMs,
  })
}

// --- system ------------------------------------------------------------------------------------

export const useConfig = () => useGet<S['AppConfig']>(['config'], '/api/config')
export const useDemos = () => useGet<S['DemoList']>(['demos'], '/api/demo')
export const useSessions = () => useGet<S['Page_SessionInfo_']>(['sessions'], '/api/sessions', { page_size: 20 })
export const useProviders = () => useGet<S['ProviderList']>(['providers'], '/api/llm/providers')
export const useRoutingEvidence = () => useGet<S['RoutingEvidence']>(['routing-evidence'], '/api/llm/routing-evidence')

export function useResetDemo() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (name: string) => request<S['DemoInfo']>(`/api/demo/${enc(name)}/reset`, { method: 'POST' }),
    onSuccess: () => {
      qc.invalidateQueries()
      toast.success('Demo reset', 'All review decisions on the demo were cleared.')
    },
  })
}

// --- overview ----------------------------------------------------------------------------------

export const useSummary = (ds: string | undefined, filters: Filters = {}) =>
  useGet<S['Summary']>(['summary', ds], ds ? `/api/${enc(ds)}/summary` : null, filters, { keepPrevious: true })
export const useDistributions = (ds: string, filters: Filters = {}) =>
  useGet<S['Distributions']>(['distributions', ds], `/api/${enc(ds)}/distributions`, filters, { keepPrevious: true })
export const useConfusions = (ds: string, filters: Filters = {}) =>
  useGet<S['Confusions']>(['confusions', ds], `/api/${enc(ds)}/confusions`, filters, { keepPrevious: true })

// --- hygiene -----------------------------------------------------------------------------------

export const useHygieneSummary = (ds: string) =>
  useGet<S['HygieneSummary']>(['hygiene-summary', ds], `/api/${enc(ds)}/hygiene/summary`)
export const useHygieneIssues = (ds: string, query: Query) =>
  useGet<S['Page_HygieneIssue_']>(['hygiene-issues', ds], `/api/${enc(ds)}/hygiene/issues`, query, { keepPrevious: true })
export const useHygieneGroup = (ds: string, groupId: number | null) =>
  useGet<S['HygieneGroup']>(['hygiene-group', ds, groupId], groupId === null ? null : `/api/${enc(ds)}/hygiene/groups/${groupId}`)

// --- views, routing, llm -----------------------------------------------------------------------

export const useCorrelations = (ds: string, filters: Filters = {}) =>
  useGet<S['Correlations']>(['correlations', ds], `/api/${enc(ds)}/views/correlations`, filters)
export const useRoutingSummary = (ds: string) =>
  useGet<S['RoutingSummary']>(['routing-summary', ds], `/api/${enc(ds)}/routing/summary`)
export const useRoutingScatter = (ds: string, filters: Filters = {}) =>
  useGet<S['ScatterOut']>(['routing-scatter', ds], `/api/${enc(ds)}/routing/scatter`, filters, { keepPrevious: true })
export const useLlmUsage = (ds: string) => useGet<S['LLMUsage']>(['llm-usage', ds], `/api/${enc(ds)}/llm/usage`)
export const useLlmOutcomes = (ds: string) => useGet<S['LLMOutcomes']>(['llm-outcomes', ds], `/api/${enc(ds)}/llm/outcomes`)
export const useReferencePool = (ds: string) =>
  useGet<S['ReferencePool']>(['reference-pool', ds], `/api/${enc(ds)}/llm/reference-pool`)
export const useLivePlan = (ds: string, provider: string | null) =>
  useGet<S['LivePlanOut']>(['live-plan', ds, provider], provider ? `/api/${enc(ds)}/llm/plan` : null, { provider })

// --- review ------------------------------------------------------------------------------------

export const useQueue = (ds: string, query: Query) =>
  useGet<S['QueuePage']>(['queue', ds], `/api/${enc(ds)}/queue`, query, { keepPrevious: true })
export const useQueuePosition = (ds: string, sampleId: number | null, query: Query) =>
  useGet<S['QueuePosition']>(
    ['queue-position', ds, sampleId],
    sampleId === null ? null : `/api/${enc(ds)}/queue/position`,
    { ...query, sample_id: sampleId ?? undefined },
  )
export const useSample = (ds: string, sampleId: number | null) =>
  useGet<S['Sample']>(['sample', ds, sampleId], sampleId === null ? null : `/api/${enc(ds)}/samples/${sampleId}`)
export const useEmbeddingMap = (ds: string, filters: Filters = {}) =>
  useGet<S['EmbeddingMap']>(['embedding-map', ds], `/api/${enc(ds)}/embedding-map`, filters, { keepPrevious: true })
export const useDecisions = (ds: string, query: Query = {}) =>
  useGet<S['DecisionPage']>(['decisions', ds], `/api/${enc(ds)}/decisions`, query, { keepPrevious: true })

function newRequestId(): string {
  const c = globalThis.crypto
  return c && 'randomUUID' in c ? c.randomUUID() : `r${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`
}

/** Record a decision with an optimistic update of the queue and the sample (brief C6). */
export function useAddDecision(ds: string) {
  const qc = useQueryClient()
  const mode = useModeKey()
  return useMutation({
    // One click = one request id, so a retry or double submit is recorded once by the server.
    mutationFn: (body: S['DecisionIn']) =>
      request<S['DecisionRecord']>(`/api/${enc(ds)}/decisions`, { method: 'POST', body: { ...body, request_id: body.request_id ?? newRequestId() } }),
    onMutate: async (body) => {
      await qc.cancelQueries({ queryKey: [mode, 'queue', ds] })
      const status =
        body.decision === 'confirm_original'
          ? 'confirmed'
          : body.decision === 'dismiss'
            ? 'dismissed'
            : body.decision === 'skip'
              ? 'skipped'
              : 'changed'
      const snapshots = qc.getQueriesData<S['QueuePage']>({ queryKey: [mode, 'queue', ds] })
      for (const [key, page] of snapshots) {
        if (!page) continue
        qc.setQueryData<S['QueuePage']>(key, {
          ...page,
          items: page.items.map((i) => (i.sample_id === body.sample_id ? { ...i, decision_status: status } : i)),
        })
      }
      return { snapshots }
    },
    onError: (err, _body, ctx) => {
      for (const [key, page] of ctx?.snapshots ?? []) qc.setQueryData(key, page)
      toast.error('Decision not saved', (err as Error).message)
    },
    onSuccess: (rec) => {
      toast.success('Decision saved', `Sample ${rec.sample_id}: ${rec.decision.replace(/_/g, ' ')}.`)
    },
    onSettled: () => {
      for (const k of ['queue', 'queue-position', 'sample', 'decisions', 'summary', 'embedding-map', 'routing-scatter']) {
        qc.invalidateQueries({ queryKey: [mode, k, ds] })
      }
    },
  })
}

// --- budget, export, report --------------------------------------------------------------------

export const useBudget = (ds: string, fraction: number) =>
  useGet<S['Budget']>(['budget', ds, fraction], `/api/${enc(ds)}/budget`, { fraction }, { keepPrevious: true })
export const useFiles = (ds: string) => useGet<S['FileInfo'][]>(['files', ds], `/api/${enc(ds)}/files`)

export const useExportPreview = (ds: string, body: S['ExportIn']) => {
  const mode = useModeKey()
  return useQuery<S['ExportPreview']>({
    queryKey: [mode, 'export-preview', ds, body],
    queryFn: () => request<S['ExportPreview']>(`/api/${enc(ds)}/export/preview`, { method: 'POST', body }),
    placeholderData: keepPreviousData,
  })
}

export function useExport(ds: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: S['ExportIn']) => request<S['ExportOut']>(`/api/${enc(ds)}/export`, { method: 'POST', body }),
    onSuccess: () => {
      qc.invalidateQueries({ predicate: (q) => q.queryKey.includes('files') })
      toast.success('Export written', 'The corrected dataset and audit log are ready to download.')
    },
    onError: (err) => toast.error('Export failed', (err as Error).message),
  })
}

export function useReport(ds: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: () => request<S['ReportOut']>(`/api/${enc(ds)}/report`, { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ predicate: (q) => q.queryKey.includes('files') }),
    onError: (err) => toast.error('Report failed', (err as Error).message),
  })
}

// --- intake and jobs ---------------------------------------------------------------------------

export function useUpload() {
  return useMutation({
    mutationFn: ({ file, header }: { file: File; header: string }) => {
      const form = new FormData()
      form.append('file', file)
      form.append('header', header)
      return request<S['UploadOut']>('/api/datasets/upload', { method: 'POST', form })
    },
  })
}

export const useDataset = (id: string | null) =>
  useGet<S['UploadOut']>(['dataset', id], id ? `/api/datasets/${enc(id)}` : null)

export function useValidate() {
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: S['ValidateIn'] }) =>
      request<S['ValidateOut']>(`/api/datasets/${enc(id)}/validate`, { method: 'POST', body }),
  })
}

export function useQualityScan() {
  return useMutation({
    mutationFn: (id: string) => request<S['QualityScanOut']>(`/api/datasets/${enc(id)}/quality-scan`, { method: 'POST' }),
  })
}

export function useStartAudit() {
  return useMutation({
    mutationFn: (body: S['AuditIn']) => request<S['JobOut']>('/api/audits', { method: 'POST', body }),
  })
}

export const useJob = (jobId: string | null, live: boolean) =>
  useGet<S['JobOut']>(['job', jobId], jobId ? `/api/audits/${enc(jobId)}` : null, undefined, {
    refetchMs: live ? 1500 : undefined,
  })

export function useCancelJob() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (jobId: string) => request<S['JobOut']>(`/api/audits/${enc(jobId)}/cancel`, { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ predicate: (q) => q.queryKey.includes('job') }),
  })
}

export function useStartLive(ds: string) {
  return useMutation({
    mutationFn: (body: S['LiveRunIn']) => request<S['JobOut']>(`/api/${enc(ds)}/llm/live`, { method: 'POST', body }),
  })
}

// --- research results --------------------------------------------------------------------------

export const useBenchmarkOverview = () => useGet<S['BenchmarkOverview']>(['bench-overview'], '/api/benchmark/overview')
export const useBenchmarkTable = (table: string, query: Query = {}) =>
  useGet<S['TablePage']>(['bench-table', table], `/api/benchmark/${table}`, { page_size: 500, ...query })
export const useBenchmarkManifests = () =>
  useGet<Record<string, unknown>>(['bench-manifests'], '/api/benchmark/manifests')
