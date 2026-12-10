/**
 * MSW handlers: serve the recorded dev-demo fixtures so every page works with no Python server
 * (`npm run dev:mock`, Vitest, Playwright). Responses mirror the real API, including its Real-Use
 * rule: ground truth is stripped when the request asks for the Real-Use view.
 */
import { http, HttpResponse, delay } from 'msw'
import fixture from './fixtures/dev_synthetic.json'
import { MODE_HEADER, stripGroundTruth } from '../lib/mode'

type Obj = Record<string, any>
const fx = fixture as unknown as Obj
const DS: string = fx.ds
const GET: Obj = fx.get

const emptyHygiene = { items: [] }

/** Mutable demo state: decisions made during this session. */
interface State {
  decisions: Obj[]
  jobs: Map<string, { started: number; payload: Obj }>
}
const state: State = { decisions: [], jobs: new Map() }

export function resetMockState() {
  state.decisions = []
  state.jobs.clear()
}

function respond(request: Request, data: unknown, init?: ResponseInit) {
  const realUse = request.headers.get(MODE_HEADER)?.toLowerCase() === 'real-use' || new URL(request.url).searchParams.get('mode') === 'real-use'
  return HttpResponse.json((realUse ? stripGroundTruth(data) : data) as any, init)
}

const notFound = (detail: string) => HttpResponse.json({ detail }, { status: 404 })
const bad = (detail: string, status = 422) => HttpResponse.json({ detail }, { status })

function latestDecision(sampleId: number): Obj | undefined {
  return [...state.decisions].reverse().find((d) => d.sample_id === sampleId)
}

function statusOf(item: Obj): string {
  const d = latestDecision(item.sample_id)
  if (!d) return 'unreviewed'
  if (d.decision === 'confirm_original') return 'confirmed'
  if (d.decision === 'dismiss') return 'dismissed'
  if (d.decision === 'skip') return 'skipped'
  return d.final_label !== null && d.final_label !== item.given_label ? 'changed' : 'confirmed'
}

function queueItems(): Obj[] {
  return (GET[`/api/${DS}/queue`].items as Obj[]).map((i) => {
    const d = latestDecision(i.sample_id)
    return { ...i, decision_status: statusOf(i), final_label: d?.final_label ?? null, final_label_name: d?.final_label_name ?? null }
  })
}

function filterQueue(items: Obj[], p: URLSearchParams, skipBucket = false): Obj[] {
  const csv = (k: string) => (p.get(k) ?? '').split(',').filter(Boolean)
  const cls = csv('class'), split = csv('split'), bucket = csv('bucket'), dec = csv('decision')
  const q = (p.get('q') ?? '').toLowerCase()
  const minU = p.get('min_u') ? Number(p.get('min_u')) : null
  return items.filter(
    (i) =>
      (!cls.length || cls.includes(i.given_label_name)) &&
      (!split.length || split.includes(i.split)) &&
      (skipBucket || !bucket.length || bucket.includes(i.route_bucket)) &&
      (!dec.length || dec.includes(i.decision_status)) &&
      (minU === null || (i.u_rrf ?? -1) >= minU) &&
      (!q || String(i.sample_id) === q || i.text.toLowerCase().includes(q)),
  )
}

function sorted(items: Obj[], sort: string | null, order: string | null) {
  const key = sort || 'fused_score'
  const asc = (order ?? (sort ? 'asc' : 'desc')) === 'asc'
  return [...items].sort((a, b) => {
    const x = a[key], y = b[key]
    if (x === y) return 0
    if (x === null || x === undefined) return 1
    if (y === null || y === undefined) return -1
    return (x < y ? -1 : 1) * (asc ? 1 : -1)
  })
}

function sampleFor(id: number): Obj | null {
  const rec = fx.samples[String(id)] as Obj | undefined
  const item = queueItems().find((i) => i.sample_id === id)
  if (!rec && !item) return null
  const base = rec ?? {
    ...item, source_row: id, source_id: null, scored: true, p_given_label: null, llm_suggested_label: null, llm_suggested_label_name: null,
    llm_confidence: null, llm_rationale: null, views: [], why_flagged: ['Detailed evidence was not recorded for this row in the demo fixtures.'], neighbours: [], hygiene: [], history: [],
  }
  const history = state.decisions.filter((d) => d.sample_id === id)
  const d = latestDecision(id)
  return { ...base, history, decision_status: item ? item.decision_status : base.decision_status, final_label: d?.final_label ?? null, final_label_name: d?.final_label_name ?? null }
}

function page<T>(items: T[], p: URLSearchParams, dflt = 50) {
  const size = Math.min(500, Math.max(1, Number(p.get('page_size')) || dflt))
  const n = Math.max(1, Number(p.get('page')) || 1)
  return { items: items.slice((n - 1) * size, n * size), total: items.length, page: n, page_size: size }
}

const classNames: string[] = GET[`/api/${DS}/summary`].class_names

function summaryNow() {
  const s = structuredClone(GET[`/api/${DS}/summary`]) as Obj
  const items = queueItems()
  const reviewed = items.filter((i) => i.decision_status !== 'unreviewed')
  const flagged = items.filter((i) => ['auto_flag', 'llm_judge', 'human_queue'].includes(i.route_bucket))
  s.review = {
    ...s.review, decisions: state.decisions.length, reviewed_samples: reviewed.length,
    labels_changed: items.filter((i) => i.decision_status === 'changed').length, flagged: flagged.length,
    flagged_reviewed: flagged.filter((i) => i.decision_status !== 'unreviewed' && i.decision_status !== 'skipped').length,
    auto_flag_remaining: items.filter((i) => i.route_bucket === 'auto_flag' && i.decision_status === 'unreviewed').length,
  }
  return s
}

const STAGES = ['parse', 'embedding_A', 'embedding_B', 'hygiene', 'oof_A', 'oof_B', 'views', 'fusion', 'routing', 'llm', 'neighbours_coords', 'budget', 'write', 'report']

function jobState(id: string) {
  const j = state.jobs.get(id)
  if (!j) return null
  const elapsed = (Date.now() - j.started) / 1000
  const step = Math.min(STAGES.length, Math.floor(elapsed / 0.4))
  const done = step >= STAGES.length
  return {
    job_id: id, kind: j.payload.hygiene_only ? 'hygiene_only' : 'audit', title: 'Audit of messy.csv', status: done ? 'complete' : 'running',
    stage: done ? null : STAGES[step], fraction: done ? 1 : step / STAGES.length, message: done ? 'Done' : `Working on ${STAGES[step]}`,
    stages: STAGES, completed_stages: STAGES.slice(0, step), created_at: new Date(j.started).toISOString(), started_at: new Date(j.started).toISOString(),
    finished_at: done ? new Date().toISOString() : null, error: null, run_id: done ? DS : null, reused: false, cache_stats: {}, info: {}, version: step,
  }
}

const policyOf = (b: Obj) => b?.policy ?? 'reviewed_only'

export const handlers = [
  http.get('/api/health', ({ request }) => respond(request, GET['/api/health'])),
  http.get('/api/config', ({ request }) => respond(request, GET['/api/config'])),
  http.get('/api/demo', ({ request }) => respond(request, GET['/api/demo'])),
  http.post('/api/demo/:name/reset', ({ request }) => { state.decisions = []; return respond(request, GET['/api/demo'].demos[0]) }),
  http.get('/api/sessions', ({ request }) => respond(request, { items: [], total: 0, page: 1, page_size: 20 })),
  http.get('/api/llm/providers', ({ request }) => respond(request, GET['/api/llm/providers'])),
  http.get('/api/llm/routing-evidence', () => HttpResponse.json({ available: false, source: null, disagreement: null, top_b: null })),

  http.get('/api/benchmark/overview', ({ request }) =>
    respond(request, { available: false, reason: 'Research results are not available yet: no benchmark output was found in the demo fixtures.', datasets: [], noise_types: [], noise_rates: [], methods: [], seeds: [], n_cells: 0, figures: [], tables: {} })),
  http.get('/api/benchmark/manifests', ({ request }) => respond(request, { available: false, reason: 'Research results are not available yet.' })),
  http.get('/api/benchmark/:table', ({ request }) =>
    respond(request, { items: [], total: 0, page: 1, page_size: 500, available: false, reason: 'Research results are not available yet.', columns: [], source: null })),

  http.post('/api/datasets/upload', async ({ request }) => { await delay(150); return respond(request, fx.upload) }),
  http.get('/api/datasets/:id', ({ request }) => respond(request, fx.upload)),
  http.post('/api/datasets/:id/validate', async ({ request }) => {
    const body = (await request.json().catch(() => ({}))) as Obj
    const out = structuredClone(fx.validate) as Obj
    const prov = body?.settings?.llm_provider
    if (prov === 'groq' || prov === 'gemini') out.llm = { ...out.llm, provider: prov, live: true, available: false, message: `Live ${prov} is not set up in the demo.` }
    return respond(request, out)
  }),
  http.post('/api/audits', async ({ request }) => {
    const body = (await request.json()) as Obj
    const id = 'job-' + (state.jobs.size + 1)
    state.jobs.set(id, { started: Date.now(), payload: body })
    return respond(request, jobState(id))
  }),
  http.get('/api/audits/:id', ({ request, params }) => {
    const j = jobState(String(params.id))
    return j ? respond(request, j) : notFound('No audit job with that id.')
  }),
  http.post('/api/audits/:id/cancel', ({ request, params }) => {
    const j = jobState(String(params.id))
    if (!j) return notFound('No audit job with that id.')
    state.jobs.delete(String(params.id))
    return respond(request, { ...j, status: 'cancelled' })
  }),

  // --- dataset-scoped ---------------------------------------------------------------------
  http.get('/api/:ds/summary', ({ request, params }) => (params.ds === DS ? respond(request, summaryNow()) : notFound('No completed audit with that name.'))),
  http.get('/api/:ds/queue/position', ({ request, params }) => {
    if (params.ds !== DS) return notFound('No such dataset.')
    const p = new URL(request.url).searchParams
    const items = sorted(filterQueue(queueItems(), p), p.get('sort'), p.get('order'))
    const id = Number(p.get('sample_id'))
    const i = items.findIndex((x) => x.sample_id === id)
    if (i < 0) return respond(request, { sample_id: id, index: null, total: items.length, prev_id: null, next_id: items[0]?.sample_id ?? null, next_unreviewed_id: items.find((x) => x.decision_status === 'unreviewed')?.sample_id ?? null })
    const after = items.slice(i + 1).find((x) => x.decision_status === 'unreviewed') ?? items.slice(0, i).find((x) => x.decision_status === 'unreviewed')
    return respond(request, { sample_id: id, index: i, total: items.length, prev_id: items[i - 1]?.sample_id ?? null, next_id: items[i + 1]?.sample_id ?? null, next_unreviewed_id: after?.sample_id ?? null })
  }),
  http.get('/api/:ds/queue', ({ request, params }) => {
    if (params.ds !== DS) return notFound('No such dataset.')
    const p = new URL(request.url).searchParams
    const all = queueItems()
    const base = filterQueue(all, p, true)
    const view = sorted(filterQueue(all, p), p.get('sort'), p.get('order'))
    const count = (key: string, rows: Obj[]) => rows.reduce<Record<string, number>>((a, r) => ({ ...a, [r[key]]: (a[r[key]] ?? 0) + 1 }), {})
    return respond(request, { ...page(view, p), bucket_counts: count('route_bucket', base), status_counts: count('decision_status', view) })
  }),
  http.get('/api/:ds/samples/:id', ({ request, params }) => {
    const s = sampleFor(Number(params.id))
    return s ? respond(request, s) : notFound(`Sample ${params.id} is not in this audit.`)
  }),
  http.get('/api/:ds/neighbours/:id', ({ request, params }) => {
    const s = sampleFor(Number(params.id))
    return s ? respond(request, { sample_id: s.sample_id, items: s.neighbours, agreeing_with_given: s.neighbours.filter((n: Obj) => n.label_name === s.given_label_name).length }) : notFound('No such sample.')
  }),
  http.get('/api/:ds/embedding-map', ({ request }) => {
    const p = new URL(request.url).searchParams
    const map = structuredClone(GET[`/api/${DS}/embedding-map`]) as Obj
    const keep = new Set(filterQueue(queueItems(), p).map((i) => i.sample_id))
    const trainIds = new Set(queueItems().map((i) => i.sample_id))
    map.points = map.points.filter((pt: Obj) => (trainIds.has(pt.sample_id) ? keep.has(pt.sample_id) : !p.get('bucket') && !p.get('decision')))
    map.points = map.points.map((pt: Obj) => ({ ...pt, decision_status: statusOf({ sample_id: pt.sample_id, given_label: pt.label }) }))
    map.total = map.returned = map.points.length
    return respond(request, map)
  }),
  http.get('/api/:ds/decisions', ({ request }) => {
    const p = new URL(request.url).searchParams
    let rows = [...state.decisions].reverse()
    if (p.get('decision')) rows = rows.filter((d) => p.get('decision')!.split(',').includes(d.decision))
    if (p.get('reviewer')) rows = rows.filter((d) => d.reviewer === p.get('reviewer'))
    if (p.get('sample_id')) rows = rows.filter((d) => String(d.sample_id) === p.get('sample_id'))
    const items = queueItems()
    const by = state.decisions.reduce<Record<string, number>>((a, d) => ({ ...a, [d.decision]: (a[d.decision] ?? 0) + 1 }), {})
    const accepted = items.filter((i) => i.decision_status === 'changed')
    return respond(request, {
      ...page(rows, p),
      summary: {
        total: state.decisions.length, by_decision: by, reviewers: [...new Set(state.decisions.map((d) => d.reviewer).filter(Boolean))],
        labels_changed: accepted.length, samples_decided: items.filter((i) => i.decision_status !== 'unreviewed').length,
        accepted_suggestions: by.accept_suggestion ?? 0, accepted_llm_suggestions: 0,
      },
    })
  }),
  http.post('/api/:ds/decisions', async ({ request }) => {
    const b = (await request.json()) as Obj
    const item = queueItems().find((i) => i.sample_id === b.sample_id)
    if (!item) return bad('Sample is not part of this run.')
    let final: number | null = null
    if (b.decision === 'accept_suggestion') final = item.suggested_label ?? null
    if (b.decision === 'custom_label') {
      final = b.final_label ?? classNames.indexOf(b.final_label_name)
      if (final === null || final < 0) return bad('Choose the label to use.')
    }
    const rec = {
      decision_id: state.decisions.length + 1, sample_id: b.sample_id, decision: b.decision, original_label: item.given_label, original_label_name: item.given_label_name,
      suggested_label: item.suggested_label ?? null, suggestion_source: item.suggestion_source ?? null, final_label: final, final_label_name: final === null ? null : classNames[final],
      reviewer: b.reviewer ?? null, note: b.note ?? null, created_at: new Date().toISOString(),
    }
    state.decisions.push(rec)
    return respond(request, rec)
  }),
  http.get('/api/:ds/hygiene/summary', ({ request }) => respond(request, GET[`/api/${DS}/hygiene/summary`])),
  http.get('/api/:ds/hygiene/issues', ({ request }) => {
    const p = new URL(request.url).searchParams
    let rows = ((GET[`/api/${DS}/hygiene/issues`] ?? emptyHygiene).items as Obj[]).slice()
    if (p.get('issue')) rows = rows.filter((r) => p.get('issue')!.split(',').includes(r.issue))
    if (p.get('split')) rows = rows.filter((r) => r.split_i === p.get('split') || r.split_j === p.get('split'))
    return respond(request, page(sorted(rows, p.get('sort') || 'similarity', p.get('order')), p, 25))
  }),
  http.get('/api/:ds/hygiene/groups/:id', ({ request, params }) => (fx.groups[String(params.id)] ? respond(request, fx.groups[String(params.id)]) : notFound('No such group.'))),
  http.get('/api/:ds/budget', ({ request }) => {
    const f = Math.min(0.2, Math.max(0, Number(new URL(request.url).searchParams.get('fraction')) || 0.02))
    return respond(request, fx.budget[f.toFixed(2)] ?? fx.budget['0.02'])
  }),
  http.get('/api/:ds/files', ({ request }) => respond(request, GET[`/api/${DS}/files`])),
  http.post('/api/:ds/export/preview', async ({ request }) => {
    const b = (await request.json()) as Obj
    return respond(request, { ...fx.export_preview[policyOf(b)], rows_changed: state.decisions.length, changed_by_source: state.decisions.length ? { human: state.decisions.length } : {} })
  }),
  http.post('/api/:ds/export', async ({ request }) => {
    const b = (await request.json()) as Obj
    return respond(request, { summary: { ...fx.export_preview[policyOf(b)], policy: policyOf(b) }, warnings: [], files: [{ name: 'corrected.csv', url: `/api/${DS}/files/corrected.csv`, size: 48211 }] })
  }),
  http.post('/api/:ds/report', ({ request }) => respond(request, { html_url: `/api/${DS}/files/report.html`, md_url: `/api/${DS}/files/report.md`, real_use_view: false })),
  http.get('/api/:ds/export', () => new HttpResponse('sample_id,text,final_label\n', { headers: { 'content-type': 'text/csv' } })),
  http.get('/api/:ds/files/:name', () => new HttpResponse('demo file', { headers: { 'content-type': 'text/plain' } })),
  http.get('/api/:ds/llm/plan', ({ request }) =>
    respond(request, { run_id: DS, provider: new URL(request.url).searchParams.get('provider') ?? 'groq', available: false, reason: 'Live LLM is off in the demo fixtures.', model_id: null, max_rpm: 0, n_scored: 240, budget_cap_fraction: 0.02, routed: 0, judged: 0, cached: 0, planned_calls: 0, estimated_seconds: 0, estimated_virtual_cost_usd: 0, routed_to_human_queue: false, message: 'Live LLM calls are not available in the demo fixtures.' })),
  http.get('/api/:ds/:section/:name', ({ request, params }) => {
    const key = `/api/${DS}/${params.section}/${params.name}`
    if (params.ds !== DS) return notFound('No such dataset.')
    return GET[key] ? respond(request, GET[key]) : notFound('Not available in the demo fixtures.')
  }),
  http.get('/api/:ds/:section', ({ request, params }) => {
    const key = `/api/${DS}/${params.section}`
    if (params.ds !== DS) return notFound('No such dataset.')
    return GET[key] ? respond(request, GET[key]) : notFound('Not available in the demo fixtures.')
  }),
]
