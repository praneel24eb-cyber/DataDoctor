import { expect, test, type Page } from '@playwright/test'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const DS = 'dev_synthetic'
let realUseDs = '' // the run flow 2 creates from clean.csv
const here = path.dirname(fileURLToPath(import.meta.url))
const FIXTURES = path.resolve(here, '..', '..', 'tests', 'fixtures', 'inputs')
const GROUND_TRUTH = /"(true_label\w*|is_noisy|oracle\w*|clean_label|injected_noise|true_noise_rate|auroc|auprc)"\s*:/

/** Pixel position of a data point in the map chart (the page keeps its ECharts instance on the element). */
async function pixelOf(page: Page, x: number, y: number) {
  return page.evaluate(
    ([px, py]) => {
      const el = Array.from(document.querySelectorAll('[role="img"]')).find((e) => (e as any).__echarts) as any
      const box = el.getBoundingClientRect()
      const [cx, cy] = el.__echarts.convertToPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [px, py])
      return { x: box.left + cx, y: box.top + cy }
    },
    [x, y],
  )
}

test('1. demo, map, flagged point, inspector, accept suggestion, download the corrected CSV', async ({ page, request }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Load demo audit' }).click()
  await expect(page).toHaveURL(/\/d\/dev_synthetic\/overview/)
  await page.getByRole('link', { name: 'Embedding Map' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Embedding Map')

  // A flagged, unreviewed row that has a different suggestion.
  const map = await (await request.get(`/api/${DS}/embedding-map`)).json()
  let target: { sample_id: number; x: number; y: number } | undefined
  for (const p of map.points.filter((q: any) => q.flagged && q.decision_status === 'unreviewed')) {
    const s = await (await request.get(`/api/${DS}/samples/${p.sample_id}`)).json()
    if (s.suggested_label_name && s.suggested_label_name !== s.given_label_name) { target = p; break }
  }
  expect(target, 'a flagged row with a suggestion').toBeTruthy()
  await page.waitForTimeout(800)
  const px = await pixelOf(page, target!.x, target!.y)
  await page.mouse.click(px.x, px.y)
  await expect(page).toHaveURL(new RegExp(`/inspector/${target!.sample_id}`))

  await page.getByRole('button', { name: /Accept suggestion:/ }).click()
  await expect.poll(async () => (await (await request.get(`/api/${DS}/samples/${target!.sample_id}`)).json()).decision_status).toBe('changed')

  await page.getByRole('link', { name: 'Export and Reports' }).click()
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('link', { name: /Corrected dataset \(CSV\)/ }).click(),
  ])
  const file = await download.path()
  const csv = fs.readFileSync(file, 'utf-8')
  expect(csv.split('\n').length).toBeGreaterThan(50)
  expect(csv.split('\n')[0].toLowerCase()).toContain('label')
})

test('2. upload a file, audit with live progress, land on the Overview', async ({ page }) => {
  await page.goto('/intake')
  await page.getByTestId('file-input').setInputFiles(path.join(FIXTURES, 'clean.csv'))
  await expect(page.getByRole('button', { name: 'Run audit' })).toBeEnabled({ timeout: 30_000 })
  await page.getByRole('button', { name: 'Run audit' }).click()
  const progress = page.getByLabel('Audit progress')
  await expect(progress).toBeVisible()
  await page.getByRole('button', { name: 'Open the results' }).click({ timeout: 240_000 })
  await expect(page).toHaveURL(/\/overview/)
  realUseDs = decodeURIComponent(new URL(page.url()).pathname.split('/')[2])
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Overview')
  await expect(page.getByTestId('kpi-card').first()).toBeVisible()
})

const PAGES = ['overview', 'map', 'routing', 'queue', 'inspector', 'budget', 'hygiene', 'decisions', 'export']
const NO_TRUTH_TEXT = /true_label|is_noisy|True label \(benchmark\)|Benchmark check/

function watchApi(page: Page) {
  const seen = { realUse: 0, other: 0, leaksRealUse: [] as string[], leaksAny: [] as string[] }
  page.on('response', async (r) => {
    if (!r.url().includes('/api/') || !(r.headers()['content-type'] ?? '').includes('json')) return
    const req = r.request()
    const realUse = req.headers()['x-datadoctor-mode'] === 'real-use' || new URL(r.url()).searchParams.get('mode') === 'real-use'
    const leaks = GROUND_TRUTH.test(await r.text().catch(() => ''))
    if (realUse) seen.realUse += 1
    else seen.other += 1
    if (leaks) seen.leaksAny.push(r.url())
    if (leaks && realUse) seen.leaksRealUse.push(r.url())
  })
  return seen
}

test('3a. the view is in the URL; in Real-Use view no response and no page shows ground truth', async ({ page }) => {
  const seen = watchApi(page)
  // Control: the same data in Benchmark view does carry ground truth, so the scan can fail.
  await page.goto(`/d/${DS}/overview?mode=benchmark`)
  await expect(page.getByRole('button', { name: 'Benchmark view' })).toHaveAttribute('aria-pressed', 'true')
  await page.waitForLoadState('networkidle')
  expect(seen.leaksAny.length, 'benchmark view should show ground truth').toBeGreaterThan(0)
  seen.leaksAny.length = 0
  seen.other = 0

  for (const u of PAGES) {
    const before = seen.realUse
    await page.goto(`/d/${DS}/${u}?mode=real-use`)
    await expect(page.getByRole('button', { name: 'Real-Use view' })).toHaveAttribute('aria-pressed', 'true')
    await page.waitForLoadState('networkidle')
    expect(seen.realUse, `${u}: at least one Real-Use API response`).toBeGreaterThan(before)
    expect(await page.locator('body').innerText(), u).not.toMatch(NO_TRUTH_TEXT)
  }
  expect(seen.leaksRealUse).toEqual([])
  expect(seen.other, 'every API request on a ?mode=real-use page carried the Real-Use flag').toBe(0)

  // The choice stays in the address bar through in-app navigation and a reload.
  await page.getByRole('link', { name: 'Overview' }).click()
  await expect(page).toHaveURL(/mode=real-use/)
  await page.reload()
  await expect(page.getByRole('button', { name: 'Real-Use view' })).toHaveAttribute('aria-pressed', 'true')
  await page.getByRole('button', { name: 'Benchmark view' }).click()
  await expect(page).not.toHaveURL(/mode=/)
})

test('3b. a genuine Real-Use run (flow 2) never carries ground truth, in any response or page', async ({ page, request }) => {
  test.skip(!realUseDs, 'flow 2 did not produce a run')
  const summary = await (await request.get(`/api/${realUseDs}/summary`)).json()
  expect(summary.mode).toBe('real-use')
  const seen = watchApi(page)
  for (const u of PAGES) {
    await page.goto(`/d/${realUseDs}/${u}`)
    await page.waitForLoadState('networkidle')
    expect(await page.locator('body').innerText(), u).not.toMatch(NO_TRUTH_TEXT)
  }
  expect(seen.realUse + seen.other).toBeGreaterThan(PAGES.length)
  expect(seen.leaksAny).toEqual([])
})

test('4. the demo works with the network blocked', async ({ page, context }) => {
  const external: string[] = []
  await context.route('**/*', (route) => {
    const u = new URL(route.request().url())
    if (u.hostname === '127.0.0.1' || u.hostname === 'localhost') return route.continue()
    external.push(route.request().url())
    return route.abort()
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Load demo audit' }).click()
  await expect(page).toHaveURL(/overview/)
  for (const name of ['Embedding Map', 'Review Queue', 'Budget and Impact', 'Export and Reports']) {
    await page.getByRole('link', { name }).click()
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  }
  expect(external).toEqual([])
})
