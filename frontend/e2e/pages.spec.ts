import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'

const DS = 'dev_synthetic'
const PAGES: Array<{ name: string; url: string; heading: RegExp }> = [
  { name: 'home', url: '/', heading: /DataDoctor|Find|label/i },
  { name: 'intake', url: '/intake', heading: /Data Intake/i },
  { name: 'overview', url: `/d/${DS}/overview`, heading: /Overview/i },
  { name: 'map', url: `/d/${DS}/map`, heading: /Embedding Map/i },
  { name: 'routing', url: `/d/${DS}/routing`, heading: /Routing/i },
  { name: 'queue', url: `/d/${DS}/queue`, heading: /Review Queue/i },
  { name: 'inspector', url: `/d/${DS}/inspector`, heading: /Sample \d+|Sample Inspector/i },
  { name: 'budget', url: `/d/${DS}/budget`, heading: /Budget/i },
  { name: 'hygiene', url: `/d/${DS}/hygiene`, heading: /Hygiene/i },
  { name: 'decisions', url: `/d/${DS}/decisions`, heading: /Decisions/i },
  { name: 'export', url: `/d/${DS}/export`, heading: /Export/i },
  { name: 'research', url: '/research', heading: /Research/i },
  { name: 'help', url: '/help', heading: /Methodology/i },
]

async function open(page: Page, url: string, heading: RegExp) {
  await page.goto(url)
  await expect(page.getByRole('heading', { level: 1 }).first()).toHaveText(heading)
  // Let charts and queries settle.
  await page.waitForLoadState('networkidle')
  await page.waitForTimeout(600)
}

for (const p of PAGES) {
  test(`page: ${p.name} renders, has no console errors and no serious a11y violations`, async ({ page }) => {
    const errors: string[] = []
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text())
    })
    page.on('pageerror', (e) => errors.push(String(e)))
    if (process.env.DD_SHOTS) await page.setViewportSize({ width: 1440, height: 2600 })
    await open(page, p.url, p.heading)
    if (process.env.DD_SHOTS) await page.screenshot({ path: `${process.env.DD_SHOTS}/${p.name}.png`, fullPage: true })

    const res = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()
    const bad = res.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical')
    expect(bad.map((v) => `${v.id}: ${v.nodes.slice(0, 3).map((n) => n.target.join(' ')).join(' | ')}`)).toEqual([])
    expect(errors).toEqual([])
  })
}
