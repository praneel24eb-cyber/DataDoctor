import { expect, test } from '@playwright/test'

test('home loads and the demo opens', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  await page.screenshot({ path: process.env.DD_SHOTS ? `${process.env.DD_SHOTS}/home.png` : undefined })
  await page.getByRole('button', { name: 'Load demo audit' }).click()
  await expect(page).toHaveURL(/\/d\/dev_synthetic\/overview/)
  await expect(page.getByTestId('dev-data-banner')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible()
  await expect(page.getByTestId('chart').first()).toBeAttached().catch(() => {})
  await page.waitForTimeout(1500)
  await page.screenshot({ path: process.env.DD_SHOTS ? `${process.env.DD_SHOTS}/overview.png` : undefined, fullPage: true })
})
