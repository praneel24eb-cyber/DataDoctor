import { defineConfig } from '@playwright/test'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PORT = 8765
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const python = process.env.DD_PYTHON ?? (process.platform === 'win32' ? path.join(root, '.venv', 'Scripts', 'python.exe') : 'python')
const server = path.join(root, 'scripts', 'e2e_server.py')

// The tests run the real API (offline dev demo, stand-in embedder) and the built app it serves.
export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    // Uses the installed Microsoft Edge (Chromium), so no browser download is needed. Set DD_CHANNEL= to use Playwright's own.
    channel: process.env.DD_CHANNEL === undefined ? 'msedge' : process.env.DD_CHANNEL || undefined,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    viewport: { width: 1440, height: 900 },
  },
  webServer: {
    command: `"${python}" "${server}" --port ${PORT}`,
    url: `http://127.0.0.1:${PORT}/api/health`,
    timeout: 180_000,
    reuseExistingServer: !process.env.CI,
    env: { PYTHONDONTWRITEBYTECODE: '1' },
  },
})
