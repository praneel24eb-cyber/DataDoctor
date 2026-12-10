import '@testing-library/jest-dom/vitest'
import { afterAll, afterEach, beforeAll, vi } from 'vitest'
import { cleanup } from '@testing-library/react'
import { server } from '../mocks/server'
import { resetMockState } from '../mocks/handlers'
import { useUi } from '../state/ui'

// jsdom has no canvas or ResizeObserver: charts are replaced by a stub that exposes their label and option.
vi.mock('../charts/LazyChart', () => ({
  Chart: ({ ariaLabel }: { ariaLabel: string }) => (
    <div role="img" aria-label={ariaLabel} data-testid="chart" />
  ),
}))

class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
;(globalThis as any).ResizeObserver ??= RO
if (!window.matchMedia) {
  window.matchMedia = (q: string) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}, onchange: null, dispatchEvent: () => false }) as any
}
Element.prototype.scrollIntoView ??= () => {}

beforeAll(() => server.listen({ onUnhandledRequest: 'error' }))
afterEach(() => {
  cleanup()
  server.resetHandlers()
  resetMockState()
  localStorage.clear()
  useUi.setState({ preferredMode: 'benchmark', reviewer: '', lastDs: null })
})
afterAll(() => server.close())
