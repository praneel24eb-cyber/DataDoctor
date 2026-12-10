import { Component, type ErrorInfo, type ReactNode } from 'react'
import { TriangleAlert } from 'lucide-react'
import { Button } from './Button'

interface Props {
  children: ReactNode
  /** Changing this value (for example the route) clears a caught error. */
  resetKey?: string
}

/** One per page: a failed chart or table never blanks the whole app (brief C6). */
export class ErrorBoundary extends Component<Props, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Page error', error, info.componentStack)
  }

  componentDidUpdate(prev: Props) {
    if (this.state.failed && prev.resetKey !== this.props.resetKey) this.setState({ failed: false })
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <div role="alert" className="flex flex-col items-center gap-3 rounded-card border border-line bg-card p-10 text-center">
        <TriangleAlert aria-hidden="true" className="text-human" />
        <h2 className="text-lg font-semibold">This page could not be shown</h2>
        <p className="max-w-md text-sm text-muted">Something went wrong while drawing it. Your data and decisions are safe. Try again; if it keeps happening, check the server log.</p>
        <Button variant="primary" onClick={() => this.setState({ failed: false })}>
          Try again
        </Button>
      </div>
    )
  }
}
