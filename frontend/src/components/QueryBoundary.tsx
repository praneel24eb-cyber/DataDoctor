import type { UseQueryResult } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { TriangleAlert } from 'lucide-react'
import { ApiError } from '../api/client'
import { Button } from './Button'
import { EmptyState } from './EmptyState'

/** Loading, error and data states for a query, with a friendly message and a next step. */
export function QueryBoundary<T>({
  query,
  skeleton,
  children,
}: {
  query: UseQueryResult<T>
  skeleton: ReactNode
  children: (data: T) => ReactNode
}) {
  if (query.isPending) return <>{skeleton}</>
  if (query.isError) {
    const err = query.error as Error
    const status = err instanceof ApiError ? err.status : 0
    return (
      <EmptyState
        icon={<TriangleAlert size={28} />}
        title={status === 409 ? 'Not available for this scan' : 'Could not load this section'}
        action={status === 409 ? undefined : <Button onClick={() => query.refetch()}>Try again</Button>}
      >
        {err.message}
      </EmptyState>
    )
  }
  return <div className="fade-in">{children(query.data)}</div>
}
