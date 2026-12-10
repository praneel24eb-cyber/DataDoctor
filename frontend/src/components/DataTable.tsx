import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from '@tanstack/react-table'
import { useVirtualizer } from '@tanstack/react-virtual'
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight } from 'lucide-react'
import { useRef, type ReactNode } from 'react'
import { fmtInt } from '../lib/format'
import { useUi } from '../state/ui'
import { Button } from './Button'
import { EmptyState } from './EmptyState'
import { TableSkeleton } from './Skeleton'
import { cx } from './cx'

export interface DataTableProps<T> {
  columns: ColumnDef<T, any>[]
  data: T[]
  rowId: (row: T) => string
  total: number
  page: number
  pageSize: number
  onPage: (page: number) => void
  /** Server-side sorting: the column id and direction currently applied. */
  sort?: string
  order?: 'asc' | 'desc'
  onSort?: (id: string, order: 'asc' | 'desc') => void
  sortable?: string[]
  loading?: boolean
  fetching?: boolean
  onRowClick?: (row: T) => void
  selectedId?: string | null
  caption: string
  empty?: ReactNode
  maxHeight?: number
}

const ROW_HEIGHT = { compact: 40, comfortable: 52 }

/** Server-side paginated, sortable table; long pages are virtualised (brief C2, C6). */
export function DataTable<T>(props: DataTableProps<T>) {
  const { columns, data, total, page, pageSize, onPage, sort, order, onSort, sortable = [], loading, fetching, onRowClick, selectedId, caption } = props
  const density = useUi((s) => s.density)
  const table = useReactTable({ data, columns, getCoreRowModel: getCoreRowModel(), manualPagination: true, manualSorting: true, getRowId: props.rowId })
  const rows = table.getRowModel().rows
  const parentRef = useRef<HTMLDivElement>(null)
  const virtual = useVirtualizer({
    count: rows.length,
    getScrollElement: () => parentRef.current,
    estimateSize: () => ROW_HEIGHT[density],
    overscan: 12,
  })
  const pages = Math.max(1, Math.ceil(total / pageSize))
  const first = total === 0 ? 0 : (page - 1) * pageSize + 1
  const last = Math.min(total, page * pageSize)
  // Virtualise only large pages: small tables keep native table layout and are easier to read for assistive tech.
  const useVirtual = rows.length > 100
  const items = useVirtual ? virtual.getVirtualItems() : rows.map((_, index) => ({ index, start: 0, size: 0, key: index }))
  const padTop = useVirtual && items.length ? items[0].start : 0
  const padBottom = useVirtual && items.length ? virtual.getTotalSize() - items[items.length - 1].start - items[items.length - 1].size : 0

  if (loading) return <TableSkeleton />
  if (!rows.length) return <>{props.empty ?? <EmptyState title="Nothing to show">No rows match the current filters.</EmptyState>}</>

  return (
    <div data-testid="data-table" aria-busy={fetching ? 'true' : 'false'}>
      <div ref={parentRef} className="overflow-auto rounded-button border border-line" style={{ maxHeight: props.maxHeight ?? 560 }}>
        <table className="w-full border-collapse text-left text-[13px]">
          <caption className="sr-only">{caption}</caption>
          <thead className="sticky top-0 z-10 bg-subtle">
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {hg.headers.map((h) => {
                  const id = h.column.id
                  const canSort = sortable.includes(id) && !!onSort
                  const active = sort === id
                  return (
                    <th
                      key={h.id}
                      scope="col"
                      aria-sort={active ? (order === 'asc' ? 'ascending' : 'descending') : undefined}
                      className="border-b border-line px-3 py-2 font-medium whitespace-nowrap text-muted"
                    >
                      {canSort ? (
                        <button
                          type="button"
                          className="inline-flex items-center gap-1 hover:text-navy"
                          onClick={() => onSort!(id, active && order === 'desc' ? 'asc' : 'desc')}
                        >
                          {flexRender(h.column.columnDef.header, h.getContext())}
                          {active ? order === 'asc' ? <ArrowUp size={13} aria-hidden="true" /> : <ArrowDown size={13} aria-hidden="true" /> : null}
                        </button>
                      ) : (
                        flexRender(h.column.columnDef.header, h.getContext())
                      )}
                    </th>
                  )
                })}
              </tr>
            ))}
          </thead>
          <tbody>
            {padTop > 0 ? <tr style={{ height: padTop }} aria-hidden="true" /> : null}
            {items.map((vi) => {
              const row = rows[vi.index]
              const clickable = !!onRowClick
              return (
                <tr
                  key={row.id}
                  data-row-id={row.id}
                  aria-selected={selectedId === row.id ? true : undefined}
                  tabIndex={clickable ? 0 : undefined}
                  onClick={clickable ? () => onRowClick!(row.original) : undefined}
                  onKeyDown={clickable ? (e) => (e.key === 'Enter' ? onRowClick!(row.original) : undefined) : undefined}
                  className={cx('border-b border-line last:border-b-0', clickable && 'cursor-pointer hover:bg-subtle', selectedId === row.id && 'bg-subtle')}
                  style={{ height: ROW_HEIGHT[density] }}
                >
                  {row.getVisibleCells().map((c) => (
                    <td key={c.id} className="px-3 align-middle">
                      {flexRender(c.column.columnDef.cell, c.getContext())}
                    </td>
                  ))}
                </tr>
              )
            })}
            {padBottom > 0 ? <tr style={{ height: padBottom }} aria-hidden="true" /> : null}
          </tbody>
        </table>
      </div>
      <nav aria-label="Pagination" className="mt-3 flex items-center justify-between text-[13px] text-muted">
        <span className="tabular">
          {fmtInt(first)}–{fmtInt(last)} of {fmtInt(total)}
        </span>
        <span className="flex items-center gap-2">
          <Button size="sm" variant="secondary" aria-label="Previous page" disabled={page <= 1} onClick={() => onPage(page - 1)}>
            <ChevronLeft size={14} aria-hidden="true" /> Prev
          </Button>
          <span className="tabular">
            Page {fmtInt(page)} of {fmtInt(pages)}
          </span>
          <Button size="sm" variant="secondary" aria-label="Next page" disabled={page >= pages} onClick={() => onPage(page + 1)}>
            Next <ChevronRight size={14} aria-hidden="true" />
          </Button>
        </span>
      </nav>
    </div>
  )
}
