/** The user's own row id (from the input file's id column) first, with DataDoctor's internal sample number second. */
export function RowId({ sourceId, sampleId }: { sourceId?: string | null; sampleId: number | string }) {
  if (!sourceId) return <span className="tabular text-muted">{sampleId}</span>
  return (
    <span className="tabular">
      <span className="font-medium text-ink" data-testid="source-id">{sourceId}</span>
      <span className="ml-1 text-xs text-muted" title="DataDoctor's internal sample number">#{sampleId}</span>
    </span>
  )
}
