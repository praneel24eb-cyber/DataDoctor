import { ArrowRight } from 'lucide-react'

const STAGES = ['Dataset', 'Two embedding models', 'Three detection views', 'Rank fusion', 'Router', 'LLM judge or human queue', 'Corrected dataset']

/** The static pipeline diagram (brief B1.2). Each arrow stays with the box it leads to when the row wraps. */
export function PipelineDiagram() {
  return (
    <ol className="flex flex-wrap items-center gap-y-2" aria-label="Pipeline stages">
      {STAGES.map((p, i) => (
        <li key={p} className="flex items-center">
          {i > 0 ? <ArrowRight size={16} className="mx-2 text-muted" aria-hidden="true" /> : null}
          <span className="rounded-button border border-line bg-subtle px-3 py-1.5 text-[13px] font-medium text-navy">{p}</span>
        </li>
      ))}
    </ol>
  )
}
