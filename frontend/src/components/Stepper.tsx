import { Check, Loader2 } from 'lucide-react'
import { humanize } from '../lib/format'

const STAGE_LABELS: Record<string, string> = {
  parse: 'Read the file',
  embedding_A: 'Embeddings, model A',
  embedding_B: 'Embeddings, model B',
  hygiene: 'Data hygiene',
  oof_A: 'Out-of-fold probabilities (A)',
  oof_B: 'Out-of-fold probabilities (B)',
  views: 'Detection views',
  fusion: 'Rank fusion',
  routing: 'Routing',
  llm: 'LLM judge',
  neighbours_coords: 'Neighbours and map',
  budget: 'Review-budget curve',
  write: 'Write results',
  report: 'Build the report',
}

export function stageLabel(stage: string): string {
  return STAGE_LABELS[stage] ?? humanize(stage)
}

/** Vertical list of pipeline stages with the current one marked (brief B2.5). */
export function Stepper({ stages, completed, current, failed }: { stages: string[]; completed: string[]; current?: string | null; failed?: boolean }) {
  return (
    <ol className="space-y-1.5" aria-label="Audit stages">
      {stages.map((s) => {
        const done = completed.includes(s)
        const active = !done && s === current
        return (
          <li key={s} data-stage={s} data-state={done ? 'done' : active ? 'active' : 'todo'} className="flex items-center gap-2.5 text-sm">
            <span
              aria-hidden="true"
              className={`flex h-5 w-5 items-center justify-center rounded-full border ${
                done ? 'border-clear bg-clear text-white' : active ? (failed ? 'border-flag' : 'border-navy text-navy') : 'border-line-strong'
              }`}
            >
              {done ? <Check size={12} /> : active && !failed ? <Loader2 size={12} className="animate-spin motion-reduce:animate-none" /> : null}
            </span>
            <span className={done ? 'text-ink' : active ? 'font-medium text-navy' : 'text-muted'}>{stageLabel(s)}</span>
            <span className="sr-only">{done ? '(done)' : active ? '(in progress)' : '(waiting)'}</span>
          </li>
        )
      })}
    </ol>
  )
}
