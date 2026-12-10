import { Check, CornerDownRight, EyeOff, Pencil, SkipForward } from 'lucide-react'
import { useState } from 'react'
import type { S } from '../api/client'
import { useAddDecision } from '../api/hooks'
import { useUi } from '../state/ui'
import { Button } from './Button'

/** Confirm original, accept suggestion, choose another label, dismiss, skip, with an optional note (brief B9.4). */
export function DecisionButtons({
  ds, sample, classNames, onSaved,
}: {
  ds: string
  sample: Pick<S['Sample'], 'sample_id' | 'given_label_name' | 'suggested_label' | 'suggested_label_name'>
  classNames: string[]
  onSaved?: () => void
}) {
  const reviewer = useUi((s) => s.reviewer)
  const mutation = useAddDecision(ds)
  const [note, setNote] = useState('')
  const [other, setOther] = useState('')
  const others = classNames.filter((c) => c !== sample.given_label_name)
  const hasSuggestion = sample.suggested_label !== null && sample.suggested_label !== undefined && sample.suggested_label_name !== sample.given_label_name

  function save(body: Omit<S['DecisionIn'], 'sample_id' | 'reviewer' | 'note'>) {
    mutation.mutate(
      { sample_id: sample.sample_id, reviewer: reviewer || null, note: note.trim() || null, ...body },
      {
        onSuccess: () => {
          setNote('')
          onSaved?.()
        },
      },
    )
  }
  const busy = mutation.isPending
  return (
    <div data-testid="decision-buttons" className="space-y-3">
      <div className="flex flex-wrap gap-2">
        <Button variant="secondary" disabled={busy} onClick={() => save({ decision: 'confirm_original' })}>
          <Check size={16} aria-hidden="true" /> Confirm original label
        </Button>
        <Button variant="primary" disabled={busy || !hasSuggestion} onClick={() => save({ decision: 'accept_suggestion' })}
          title={hasSuggestion ? undefined : 'There is no different suggestion for this row'}>
          <CornerDownRight size={16} aria-hidden="true" />
          {hasSuggestion ? `Accept suggestion: ${sample.suggested_label_name}` : 'Accept suggestion'}
        </Button>
        <Button variant="secondary" disabled={busy} onClick={() => save({ decision: 'dismiss' })} title="Not a label problem: keep the original and stop flagging it">
          <EyeOff size={16} aria-hidden="true" /> Dismiss
        </Button>
        <Button variant="ghost" disabled={busy} onClick={() => save({ decision: 'skip' })}>
          <SkipForward size={16} aria-hidden="true" /> Skip
        </Button>
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <label className="flex flex-col gap-1 text-xs text-muted">
          Choose another label
          <select className="rounded-button border border-line-strong bg-white px-2.5 py-1.5 text-[13px] text-ink" value={other} onChange={(e) => setOther(e.target.value)}>
            <option value="">Select a label</option>
            {others.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
        <Button variant="secondary" disabled={busy || !other} onClick={() => save({ decision: 'custom_label', final_label_name: other })}>
          <Pencil size={16} aria-hidden="true" /> Use this label
        </Button>
      </div>
      <label className="block text-xs text-muted">
        Note (optional)
        <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={500} placeholder="Why you decided this"
          className="mt-1 w-full rounded-button border border-line-strong px-2.5 py-1.5 text-[13px] text-ink" />
      </label>
      {mutation.isError ? <p role="alert" className="text-[13px] text-flag-text">{(mutation.error as Error).message}</p> : null}
    </div>
  )
}
