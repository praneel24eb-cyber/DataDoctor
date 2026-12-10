import { Inbox } from 'lucide-react'
import type { ReactNode } from 'react'

export function EmptyState({ title, children, action, icon }: { title: string; children?: ReactNode; action?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-2 rounded-card border border-dashed border-line-strong bg-card px-6 py-10 text-center">
      <div className="text-muted" aria-hidden="true">
        {icon ?? <Inbox size={28} />}
      </div>
      <h3 className="text-base font-semibold text-ink">{title}</h3>
      {children ? <p className="max-w-md text-sm text-muted">{children}</p> : null}
      {action ? <div className="mt-2">{action}</div> : null}
    </div>
  )
}
