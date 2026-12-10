import * as Toast from '@radix-ui/react-toast'
import { CheckCircle2, Info, XCircle, X } from 'lucide-react'
import { useToasts } from '../state/toast'

const ICON = { success: CheckCircle2, error: XCircle, info: Info } as const
const TONE = { success: 'text-clear-text', error: 'text-flag-text', info: 'text-llm-text' } as const

export function Toaster() {
  const { toasts, dismiss } = useToasts()
  return (
    <Toast.Provider duration={4500} label="Notifications">
      {toasts.map((t) => {
        const Icon = ICON[t.tone]
        return (
          <Toast.Root
            key={t.id}
            onOpenChange={(open) => !open && dismiss(t.id)}
            className="fade-in flex w-80 items-start gap-3 rounded-card border border-line bg-white p-4 shadow-lg"
          >
            <Icon size={18} className={TONE[t.tone]} aria-hidden="true" />
            <div className="flex-1">
              <Toast.Title className="text-sm font-semibold">{t.title}</Toast.Title>
              {t.description ? <Toast.Description className="mt-0.5 text-[13px] text-muted">{t.description}</Toast.Description> : null}
            </div>
            <Toast.Close aria-label="Dismiss notification" className="text-muted hover:text-ink">
              <X size={16} aria-hidden="true" />
            </Toast.Close>
          </Toast.Root>
        )
      })}
      <Toast.Viewport className="fixed right-6 bottom-6 z-50 flex flex-col gap-2" />
    </Toast.Provider>
  )
}
