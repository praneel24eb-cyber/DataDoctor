import type { ReactNode } from 'react'
import { cx } from './cx'

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={cx('rounded-card border border-line bg-card p-6 shadow-card', className)}>{children}</section>
}

export function SectionTitle({ children, info }: { children: ReactNode; info?: ReactNode }) {
  return (
    <h2 className="mb-3 flex items-center gap-1.5 text-lg font-semibold text-ink">
      {children}
      {info}
    </h2>
  )
}
