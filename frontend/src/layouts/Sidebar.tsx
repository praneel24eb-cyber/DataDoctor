import { NavLink, useLocation } from 'react-router-dom'
import { useConfig } from '../api/hooks'
import { cx } from '../components/cx'
import { filterQuery } from '../state/filters'
import { useUi } from '../state/ui'
import { NAV } from './nav'
import { useDsParam } from './dataset'

export function Sidebar() {
  const urlDs = useDsParam()
  const lastDs = useUi((s) => s.lastDs)
  const preferred = useUi((s) => s.preferredMode)
  const config = useConfig()
  const ds = urlDs ?? lastDs ?? config.data?.default_ds ?? null
  const { search } = useLocation()
  const keep = filterQuery(new URLSearchParams(search))
  const items = NAV.filter((n) => !(n.benchmarkOnly && preferred === 'real-use'))
  return (
    <nav aria-label="Main" className="flex w-60 shrink-0 flex-col border-r border-line bg-card">
      <div className="flex h-14 items-center gap-2.5 border-b border-line px-5">
        <span aria-hidden="true" className="flex h-7 w-7 items-center justify-center rounded-md bg-navy text-sm font-bold text-white">D</span>
        <span className="text-[17px] font-semibold text-navy">DataDoctor</span>
      </div>
      <ul className="flex-1 space-y-0.5 overflow-y-auto p-3">
        {items.map((n) => {
          const to = n.dataset ? (ds ? `/d/${encodeURIComponent(ds)}/${n.path}${n.key === 'inspector' ? '' : keep}` : '/') : n.path
          const disabled = n.dataset && !ds
          return (
            <li key={n.key}>
              <NavLink
                to={to}
                end={n.path === '/'}
                aria-disabled={disabled || undefined}
                title={disabled ? 'Load a demo or run an audit first' : undefined}
                className={({ isActive }) =>
                  cx(
                    'flex items-center gap-3 rounded-button px-3 py-2 text-sm font-medium transition-colors',
                    isActive && !disabled ? 'bg-[#EAF0F8] text-navy' : 'text-ink hover:bg-subtle',
                    disabled && 'opacity-50',
                  )
                }
              >
                <n.icon size={18} aria-hidden="true" />
                {n.label}
              </NavLink>
            </li>
          )
        })}
      </ul>
      <p className="border-t border-line px-5 py-3 text-xs text-muted">Runs on this computer. Nothing is uploaded.</p>
    </nav>
  )
}
