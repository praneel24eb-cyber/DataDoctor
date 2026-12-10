import {
  Activity, BookOpen, Database, FlaskConical, GitBranch, History, Home, LayoutDashboard, ListChecks, Map as MapIcon,
  ScanSearch, Sheet, UploadCloud, type LucideIcon,
} from 'lucide-react'

export interface NavItem {
  key: string
  label: string
  icon: LucideIcon
  /** Path under /d/:ds (dataset pages) or an absolute path. */
  path: string
  dataset: boolean
  /** Only meaningful with ground truth (hidden in Real-Use view). */
  benchmarkOnly?: boolean
}

/** Sidebar (plan P6b). "Detection Analysis" and "LLM Judge" are Phase 2 and are not listed. */
export const NAV: NavItem[] = [
  { key: 'home', label: 'Home', icon: Home, path: '/', dataset: false },
  { key: 'intake', label: 'Data Intake', icon: UploadCloud, path: '/intake', dataset: false },
  { key: 'overview', label: 'Overview', icon: LayoutDashboard, path: 'overview', dataset: true },
  { key: 'map', label: 'Embedding Map', icon: MapIcon, path: 'map', dataset: true },
  { key: 'routing', label: 'Routing and Triage', icon: GitBranch, path: 'routing', dataset: true },
  { key: 'queue', label: 'Review Queue', icon: ListChecks, path: 'queue', dataset: true },
  { key: 'inspector', label: 'Sample Inspector', icon: ScanSearch, path: 'inspector', dataset: true },
  { key: 'budget', label: 'Budget and Impact', icon: Activity, path: 'budget', dataset: true },
  { key: 'hygiene', label: 'Data Hygiene', icon: Database, path: 'hygiene', dataset: true },
  { key: 'decisions', label: 'Decisions and History', icon: History, path: 'decisions', dataset: true },
  { key: 'export', label: 'Export and Reports', icon: Sheet, path: 'export', dataset: true },
  { key: 'research', label: 'Research Results', icon: FlaskConical, path: '/research', dataset: false, benchmarkOnly: true },
  { key: 'help', label: 'Methodology and Help', icon: BookOpen, path: '/help', dataset: false },
]
