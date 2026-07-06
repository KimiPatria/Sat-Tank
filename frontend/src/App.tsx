import { BrowserRouter, NavLink, Navigate, Route, Routes } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import Investigation from './pages/Investigation'
import Review from './pages/Review'
import Validation from './pages/Validation'

const tabs = [
  { to: '/dashboard', label: 'Dashboard' },
  { to: '/investigations', label: 'Investigations' },
  { to: '/review', label: 'Review' },
  { to: '/validation', label: 'Validation' },
]

export default function App() {
  return (
    <BrowserRouter>
      <header className="sticky top-0 z-20 border-b border-hairline bg-surface/80 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-6xl items-center gap-8 px-6">
          <div className="flex items-center gap-2.5">
            <span className="grid h-7 w-7 place-items-center rounded-lg bg-series-index text-sm text-white">◉</span>
            <span className="text-[15px] font-semibold tracking-tight">Oil Storage Intelligence</span>
          </div>
          <nav className="flex gap-1">
            {tabs.map((t) => (
              <NavLink
                key={t.to}
                to={t.to}
                className={({ isActive }) =>
                  `rounded-full px-4 py-1.5 text-[13px] font-medium transition-colors ${
                    isActive ? 'bg-ink text-white' : 'text-ink-2 hover:bg-ink/5'
                  }`
                }
              >
                {t.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-6 py-8">
        <Routes>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/investigations" element={<Investigation />} />
          <Route path="/investigations/:runId" element={<Investigation />} />
          <Route path="/review" element={<Review />} />
          <Route path="/validation" element={<Validation />} />
        </Routes>
      </main>
    </BrowserRouter>
  )
}
