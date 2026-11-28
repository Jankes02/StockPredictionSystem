import { NavLink, Outlet } from 'react-router'

import { visibleRoutes } from './routes'

const REPO_URL = 'https://github.com/Jankes02/StockPredictionSystem'
const DOI_URL = 'https://doi.org/10.1109/ACCESS.2026.3735585'

export function Layout({ usData }: { usData: boolean }) {
  const routes = visibleRoutes(usData)
  return (
    <div className="flex min-h-screen flex-col">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:rounded focus:bg-sky-600 focus:px-3 focus:py-2 focus:text-white"
      >
        Skip to content
      </a>
      <header className="border-b border-slate-200 dark:border-slate-800">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4">
          <NavLink to="/" className="font-semibold text-slate-900 dark:text-slate-50">
            Stock Prediction System
          </NavLink>
          <nav aria-label="Main">
            <ul className="flex flex-wrap gap-1 text-sm">
              {routes.map((r) => (
                <li key={r.path}>
                  <NavLink
                    to={r.path}
                    end={r.path === '/'}
                    className={({ isActive }) =>
                      `block rounded-md px-3 py-1.5 transition-colors ${
                        isActive
                          ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                          : 'hover:bg-slate-100 dark:hover:bg-slate-800'
                      }`
                    }
                  >
                    {r.label}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>

      <main id="main" className="mx-auto min-h-screen w-full max-w-6xl flex-1 px-4 py-10">
        <Outlet />
      </main>

      <footer className="border-t border-slate-200 text-sm text-slate-500 dark:border-slate-800 dark:text-slate-400">
        <div className="mx-auto flex max-w-6xl flex-wrap justify-between gap-2 px-4 py-6">
          <p>Research project. Paper trading only, not investment advice.</p>
          <span className="flex gap-4">
            <a className="underline hover:text-slate-900 dark:hover:text-slate-100" href={DOI_URL}>
              Article (IEEE Access)
            </a>
            <a className="underline hover:text-slate-900 dark:hover:text-slate-100" href={REPO_URL}>
              Source on GitHub
            </a>
          </span>
        </div>
      </footer>
    </div>
  )
}
