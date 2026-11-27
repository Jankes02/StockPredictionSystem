import { useEffect, type ReactNode } from 'react'

const SITE = 'Stock Prediction System'

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  useEffect(() => {
    document.title = title === SITE ? SITE : `${title} · ${SITE}`
  }, [title])
  return (
    <header className="mb-8 max-w-3xl">
      <h1 className="text-3xl font-bold tracking-tight">{title}</h1>
      {children && <div className="mt-3 text-lg">{children}</div>}
    </header>
  )
}

export function ComingSoon() {
  return (
    <p className="rounded-lg border border-dashed border-slate-300 p-6 text-slate-500 dark:border-slate-700">
      This section is under construction.
    </p>
  )
}
