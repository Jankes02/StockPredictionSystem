import { useState, type ReactNode } from 'react'

/**
 * A chart with its accessible twin: every chart can be switched to a table
 * holding the same values (tooltips enhance, they never gate).
 */
export function ChartCard({
  title,
  subtitle,
  legend,
  chart,
  table,
}: {
  title: string
  subtitle?: ReactNode
  legend?: ReactNode
  chart: ReactNode
  table: ReactNode
}) {
  const [showTable, setShowTable] = useState(false)
  return (
    <figure className="rounded-xl border border-slate-200 p-4 sm:p-5 dark:border-slate-800">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <figcaption>
          <div className="font-medium text-slate-900 dark:text-slate-50">{title}</div>
          {subtitle && <div className="mt-0.5 text-sm text-slate-500 dark:text-slate-400">{subtitle}</div>}
        </figcaption>
        <button
          type="button"
          aria-pressed={showTable}
          onClick={() => setShowTable((v) => !v)}
          className="rounded-md border border-slate-200 px-2.5 py-1 text-xs hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
        >
          {showTable ? 'Show chart' : 'Show table'}
        </button>
      </div>
      {!showTable && legend && <div className="mt-3">{legend}</div>}
      <div className="mt-4">{showTable ? table : chart}</div>
    </figure>
  )
}

export type SeriesKey = { key: string; label: string; color: string }

/** Legend that mirrors the mark: a short line for line charts, a square for bars. */
export function Legend({ series, mark = 'line' }: { series: SeriesKey[]; mark?: 'line' | 'rect' }) {
  if (series.length < 2) return null
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-slate-600 dark:text-slate-400">
      {series.map((s) => (
        <li key={s.key} className="inline-flex items-center gap-2">
          <span
            aria-hidden="true"
            className={mark === 'line' ? 'h-0.5 w-4 rounded-full' : 'size-2.5 rounded-sm'}
            style={{ background: s.color }}
          />
          {s.label}
        </li>
      ))}
    </ul>
  )
}
