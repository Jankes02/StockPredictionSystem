import type { SeriesKey } from './ChartCard'

export type BarRow = { key: string; label: string; values: Record<string, number | null>; emphasis?: boolean }

/**
 * Horizontal bars in plain HTML: one row per category, one bar per series,
 * growing from a shared zero line (negative values extend left). The value
 * sits at the bar tip, so nothing depends on hovering.
 */
export function BarList({
  rows,
  series,
  format,
  dimOthers = false,
}: {
  rows: BarRow[]
  series: SeriesKey[]
  format: (v: number) => string
  /** Grey every row except the emphasised one (single-series highlight). */
  dimOthers?: boolean
}) {
  const all = rows.flatMap((r) => series.map((s) => r.values[s.key] ?? 0))
  // 18 % headroom on each used side leaves space for the value label at the tip
  const lo = Math.min(0, ...all) * 1.18
  const hi = Math.max(0, ...all) * 1.18
  const span = hi - lo || 1
  const zero = (-lo / span) * 100

  return (
    <ul className="space-y-3">
      {rows.map((r) => (
        <li key={r.key} className="grid grid-cols-[minmax(6.5rem,11rem)_1fr] items-center gap-3">
          <span className={`text-sm ${r.emphasis ? 'font-semibold text-slate-900 dark:text-slate-50' : ''}`}>
            {r.label}
          </span>
          <div className="space-y-1">
            {series.map((s) => {
              const v = r.values[s.key]
              if (v == null) return null
              const width = (Math.abs(v) / span) * 100
              const left = v >= 0 ? zero : zero - width
              const color = dimOthers && !r.emphasis ? 'var(--muted)' : s.color
              return (
                <div key={s.key} className="relative h-5">
                  <span
                    aria-hidden="true"
                    className="absolute inset-y-0 w-px"
                    style={{ left: `${zero}%`, background: 'var(--axis)' }}
                  />
                  <span
                    aria-hidden="true"
                    className={`absolute top-0.5 h-4 ${v >= 0 ? 'rounded-r' : 'rounded-l'}`}
                    style={{ left: `${left}%`, width: `${Math.max(width, 0.4)}%`, background: color }}
                  />
                  <span
                    className="absolute top-0 text-xs leading-5 whitespace-nowrap text-slate-700 tabular-nums dark:text-slate-300"
                    style={
                      v >= 0
                        ? { left: `calc(${left + width}% + 6px)` }
                        : { right: `calc(${100 - left}% + 6px)` }
                    }
                  >
                    {series.length > 1 && <span className="sr-only">{s.label}: </span>}
                    {format(v)}
                  </span>
                </div>
              )
            })}
          </div>
        </li>
      ))}
    </ul>
  )
}
