import type { Curve } from '../data/schemas'

export type Row = Record<string, number | string | null>

/** Join several {date, value} curves into rows keyed by date (one column per series). */
export function mergeCurves(curves: Record<string, Curve | undefined>): Row[] {
  const byDate = new Map<string, Row>()
  for (const [key, curve] of Object.entries(curves)) {
    for (const p of curve ?? []) {
      const row = byDate.get(p.date) ?? { date: p.date }
      row[key] = p.value
      byDate.set(p.date, row)
    }
  }
  return [...byDate.values()].sort((a, b) => String(a.date).localeCompare(String(b.date)))
}

/** Last row of every calendar month: a compact table view of a daily curve. */
export function monthEnds(rows: Row[]): Row[] {
  return rows.filter((r, i) => {
    const next = rows[i + 1]
    return !next || String(next.date).slice(0, 7) !== String(r.date).slice(0, 7)
  })
}
