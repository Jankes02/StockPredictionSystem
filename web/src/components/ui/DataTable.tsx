import { useMemo, useState, type ReactNode } from 'react'

export type Column<T> = {
  key: string
  header: string
  render: (row: T) => ReactNode
  /** Enables sorting on this column. */
  sortValue?: (row: T) => number | string | null
  align?: 'left' | 'right'
  /** Let long text wrap instead of scrolling the table sideways. */
  wrap?: boolean
}

type Sort = { key: string; dir: 'asc' | 'desc' } | null

export function DataTable<T>({
  columns,
  rows,
  caption,
  rowKey,
  initialSort = null,
}: {
  columns: Column<T>[]
  rows: T[]
  caption: string
  rowKey: (row: T, index: number) => string
  initialSort?: Sort
}) {
  const [sort, setSort] = useState<Sort>(initialSort)

  const sorted = useMemo(() => {
    const col = sort && columns.find((c) => c.key === sort.key)
    if (!sort || !col?.sortValue) return rows
    const get = col.sortValue
    return [...rows].sort((a, b) => {
      const x = get(a)
      const y = get(b)
      if (x == null) return 1
      if (y == null) return -1
      const cmp = x < y ? -1 : x > y ? 1 : 0
      return sort.dir === 'asc' ? cmp : -cmp
    })
  }, [rows, columns, sort])

  function toggle(key: string) {
    setSort((s) => (s?.key === key ? { key, dir: s.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: 'desc' }))
  }

  return (
    <div
      className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-sky-500"
      tabIndex={0}
      role="region"
      aria-label={caption}
    >
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-slate-200 dark:border-slate-800">
            {columns.map((c) => {
              const active = sort?.key === c.key
              const ariaSort = active ? (sort.dir === 'asc' ? 'ascending' : 'descending') : undefined
              return (
                <th
                  key={c.key}
                  scope="col"
                  aria-sort={ariaSort}
                  className={`px-3 py-2 font-medium whitespace-nowrap text-slate-500 dark:text-slate-400 ${
                    c.align === 'right' ? 'text-right' : 'text-left'
                  }`}
                >
                  {c.sortValue ? (
                    <button
                      type="button"
                      onClick={() => toggle(c.key)}
                      className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-slate-100"
                    >
                      {c.header}
                      <span aria-hidden="true">{active ? (sort.dir === 'asc' ? '▲' : '▼') : '↕'}</span>
                    </button>
                  ) : (
                    c.header
                  )}
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {sorted.map((row, i) => (
            <tr
              key={rowKey(row, i)}
              className="border-b border-slate-100 last:border-0 dark:border-slate-900"
            >
              {columns.map((c) => (
                <td
                  key={c.key}
                  className={`px-3 py-2 align-top ${c.wrap ? 'min-w-48' : 'whitespace-nowrap'} ${c.align === 'right' ? 'text-right tabular-nums' : ''}`}
                >
                  {c.render(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
