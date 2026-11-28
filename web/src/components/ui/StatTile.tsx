import type { ReactNode } from 'react'

export function StatTile({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
      <dt className="text-sm text-slate-500 dark:text-slate-400">{label}</dt>
      <dd className="mt-1 text-2xl font-semibold text-slate-900 dark:text-slate-50">{value}</dd>
      {sub && <dd className="mt-1 text-sm text-slate-500 dark:text-slate-400">{sub}</dd>}
    </div>
  )
}

// Layout per number of tiles, so no row ends with an empty gap. A lone tile in the last row is centred,
// and two tiles under three sit centred under the gaps of the row above (a grid twice as fine, each
// tile spanning two columns). Full class names so Tailwind can find them in the source.
const LAYOUT = {
  3: [
    'grid-cols-4 *:col-span-2 [&>:nth-child(3)]:col-start-2', // 2 + 1 centred
    'sm:grid-cols-3 sm:*:col-span-1 sm:[&>:nth-child(3)]:col-start-auto', // 3
  ].join(' '),
  4: 'grid-cols-2 lg:grid-cols-4', // 2 + 2, then 4
  5: [
    'grid-cols-4 *:col-span-2 [&>:nth-child(5)]:col-start-2', // 2 + 2 + 1 centred
    'sm:grid-cols-6 sm:[&>:nth-child(4)]:col-start-2 sm:[&>:nth-child(5)]:col-start-auto', // 3 + 2 centred
    'lg:grid-cols-5 lg:*:col-span-1 lg:[&>:nth-child(4)]:col-start-auto', // 5
  ].join(' '),
} as const

/** `count` is the number of tiles inside, which picks a layout with no empty gaps. */
export function StatGrid({ children, count = 5 }: { children: ReactNode; count?: keyof typeof LAYOUT }) {
  // auto-rows-fr: every row as tall as the tallest, so a tile alone in its row matches the others.
  return <dl className={`grid auto-rows-fr gap-3 ${LAYOUT[count]}`}>{children}</dl>
}
