/**
 * Diverging matrix on [-1, 1]: blue for positive, red for negative and a
 * neutral grey at zero. Rendered as a real table, so every value is in the DOM.
 */
export function Heatmap({
  labels,
  matrix,
  caption,
  format,
}: {
  labels: string[]
  matrix: (number | null)[][]
  caption: string
  format: (v: number) => string
}) {
  return (
    <div
      className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-sky-500"
      tabIndex={0}
      role="region"
      aria-label={caption}
    >
      <table className="border-separate border-spacing-0.5 text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            <td />
            {labels.map((l) => (
              <th
                key={l}
                scope="col"
                className="px-2 pb-1 text-xs font-medium text-slate-500 dark:text-slate-400"
              >
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th
                scope="row"
                className="pr-3 text-right text-xs font-medium text-slate-500 dark:text-slate-400"
              >
                {labels[i]}
              </th>
              {row.map((v, j) => {
                // cap the fill at 55 %: the value text keeps >= 5:1 contrast in both themes
                const strength = v == null ? 0 : Math.round(Math.min(Math.abs(v), 1) * 55)
                const pole = v != null && v < 0 ? 'var(--div-neg)' : 'var(--div-pos)'
                return (
                  <td
                    key={labels[j]}
                    title={v == null ? undefined : `${labels[i]} × ${labels[j]}: ${format(v)}`}
                    className="h-11 w-16 rounded text-center text-xs tabular-nums"
                    style={{
                      color: 'var(--ink)',
                      background: `color-mix(in oklab, ${pole} ${strength}%, var(--div-mid))`,
                    }}
                  >
                    {v == null ? '–' : format(v)}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
