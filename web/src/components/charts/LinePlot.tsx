import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type { Row } from '../../lib/curves'
import type { SeriesKey } from './ChartCard'

const AXIS_TICK = { fill: 'var(--ink-2)', fontSize: 12 }

export function LinePlot({
  rows,
  series,
  xKey,
  xType = 'category',
  formatX,
  formatY,
  baseline,
  height = 320,
  ariaLabel,
}: {
  rows: Row[]
  series: SeriesKey[]
  xKey: string
  xType?: 'category' | 'number'
  formatX: (x: string | number) => string
  formatY: (y: number) => string
  /** Draws a hairline at this y (e.g. 1.0 = the starting value of a normalised curve). */
  baseline?: number
  height?: number
  ariaLabel: string
}) {
  return (
    <div role="img" aria-label={ariaLabel} style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis
            dataKey={xKey}
            type={xType}
            domain={xType === 'number' ? ['dataMin', 'dataMax'] : undefined}
            tickFormatter={formatX}
            tick={AXIS_TICK}
            tickLine={false}
            axisLine={{ stroke: 'var(--axis)' }}
            minTickGap={40}
          />
          <YAxis
            tickFormatter={formatY}
            tick={AXIS_TICK}
            tickLine={false}
            axisLine={false}
            width={56}
            domain={['auto', 'auto']}
          />
          {baseline !== undefined && <ReferenceLine y={baseline} stroke="var(--axis)" />}
          <Tooltip
            cursor={{ stroke: 'var(--axis)', strokeWidth: 1 }}
            content={({ active, payload, label }) => (
              <TooltipBody
                active={active}
                row={payload?.[0]?.payload as Row | undefined}
                label={label}
                series={series}
                formatX={formatX}
                formatY={formatY}
              />
            )}
          />
          {series.map((s) => (
            <Line
              key={s.key}
              dataKey={s.key}
              name={s.label}
              stroke={s.color}
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              dot={false}
              activeDot={{ r: 4, fill: s.color, stroke: 'var(--surface)', strokeWidth: 2 }}
              isAnimationActive={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function TooltipBody({
  active,
  row,
  label,
  series,
  formatX,
  formatY,
}: {
  active?: boolean
  row?: Row
  label?: string | number
  series: SeriesKey[]
  formatX: (x: string | number) => string
  formatY: (y: number) => string
}) {
  if (!active || !row) return null
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm shadow-md dark:border-slate-700 dark:bg-slate-900">
      {label !== undefined && (
        <div className="mb-1 text-xs text-slate-500 dark:text-slate-400">{formatX(label)}</div>
      )}
      {series.map((s) => {
        const v = row[s.key]
        if (typeof v !== 'number') return null
        return (
          <div key={s.key} className="flex items-center gap-2">
            <span aria-hidden="true" className="h-0.5 w-3 rounded-full" style={{ background: s.color }} />
            <span className="font-semibold text-slate-900 tabular-nums dark:text-slate-50">{formatY(v)}</span>
            <span className="text-slate-500 dark:text-slate-400">{s.label}</span>
          </div>
        )
      })}
    </div>
  )
}
