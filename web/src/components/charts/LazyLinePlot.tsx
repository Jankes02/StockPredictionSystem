import { lazy, Suspense, type ComponentProps } from 'react'

import type { LinePlot as LinePlotImpl } from './LinePlot'

// Recharts is the heaviest dependency: load it after the page's text and tables
// have rendered, keeping the box at its final height so nothing shifts.
const Impl = lazy(() => import('./LinePlot').then((m) => ({ default: m.LinePlot })))

export function LinePlot(props: ComponentProps<typeof LinePlotImpl>) {
  return (
    <Suspense fallback={<div aria-hidden="true" style={{ height: props.height ?? 320 }} />}>
      <Impl {...props} />
    </Suspense>
  )
}
