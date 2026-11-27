export type NavRoute = {
  path: string
  label: string
  /** Pages built on Alpaca data are hidden unless the usData flag is on. */
  usData?: boolean
}

export const NAV_ROUTES: readonly NavRoute[] = [
  { path: '/', label: 'Overview' },
  { path: '/how-it-works', label: 'How it works' },
  { path: '/research/paper', label: 'Paper results' },
  { path: '/research/us', label: 'US research', usData: true },
  { path: '/live', label: 'Live bot', usData: true },
  { path: '/about', label: 'About' },
]

export function visibleRoutes(usData: boolean): NavRoute[] {
  return NAV_ROUTES.filter((r) => usData || !r.usData)
}
