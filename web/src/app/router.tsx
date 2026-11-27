import { createBrowserRouter, type RouteObject } from 'react-router'

import NotFound from '../pages/NotFound'
import Overview from '../pages/Overview'
import { features } from './features'
import { Layout } from './Layout'

// Every page except the landing page is its own chunk, so the chart library
// is only downloaded when a page with charts is opened.
const page = (load: () => Promise<{ default: React.ComponentType }>) => async () => ({
  Component: (await load()).default,
})

export function buildRoutes(usData: boolean = features.usData): RouteObject[] {
  const children: RouteObject[] = [
    { index: true, element: <Overview /> },
    { path: 'how-it-works', lazy: page(() => import('../pages/HowItWorks')) },
    { path: 'research/paper', lazy: page(() => import('../pages/PaperResults')) },
    { path: 'about', lazy: page(() => import('../pages/About')) },
    { path: '*', element: <NotFound /> },
  ]
  if (usData) {
    children.push(
      { path: 'research/us', lazy: page(() => import('../pages/UsResearch')) },
      { path: 'live', lazy: page(() => import('../pages/LiveBot')) },
    )
  }
  return [{ path: '/', element: <Layout usData={usData} />, children }]
}

export const router = createBrowserRouter(buildRoutes())
