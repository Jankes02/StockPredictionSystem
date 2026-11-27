import { createBrowserRouter, type RouteObject } from 'react-router'

import About from '../pages/About'
import HowItWorks from '../pages/HowItWorks'
import LiveBot from '../pages/LiveBot'
import NotFound from '../pages/NotFound'
import Overview from '../pages/Overview'
import PaperResults from '../pages/PaperResults'
import UsResearch from '../pages/UsResearch'
import { features } from './features'
import { Layout } from './Layout'

export function buildRoutes(usData: boolean = features.usData): RouteObject[] {
  const children: RouteObject[] = [
    { index: true, element: <Overview /> },
    { path: 'how-it-works', element: <HowItWorks /> },
    { path: 'research/paper', element: <PaperResults /> },
    { path: 'about', element: <About /> },
    { path: '*', element: <NotFound /> },
  ]
  if (usData) {
    children.push({ path: 'research/us', element: <UsResearch /> }, { path: 'live', element: <LiveBot /> })
  }
  return [{ path: '/', element: <Layout usData={usData} />, children }]
}

export const router = createBrowserRouter(buildRoutes())
