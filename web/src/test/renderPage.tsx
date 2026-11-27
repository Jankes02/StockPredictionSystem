import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { vi } from 'vitest'

import { buildRoutes } from '../app/router'

export const DATA_DIR = resolve(__dirname, '../../public/data')

/** Serve /data/*.json from the exported files, render the app at `path`. */
export function renderPage(path: string, usData = true) {
  // Recharts' ResponsiveContainer measures its parent; jsdom has no layout.
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  )
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      const file = resolve(DATA_DIR, url.replace(/^\/data\//, ''))
      try {
        return new Response(readFileSync(file, 'utf-8'), { status: 200 })
      } catch {
        return new Response('', { status: 404 })
      }
    }),
  )
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const router = createMemoryRouter(buildRoutes(usData), { initialEntries: [path] })
  return render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  )
}
