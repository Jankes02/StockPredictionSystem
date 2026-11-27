import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { describe, expect, it } from 'vitest'

import { buildRoutes } from './router'

function renderAt(path: string, usData: boolean) {
  const router = createMemoryRouter(buildRoutes(usData), { initialEntries: [path] })
  render(<RouterProvider router={router} />)
  return router
}

describe('layout and routing', () => {
  it('hides Alpaca-based pages when US data is disabled', () => {
    renderAt('/', false)
    const nav = screen.getByRole('navigation', { name: 'Main' })
    expect(nav).toHaveTextContent('Paper results')
    expect(nav).not.toHaveTextContent('US research')
    expect(nav).not.toHaveTextContent('Live bot')
  })

  it('shows Alpaca-based pages when US data is enabled', () => {
    renderAt('/', true)
    expect(screen.getByRole('link', { name: 'Live bot' })).toBeInTheDocument()
  })

  it('treats a disabled page as not found', () => {
    renderAt('/live', false)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Page not found')
  })

  it('navigates between pages and marks the active link', async () => {
    renderAt('/', false)
    await userEvent.click(screen.getByRole('link', { name: 'How it works' }))
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('How it works')
    expect(screen.getByRole('link', { name: 'How it works' })).toHaveAttribute('aria-current', 'page')
  })
})
