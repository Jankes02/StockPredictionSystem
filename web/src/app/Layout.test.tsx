import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { renderPage } from '../test/renderPage'

const renderAt = (path: string, usData: boolean) => renderPage(path, usData)
afterEach(() => vi.unstubAllGlobals())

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
    expect(await screen.findByRole('heading', { level: 1, name: 'How it works' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'How it works' })).toHaveAttribute('aria-current', 'page')
  })
})
