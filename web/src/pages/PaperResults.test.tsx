import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { DATA_DIR, renderPage } from '../test/renderPage'

afterEach(() => vi.unstubAllGlobals())

describe.skipIf(!existsSync(resolve(DATA_DIR, 'paper_wig20.json')))('Paper results page', () => {
  it('shows the published WIG20 headline', async () => {
    renderPage('/research/paper')
    const tiles = await screen.findByRole('heading', { name: 'Headline' }, { timeout: 5000 })
    const section = tiles.closest('section')!
    expect(within(section).getByText('+23.1%')).toBeInTheDocument()
    expect(within(section).getByText('1.06')).toBeInTheDocument()
  })

  it('switches market and offers a table view of each chart', async () => {
    renderPage('/research/paper')
    await screen.findByRole('heading', { name: 'Headline' }, { timeout: 5000 })
    await userEvent.click(screen.getByRole('radio', { name: 'FTSE 100' }))
    expect(await screen.findByText('FTSE 100: growth of 1')).toBeInTheDocument()
    const toggles = screen.getAllByRole('button', { name: 'Show table' })
    await userEvent.click(toggles[0]!)
    expect(screen.getByRole('table', { name: 'Month-end values of the equity curves' })).toBeInTheDocument()
  })

  it('reports a missing dataset instead of crashing', async () => {
    renderPage('/research/us', false)
    expect(await screen.findByRole('heading', { level: 1 })).toHaveTextContent('Page not found')
  })
})
