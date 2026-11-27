import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { renderPage } from '../test/renderPage'

afterEach(() => vi.unstubAllGlobals())

const verdict = () => screen.getByText(/^(BUY|SELL|HOLD)$/)

describe('decision simulator', () => {
  it('reacts to mode, votes and the minimum confidence', async () => {
    renderPage('/how-it-works')
    await screen.findByRole('heading', { name: 'Try the decision agent' }, { timeout: 5000 })
    expect(verdict()).toHaveTextContent('BUY') // 0.45 + 0.12 + 0.195 = 0.765 >= 0.7

    await userEvent.click(screen.getByRole('radio', { name: 'Passive' }))
    expect(verdict()).toHaveTextContent('HOLD') // below the passive threshold 1.2

    await userEvent.click(screen.getByRole('radio', { name: 'Aggressive' }))
    const macd = screen.getByRole('group', { name: 'MACD vote' })
    await userEvent.click(within(macd).getByRole('radio', { name: 'Sell' }))
    expect(verdict()).toHaveTextContent('HOLD') // -0.45 + 0.12 + 0.195 = -0.135
    expect(screen.getByLabelText('Scenario')).toHaveValue('custom')
  })

  it('loads a scenario', async () => {
    renderPage('/how-it-works')
    await userEvent.selectOptions(await screen.findByLabelText('Scenario', {}, { timeout: 5000 }), 'dip')
    expect(screen.getAllByText(/against the trend \(passive mode\)/)).toHaveLength(2)
  })
})
