import { screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { Live } from '../data/schemas'
import { renderPage } from '../test/renderPage'

afterEach(() => vi.unstubAllGlobals())

const curve = (values: number[]) => values.map((value, i) => ({ date: `2026-12-0${i + 1}`, value }))

const LIVE: Live = {
  schema_version: 1,
  generated_utc: '2026-12-04T08:05:00+00:00',
  selection: { mode: 'aggressive', min_confidence: 0.25, selected_utc: '2026-11-26T22:12:26+00:00' },
  forward_test_not_before: '2027-05-27',
  metrics: {
    sessions: 3,
    live_total_return: 0.005,
    shadow_total_return: 0.004,
    live_max_drawdown: -0.00495,
    orders_matching_shadow: 1,
    orders_compared: 1,
  },
  curves: { live: curve([1, 1.01, 1.005]), shadow: curve([1, 1.009, 1.004]) },
  latest: {
    decision_date: '2026-12-03',
    fill_date: '2026-12-04',
    status: 'submitted',
    dry_run: false,
    signals: [
      { symbol: 'AAPL', agent: 'macd', signal: 1, confidence: 0.42 },
      { symbol: 'AAPL', agent: 'ma_trend', signal: 1, confidence: 0.05 },
      { symbol: 'KO', agent: 'macd', signal: 0, confidence: 0 },
      { symbol: 'KO', agent: 'ma_trend', signal: -1, confidence: 0.02 },
    ],
    decisions: [{ symbol: 'AAPL', action: 'BUY', score: 0.49, filtered: false }],
  },
  holdings: [{ symbol: 'AAPL', weight: 0.1 }],
  orders: [
    { decision_date: '2026-12-03', fill_date: '2026-12-04', symbol: 'AAPL', side: 'buy', status: 'filled' },
  ],
  runs: [
    {
      decision_date: '2026-12-03',
      fill_date: '2026-12-04',
      status: 'submitted',
      dry_run: false,
      started_utc: '2026-12-04T08:00:00+00:00',
    },
  ],
}

describe('Live bot page', () => {
  it('shows status, signals, decisions and holdings', async () => {
    renderPage('/live', true, { 'live.json': LIVE })
    const status = (await screen.findByRole('heading', { name: 'Status' }, { timeout: 5000 })).closest(
      'section',
    )!
    expect(within(status).getByText('+0.50%')).toBeInTheDocument()
    expect(within(status).getByText('1 / 1')).toBeInTheDocument()

    const grid = screen.getByRole('table', { name: 'Latest signal of each agent for each stock' })
    expect(within(grid).getByText('AAPL')).toBeInTheDocument()
    expect(within(grid).queryByText('KO')).toBeNull() // only MA trend voted: hidden by default
    expect(screen.getByText(/\(1 of 2\)/)).toBeInTheDocument()

    expect(screen.getByText('score +0.49')).toBeInTheDocument()
    expect(screen.getByText('10% invested, 90% cash')).toBeInTheDocument()
  })

  it('has an empty state before the first snapshot', async () => {
    renderPage('/live', true, { 'live.json': null })
    expect(
      await screen.findByText(
        'The first snapshot of the bot has not been published yet.',
        {},
        { timeout: 5000 },
      ),
    ).toBeInTheDocument()
  })
})
