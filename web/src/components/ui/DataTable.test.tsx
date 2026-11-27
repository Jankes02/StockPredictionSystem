import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'

import { DataTable } from './DataTable'

type R = { name: string; sharpe: number | null }
const rows: R[] = [
  { name: 'b', sharpe: 0.5 },
  { name: 'a', sharpe: 1.2 },
  { name: 'c', sharpe: null },
]

function names() {
  return screen
    .getAllByRole('row')
    .slice(1)
    .map((r) => within(r).getAllByRole('cell')[0]!.textContent)
}

describe('DataTable', () => {
  it('sorts by a column, descending first, nulls last', async () => {
    render(
      <DataTable<R>
        caption="t"
        rows={rows}
        rowKey={(r) => r.name}
        columns={[
          { key: 'name', header: 'Name', render: (r) => r.name },
          { key: 'sharpe', header: 'Sharpe', sortValue: (r) => r.sharpe, render: (r) => String(r.sharpe) },
        ]}
      />,
    )
    expect(names()).toEqual(['b', 'a', 'c'])
    const button = screen.getByRole('button', { name: /Sharpe/ })
    await userEvent.click(button)
    expect(names()).toEqual(['a', 'b', 'c'])
    expect(screen.getByRole('columnheader', { name: /Sharpe/ })).toHaveAttribute('aria-sort', 'descending')
    await userEvent.click(button)
    expect(names()).toEqual(['b', 'a', 'c'])
  })
})
