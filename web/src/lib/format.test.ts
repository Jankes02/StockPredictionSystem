import { describe, expect, it } from 'vitest'

import { bootstrapName, comparisonName, label, monthYear, num, pct, signedNum, signedPct } from './format'

describe('format', () => {
  it('formats percentages and signs', () => {
    expect(pct(0.23105)).toBe('23.1%')
    expect(signedPct(0.23105)).toBe('+23.1%')
    expect(signedPct(-0.0603)).toBe('−6.0%')
    expect(signedPct(-0.0003)).toBe('0.0%')
    expect(signedNum(-0.0004)).toBe('0.00')
    expect(num(1.06332)).toBe('1.06')
    expect(pct(null)).toBe('–')
  })

  it('formats dates in UTC', () => {
    expect(monthYear('2024-07-01')).toBe('Jul 2024')
  })

  it('labels known keys and humanises the rest', () => {
    expect(label('ma_trend')).toBe('MA trend')
    expect(label('some_new_key')).toBe('Some new key')
  })

  it('names bootstrap comparisons', () => {
    expect(bootstrapName('ensemble_sharpe_ci')).toBe('Ensemble Sharpe (95 % CI)')
    expect(bootstrapName('ensemble_vs_only_macd_total_return')).toBe('Ensemble − MACD alone, total return')
    expect(comparisonName('lstm', 'buy_and_hold', 'sharpe')).toBe('LSTM − Buy and hold, Sharpe')
  })
})
