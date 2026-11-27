const pctFmt = (digits: number) =>
  new Intl.NumberFormat('en-US', {
    style: 'percent',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })

/** 0.2310 -> "23.1%" */
export function pct(x: number | null | undefined, digits = 1): string {
  return x == null ? '–' : pctFmt(digits).format(x)
}

/** 0.0548 -> "+5.5%" */
export function signedPct(x: number | null | undefined, digits = 1): string {
  if (x == null) return '–'
  const text = pctFmt(digits).format(Math.abs(x))
  if (Number(text.replace(/[^0-9.]/g, '')) === 0) return text // no sign on a value that rounds to zero
  return (x > 0 ? '+' : '−') + text
}

/** 1.06332 -> "1.06" */
export function num(x: number | null | undefined, digits = 2): string {
  return x == null
    ? '–'
    : x.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}

export function signedNum(x: number | null | undefined, digits = 2): string {
  if (x == null) return '–'
  const text = num(Math.abs(x), digits)
  if (Number(text.replace(/[^0-9.]/g, '')) === 0) return text
  return (x > 0 ? '+' : '−') + text
}

export function int(x: number | null | undefined): string {
  return x == null ? '–' : Math.round(x).toLocaleString('en-US')
}

/** "2024-07-01" -> "Jul 2024" */
export function monthYear(date: string): string {
  const d = new Date(`${date}T00:00:00Z`)
  return d.toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' })
}

/** "2024-07-01" -> "1 Jul 2024" */
export function longDate(date: string): string {
  const d = new Date(`${date}T00:00:00Z`)
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
}

const LABELS: Record<string, string> = {
  macd: 'MACD',
  rsi: 'RSI',
  roc: 'ROC',
  bollinger: 'Bollinger',
  ma_trend: 'MA trend',
  ensemble_oos: 'Ensemble (this system)',
  buy_and_hold_oos: 'Buy and hold',
  lstm_oos: 'LSTM',
  gbm_oos: 'Gradient boosting',
  ensemble_oos_vol_scaled: 'Ensemble, volatility-scaled',
  ensemble: 'Ensemble',
  buy_and_hold: 'Buy and hold',
  bh: 'buy and hold',
  lstm: 'LSTM',
  gbm: 'Gradient boosting',
  sharpe: 'Sharpe',
  total_return: 'total return',
}

export function label(key: string): string {
  return LABELS[key] ?? key.replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase())
}

export const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-')

/** ("ensemble", "only_rsi", "sharpe") -> "Ensemble − RSI alone, Sharpe" */
export function comparisonName(a: string, b: string, statistic: string): string {
  const side = (x: string) => (x.startsWith('only_') ? `${label(x.slice(5))} alone` : label(x))
  return `${side(a)} − ${side(b)}, ${label(statistic)}`
}

/** "ensemble_sharpe_ci" or "ensemble_vs_bh_total_return" -> readable name */
export function bootstrapName(key: string): string {
  const ci = key.match(/^(.+)_(total_return|sharpe)_ci$/)
  if (ci) return `${label(ci[1]!)} ${label(ci[2]!)} (95 % CI)`
  const vs = key.match(/^(.+?)_vs_(.+)_(total_return|sharpe)$/)
  return vs ? comparisonName(vs[1]!, vs[2]!, vs[3]!) : label(key)
}
