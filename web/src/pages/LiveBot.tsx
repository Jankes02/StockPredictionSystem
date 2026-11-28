import { useState } from 'react'

import { BarList } from '../components/charts/BarList'
import { ChartCard, Legend, type SeriesKey } from '../components/charts/ChartCard'
import { LinePlot } from '../components/charts/LazyLinePlot'
import { PageHeader } from '../components/PageHeader'
import { DataTable } from '../components/ui/DataTable'
import { QueryState } from '../components/ui/QueryState'
import { Section } from '../components/ui/Section'
import { StatGrid, StatTile } from '../components/ui/StatTile'
import { useLive } from '../data/queries'
import type { Live } from '../data/schemas'
import { mergeCurves, type Row } from '../lib/curves'
import { int, label, longDate, num, pct, signedNum, signedPct } from '../lib/format'

const AGENT_ORDER = ['macd', 'rsi', 'roc', 'bollinger', 'ma_trend']

export default function LiveBot() {
  const query = useLive()
  return (
    <>
      <PageHeader title="Live bot">
        The forward test: the frozen system trades an Alpaca paper account every weekday, deciding at the
        close and filling with market-on-open orders. A shadow backtest of the same system over the same
        sessions shows whether the bot does what the research says it should.
      </PageHeader>
      <QueryState query={query}>
        {(data) =>
          data ? (
            <Dashboard data={data} />
          ) : (
            <p className="rounded-lg border border-dashed border-slate-300 p-6 dark:border-slate-700">
              The first snapshot of the bot has not been published yet.
            </p>
          )
        }
      </QueryState>
    </>
  )
}

function Dashboard({ data }: { data: Live }) {
  const m = data.metrics
  const last = data.runs[0]
  return (
    <>
      <p className="text-sm text-slate-500 dark:text-slate-400">
        Updated {new Date(data.generated_utc).toUTCString().replace('GMT', 'UTC')}. Frozen selection: mode{' '}
        {data.selection.mode}, minimum confidence {num(data.selection.min_confidence)}.
      </p>

      <Section title="Status">
        <StatGrid>
          <StatTile
            label="Last run"
            value={last ? <RunStatus status={last.status} dryRun={last.dry_run} /> : '–'}
            sub={
              last ? `Decided ${longDate(last.decision_date)}, fills ${longDate(last.fill_date)}` : undefined
            }
          />
          <StatTile label="Sessions recorded" value={int(m.sessions)} />
          <StatTile
            label="Paper account return"
            value={signedPct(m.live_total_return, 2)}
            sub={`Shadow backtest ${signedPct(m.shadow_total_return, 2)}`}
          />
          <StatTile
            label="Max drawdown"
            value={m.live_max_drawdown == null ? '–' : pct(m.live_max_drawdown, 2)}
          />
          <StatTile
            label="Orders as in the shadow"
            value={m.orders_compared ? `${m.orders_matching_shadow} / ${m.orders_compared}` : '–'}
            sub="Same session, stock, side and size"
          />
        </StatGrid>
        {data.forward_test_not_before && (
          <p className="mt-3 text-sm">
            The forward comparison with candidate C4 runs no earlier than{' '}
            {longDate(data.forward_test_not_before)}.
          </p>
        )}
      </Section>

      <Section title="Paper account against the shadow backtest">
        <EquityChart data={data} />
      </Section>

      {data.latest && (
        <Section
          title="Latest signals"
          description={
            <p>
              Votes for the session decided on {longDate(data.latest.decision_date)}
              {data.latest.dry_run ? ' (dry run, no orders sent)' : ''}. ▲ buy, ▼ sell, with the agent's
              confidence.
            </p>
          }
        >
          <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <SignalGrid latest={data.latest} />
            <Decisions latest={data.latest} />
          </div>
        </Section>
      )}

      <Section
        title="Portfolio"
        description={<p>Weights of the open positions, rounded to whole percent.</p>}
      >
        <Holdings holdings={data.holdings} />
      </Section>

      <Section title="Orders" description={<p>Market-on-open orders sent to the paper account.</p>}>
        <DataTable
          caption="Orders sent by the bot"
          rows={data.orders}
          rowKey={(r, i) => `${r.decision_date}-${r.symbol}-${r.side}-${i}`}
          columns={[
            {
              key: 'fill',
              header: 'Session',
              sortValue: (r) => r.fill_date,
              render: (r) => longDate(r.fill_date),
            },
            { key: 'symbol', header: 'Stock', render: (r) => r.symbol },
            { key: 'side', header: 'Side', render: (r) => (r.side === 'buy' ? 'Buy' : 'Sell') },
            { key: 'status', header: 'Status', render: (r) => label(r.status ?? 'unknown') },
          ]}
        />
      </Section>

      <Section title="Run log">
        <DataTable
          caption="Daily runs of the bot"
          rows={data.runs}
          rowKey={(r) => r.started_utc}
          columns={[
            {
              key: 'started',
              header: 'Started (UTC)',
              render: (r) => r.started_utc.slice(0, 16).replace('T', ' '),
            },
            { key: 'decision', header: 'Decision date', render: (r) => longDate(r.decision_date) },
            {
              key: 'status',
              header: 'Result',
              render: (r) => <RunStatus status={r.status} dryRun={r.dry_run} />,
            },
          ]}
        />
      </Section>
    </>
  )
}

function RunStatus({ status, dryRun }: { status: string; dryRun: boolean }) {
  const ok = status === 'submitted' || status === 'dry_run' || status.startsWith('skipped')
  const text =
    status === 'submitted'
      ? 'Orders sent'
      : status === 'dry_run' || dryRun
        ? 'Dry run'
        : status === 'error'
          ? 'Error'
          : label(status.replace(/^skipped_/, 'skipped: '))
  return (
    <span className={`inline-flex items-center gap-1.5 ${ok ? '' : 'text-[var(--bad)]'}`}>
      <span aria-hidden="true">{ok ? '✓' : '✕'}</span>
      {text}
    </span>
  )
}

const CURVE_SERIES: SeriesKey[] = [
  { key: 'live', label: 'Paper account', color: 'var(--series-1)' },
  { key: 'shadow', label: 'Shadow backtest', color: 'var(--series-2)' },
]

function EquityChart({ data }: { data: Live }) {
  const series = CURVE_SERIES.filter((s) => data.curves[s.key as 'live' | 'shadow']?.length)
  const rows = mergeCurves(data.curves)
  if (rows.length < 2) {
    return (
      <p className="rounded-lg border border-dashed border-slate-300 p-6 dark:border-slate-700">
        The curves appear after the second recorded session.
      </p>
    )
  }
  return (
    <ChartCard
      title="Growth of 1 since the start of the forward test"
      subtitle="Daily equity snapshots"
      legend={<Legend series={series} />}
      chart={
        <LinePlot
          rows={rows}
          series={series}
          xKey="date"
          formatX={(d) => longDate(String(d))}
          formatY={(v) => num(v, 3)}
          baseline={1}
          height={280}
          ariaLabel="Equity of the paper account and of the shadow backtest"
        />
      }
      table={
        <DataTable<Row>
          caption="Daily values"
          rows={rows}
          rowKey={(r) => String(r.date)}
          columns={[
            { key: 'date', header: 'Date', render: (r) => longDate(String(r.date)) },
            ...series.map((s) => ({
              key: s.key,
              header: s.label,
              align: 'right' as const,
              render: (r: Row) => num(r[s.key] as number | null, 4),
            })),
          ]}
        />
      }
    />
  )
}

function SignalGrid({ latest }: { latest: NonNullable<Live['latest']> }) {
  const [activeOnly, setActiveOnly] = useState(true)
  const agents = AGENT_ORDER.filter((a) => latest.signals.some((s) => s.agent === a))
  const symbols = [...new Set(latest.signals.map((s) => s.symbol))].sort()
  const get = (sym: string, agent: string) =>
    latest.signals.find((s) => s.symbol === sym && s.agent === agent)
  const shown = activeOnly
    ? symbols.filter((sym) => agents.some((a) => get(sym, a)?.signal && get(sym, a)?.agent !== 'ma_trend'))
    : symbols
  return (
    <div>
      <label className="mb-3 inline-flex items-center gap-2 text-sm">
        <input type="checkbox" checked={activeOnly} onChange={(e) => setActiveOnly(e.target.checked)} />
        Only stocks with a vote besides MA trend ({shown.length} of {symbols.length})
      </label>
      <div
        className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-sky-500"
        tabIndex={0}
        role="region"
        aria-label="Latest signals"
      >
        <table className="border-separate border-spacing-0.5 text-xs">
          <caption className="sr-only">Latest signal of each agent for each stock</caption>
          <thead>
            <tr>
              <th scope="col" className="pr-3 text-left font-medium text-slate-500 dark:text-slate-400">
                Stock
              </th>
              {agents.map((a) => (
                <th key={a} scope="col" className="px-2 font-medium text-slate-500 dark:text-slate-400">
                  {label(a)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((sym) => (
              <tr key={sym}>
                <th scope="row" className="pr-3 text-left font-medium">
                  {sym}
                </th>
                {agents.map((a) => {
                  const s = get(sym, a)
                  const v = s?.signal ?? 0
                  const strength = Math.round(Math.min(1, (s?.confidence ?? 0) / 0.5) * 45) + (v ? 10 : 0) // <= 55 %: text contrast >= 5:1
                  const pole = v > 0 ? 'var(--div-pos)' : 'var(--div-neg)'
                  return (
                    <td
                      key={a}
                      className="h-8 w-20 rounded text-center tabular-nums"
                      style={{
                        color: 'var(--ink)',
                        background: v
                          ? `color-mix(in oklab, ${pole} ${strength}%, var(--div-mid))`
                          : 'var(--div-mid)',
                      }}
                    >
                      {v ? (
                        <>
                          <span aria-hidden="true">{v > 0 ? '▲' : '▼'}</span>
                          <span className="sr-only">{v > 0 ? 'buy' : 'sell'}</span> {num(s?.confidence)}
                        </>
                      ) : (
                        <span className="text-[var(--ink-2)]">–</span>
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function Decisions({ latest }: { latest: NonNullable<Live['latest']> }) {
  const buys = latest.decisions.filter((d) => d.action !== 'HOLD')
  return (
    <div className="self-start rounded-xl border border-slate-200 p-4 dark:border-slate-800">
      <div className="font-medium text-slate-900 dark:text-slate-50">Decisions</div>
      {buys.length === 0 ? (
        <p className="mt-2 text-sm">No stock cleared the threshold: no trades.</p>
      ) : (
        <ul className="mt-3 space-y-2 text-sm">
          {buys.map((d) => (
            <li key={`${d.symbol}-${d.action}`} className="flex items-center justify-between gap-3">
              <span>
                <span aria-hidden="true">{d.action === 'BUY' ? '▲' : '▼'}</span>{' '}
                <strong>{d.action === 'BUY' ? 'Buy' : 'Sell'}</strong> {d.symbol}
                {d.filtered && (
                  <span className="text-slate-500 dark:text-slate-400"> (dropped by limits)</span>
                )}
              </span>
              <span className="tabular-nums">score {signedNum(d.score)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function Holdings({ holdings }: { holdings: Live['holdings'] }) {
  if (!holdings.length) return <p>No open positions yet.</p>
  const invested = holdings.reduce((a, h) => a + h.weight, 0)
  return (
    <ChartCard
      title="Open positions"
      subtitle={`${pct(invested, 0)} invested, ${pct(Math.max(0, 1 - invested), 0)} cash`}
      chart={
        <BarList
          series={[{ key: 'weight', label: 'Weight', color: 'var(--series-1)' }]}
          format={(v) => pct(v, 0)}
          rows={holdings.map((h) => ({ key: h.symbol, label: h.symbol, values: { weight: h.weight } }))}
        />
      }
      table={
        <DataTable
          caption="Open positions"
          rows={holdings}
          rowKey={(r) => r.symbol}
          columns={[
            { key: 'symbol', header: 'Stock', render: (r) => r.symbol },
            { key: 'weight', header: 'Weight', align: 'right', render: (r) => pct(r.weight, 0) },
          ]}
        />
      }
    />
  )
}
