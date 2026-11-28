import { useSearchParams } from 'react-router'

import { BarList } from '../components/charts/BarList'
import { ChartCard, Legend, type SeriesKey } from '../components/charts/ChartCard'
import { Heatmap } from '../components/charts/Heatmap'
import { LinePlot } from '../components/charts/LazyLinePlot'
import { mergeCurves, monthEnds, type Row } from '../lib/curves'
import { PageHeader } from '../components/PageHeader'
import { DataTable, type Column } from '../components/ui/DataTable'
import { QueryState } from '../components/ui/QueryState'
import { Section } from '../components/ui/Section'
import { Segmented } from '../components/ui/Segmented'
import { StatGrid, StatTile } from '../components/ui/StatTile'
import { usePaper } from '../data/queries'
import type { Paper } from '../data/schemas'
import {
  bootstrapName,
  comparisonName,
  int,
  label,
  longDate,
  monthYear,
  num,
  pct,
  signedNum,
  signedPct,
} from '../lib/format'

type Market = 'wig20' | 'ftse'
const MARKETS = [
  { value: 'wig20', label: 'WIG20' },
  { value: 'ftse', label: 'FTSE 100' },
] as const

export default function PaperResults() {
  const [params, setParams] = useSearchParams()
  const market: Market = params.get('market') === 'ftse' ? 'ftse' : 'wig20'
  const query = usePaper(market)

  return (
    <>
      <PageHeader title="Paper results">
        Out-of-sample results from the IEEE Access article. Decision parameters are chosen on the training
        window only and then tested once on the window that follows.
      </PageHeader>
      <Segmented
        legend="Market"
        options={MARKETS}
        value={market}
        onChange={(m) => setParams(m === 'wig20' ? {} : { market: m }, { replace: true })}
      />
      <QueryState query={query}>{(data) => <MarketResults data={data} />}</QueryState>
    </>
  )
}

function MarketResults({ data }: { data: Paper }) {
  const head = data.headline[0]!
  const bh = data.baselines.find((b) => b.series === 'buy_and_hold_oos')
  return (
    <>
      <Section
        title="Headline"
        description={
          <p>
            Test window {longDate(head.test_start)} to {longDate(head.test_end)}. Selected on training data:
            mode <strong>{head.selected_mode}</strong>, minimum confidence{' '}
            <strong>{num(head.selected_min_confidence)}</strong>. Buy and hold means holding the{' '}
            {data.benchmark} over the same window.
          </p>
        }
      >
        <StatGrid>
          <StatTile
            label="Total return"
            value={signedPct(head.test_total_return)}
            sub={`Buy and hold ${signedPct(bh?.total_return)}`}
          />
          <StatTile
            label="Sharpe ratio"
            value={num(head.test_sharpe)}
            sub={`Buy and hold ${num(bh?.sharpe)}`}
          />
          <StatTile
            label="Max drawdown"
            value={pct(head.test_max_drawdown)}
            sub={`Buy and hold ${pct(bh?.max_drawdown)}`}
          />
          <StatTile label="Trades" value={int(head.test_num_trades)} />
          <StatTile label="Win rate" value={pct(head.test_win_rate, 0)} />
        </StatGrid>
      </Section>

      <Section
        title="Equity curves"
        description={
          <p>
            Growth of 1 unit invested at the start of the test window, against two machine-learning baselines
            trained on the same data. The benchmark is listed as numbers only: index data may not be
            republished.
          </p>
        }
      >
        <EquityChart data={data} />
      </Section>

      <Section title="Against the baselines">
        <BaselinesTable data={data} />
      </Section>

      <Section
        title="Which agents matter"
        description={
          <p>
            Ablation: the walk-forward is rerun with one agent removed, or with a single agent alone. Sharpe
            ratio on the test window; the full ensemble is highlighted.
          </p>
        }
      >
        <AblationChart data={data} />
      </Section>

      <Section
        title="Sensitivity to trading costs"
        description={<p>Test-window Sharpe ratio for each commission level, one line per slippage level.</p>}
      >
        <CostChart data={data} />
      </Section>

      <Section
        title="Market regimes"
        description={
          <p>
            Test-window days labelled by the index: correction (10 % or more below its one-year high), bull
            (within 5 % of the high with the 50-day average above the 200-day average) or sideways.
          </p>
        }
      >
        <RegimeChart data={data} />
      </Section>

      <Section title="Walk-forward folds" description={<p>Each fold re-selects the decision parameters.</p>}>
        <FoldsTable folds={data.kfolds} />
      </Section>

      <Section
        title="Statistical tests"
        description={
          <p>Bootstrap over daily returns. p-values are one-sided, in favour of the first strategy named.</p>
        }
      >
        <StatsTable data={data} />
      </Section>

      {data.signal_correlation && (
        <Section
          title="How the agents agree"
          description={
            <p>Correlation of the agents' daily signals. Low correlation is what makes an ensemble useful.</p>
          }
        >
          <ChartCard
            title="Signal correlation"
            subtitle="Pearson correlation, −1 to 1"
            chart={
              <Heatmap
                labels={data.signal_correlation.agents.map(label)}
                matrix={data.signal_correlation.matrix}
                caption="Correlation between agent signals"
                format={(v) => num(v)}
              />
            }
            table={
              <Heatmap
                labels={data.signal_correlation.agents.map(label)}
                matrix={data.signal_correlation.matrix}
                caption="Correlation between agent signals"
                format={(v) => num(v, 3)}
              />
            }
          />
        </Section>
      )}
    </>
  )
}

// ---------------------------------------------------------------- charts

const CURVE_SERIES: SeriesKey[] = [
  { key: 'strategy', label: 'Ensemble (this system)', color: 'var(--series-1)' },
  { key: 'lstm', label: 'LSTM', color: 'var(--series-2)' },
  { key: 'gbm', label: 'Gradient boosting', color: 'var(--series-3)' },
]

function EquityChart({ data }: { data: Paper }) {
  const series = CURVE_SERIES.filter((s) => data.curves[s.key])
  const rows = mergeCurves(data.curves)
  const fmt = (v: number) => num(v, 2)
  return (
    <ChartCard
      title={`${data.name}: growth of 1`}
      subtitle="Daily, test window"
      legend={<Legend series={series} />}
      chart={
        <LinePlot
          rows={rows}
          series={series}
          xKey="date"
          formatX={(d) => monthYear(String(d))}
          formatY={fmt}
          baseline={1}
          ariaLabel={`Equity curves of the ensemble and the baselines on ${data.name}`}
        />
      }
      table={
        <DataTable<Row>
          caption="Month-end values of the equity curves"
          rows={monthEnds(rows)}
          rowKey={(r) => String(r.date)}
          columns={[
            { key: 'date', header: 'Month end', render: (r) => longDate(String(r.date)) },
            ...series.map((s) => ({
              key: s.key,
              header: s.label,
              align: 'right' as const,
              render: (r: Row) => (typeof r[s.key] === 'number' ? fmt(r[s.key] as number) : '–'),
            })),
          ]}
        />
      }
    />
  )
}

function AblationChart({ data }: { data: Paper }) {
  const rows = [...data.ablation].sort((a, b) => (b.sharpe ?? 0) - (a.sharpe ?? 0))
  const name = (v: string) =>
    v === 'all'
      ? 'All five agents'
      : v.startsWith('no_')
        ? `Without ${label(v.slice(3))}`
        : `Only ${label(v.slice(5))}`
  const series: SeriesKey[] = [{ key: 'sharpe', label: 'Sharpe ratio', color: 'var(--series-1)' }]
  return (
    <ChartCard
      title="Sharpe ratio by agent set"
      subtitle="Test window"
      chart={
        <BarList
          dimOthers
          series={series}
          format={(v) => num(v)}
          rows={rows.map((r) => ({
            key: r.variant,
            label: name(r.variant),
            values: { sharpe: r.sharpe },
            emphasis: r.variant === 'all',
          }))}
        />
      }
      table={
        <DataTable
          caption="Ablation results"
          rows={rows}
          rowKey={(r) => r.variant}
          initialSort={{ key: 'sharpe', dir: 'desc' }}
          columns={[
            { key: 'variant', header: 'Agent set', render: (r) => name(r.variant) },
            metricCol<Paper['ablation'][number]>(
              'total_return',
              'Total return',
              (r) => r.total_return,
              signedPct,
            ),
            metricCol<Paper['ablation'][number]>(
              'sharpe',
              'Sharpe',
              (r) => r.sharpe,
              (v) => num(v),
            ),
            metricCol<Paper['ablation'][number]>(
              'max_drawdown',
              'Max drawdown',
              (r) => r.max_drawdown,
              (v) => pct(v),
            ),
            metricCol<Paper['ablation'][number]>('num_trades', 'Trades', (r) => r.num_trades ?? null, int),
          ]}
        />
      }
    />
  )
}

function CostChart({ data }: { data: Paper }) {
  const grid = data.cost_sensitivity.filter((r) => r.commission_bps != null && r.slippage_bps != null)
  const slippages = [...new Set(grid.map((r) => r.slippage_bps!))].sort((a, b) => a - b)
  const commissions = [...new Set(grid.map((r) => r.commission_bps!))].sort((a, b) => a - b)
  const colors = ['var(--series-1)', 'var(--series-2)', 'var(--series-3)', 'var(--series-4)']
  const series: SeriesKey[] = slippages.slice(0, 4).map((s, i) => ({
    key: `s${s}`,
    label: `Slippage ${s} bps`,
    color: colors[i]!,
  }))
  const rows: Row[] = commissions.map((c) => {
    const row: Row = { commission: c }
    for (const r of grid) if (r.commission_bps === c) row[`s${r.slippage_bps}`] = r.sharpe
    return row
  })
  return (
    <ChartCard
      title="Sharpe ratio vs. commission"
      subtitle="Commission in basis points per trade"
      legend={<Legend series={series} />}
      chart={
        <LinePlot
          rows={rows}
          series={series}
          xKey="commission"
          xType="number"
          formatX={(c) => `${c} bps`}
          formatY={(v) => num(v)}
          height={280}
          ariaLabel="Sharpe ratio falling as commission and slippage rise"
        />
      }
      table={
        <DataTable<Row>
          caption="Sharpe ratio by commission and slippage"
          rows={rows}
          rowKey={(r) => String(r.commission)}
          columns={[
            { key: 'commission', header: 'Commission', render: (r) => `${r.commission} bps` },
            ...series.map((s) => ({
              key: s.key,
              header: s.label,
              align: 'right' as const,
              render: (r: Row) => num(r[s.key] as number | null),
            })),
          ]}
        />
      }
    />
  )
}

function RegimeChart({ data }: { data: Paper }) {
  const regimes = ['bull', 'sideways', 'correction', 'all']
  const series: SeriesKey[] = [
    { key: 'ensemble', label: 'Ensemble', color: 'var(--series-1)' },
    { key: 'buy_and_hold', label: 'Buy and hold', color: 'var(--series-2)' },
  ]
  const get = (s: string, r: string) => data.regimes.find((x) => x.series === s && x.regime === r)
  const rows = regimes
    .filter((r) => get('ensemble', r))
    .map((r) => ({
      key: r,
      label: `${label(r)} (${get('ensemble', r)!.days} days)`,
      values: {
        ensemble: get('ensemble', r)?.total_return ?? null,
        buy_and_hold: get('buy_and_hold', r)?.total_return ?? null,
      },
    }))
  return (
    <ChartCard
      title="Total return by regime"
      subtitle="Test window"
      legend={<Legend series={series} mark="rect" />}
      chart={<BarList rows={rows} series={series} format={(v) => signedPct(v)} />}
      table={
        <DataTable
          caption="Return and Sharpe ratio by market regime"
          rows={data.regimes}
          rowKey={(r) => `${r.series}-${r.regime}`}
          columns={[
            { key: 'series', header: 'Series', render: (r) => label(r.series) },
            { key: 'regime', header: 'Regime', render: (r) => label(r.regime) },
            metricCol<Paper['regimes'][number]>('days', 'Days', (r) => r.days, int),
            metricCol<Paper['regimes'][number]>(
              'total_return',
              'Total return',
              (r) => r.total_return,
              signedPct,
            ),
            metricCol<Paper['regimes'][number]>(
              'sharpe',
              'Sharpe',
              (r) => r.sharpe,
              (v) => num(v),
            ),
          ]}
        />
      }
    />
  )
}

// ---------------------------------------------------------------- tables

function metricCol<T>(
  key: string,
  header: string,
  get: (r: T) => number | null,
  fmt: (v: number | null) => string,
): Column<T> {
  return { key, header, align: 'right', sortValue: get, render: (r) => fmt(get(r)) }
}

function BaselinesTable({ data }: { data: Paper }) {
  const extra = data.risk.filter((r) => r.series === 'ensemble_oos_vol_scaled')
  const rows = [...data.baselines, ...extra]
  return (
    <DataTable
      caption="Ensemble against the baselines on the test window"
      rows={rows}
      rowKey={(r) => r.series}
      initialSort={{ key: 'sharpe', dir: 'desc' }}
      columns={[
        { key: 'series', header: 'Strategy', render: (r) => label(r.series) },
        metricCol<Paper['baselines'][number] | Paper['risk'][number]>(
          'total_return',
          'Total return',
          (r) => r.total_return,
          signedPct,
        ),
        metricCol<Paper['baselines'][number] | Paper['risk'][number]>(
          'cagr',
          'CAGR',
          (r) => r.cagr ?? null,
          signedPct,
        ),
        metricCol<Paper['baselines'][number] | Paper['risk'][number]>(
          'sharpe',
          'Sharpe',
          (r) => r.sharpe,
          (v) => num(v),
        ),
        metricCol<Paper['baselines'][number] | Paper['risk'][number]>(
          'max_drawdown',
          'Max drawdown',
          (r) => r.max_drawdown,
          (v) => pct(v),
        ),
        metricCol<Paper['baselines'][number] | Paper['risk'][number]>(
          'calmar_ratio',
          'Calmar',
          (r) => r.calmar_ratio ?? null,
          (v) => num(v),
        ),
      ]}
    />
  )
}

function FoldsTable({ folds }: { folds: Paper['kfolds'] }) {
  return (
    <DataTable
      caption="Walk-forward folds"
      rows={folds}
      rowKey={(r) => String(r.fold_index)}
      columns={[
        { key: 'fold', header: 'Fold', render: (r) => r.fold_index + 1 },
        {
          key: 'test',
          header: 'Test window',
          render: (r) => `${longDate(r.test_start)} – ${longDate(r.test_end)}`,
        },
        { key: 'mode', header: 'Mode', render: (r) => r.selected_mode },
        metricCol<Paper['kfolds'][number]>(
          'mc',
          'Min. confidence',
          (r) => r.selected_min_confidence,
          (v) => num(v),
        ),
        metricCol<Paper['kfolds'][number]>('ret', 'Total return', (r) => r.test_total_return, signedPct),
        metricCol<Paper['kfolds'][number]>(
          'sharpe',
          'Sharpe',
          (r) => r.test_sharpe,
          (v) => num(v),
        ),
        metricCol<Paper['kfolds'][number]>(
          'mdd',
          'Max drawdown',
          (r) => r.test_max_drawdown,
          (v) => pct(v),
        ),
      ]}
    />
  )
}

function StatsTable({ data }: { data: Paper }) {
  type R = { key: string; name: string; value: string; ci: string; p: number | null }
  const isReturn = (s: string) => s.includes('total_return')
  const fmt = (s: string, v: number | null) => (isReturn(s) ? signedPct(v) : signedNum(v))
  const rows: R[] = [
    ...data.bootstrap.map((r) => ({
      key: r.comparison,
      name: bootstrapName(r.comparison),
      value: fmt(r.comparison, r.point),
      ci: r.ci_low == null ? '' : `${fmt(r.comparison, r.ci_low)} to ${fmt(r.comparison, r.ci_high)}`,
      p: r.p_value,
    })),
    ...data.baseline_stats.map((r) => ({
      key: `${r.comparison}-${r.statistic}`,
      name: comparisonName(
        r.comparison.split('_vs_')[0] ?? '',
        r.comparison.split('_vs_')[1] ?? '',
        r.statistic,
      ),
      value: fmt(r.statistic, r.observed_diff),
      ci: '',
      p: r.p_value,
    })),
  ]
  return (
    <DataTable
      caption="Bootstrap confidence intervals and significance tests"
      rows={rows}
      rowKey={(r) => r.key}
      columns={[
        { key: 'name', header: 'Comparison', render: (r) => r.name },
        { key: 'value', header: 'Estimate', align: 'right', render: (r) => r.value },
        { key: 'ci', header: '95 % interval', align: 'right', render: (r) => r.ci || '–' },
        { key: 'p', header: 'p-value', align: 'right', sortValue: (r) => r.p, render: (r) => num(r.p, 3) },
      ]}
    />
  )
}
