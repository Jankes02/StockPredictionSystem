import { useMemo, useState } from 'react'

import { BarList } from '../components/charts/BarList'
import { ChartCard, Legend, type SeriesKey } from '../components/charts/ChartCard'
import { LinePlot } from '../components/charts/LazyLinePlot'
import { PageHeader } from '../components/PageHeader'
import { DataTable, type Column } from '../components/ui/DataTable'
import { QueryState } from '../components/ui/QueryState'
import { Section } from '../components/ui/Section'
import { StatGrid, StatTile } from '../components/ui/StatTile'
import { useRegistry, useUsResearch } from '../data/queries'
import type { RegistryEntry, UsResearch as UsData } from '../data/schemas'
import { mergeCurves, monthEnds, type Row } from '../lib/curves'
import { int, label, longDate, monthYear, num, pct, signedNum, signedPct } from '../lib/format'

const CANDIDATES: Record<string, string> = {
  baseline: 'Baseline',
  c1_regime: 'C1: regime filter (no buys while SPY is below its 200-day average)',
  c2_pead: 'C2: post-earnings drift agent',
  c3a_equity: 'C3a: 10 % of equity per position',
  c3b_invvol: 'C3b: inverse-volatility sizing',
  c4_volnorm: 'C4: volatility-normalised confidence',
  c4_c3a: 'C4 + C3a',
  c4_volnorm_exploratory: 'C4 (exploratory, failed stage B)',
  close_execution: 'Same-close execution (diagnostic)',
}
const candidate = (v: string) => CANDIDATES[v] ?? label(v)

const ROUNDS: Record<string, string> = {
  us_dev_round1: 'Round 1',
  us_dev_round2: 'Round 2',
  us_dev_round3: 'Round 3',
}
const ROUND_NOTES: Record<string, string> = {
  us_dev_round1: 'mode chosen from passive, balanced and aggressive',
  us_dev_round2: 'mode chosen from passive, balanced and aggressive',
  us_dev_round3: 'mode fixed to aggressive',
}

export default function UsResearch() {
  const query = useUsResearch()
  return (
    <>
      <PageHeader title="US research">
        The system moved to US large caps: the 30 stocks of the Dow Jones Industrial Average with
        point-in-time membership since 2016. Four candidate improvements were tested under rules fixed before
        any result was computed.
      </PageHeader>
      <QueryState query={query}>{(data) => <Content data={data} />}</QueryState>
    </>
  )
}

function Content({ data }: { data: UsData }) {
  return (
    <>
      <Section title="Protocol">
        <Protocol forwardDate={data.forward_test_not_before} />
      </Section>
      <Section
        title="Candidates and decisions"
        description={
          <p>
            Stage B go-rule, the same in every round: the mean Sharpe gain over the 4 development folds is
            positive, Sharpe improves in at least 3 of the 4 folds, and no fold loses more than 3 percentage
            points of maximum drawdown. No candidate passed, so the bot trades the baseline.
          </p>
        }
      >
        <Decisions data={data} />
      </Section>
      <Section
        title="One-shot test"
        description={
          <p>
            The held-out window was opened exactly once. The baseline is the system as it will trade; C4 is
            shown for information only, because it failed stage B and cannot be adopted on this result.
          </p>
        }
      >
        <OneShot data={data} />
      </Section>
      {data.diagnostics && (
        <Section
          title="Why the US is harder"
          description={
            <p>
              Price-relative confidences scale with volatility, and DJIA stocks move less than WIG20 stocks
              (median annualised volatility {pct(data.diagnostics.median_ann_vol['median_ann_vol_us'])}{' '}
              against {pct(data.diagnostics.median_ann_vol['median_ann_vol_wig20'])}). Fewer single signals
              reach the aggressive threshold on their own.
            </p>
          }
        >
          <Diagnostics data={data} />
        </Section>
      )}
      <Section title="The bot and the forward test">
        <BotSelection data={data} />
      </Section>
      <Section
        title="Experiment registry"
        description={
          <p>
            Every run is appended to an append-only registry. Its size sets the number of trials used to
            deflate the Sharpe ratio of the final test.
          </p>
        }
      >
        <RegistryExplorer />
      </Section>
    </>
  )
}

function Protocol({ forwardDate }: { forwardDate: string | null }) {
  const steps = [
    [
      'Pre-registration',
      'Each round is written down as a spec file, with its go/no-go rules, before it runs.',
    ],
    ['Stage A: signal', 'Cheap checks on the development window, e.g. whether earnings drift exists at all.'],
    [
      'Stage B: system',
      'Each candidate re-selects its own parameters on 4 anchored walk-forward folds (2019–2024).',
    ],
    ['Stage C: one-shot test', 'Jul 2024 – Nov 2026, run once. A tested config can never be tested again.'],
    [
      'Forward test',
      `Paper trading from Nov 2026; evaluated no earlier than ${forwardDate ? longDate(forwardDate) : 'six months later'}.`,
    ],
  ]
  return (
    // sm: 4 columns, each step spans 2 (2 + 2 + 1); the 5th starts at column 2, so it is centred.
    // lg: one row of 5. auto-rows-fr keeps every row as tall as the tallest.
    <ol className="grid auto-rows-fr gap-3 sm:grid-cols-4 lg:grid-cols-5">
      {steps.map(([title, text], i) => (
        <li
          key={title}
          className={`rounded-xl border border-slate-200 p-4 sm:col-span-2 lg:col-span-1 dark:border-slate-800 ${
            i === 4 ? 'sm:col-start-2 lg:col-start-auto' : ''
          }`}
        >
          <div className="text-xs text-slate-500 dark:text-slate-400">Step {i + 1}</div>
          <div className="mt-1 font-medium text-slate-900 dark:text-slate-50">{title}</div>
          <p className="mt-2 text-sm">{text}</p>
        </li>
      ))}
    </ol>
  )
}

// ---------------------------------------------------------------- decisions

type Decision = {
  key: string
  round: string
  candidate: string
  stage: string
  evidence: string
  go: boolean
}

function Verdict({ go }: { go: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1 font-medium ${go ? 'text-[var(--good)]' : 'text-[var(--bad)]'}`}
    >
      <span aria-hidden="true">{go ? '✓' : '✕'}</span>
      {go ? 'Go' : 'Stop'}
    </span>
  )
}

function decisions(data: UsData): Decision[] {
  const rows: Decision[] = []
  for (const a of data.stage_a) {
    const round = ROUNDS[a.experiment] ?? a.experiment
    if (a.c2_pead) {
      rows.push({
        key: `${a.run_id}-c2`,
        round,
        candidate: candidate('c2_pead'),
        stage: 'A',
        evidence: `return spread ${signedPct(a.c2_pead.spread_pos_minus_neg, 2)}, t = ${num(a.c2_pead.t_spread)} (needed |t| ≥ 2)`,
        go: a.c2_pead.go,
      })
    }
    if (a.c1_regime && a.c1_regime.sharpe_gap != null) {
      rows.push({
        key: `${a.run_id}-c1`,
        round,
        candidate: candidate('c1_regime'),
        stage: 'A',
        evidence: `Sharpe gap on/off ${signedNum(a.c1_regime.sharpe_gap)} (needed ≥ 0.5)`,
        go: Boolean(a.c1_regime.go),
      })
    }
  }
  for (const run of data.runs.filter((r) => r.protocol === 'dev' && ROUNDS[r.experiment])) {
    for (const c of run.comparisons) {
      const folds = c.folds ?? 0
      const improved = c.folds_improved ?? 0
      const worst = c.worst_fold_delta_mdd ?? 0
      const mean = c.mean_fold_delta_sharpe ?? 0
      rows.push({
        key: `${run.run_id}-${c.variant}`,
        round: `${ROUNDS[run.experiment]} (${ROUND_NOTES[run.experiment]})`,
        candidate: candidate(c.variant),
        stage: 'B',
        evidence: `${improved}/${folds} folds improved, mean ΔSharpe ${signedNum(mean)}, worst fold ΔMDD ${signedPct(worst)}`,
        go: mean > 0 && improved >= 3 && worst >= -0.03,
      })
    }
  }
  return rows
}

function Decisions({ data }: { data: UsData }) {
  const rows = useMemo(() => decisions(data), [data])
  return (
    <DataTable
      caption="Candidate modifications and their go/no-go results"
      rows={rows}
      rowKey={(r) => r.key}
      columns={[
        { key: 'round', header: 'Round', wrap: true, render: (r) => r.round },
        { key: 'candidate', header: 'Candidate', wrap: true, render: (r) => r.candidate },
        { key: 'stage', header: 'Stage', render: (r) => r.stage },
        { key: 'evidence', header: 'Evidence', wrap: true, render: (r) => r.evidence },
        { key: 'go', header: 'Result', render: (r) => <Verdict go={r.go} /> },
      ]}
    />
  )
}

// ---------------------------------------------------------------- one-shot test

function OneShot({ data }: { data: UsData }) {
  const test = data.runs.find((r) => r.protocol === 'test')
  if (!test) return <p>The one-shot test has not been run yet.</p>
  const base = test.summary.find((s) => s.variant === 'baseline')
  const cmp = test.comparisons[0]
  const series: SeriesKey[] = Object.keys(test.curves).map((k, i) => ({
    key: k,
    label: candidate(k),
    color: i === 0 ? 'var(--series-1)' : 'var(--series-2)',
  }))
  const rows = mergeCurves(test.curves)
  return (
    <div className="space-y-5">
      <StatGrid>
        <StatTile label="Baseline Sharpe ratio" value={num(base?.sharpe)} />
        <StatTile label="Total return" value={signedPct(base?.total_return)} />
        <StatTile label="Max drawdown" value={pct(base?.max_drawdown)} />
        <StatTile
          label="Deflated Sharpe ratio"
          value={num(base?.dsr)}
          sub={`Probability, ${int(base?.dsr_trials)} trials`}
        />
        <StatTile
          label="Closed trades"
          value={int(base?.closed_trades)}
          sub={`Exposure ${pct(base?.avg_exposure, 0)}`}
        />
      </StatGrid>
      {cmp && (
        <p>
          {candidate(cmp.variant)} against the baseline: ΔSharpe{' '}
          <strong>{signedNum(cmp.delta_sharpe)}</strong>, 95 % interval {signedNum(cmp.delta_sharpe_ci_low)}{' '}
          to {signedNum(cmp.delta_sharpe_ci_high)}, p = {num(cmp.p_sharpe_b10)} (stationary block bootstrap,
          block length 10). Not significant.
        </p>
      )}
      <ChartCard
        title="Growth of 1 in the one-shot test"
        subtitle={`${longDate(String(rows[0]?.date))} – ${longDate(String(rows.at(-1)?.date))}, next-open execution after costs`}
        legend={<Legend series={series} />}
        chart={
          <LinePlot
            rows={rows}
            series={series}
            xKey="date"
            formatX={(d) => monthYear(String(d))}
            formatY={(v) => num(v)}
            baseline={1}
            ariaLabel="Equity curves of the baseline and C4 in the one-shot test"
          />
        }
        table={<CurveTable rows={monthEnds(rows)} series={series} />}
      />
      <SensitivityTable data={data} />
    </div>
  )
}

function CurveTable({ rows, series }: { rows: Row[]; series: SeriesKey[] }) {
  return (
    <DataTable<Row>
      caption="Month-end values"
      rows={rows}
      rowKey={(r) => String(r.date)}
      columns={[
        { key: 'date', header: 'Month end', render: (r) => longDate(String(r.date)) },
        ...series.map((s) => ({
          key: s.key,
          header: s.label,
          align: 'right' as const,
          render: (r: Row) => num(r[s.key] as number | null),
        })),
      ]}
    />
  )
}

function SensitivityTable({ data }: { data: UsData }) {
  if (!data.test_sensitivity.length) return null
  return (
    <ChartCard
      title="Baseline sensitivity in the test window"
      subtitle="Execution timing and slippage"
      chart={
        <BarList
          series={[{ key: 'sharpe', label: 'Sharpe ratio', color: 'var(--series-1)' }]}
          format={(v) => num(v)}
          rows={data.test_sensitivity.map((r) => ({
            key: `${r.execution}-${r.slippage_bps}`,
            label: `${r.execution === 'close' ? 'Same close' : 'Next open'}, ${r.slippage_bps} bps`,
            values: { sharpe: r.sharpe },
          }))}
        />
      }
      table={
        <DataTable
          caption="Baseline sensitivity to execution and slippage"
          rows={data.test_sensitivity}
          rowKey={(r) => `${r.execution}-${r.slippage_bps}`}
          columns={[
            {
              key: 'execution',
              header: 'Execution',
              render: (r) => (r.execution === 'close' ? 'Same close' : 'Next open'),
            },
            { key: 'slippage', header: 'Slippage', align: 'right', render: (r) => `${r.slippage_bps} bps` },
            { key: 'sharpe', header: 'Sharpe', align: 'right', render: (r) => num(r.sharpe) },
            { key: 'ret', header: 'Total return', align: 'right', render: (r) => signedPct(r.total_return) },
            { key: 'mdd', header: 'Max drawdown', align: 'right', render: (r) => pct(r.max_drawdown) },
          ]}
        />
      }
    />
  )
}

// ---------------------------------------------------------------- diagnostics

function Diagnostics({ data }: { data: UsData }) {
  const stats = data.diagnostics!.agent_stats
  const markets = [...new Set(stats.map((s) => s.market))]
  const colors = ['var(--series-1)', 'var(--series-2)']
  const series: SeriesKey[] = markets.slice(0, 2).map((m, i) => ({
    key: m,
    label: m.startsWith('WIG20') ? 'WIG20 (training window)' : 'DJIA (development window)',
    color: colors[i]!,
  }))
  const agents = [...new Set(stats.map((s) => s.agent))]
  const value = (m: string, a: string) =>
    stats.find((s) => s.market === m && s.agent === a)?.alone_crosses_aggressive ?? null
  return (
    <ChartCard
      title="Days on which one agent alone clears the aggressive threshold"
      subtitle="Share of stock-days"
      legend={<Legend series={series} mark="rect" />}
      chart={
        <BarList
          series={series}
          format={(v) => pct(v, 1)}
          rows={agents.map((a) => ({
            key: a,
            label: label(a),
            values: Object.fromEntries(series.map((s) => [s.key, value(s.key, a)])),
          }))}
        />
      }
      table={
        <DataTable
          caption="Agent activity by market"
          rows={stats}
          rowKey={(r) => `${r.market}-${r.agent}`}
          columns={[
            { key: 'market', header: 'Market', render: (r) => r.market.replace('_', ', ') },
            { key: 'agent', header: 'Agent', render: (r) => label(r.agent) },
            { key: 'act', header: 'Active days', align: 'right', render: (r) => pct(r.activity_rate, 1) },
            { key: 'conf', header: 'Median confidence', align: 'right', render: (r) => num(r.conf_q50, 3) },
            {
              key: 'alone',
              header: 'Clears alone',
              align: 'right',
              render: (r) => pct(r.alone_crosses_aggressive, 1),
            },
          ]}
        />
      }
    />
  )
}

// ---------------------------------------------------------------- bot

function daysUntil(date: string): number {
  return Math.ceil((new Date(`${date}T00:00:00Z`).getTime() - Date.now()) / 86_400_000)
}

function BotSelection({ data }: { data: UsData }) {
  const s = data.bot_selection
  const forward = data.forward_test_not_before
  const days = forward ? daysUntil(forward) : null
  return (
    <div className="space-y-4">
      <p>
        The bot trades the baseline in mode <strong>{s.mode}</strong> with minimum confidence{' '}
        <strong>{num(s.min_confidence)}</strong>, selected on {longDate(s.train_start)} –{' '}
        {longDate(s.train_end)} and frozen for the forward test.
      </p>
      <StatGrid count={forward ? 4 : 3}>
        <StatTile label="Selection Sharpe ratio" value={num(s.train_metrics['sharpe'])} sub="In sample" />
        <StatTile label="Selection CAGR" value={signedPct(s.train_metrics['cagr'])} sub="In sample" />
        <StatTile
          label="Selection max drawdown"
          value={pct(s.train_metrics['max_drawdown'])}
          sub="In sample"
        />
        {forward && (
          <StatTile
            label="Forward evaluation"
            value={days != null && days > 0 ? `in ${days} days` : 'due'}
            sub={`Not before ${longDate(forward)}`}
          />
        )}
      </StatGrid>
    </div>
  )
}

// ---------------------------------------------------------------- registry

function RegistryExplorer() {
  const query = useRegistry()
  const [experiment, setExperiment] = useState('all')
  return (
    <QueryState query={query}>
      {(reg) => {
        const experiments = [...new Set(reg.entries.map((e) => e.experiment))]
        const rows = reg.entries.filter((e) => experiment === 'all' || e.experiment === experiment)
        const col = (
          key: string,
          header: string,
          get: (r: RegistryEntry) => number | null,
          fmt: (v: number | null) => string,
        ): Column<RegistryEntry> => ({
          key,
          header,
          align: 'right',
          sortValue: get,
          render: (r) => fmt(get(r)),
        })
        return (
          <div className="space-y-4">
            <label className="inline-flex items-center gap-2 text-sm">
              Experiment
              <select
                className="rounded-md border border-slate-200 bg-transparent px-2 py-1 dark:border-slate-700 dark:bg-slate-900"
                value={experiment}
                onChange={(e) => setExperiment(e.target.value)}
              >
                <option value="all">All ({reg.entries.length} runs)</option>
                {experiments.map((x) => (
                  <option key={x} value={x}>
                    {x}
                  </option>
                ))}
              </select>
            </label>
            <DataTable
              caption="Experiment registry"
              rows={rows}
              rowKey={(r, i) => `${r.ts}-${r.variant}-${i}`}
              columns={[
                {
                  key: 'ts',
                  header: 'Run (UTC)',
                  sortValue: (r) => r.ts,
                  render: (r) => r.ts.slice(0, 16).replace('T', ' '),
                },
                { key: 'experiment', header: 'Experiment', render: (r) => r.experiment },
                { key: 'protocol', header: 'Protocol', render: (r) => r.protocol },
                { key: 'variant', header: 'Variant', render: (r) => r.variant },
                col(
                  'sr',
                  'Sharpe',
                  (r) => r.sr_ann,
                  (v) => num(v),
                ),
                col('ret', 'Total return', (r) => r.total_return, signedPct),
                col(
                  'mdd',
                  'Max drawdown',
                  (r) => r.max_drawdown,
                  (v) => pct(v),
                ),
                col('trades', 'Trades', (r) => r.trades, int),
              ]}
            />
          </div>
        )
      }}
    </QueryState>
  )
}
