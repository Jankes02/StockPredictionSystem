import { Link } from 'react-router'

import { features } from '../app/features'
import { PageHeader } from '../components/PageHeader'
import { Section } from '../components/ui/Section'
import { StatGrid, StatTile } from '../components/ui/StatTile'
import { usePaper, useUsResearch } from '../data/queries'
import { num, signedPct } from '../lib/format'

const DOI_URL = 'https://doi.org/10.1109/ACCESS.2026.3735585'

const AGENTS = [
  { name: 'MACD', role: 'Momentum', text: 'Crossovers of the MACD line and its signal line.' },
  { name: 'MA trend', role: 'Trend', text: 'Position of the fast moving average against the slow one.' },
  { name: 'ROC', role: 'Momentum', text: 'Rate of change over a fixed look-back.' },
  { name: 'RSI', role: 'Mean reversion', text: 'Overbought and oversold levels of the RSI.' },
  { name: 'Bollinger', role: 'Volatility', text: 'Closes outside the Bollinger bands.' },
]

export default function Overview() {
  return (
    <>
      <PageHeader title="Stock Prediction System">
        <p>
          Five technical-analysis agents each vote buy, sell or hold with a confidence. A decision agent
          weighs the votes and turns them into trades. The system is described in an article in{' '}
          <a className="underline" href={DOI_URL}>
            IEEE Access
          </a>
          , tested out of sample on WIG20 and FTSE 100 stocks, extended to US large caps and forward-tested
          with a paper-trading bot.
        </p>
      </PageHeader>

      <Section
        title="Results at a glance"
        description={<p>Out-of-sample test windows, after trading costs.</p>}
      >
        <Highlights />
      </Section>

      <Section title="How a decision is made">
        <Pipeline />
        <p className="mt-4">
          <Link className="underline" to="/how-it-works">
            Try the decision agent yourself
          </Link>
        </p>
      </Section>

      <Section title="Explore">
        <ul className="grid gap-3 sm:grid-cols-2">
          <ExploreLink to="/research/paper" title="Paper results">
            Walk-forward results, ablation, costs, baselines and regimes on WIG20 and FTSE 100.
          </ExploreLink>
          {features.usData && (
            <ExploreLink to="/research/us" title="US research">
              Pre-registered tests of four candidate improvements on DJIA stocks.
            </ExploreLink>
          )}
          {features.usData && (
            <ExploreLink to="/live" title="Live bot">
              The forward test on a paper-trading account.
            </ExploreLink>
          )}
          <ExploreLink to="/about" title="About">
            Methodology, data sources and disclaimers.
          </ExploreLink>
        </ul>
      </Section>
    </>
  )
}

function Highlights() {
  const wig = usePaper('wig20')
  const ftse = usePaper('ftse')
  const us = useUsResearch(features.usData)
  const tile = (name: string, data: typeof wig.data) => {
    const head = data?.headline[0]
    const bh = data?.baselines.find((b) => b.series === 'buy_and_hold_oos')
    return (
      <>
        <StatTile
          label={`${name}: Sharpe ratio`}
          value={num(head?.test_sharpe)}
          sub={`Buy and hold ${num(bh?.sharpe)}`}
        />
        <StatTile
          label={`${name}: total return`}
          value={signedPct(head?.test_total_return)}
          sub={`Buy and hold ${signedPct(bh?.total_return)}`}
        />
      </>
    )
  }
  const test = us.data?.runs.find((r) => r.protocol === 'test')
  const base = test?.summary.find((s) => s.variant === 'baseline')
  return (
    <StatGrid>
      {tile('WIG20', wig.data)}
      {tile('FTSE 100', ftse.data)}
      {features.usData && (
        <StatTile
          label="DJIA one-shot test: Sharpe"
          value={num(base?.sharpe)}
          sub={`Total return ${signedPct(base?.total_return)}`}
        />
      )}
    </StatGrid>
  )
}

function Pipeline() {
  return (
    <ol className="grid items-stretch gap-3 lg:grid-cols-[1fr_auto_1fr_auto_1fr]">
      <li className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
        <div className="text-sm font-medium text-slate-900 dark:text-slate-50">1. Signal agents</div>
        <ul className="mt-3 space-y-2 text-sm">
          {AGENTS.map((a) => (
            <li key={a.name}>
              <span className="font-medium text-slate-900 dark:text-slate-100">{a.name}</span>{' '}
              <span className="text-slate-500 dark:text-slate-400">({a.role})</span>: {a.text}
            </li>
          ))}
        </ul>
      </li>
      <Arrow />
      <li className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
        <div className="text-sm font-medium text-slate-900 dark:text-slate-50">2. Decision agent</div>
        <p className="mt-3 text-sm">
          Drops votes below a minimum confidence, weights the rest by family (trend, momentum, mean reversion,
          volatility) and buys or sells when the weighted score clears the threshold of the chosen mode:
          passive, balanced or aggressive.
        </p>
      </li>
      <Arrow />
      <li className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
        <div className="text-sm font-medium text-slate-900 dark:text-slate-50">3. Execution</div>
        <p className="mt-3 text-sm">
          The article's backtests trade at the close of the signal day, after costs. The US extension decides
          at the close and fills at the next open, exactly like the paper bot's market-on-open orders.
        </p>
      </li>
    </ol>
  )
}

function Arrow() {
  return (
    <li
      aria-hidden="true"
      className="flex items-center justify-center text-2xl text-slate-400 max-lg:rotate-90"
    >
      →
    </li>
  )
}

function ExploreLink({ to, title, children }: { to: string; title: string; children: string }) {
  return (
    <li>
      <Link
        to={to}
        className="block h-full rounded-xl border border-slate-200 p-4 transition-colors hover:border-slate-400 dark:border-slate-800 dark:hover:border-slate-600"
      >
        <span className="font-medium text-slate-900 dark:text-slate-50">{title}</span>
        <span className="mt-1 block text-sm">{children}</span>
      </Link>
    </li>
  )
}
