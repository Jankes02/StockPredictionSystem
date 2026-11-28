import { useState } from 'react'

import { PageHeader } from '../components/PageHeader'
import { DataTable } from '../components/ui/DataTable'
import { Section } from '../components/ui/Section'
import { useMeta } from '../data/queries'

const DOI = '10.1109/ACCESS.2026.3735585'
const REPO_URL = 'https://github.com/Jankes02/StockPredictionSystem'
const GITHUB_URL = 'https://github.com/Jankes02'
const LINKEDIN_URL = 'https://www.linkedin.com/in/rafa%C5%82-jankowski-ab4050247/'

const TITLE =
  'A Risk-Aware Multi-Agent Decision Support System for Stock Trading on the Warsaw Stock Exchange: ' +
  'A Forecast-Combination Approach with Walk-Forward Evaluation'

const BIBTEX = `@article{jankowski2026riskaware,
  author  = {Jankowski, Rafa{\\l} and Weichbroth, Pawe{\\l}},
  title   = {${TITLE}},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {${DOI}}
}`

const SETUPS = [
  {
    market: 'WIG20',
    universe: '19 WIG20 stocks',
    costs: '39 bps commission, 5 bps slippage',
    execution: 'Close of the signal day',
    benchmark: 'WIG20 index',
  },
  {
    market: 'FTSE 100',
    universe: '20 FTSE 100 stocks',
    costs: '5 bps commission, 5 bps slippage, 50 bps stamp duty on buys',
    execution: 'Close of the signal day',
    benchmark: 'FTSE 100 index',
  },
  {
    market: 'DJIA (US extension)',
    universe: '30 DJIA members, point in time since 2016',
    costs: '0 bps commission, 5 bps slippage',
    execution: 'Next open (market-on-open)',
    benchmark: 'DIA, total return',
  },
]

const SOURCES = [
  {
    name: 'Stooq',
    use: 'Daily prices of the WIG20 and FTSE 100 stocks and indices used in the article.',
    terms:
      'Not redistributed: the repository lists checksums only, and this site shows results computed from them.',
  },
  {
    name: 'Alpaca Markets',
    use: 'Daily US bars (SIP feed) for the US extension, and the paper-trading account of the bot.',
    terms:
      'Used for personal, non-commercial research. This site shows only derived results: no quotes, prices or dollar amounts.',
  },
  {
    name: 'SEC EDGAR',
    use: 'Dates of 8-K Item 2.02 earnings releases (candidate C2).',
    terms: 'Public filings.',
  },
  {
    name: 'Wikipedia; S&P Dow Jones Indices press release',
    use: 'Historical membership of the Dow Jones Industrial Average.',
    terms: 'Membership dates only.',
  },
]

const STACK = [
  'React 19, TypeScript (strict), Vite',
  'React Router with lazy-loaded pages, TanStack Query',
  'zod schemas for every data file',
  'Tailwind CSS v4, Recharts',
  'Vitest + Testing Library, Playwright with axe accessibility checks',
  'GitHub Actions, Cloudflare Pages',
]

export default function About() {
  return (
    <>
      <PageHeader title="About">
        A research project on transparent, multi-agent trading systems, developed for a master's thesis in
        computer science at Gdańsk University of Technology and published as an article in IEEE Access. It now
        runs as a forward test on US stocks.
      </PageHeader>

      <Section title="The article">
        <Citation />
      </Section>

      <Section
        title="Method in brief"
        description={
          <ul className="list-disc space-y-1 pl-5">
            <li>
              Agent parameters and family weights are fixed in advance; only the decision mode and the minimum
              confidence are chosen.
            </li>
            <li>
              They are chosen on a training window and tested once on the window that follows (walk-forward),
              with trading costs included.
            </li>
            <li>
              Each new position uses 10 % of the available cash, and the system only holds long positions.
            </li>
            <li>
              The US extension pre-registers every test, counts every trial in a registry and reports the
              deflated Sharpe ratio, with bootstrap confidence intervals and Holm correction.
            </li>
          </ul>
        }
      >
        <DataTable
          caption="Evaluation set-up per market"
          rows={SETUPS}
          rowKey={(r) => r.market}
          columns={[
            { key: 'market', header: 'Market', render: (r) => r.market },
            { key: 'universe', header: 'Universe', wrap: true, render: (r) => r.universe },
            { key: 'costs', header: 'Costs', wrap: true, render: (r) => r.costs },
            { key: 'execution', header: 'Execution', wrap: true, render: (r) => r.execution },
            { key: 'benchmark', header: 'Benchmark', render: (r) => r.benchmark },
          ]}
        />
      </Section>

      <Section title="Data sources">
        <DataTable
          caption="Data sources and how they are used"
          rows={SOURCES}
          rowKey={(r) => r.name}
          columns={[
            { key: 'name', header: 'Source', wrap: true, render: (r) => r.name },
            { key: 'use', header: 'Used for', wrap: true, render: (r) => r.use },
            { key: 'terms', header: 'On this site', wrap: true, render: (r) => r.terms },
          ]}
        />
      </Section>

      <Section title="Disclaimer">
        <div className="max-w-3xl space-y-2">
          <p>
            This is a research project. Nothing here is investment advice or an offer to buy or sell
            securities. The bot trades a paper account with simulated money; backtests and paper results do
            not guarantee future returns.
          </p>
          <p>
            The project is not affiliated with or endorsed by Alpaca, Stooq, IEEE, S&amp;P Dow Jones Indices
            or any exchange.
          </p>
        </div>
      </Section>

      <Section title="This website">
        <div className="grid gap-6 md:grid-cols-2">
          <div>
            <p>
              A static single-page app built from the repository; every number on it comes from files in the
              repo or from the bot's published snapshot.
            </p>
            <ul className="mt-3 list-disc space-y-1 pl-5 text-sm">
              {STACK.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </div>
          <div>
            <BuildInfo />
            <ul className="mt-4 space-y-1">
              <li>
                <a className="underline" href={REPO_URL}>
                  Source code on GitHub
                </a>
              </li>
              <li>
                Rafał Jankowski:{' '}
                <a className="underline" href={GITHUB_URL}>
                  GitHub
                </a>
                ,{' '}
                <a className="underline" href={LINKEDIN_URL}>
                  LinkedIn
                </a>
              </li>
            </ul>
          </div>
        </div>
      </Section>
    </>
  )
}

function Citation() {
  const [copied, setCopied] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(BIBTEX)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      setCopied(false)
    }
  }
  return (
    <div className="max-w-3xl space-y-4">
      <p>
        R. Jankowski and P. Weichbroth, “{TITLE},” <em>IEEE Access</em>, 2026.{' '}
        <a className="underline" href={`https://doi.org/${DOI}`}>
          doi:{DOI}
        </a>
      </p>
      <div className="relative">
        <pre
          className="overflow-x-auto rounded-lg bg-slate-100 p-4 pr-24 text-xs dark:bg-slate-900"
          tabIndex={0}
        >
          <code>{BIBTEX}</code>
        </pre>
        <button
          type="button"
          onClick={copy}
          className="absolute top-2 right-2 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:hover:bg-slate-700"
        >
          {copied ? 'Copied' : 'Copy BibTeX'}
        </button>
        <span aria-live="polite" className="sr-only">
          {copied ? 'BibTeX copied to the clipboard' : ''}
        </span>
      </div>
    </div>
  )
}

function BuildInfo() {
  const meta = useMeta()
  if (!meta.data) return null
  const { generated_utc, git_sha } = meta.data
  return (
    <p className="text-sm text-slate-500 dark:text-slate-400">
      Data exported {new Date(generated_utc).toUTCString().replace('GMT', 'UTC')}
      {git_sha && (
        <>
          {' '}
          from commit{' '}
          <a className="underline" href={`${REPO_URL}/commit/${git_sha}`}>
            {git_sha.slice(0, 7)}
          </a>
        </>
      )}
      .
    </p>
  )
}
