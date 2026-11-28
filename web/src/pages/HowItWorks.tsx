import { useId, useMemo, useState } from 'react'

import { PageHeader } from '../components/PageHeader'
import { Section } from '../components/ui/Section'
import { Segmented } from '../components/ui/Segmented'
import {
  DEFAULT_KIND_WEIGHTS,
  explainSymbol,
  type AgentSignal,
  type Explanation,
  type Kind,
  type Mode,
  type Status,
} from '../lib/decision'
import { num, signedNum } from '../lib/format'

type AgentInfo = { id: string; name: string; kind: Kind; params: string; rule: string; confidence: string }

// Rules and parameters as implemented in src/agents/*.py and config.yaml.
const AGENTS: AgentInfo[] = [
  {
    id: 'macd',
    name: 'MACD',
    kind: 'momentum',
    params: 'EMAs 8 / 17, signal line 9',
    rule: 'Buy when the MACD line crosses above its signal line, sell when it crosses below.',
    confidence: 'tanh of the histogram over twice its 50-day standard deviation.',
  },
  {
    id: 'rsi',
    name: 'RSI',
    kind: 'mean_reversion',
    params: '14 days',
    rule: 'Buy below 30 (oversold), sell above 70 (overbought).',
    confidence: 'Distance beyond the level, divided by 30.',
  },
  {
    id: 'roc',
    name: 'ROC',
    kind: 'momentum',
    params: '10 days, ±2 %',
    rule: 'Buy when the 10-day change is above +2 %, sell when it is below −2 %.',
    confidence: 'The size of the change itself.',
  },
  {
    id: 'bollinger',
    name: 'Bollinger',
    kind: 'volatility',
    params: '20 days, 2 standard deviations',
    rule: 'Buy below the lower band, sell above the upper band.',
    confidence: 'Distance outside the band, relative to the price.',
  },
  {
    id: 'ma_trend',
    name: 'MA trend',
    kind: 'trend',
    params: '50 / 200 days',
    rule: 'Buy while the 50-day average is above the 200-day average, sell while it is below.',
    confidence: 'Gap between the averages, relative to the price.',
  },
]

type AgentState = { signal: -1 | 0 | 1; confidence: number }
type SimState = { mode: Mode; minConfidence: number; agents: Record<string, AgentState> }

const PRESETS: { id: string; label: string; state: SimState }[] = [
  {
    id: 'trend',
    label: 'Steady uptrend',
    state: {
      mode: 'balanced',
      minConfidence: 0.1,
      agents: {
        macd: { signal: 1, confidence: 0.45 },
        rsi: { signal: 0, confidence: 0 },
        roc: { signal: 1, confidence: 0.12 },
        bollinger: { signal: 0, confidence: 0 },
        ma_trend: { signal: 1, confidence: 0.15 },
      },
    },
  },
  {
    id: 'dip',
    label: 'Sharp dip in an uptrend',
    state: {
      mode: 'passive',
      minConfidence: 0.05,
      agents: {
        macd: { signal: -1, confidence: 0.6 },
        rsi: { signal: 1, confidence: 0.4 },
        roc: { signal: -1, confidence: 0.08 },
        bollinger: { signal: 1, confidence: 0.06 },
        ma_trend: { signal: 1, confidence: 0.12 },
      },
    },
  },
  {
    id: 'mixed',
    label: 'Mixed votes',
    state: {
      mode: 'aggressive',
      minConfidence: 0.15,
      agents: {
        macd: { signal: 1, confidence: 0.3 },
        rsi: { signal: -1, confidence: 0.25 },
        roc: { signal: 1, confidence: 0.1 },
        bollinger: { signal: -1, confidence: 0.2 },
        ma_trend: { signal: -1, confidence: 0.04 },
      },
    },
  },
]

const MODES = [
  { value: 'passive', label: 'Passive' },
  { value: 'balanced', label: 'Balanced' },
  { value: 'aggressive', label: 'Aggressive' },
] as const

export default function HowItWorks() {
  return (
    <>
      <PageHeader title="How it works">
        Each agent looks at one stock's price history and votes buy, sell or no signal, with a confidence. The
        decision agent drops weak votes, weights the rest by agent and trades only when the weighted score
        clears the threshold of its mode.
      </PageHeader>

      <Section title="The five agents">
        {/* Each tile spans 2 columns of a grid twice as fine as the visible one.
            sm: 4 columns (2 + 2 + 1), the 5th tile starts at column 2, so it is centred.
            lg: 6 columns (3 + 2), the 4th tile starts at column 2, so the bottom row (columns 2-3 and
            4-5) is centred under the gaps between the three top tiles. */}
        <ul className="grid auto-rows-fr gap-3 sm:grid-cols-4 lg:grid-cols-6">
          {AGENTS.map((a, i) => (
            <li
              key={a.id}
              className={`rounded-xl border border-slate-200 p-4 sm:col-span-2 dark:border-slate-800 ${
                i === 3 ? 'lg:col-start-2' : i === 4 ? 'sm:col-start-2 lg:col-start-auto' : ''
              }`}
            >
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-medium text-slate-900 dark:text-slate-50">{a.name}</span>
                <span className="text-xs text-slate-500 dark:text-slate-400">
                  weight {num(DEFAULT_KIND_WEIGHTS[a.kind] ?? 1, 1)}
                </span>
              </div>
              <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{a.params}</div>
              <p className="mt-3 text-sm">{a.rule}</p>
              <p className="mt-2 text-sm">
                <span className="text-slate-500 dark:text-slate-400">Confidence: </span>
                {a.confidence}
              </p>
            </li>
          ))}
        </ul>
      </Section>

      <Section
        title="Try the decision agent"
        description={
          <p>
            Set each agent's vote and confidence for one stock. The score is the sum of signal × confidence ×
            agent weight over the votes that pass the minimum confidence. In passive mode, votes against the
            trend agent's direction are ignored. This runs the same logic as the backtests: a port of the
            Python decision agent, tested against it on 250 generated cases.
          </p>
        }
      >
        <Simulator />
      </Section>
    </>
  )
}

// ---------------------------------------------------------------- simulator

function Simulator() {
  const [state, setState] = useState<SimState>(PRESETS[0]!.state)
  const [preset, setPreset] = useState<string>(PRESETS[0]!.id)

  const explanation = useMemo(() => {
    const signals: AgentSignal[] = AGENTS.map((a) => ({
      symbol: 'DEMO',
      agent: a.id,
      kind: a.kind,
      signal: state.agents[a.id]!.signal,
      confidence: state.agents[a.id]!.confidence,
    }))
    return explainSymbol('DEMO', signals, { mode: state.mode, minConfidence: state.minConfidence })
  }, [state])

  const update = (patch: Partial<SimState>) => {
    setPreset('custom')
    setState((s) => ({ ...s, ...patch }))
  }
  const updateAgent = (id: string, patch: Partial<AgentState>) =>
    update({ agents: { ...state.agents, [id]: { ...state.agents[id]!, ...patch } } })

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <div className="space-y-5 rounded-xl border border-slate-200 p-4 sm:p-5 dark:border-slate-800">
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex items-center gap-2 text-sm">
            Scenario
            <select
              className="rounded-md border border-slate-200 bg-transparent px-2 py-1 dark:border-slate-700 dark:bg-slate-900"
              value={preset}
              onChange={(e) => {
                const p = PRESETS.find((x) => x.id === e.target.value)
                if (p) {
                  setPreset(p.id)
                  setState(p.state)
                }
              }}
            >
              {PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
              <option value="custom" disabled>
                Custom
              </option>
            </select>
          </label>
        </div>
        <div className="flex flex-wrap items-end gap-x-6 gap-y-4">
          <div>
            <div className="mb-1 text-sm">Mode</div>
            <Segmented
              legend="Mode"
              options={MODES}
              value={state.mode}
              onChange={(mode) => update({ mode })}
            />
          </div>
          <Slider
            label="Minimum confidence"
            value={state.minConfidence}
            max={0.5}
            onChange={(minConfidence) => update({ minConfidence })}
          />
        </div>
        <ul className="divide-y divide-slate-100 dark:divide-slate-900">
          {AGENTS.map((a) => (
            <AgentControl
              key={a.id}
              agent={a}
              value={state.agents[a.id]!}
              onChange={(patch) => updateAgent(a.id, patch)}
            />
          ))}
        </ul>
      </div>
      <Result explanation={explanation} />
    </div>
  )
}

function Slider({
  label,
  value,
  max = 1,
  disabled,
  onChange,
}: {
  label: string
  value: number
  max?: number
  disabled?: boolean
  onChange: (v: number) => void
}) {
  const id = useId()
  return (
    <div className="min-w-44 flex-1">
      <div className="flex justify-between text-sm">
        <label htmlFor={id}>{label}</label>
        <output htmlFor={id} className="tabular-nums">
          {num(value)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={0}
        max={max}
        step={0.01}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-1 w-full accent-sky-600 disabled:opacity-40"
      />
    </div>
  )
}

const VOTES = [
  { value: '-1', label: 'Sell' },
  { value: '0', label: 'None' },
  { value: '1', label: 'Buy' },
] as const

function AgentControl({
  agent,
  value,
  onChange,
}: {
  agent: AgentInfo
  value: AgentState
  onChange: (patch: Partial<AgentState>) => void
}) {
  return (
    <li className="flex flex-wrap items-end gap-x-5 gap-y-2 py-3">
      <div className="w-28">
        <div className="font-medium text-slate-900 dark:text-slate-50">{agent.name}</div>
      </div>
      <Segmented
        legend={`${agent.name} vote`}
        options={VOTES}
        value={String(value.signal) as '-1' | '0' | '1'}
        onChange={(v) => onChange({ signal: Number(v) as -1 | 0 | 1 })}
      />
      <Slider
        label="Confidence"
        value={value.confidence}
        disabled={value.signal === 0}
        onChange={(confidence) => onChange({ confidence })}
      />
    </li>
  )
}

// ---------------------------------------------------------------- result

const STATUS_TEXT: Record<Status, string> = {
  counted: 'counted',
  no_signal: 'no signal',
  below_min_confidence: 'below minimum confidence',
  against_trend: 'against the trend (passive mode)',
}

function Result({ explanation: e }: { explanation: Explanation }) {
  const action = e.decision.action
  const style =
    action === 'BUY'
      ? { icon: '▲', color: 'var(--div-pos)' }
      : action === 'SELL'
        ? { icon: '▼', color: 'var(--div-neg)' }
        : { icon: '■', color: 'var(--muted)' }
  return (
    <div className="space-y-5 rounded-xl border border-slate-200 p-4 sm:p-5 dark:border-slate-800">
      <div aria-live="polite" className="flex items-center gap-4">
        <span
          aria-hidden="true"
          className="grid size-12 place-items-center rounded-full text-xl text-white"
          style={{ background: style.color }}
        >
          {style.icon}
        </span>
        <div>
          <div className="text-3xl font-semibold text-slate-900 dark:text-slate-50">{action}</div>
          <div className="text-sm text-slate-500 dark:text-slate-400">
            Score {signedNum(e.score)} · buy at {num(e.thresholds.buy, 1)} or more, sell at{' '}
            {num(e.thresholds.sell, 1)} or less
            {e.trendDirection !== 0 && ` · trend ${e.trendDirection > 0 ? 'up' : 'down'}`}
          </div>
        </div>
      </div>
      <ScoreAxis score={e.score} thresholds={e.thresholds} />
      <Contributions items={e.items} />
    </div>
  )
}

const AXIS_MAX = 2

function ScoreAxis({ score, thresholds }: { score: number; thresholds: { buy: number; sell: number } }) {
  const x = (v: number) => ((Math.max(-AXIS_MAX, Math.min(AXIS_MAX, v)) + AXIS_MAX) / (2 * AXIS_MAX)) * 100
  const clipped = Math.abs(score) > AXIS_MAX
  return (
    <div aria-hidden="true" className="pt-6 pb-5">
      <div className="relative h-3 rounded-full" style={{ background: 'var(--div-mid)' }}>
        <div
          className="absolute inset-y-0 left-0 rounded-l-full opacity-30"
          style={{ width: `${x(thresholds.sell)}%`, background: 'var(--div-neg)' }}
        />
        <div
          className="absolute inset-y-0 right-0 rounded-r-full opacity-30"
          style={{ width: `${100 - x(thresholds.buy)}%`, background: 'var(--div-pos)' }}
        />
        {[thresholds.sell, thresholds.buy].map((t) => (
          <div
            key={t}
            className="absolute -top-1 -bottom-1 w-px"
            style={{ left: `${x(t)}%`, background: 'var(--ink-2)' }}
          >
            <span className="absolute top-5 -translate-x-1/2 text-xs text-slate-500 dark:text-slate-400">
              {num(t, 1)}
            </span>
          </div>
        ))}
        <div
          className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 transition-[left] duration-150"
          style={{ left: `${x(score)}%`, background: 'var(--ink)', borderColor: 'var(--surface)' }}
        >
          <span className="absolute -top-6 left-1/2 -translate-x-1/2 text-xs font-semibold whitespace-nowrap text-slate-900 dark:text-slate-50">
            {signedNum(score)}
            {clipped && (score > 0 ? ' →' : ' ←')}
          </span>
        </div>
      </div>
      <div className="mt-6 flex justify-between text-xs text-slate-500 dark:text-slate-400">
        <span>Sell</span>
        <span>Hold</span>
        <span>Buy</span>
      </div>
    </div>
  )
}

function Contributions({ items }: { items: Explanation['items'] }) {
  const max = Math.max(0.5, ...items.map((i) => Math.abs(i.signal * i.confidence * i.weight)))
  return (
    <div>
      <div className="mb-2 text-sm font-medium text-slate-900 dark:text-slate-50">
        Contribution to the score
      </div>
      <ul className="space-y-2">
        {items.map((i) => {
          const name = AGENTS.find((a) => a.id === i.agent)?.name ?? i.agent
          const raw = i.signal * i.confidence * i.weight
          const counted = i.status === 'counted'
          const width = (Math.abs(raw) / max) * 50
          return (
            <li key={i.agent} className="grid grid-cols-[5.5rem_1fr] items-center gap-3 text-sm">
              <span>{name}</span>
              <div>
                <div className="relative h-4">
                  <span
                    aria-hidden="true"
                    className="absolute inset-y-0 left-1/2 w-px"
                    style={{ background: 'var(--axis)' }}
                  />
                  {raw !== 0 && (
                    <span
                      aria-hidden="true"
                      className={`absolute top-0.5 h-3 ${raw > 0 ? 'rounded-r' : 'rounded-l'}`}
                      style={{
                        left: raw > 0 ? '50%' : `${50 - width}%`,
                        width: `${width}%`,
                        background: counted
                          ? raw > 0
                            ? 'var(--div-pos)'
                            : 'var(--div-neg)'
                          : 'var(--muted)',
                        opacity: counted ? 1 : 0.5,
                      }}
                    />
                  )}
                </div>
                <div className="text-xs text-slate-500 dark:text-slate-400">
                  {i.status === 'no_signal'
                    ? 'no signal'
                    : `${i.signal > 0 ? 'buy' : 'sell'} ${num(i.confidence)} × weight ${num(i.weight, 1)} = ${signedNum(raw)}, ${STATUS_TEXT[i.status]}`}
                </div>
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
