import { z } from 'zod'

/**
 * Contract for the JSON written by scripts/export_web_data.py.
 * Parsing fails loudly when the exporter and the site drift apart.
 */
export const SCHEMA_VERSION = 1

const n = z.number().nullable()
const versioned = { schema_version: z.literal(SCHEMA_VERSION) }

export const CurvePoint = z.object({ date: z.string(), value: z.number() })
export const Curve = z.array(CurvePoint)
export type Curve = z.infer<typeof Curve>

const metrics = {
  total_return: n,
  cagr: n.optional(),
  max_drawdown: n,
  sharpe: n,
  calmar_ratio: n.optional(),
  num_trades: n.optional(),
  win_rate: n.optional(),
}

export const Fold = z.object({
  fold_index: z.number(),
  train_start: z.string(),
  train_end: z.string(),
  test_start: z.string(),
  test_end: z.string(),
  selected_mode: z.string(),
  selected_min_confidence: z.number(),
  train_total_return: n,
  train_sharpe: n,
  test_total_return: n,
  test_cagr: n,
  test_max_drawdown: n,
  test_sharpe: n,
  test_calmar_ratio: n,
  test_num_trades: n,
  test_win_rate: n,
})
export type Fold = z.infer<typeof Fold>

export const Paper = z.object({
  ...versioned,
  market: z.enum(['wig20', 'ftse']),
  name: z.string(),
  benchmark: z.string(),
  headline: z.array(Fold).min(1),
  kfolds: z.array(Fold),
  curves: z.record(z.string(), Curve),
  ablation: z.array(z.object({ variant: z.string(), agents: z.string(), ...metrics })),
  ablation_curves: z.object({ curves: z.record(z.string(), Curve) }),
  cost_sensitivity: z.array(
    z.object({ commission_bps: n, slippage_bps: n, sharpe: n, total_return: n, max_drawdown: n }),
  ),
  baselines: z.array(z.object({ series: z.string(), ...metrics })),
  baseline_stats: z.array(
    z.object({ comparison: z.string(), statistic: z.string(), observed_diff: n, p_value: n, n_days: n }),
  ),
  bootstrap: z.array(z.object({ comparison: z.string(), point: n, ci_low: n, ci_high: n, p_value: n })),
  risk: z.array(
    z.object({ series: z.string(), ...metrics, sortino: n, ulcer_index: n, downside_deviation: n }),
  ),
  regimes: z.array(
    z.object({
      series: z.string(),
      regime: z.string(),
      days: z.number(),
      total_return: n,
      sharpe: n,
      share: n,
    }),
  ),
  signal_correlation: z.object({ agents: z.array(z.string()), matrix: z.array(z.array(n)) }).nullable(),
})
export type Paper = z.infer<typeof Paper>

const RunSummary = z.object({
  variant: z.string(),
  n_days: z.number(),
  sharpe: n,
  total_return: n,
  max_drawdown: n,
  ann_vol: n,
  avg_exposure: n,
  closed_trades: n,
  dsr: n,
  dsr_trials: n,
})
const RunComparison = z.object({
  variant: z.string(),
  baseline: z.string(),
  delta_sharpe: n,
  delta_total_return: n,
  delta_max_drawdown: n,
  p_sharpe_b10: n,
  p_sharpe_holm: n.optional(),
  delta_sharpe_ci_low: n,
  delta_sharpe_ci_high: n,
  folds: n.optional(),
  mean_fold_delta_sharpe: n.optional(),
  folds_improved: n.optional(),
  worst_fold_delta_mdd: n.optional(),
  adopt: z.boolean().nullable().optional(),
})
const RunFold = z.object({
  variant: z.string(),
  fold: z.number(),
  test_start: z.string(),
  test_end: z.string(),
  selected_mode: z.string(),
  selected_min_confidence: z.number(),
  test_total_return: n,
  test_max_drawdown: n,
  test_sharpe: n,
})
export const Run = z.object({
  experiment: z.string(),
  protocol: z.string().nullable(),
  run_id: z.string(),
  summary: z.array(RunSummary),
  comparisons: z.array(RunComparison),
  folds: z.array(RunFold),
  curves: z.record(z.string(), Curve),
})
export type Run = z.infer<typeof Run>

export const UsResearch = z.object({
  ...versioned,
  runs: z.array(Run),
  stage_a: z.array(
    z.object({
      run_id: z.string(),
      experiment: z.string(),
      c2_pead: z
        .looseObject({ t_spread: n, spread_pos_minus_neg: n, n_events: n, go: z.boolean() })
        .optional(),
      c1_regime: z.looseObject({ sharpe_gap: n.optional(), go: z.boolean().optional() }).optional(),
    }),
  ),
  test_sensitivity: z.array(
    z.object({ execution: z.string(), slippage_bps: n, sharpe: n, total_return: n, max_drawdown: n }),
  ),
  diagnostics: z
    .object({
      agent_stats: z.array(
        z.object({
          market: z.string(),
          agent: z.string(),
          activity_rate: n,
          conf_q50: n,
          alone_crosses_aggressive: n,
        }),
      ),
      median_ann_vol: z.record(z.string(), n),
    })
    .nullable(),
  bot_selection: z.object({
    mode: z.string(),
    min_confidence: z.number(),
    train_start: z.string(),
    train_end: z.string(),
    train_metrics: z.record(z.string(), z.number()),
    selected_utc: z.string(),
  }),
  forward_test_not_before: z.string().nullable(),
})
export type UsResearch = z.infer<typeof UsResearch>

export const RegistryEntry = z.object({
  ts: z.string(),
  experiment: z.string(),
  protocol: z.string(),
  variant: z.string(),
  window_start: z.string().nullable(),
  window_end: z.string().nullable(),
  n_obs: n,
  sr_ann: n,
  total_return: n,
  max_drawdown: n,
  trades: n,
  avg_exposure: n,
  config_hash: z.string(),
})
export type RegistryEntry = z.infer<typeof RegistryEntry>
export const Registry = z.object({ ...versioned, entries: z.array(RegistryEntry) })

export const Meta = z.object({
  ...versioned,
  generated_utc: z.string(),
  git_sha: z.string().nullable(),
  us_data: z.boolean(),
  files: z.array(z.string()),
})

export const Live = z.object({
  ...versioned,
  generated_utc: z.string(),
  selection: z.object({
    mode: z.string().nullable(),
    min_confidence: n,
    selected_utc: z.string().nullable(),
  }),
  forward_test_not_before: z.string().nullable(),
  metrics: z.object({
    sessions: z.number(),
    live_total_return: n,
    shadow_total_return: n,
    live_max_drawdown: n,
    orders_matching_shadow: z.number(),
    orders_compared: z.number(),
  }),
  curves: z.object({ live: Curve.optional(), shadow: Curve.optional() }),
  latest: z
    .object({
      decision_date: z.string(),
      fill_date: z.string(),
      status: z.string(),
      dry_run: z.boolean(),
      signals: z.array(
        z.object({ symbol: z.string(), agent: z.string(), signal: z.number(), confidence: z.number() }),
      ),
      decisions: z.array(
        z.object({ symbol: z.string(), action: z.string(), score: z.number(), filtered: z.boolean() }),
      ),
    })
    .nullable(),
  holdings: z.array(z.object({ symbol: z.string(), weight: z.number() })),
  orders: z.array(
    z.object({
      decision_date: z.string(),
      fill_date: z.string(),
      symbol: z.string(),
      side: z.string(),
      status: z.string().nullable(),
    }),
  ),
  runs: z.array(
    z.object({
      decision_date: z.string(),
      fill_date: z.string(),
      status: z.string(),
      dry_run: z.boolean(),
      started_utc: z.string(),
    }),
  ),
})
export type Live = z.infer<typeof Live>
