"""
Paired A/B evaluation of system variants (candidate modifications).

Each variant = base config + overlay YAMLs. Every variant runs its *own*
walk-forward grid (decision mode and min_confidence re-selected on its own
training data), so a candidate is judged as a complete, deployable system.

Protocols
  dev   data truncated at `evaluation.dev_end`; anchored K-fold walk-forward
        (`dev_first_test_start`, `dev_folds`); go/no-go by the spec's
        pre-registered `go_rule`.
  test  anchored split at `evaluation.train_end` on the full snapshot; each
        config hash may be evaluated only once (experiment registry guard).

Every variant run is appended to the experiment registry (trial count for
the Deflated Sharpe Ratio).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from config import (
    build_agents,
    get_backtest_options,
    get_engine_options,
    get_evaluation_options,
    get_signal_cache,
    load_config,
    load_data,
)
from src.utils import experiment_registry as registry
from src.utils.MetricsCalculator import MetricsCalculator
from src.utils.stats import (
    deflated_sharpe_ratio,
    holm_adjust,
    paired_block_bootstrap,
    sharpe_from_daily,
    total_return_from_daily,
)
from src.utils.walk_forward import DEFAULT_MIN_CONFIDENCES, MODES, WalkForwardEvaluator

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROTECTED_RESULTS = [REPO_ROOT / "results", REPO_ROOT / "results" / "ftse"]


class ProtectedResultsDir(RuntimeError):
    pass


@dataclass
class VariantResult:
    name: str
    config_hash: str
    data_hash: str
    folds: List[dict]
    returns: pd.Series                 # concatenated out-of-sample daily returns
    exposure: pd.Series                # invested fraction per day
    trades: int
    cfg: dict = field(repr=False, default_factory=dict)


def check_output_dir(out_dir: Path) -> None:
    out = Path(out_dir).resolve()
    for protected in PROTECTED_RESULTS:
        if out == protected.resolve():
            raise ProtectedResultsDir(f"refusing to write experiment output into {protected}")


def load_spec(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    for key in ("experiment", "protocol", "base_config", "variants", "compare_to"):
        if key not in spec:
            raise ValueError(f"{path}: missing '{key}'")
    if spec["protocol"] not in ("dev", "test", "forward"):
        raise ValueError("protocol must be 'dev', 'test' or 'forward'")
    if spec["compare_to"] not in spec["variants"]:
        raise ValueError("compare_to must name one of the variants")
    return spec


def _simulator_kwargs(cfg: dict) -> dict:
    bt = get_backtest_options(cfg)
    return {k: bt[k] for k in ("initial_cash", "position_size", "commission_bps", "slippage_bps", "stamp_duty_bps")}


def _curve_returns(equity_curve: List[dict]) -> Tuple[pd.Series, pd.Series]:
    eq = pd.DataFrame(equity_curve).set_index("date")
    equity = eq["equity"].astype(float)
    exposure = (1.0 - eq["cash"].astype(float) / equity).clip(lower=0.0)
    return equity.pct_change().dropna(), exposure


def _truncate(data: Dict[str, pd.DataFrame], end: pd.Timestamp) -> Dict[str, pd.DataFrame]:
    out = {}
    for s, df in data.items():
        cut = df[df.index <= end]
        if len(cut):
            out[s] = cut
    return out


def run_variant(
    name: str,
    base_config: Path,
    overlays: Sequence[Path],
    protocol: str,
    *,
    experiment: str,
    registry_path: Path = registry.DEFAULT_REGISTRY,
    confirm_one_shot: bool = False,
) -> VariantResult:
    cfg = load_config(base_config, overrides=list(overlays))
    cfg_hash = registry.config_hash(cfg)
    ev = cfg.get("evaluation") or {}
    data = load_data(cfg)
    if not data:
        raise RuntimeError(f"{name}: no price data loaded")

    if protocol == "dev":
        dev_end = pd.Timestamp(ev["dev_end"])
        data = _truncate(data, dev_end)
    else:
        if not confirm_one_shot:
            raise RuntimeError(f"the {protocol} protocol needs --confirm-one-shot")
        registry.assert_one_shot(cfg_hash, registry_path, protocol=protocol)

    dat_hash = registry.data_hash(data)
    engine = get_engine_options(cfg, data)
    evaluator = WalkForwardEvaluator(
        agents=build_agents(cfg),
        data_by_symbol=data,
        simulator_kwargs=_simulator_kwargs(cfg),
        modes=get_evaluation_options(cfg)["modes"],
        min_confidences=DEFAULT_MIN_CONFIDENCES,
        engine=engine,
        signal_cache=get_signal_cache(cfg),
    )

    if protocol == "dev":
        fold_results = evaluator.evaluate_k_folds(
            first_test_start=pd.Timestamp(ev["dev_first_test_start"]),
            folds=int(ev.get("dev_folds", 4)),
            last_test_end=pd.Timestamp(ev["dev_end"]),
        )
    elif protocol == "test":
        fold_results = [evaluator.evaluate_anchored_split(train_end=pd.Timestamp(ev["train_end"]))]
    else:  # forward: train on everything up to the freeze date, test on later data only
        fold_results = [evaluator.evaluate_anchored_split(train_end=pd.Timestamp(ev["forward_train_end"]))]

    folds, rets, expo, trades = [], [], [], 0
    for f in fold_results:
        r, x = _curve_returns(f.test_portfolio.equity_curve)
        rets.append(r)
        expo.append(x)
        trades += int(f.test_metrics.get("num_trades", 0))
        folds.append({
            "variant": name,
            "fold": f.fold_index,
            "train_start": f.train_start.date(),
            "train_end": f.train_end.date(),
            "test_start": f.test_start.date(),
            "test_end": f.test_end.date(),
            "selected_mode": f.selected_mode,
            "selected_min_confidence": f.selected_min_confidence,
            **{f"train_{k}": v for k, v in f.train_metrics.items()},
            **{f"test_{k}": v for k, v in f.test_metrics.items()},
            "test_avg_exposure": float(x.mean()) if len(x) else 0.0,
            "test_dropped_orders": len(f.test_portfolio.dropped_orders),
            "test_cash_min": float(f.test_portfolio.cash_min),
        })
    returns = pd.concat(rets).sort_index()
    exposure = pd.concat(expo).sort_index()

    registry.append(
        registry.entry_from_returns(
            experiment=experiment, variant=name, protocol=protocol, returns=returns,
            cfg_hash=cfg_hash, dat_hash=dat_hash,
            notes=";".join(str(o) for o in overlays),
            extra={"folds": len(folds), "trades": trades, "avg_exposure": float(exposure.mean())},
        ),
        registry_path,
    )
    return VariantResult(name, cfg_hash, dat_hash, folds, returns, exposure, trades, cfg)


def _max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    eq = (1.0 + returns).cumprod()
    return float((eq / eq.cummax() - 1.0).min())


def summarize(results: Dict[str, VariantResult], dsr_trials: Tuple[int, float]) -> pd.DataFrame:
    n_trials, var_sr = dsr_trials
    rows = []
    for name, res in results.items():
        r = res.returns.to_numpy()
        rows.append({
            "variant": name,
            "config_hash": res.config_hash,
            "n_days": int(r.size),
            "sharpe": sharpe_from_daily(r),
            "total_return": total_return_from_daily(r),
            "max_drawdown": _max_drawdown(res.returns),
            "ann_vol": float(np.std(r, ddof=1) * np.sqrt(252)) if r.size > 1 else 0.0,
            "avg_exposure": float(res.exposure.mean()),
            "closed_trades": res.trades,
            "dsr": deflated_sharpe_ratio(r, max(n_trials, 1), var_sr),
            "dsr_trials": n_trials,
        })
    return pd.DataFrame(rows)


def compare(
    results: Dict[str, VariantResult],
    baseline: str,
    *,
    bootstrap: dict,
    go_rule: Optional[dict],
    protocol: str,
) -> pd.DataFrame:
    base = results[baseline]
    blocks = list(bootstrap.get("blocks", [5, 10, 20]))
    primary = int(bootstrap.get("primary_block", blocks[len(blocks) // 2]))
    method = bootstrap.get("method", "stationary")
    n_boot = int(bootstrap.get("n_boot", 10_000))
    seed = int(bootstrap.get("seed", 20260421))

    rows = []
    for name, res in results.items():
        if name == baseline:
            continue
        idx = base.returns.index.intersection(res.returns.index)
        a = res.returns.reindex(idx).to_numpy()
        b = base.returns.reindex(idx).to_numpy()
        row = {"variant": name, "baseline": baseline, "n_days": int(idx.size)}
        row["delta_sharpe"] = sharpe_from_daily(a) - sharpe_from_daily(b)
        row["delta_total_return"] = total_return_from_daily(a) - total_return_from_daily(b)
        row["delta_max_drawdown"] = _max_drawdown(pd.Series(a)) - _max_drawdown(pd.Series(b))
        # volatility-matched comparison (ex post, diagnostic): scale the candidate to the baseline's vol
        sa, sb = np.std(a, ddof=1), np.std(b, ddof=1)
        if sa > 0:
            scaled = a * (sb / sa)
            row["volmatched_delta_total_return"] = total_return_from_daily(scaled) - total_return_from_daily(b)
            row["volmatched_delta_max_drawdown"] = _max_drawdown(pd.Series(scaled)) - _max_drawdown(pd.Series(b))
        for blk in blocks:
            res_s = paired_block_bootstrap(a, b, sharpe_from_daily, block=blk, method=method, n_boot=n_boot, seed=seed)
            row[f"p_sharpe_b{blk}"] = res_s.p_value
            if blk == primary:
                row["delta_sharpe_ci_low"] = res_s.ci_low
                row["delta_sharpe_ci_high"] = res_s.ci_high
                res_t = paired_block_bootstrap(a, b, total_return_from_daily, block=blk, method=method,
                                               n_boot=n_boot, seed=seed)
                row["p_total_return"] = res_t.p_value

        # fold-level statistics (dev protocol)
        by_fold_base = {f["fold"]: f for f in base.folds}
        deltas, mdd_deltas = [], []
        for f in res.folds:
            bf = by_fold_base.get(f["fold"])
            if bf is None:
                continue
            deltas.append(f["test_sharpe"] - bf["test_sharpe"])
            mdd_deltas.append(f["test_max_drawdown"] - bf["test_max_drawdown"])
        row["folds"] = len(deltas)
        row["fold_delta_sharpe"] = ";".join(f"{d:.3f}" for d in deltas)
        row["mean_fold_delta_sharpe"] = float(np.mean(deltas)) if deltas else float("nan")
        row["folds_improved"] = int(sum(d > 0 for d in deltas))
        row["worst_fold_delta_mdd"] = float(min(mdd_deltas)) if mdd_deltas else float("nan")
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    adj = holm_adjust({r["variant"]: r[f"p_sharpe_b{primary}"] for r in rows})
    out["p_sharpe_holm"] = out["variant"].map(adj)

    if protocol == "dev" and go_rule:
        mean_gt = float(go_rule.get("mean_delta_sharpe_gt", 0.0))
        min_improved = int(go_rule.get("min_folds_improved", 0))
        mdd_max = float(go_rule.get("worst_fold_mdd_worse_max", 1.0))
        out["go"] = (
            (out["mean_fold_delta_sharpe"] > mean_gt)
            & (out["folds_improved"] >= min_improved)
            & (out["worst_fold_delta_mdd"] >= -mdd_max)
        )
    elif protocol == "test":
        out["adopt"] = out["delta_sharpe"] >= 0.0   # conservative veto, significance not required
    elif protocol == "forward" and go_rule:
        out["adopt"] = (out["delta_sharpe"] > float(go_rule.get("delta_sharpe_gt", 0.0))) & (
            out["delta_max_drawdown"] >= -float(go_rule.get("mdd_worse_max", 1.0)))
    return out


def write_outputs(
    out_dir: Path,
    spec: dict,
    results: Dict[str, VariantResult],
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
) -> Path:
    check_output_dir(out_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out_dir) / spec["experiment"] / stamp
    (run_dir / "returns").mkdir(parents=True, exist_ok=True)
    (run_dir / "configs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([f for r in results.values() for f in r.folds]).to_csv(run_dir / "folds.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    comparisons.to_csv(run_dir / "comparisons.csv", index=False)
    for name, res in results.items():
        pd.DataFrame({"ret": res.returns, "exposure": res.exposure.reindex(res.returns.index)}).to_csv(
            run_dir / "returns" / f"{name}.csv", index_label="date")
        clean = {k: v for k, v in res.cfg.items() if not str(k).startswith("_")}
        (run_dir / "configs" / f"{name}.yaml").write_text(
            yaml.safe_dump(json.loads(json.dumps(clean, default=str)), sort_keys=False), encoding="utf-8")
    sha, dirty = registry.git_info()
    manifest = {
        "experiment": spec["experiment"],
        "protocol": spec["protocol"],
        "created_utc": stamp,
        "git_sha": sha,
        "git_dirty": dirty,
        "variants": {n: {"config_hash": r.config_hash, "data_hash": r.data_hash} for n, r in results.items()},
        "spec": spec,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return run_dir
