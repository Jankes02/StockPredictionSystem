"""
Export the research results as JSON for the web frontend (web/public/data/).

The site is public, so only *derived output* may leave this script: metrics,
strategy equity curves normalised to 1.0, discrete signals and experiment
statistics. Raw prices, dollar amounts and the return series of a single
instrument must never be exported (Stooq and Alpaca terms; see README "Data").
Two layers enforce that:

1. every file is built from an explicit whitelist of fields, and
2. `assert_derived_only` checks the finished document before it is written
   and refuses forbidden keys or curves that do not start at 1.0.

Results based on Alpaca data (US research, experiment registry) are written
only with --include-us, for local viewing only: Alpaca does not allow showing
even derived output to third parties without advance written approval, so no
public build (production or preview) includes them.

Uses only the standard library, so CI needs no scientific Python stack.

Usage:
    python scripts/export_web_data.py                       # -> web/public/data/
    python scripts/export_web_data.py --include-us --out <dir>
    python scripts/export_web_data.py --live --out <dir>    # live.json from the bot's journal (bot machine)
    python scripts/export_web_data.py --check <file.json>   # validate a file before it is published
"""
import argparse
import csv
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
SCHEMA_VERSION = 1
DECIMALS = 6
CURVE_DECIMALS = 5  # 1e-5 of the starting value: far below chart resolution

# Key names that would carry prices, dollar amounts or volumes.
FORBIDDEN_EXACT = re.compile(r"^(open|high|low|close|adj_?close|equity|trade_?count)$", re.IGNORECASE)
FORBIDDEN_PART = re.compile(r"price|fill|cash|qty|quantity|volume|vwap|buying_power|notional|_usd|_pln|_gbp",
                            re.IGNORECASE)


# Dates are fine even though their names mention a fill.
ALLOWED_KEYS = {"fill_date"}


def forbidden_key(key: str) -> bool:
    if key in ALLOWED_KEYS:
        return False
    return bool(FORBIDDEN_EXACT.match(key) or FORBIDDEN_PART.search(key))


METRICS = ["total_return", "cagr", "max_drawdown", "sharpe", "calmar_ratio", "num_trades", "win_rate"]
FOLD_FIELDS = (
    ["fold_index", "train_start", "train_end", "test_start", "test_end", "selected_mode", "selected_min_confidence"]
    + [f"train_{m}" for m in METRICS]
    + [f"test_{m}" for m in METRICS]
)
MARKETS = {
    "wig20": {"name": "WIG20", "benchmark": "WIG20 index", "dir": RESULTS},
    "ftse": {"name": "FTSE 100", "benchmark": "FTSE 100 index", "dir": RESULTS / "ftse"},
}


# ---------------------------------------------------------------- helpers

def _value(raw: str) -> Any:
    """CSV cell -> bool / int / float / str / None (empty or NaN)."""
    if raw is None or raw == "":
        return None
    if raw in ("True", "False"):
        return raw == "True"
    try:
        num = float(raw)
    except ValueError:
        return raw
    if math.isnan(num) or math.isinf(num):
        return None
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    return round(num, DECIMALS)


def read_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [{k: _value(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def pick(rows: Iterable[Dict[str, Any]], fields: List[str]) -> List[Dict[str, Any]]:
    """Whitelist: keep only `fields` (in that order), skipping absent ones."""
    return [{f: r[f] for f in fields if f in r} for r in rows]


def curve_from_levels(dates: List[str], levels: List[float]) -> List[Dict[str, Any]]:
    base = levels[0]
    if not base:
        raise ValueError("curve starts at zero")
    return [{"date": d, "value": round(v / base, CURVE_DECIMALS)} for d, v in zip(dates, levels)]


def equity_curve(path: Path) -> List[Dict[str, Any]]:
    """date,equity[,cash,positions] backtest file -> curve normalised to 1.0."""
    rows = read_rows(path)
    return curve_from_levels([r["date"] for r in rows], [float(r["equity"]) for r in rows])


def returns_curve(path: Path) -> List[Dict[str, Any]]:
    """date,ret[,exposure] daily strategy returns -> cumulative curve normalised to 1.0."""
    level, dates, levels = 1.0, [], []
    for r in read_rows(path):
        level *= 1.0 + float(r["ret"] or 0.0)
        dates.append(r["date"])
        levels.append(level)
    return curve_from_levels(dates, levels)


def assert_derived_only(obj: Any, where: str = "$") -> None:
    """Fail closed on anything that looks like market data or money."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if forbidden_key(str(key)):
                raise ValueError(f"forbidden key '{key}' at {where}")
            if key in ("curve", "curves"):
                curves = val.values() if isinstance(val, dict) else [val]
                for c in curves:
                    if c and abs(c[0]["value"] - 1.0) > 1e-9:
                        raise ValueError(f"curve at {where}.{key} does not start at 1.0")
            assert_derived_only(val, f"{where}.{key}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            assert_derived_only(item, f"{where}[{i}]")


def _optional(path: Path, loader, default=None):
    return loader(path) if path.exists() else default


# ---------------------------------------------------------------- paper (WIG20 / FTSE 100)

def export_paper(market: str) -> Dict[str, Any]:
    spec = MARKETS[market]
    d: Path = spec["dir"]
    baselines: Dict[str, Dict[str, Any]] = {}
    for f in ("ml_baselines.csv", "gbm_baselines.csv"):
        for r in _optional(d / f, read_rows, []):
            baselines.setdefault(r["series"], pick([r], ["series"] + METRICS)[0])
    stats = []
    for f in ("ml_baseline_stats.csv", "gbm_baseline_stats.csv"):
        stats += pick(_optional(d / f, read_rows, []), ["comparison", "statistic", "observed_diff", "p_value", "n_days"])

    corr = None
    corr_rows = _optional(d / "agent_signal_correlation.csv", read_rows)
    if corr_rows:
        agents = [k for k in corr_rows[0] if k]
        corr = {"agents": agents, "matrix": [[r[a] for a in agents] for r in corr_rows]}

    curves = {"strategy": equity_curve(d / "walk_forward_headline_equity.csv")}
    for name, f in (("lstm", "ml_baseline_equity.csv"), ("gbm", "gbm_baseline_equity.csv")):
        if (d / f).exists():
            curves[name] = equity_curve(d / f)

    return {
        "market": market,
        "name": spec["name"],
        "benchmark": spec["benchmark"],
        "headline": pick(read_rows(d / "walk_forward_headline.csv"), FOLD_FIELDS),
        "kfolds": pick(read_rows(d / "walk_forward_kfolds.csv"), FOLD_FIELDS),
        "grid_train": pick(read_rows(d / "walk_forward_grid_train.csv"), ["mode", "min_confidence"] + METRICS),
        "curves": curves,
        "ablation": pick(read_rows(d / "ablation.csv"), ["variant", "agents"] + METRICS),
        "ablation_curves": {
            "curves": {p.stem: equity_curve(p) for p in sorted((d / "ablation_equity").glob("*.csv"))}
        },
        "cost_sensitivity": pick(
            read_rows(d / "cost_sensitivity.csv"),
            ["commission_bps", "slippage_bps", "total_return", "cagr", "sharpe", "max_drawdown", "calmar_ratio",
             "num_trades"],
        ),
        "baselines": list(baselines.values()),
        "baseline_stats": stats,
        "bootstrap": pick(read_rows(d / "stats.csv"), ["comparison", "point", "ci_low", "ci_high", "p_value"]),
        "risk": pick(
            read_rows(d / "risk_metrics.csv"),
            ["series", "total_return", "cagr", "sharpe", "max_drawdown", "calmar_ratio", "downside_deviation",
             "sortino", "ulcer_index", "martin_ratio"],
        ),
        "regimes": pick(read_rows(d / "regime_analysis.csv"), ["series", "regime", "days", "total_return", "sharpe", "share"]),
        "objectives": pick(
            read_rows(d / "objective_comparison.csv"),
            ["objective", "selected_mode", "selected_min_confidence", "train_total_return", "train_sharpe",
             "test_total_return", "test_sharpe", "test_max_drawdown", "test_calmar_ratio", "test_num_trades"],
        ),
        "weight_sensitivity": pick(
            _optional(d / "weight_sensitivity.csv", read_rows, []),
            ["scheme", "w_trend", "w_momentum", "w_mean_reversion", "w_volatility", "train_total_return",
             "test_total_return", "test_sharpe", "test_max_drawdown", "test_calmar_ratio", "test_num_trades"],
        ),
        "confidence": {
            "summary": pick(
                read_rows(d / "confidence_validation_summary.csv"),
                ["agent", "horizon", "n", "hit_rate", "spearman_rho", "spearman_p", "hit_rate_bottom_quintile",
                 "hit_rate_top_quintile"],
            ),
            "bins": pick(
                read_rows(d / "confidence_validation_bins.csv"),
                ["agent", "horizon", "bin", "n", "confidence_mean", "hit_rate"],
            ),
        },
        "signal_correlation": corr,
    }


# ---------------------------------------------------------------- US research (Alpaca-based)

RUN_SUMMARY = ["variant", "n_days", "sharpe", "total_return", "max_drawdown", "ann_vol", "avg_exposure",
               "closed_trades", "dsr", "dsr_trials"]
RUN_COMPARISON = ["variant", "baseline", "n_days", "delta_sharpe", "delta_total_return", "delta_max_drawdown",
                  "volmatched_delta_total_return", "volmatched_delta_max_drawdown", "p_sharpe_b10", "p_sharpe_holm",
                  "delta_sharpe_ci_low", "delta_sharpe_ci_high", "folds", "mean_fold_delta_sharpe",
                  "folds_improved", "worst_fold_delta_mdd", "adopt"]
RUN_FOLD = (["variant", "fold", "train_start", "train_end", "test_start", "test_end", "selected_mode",
             "selected_min_confidence"]
            + [f"test_{m}" for m in ("total_return", "max_drawdown", "sharpe", "num_trades", "win_rate",
                                     "avg_exposure")])
REGISTRY_FIELDS = ["ts", "experiment", "protocol", "variant", "window_start", "window_end", "n_obs", "sr_ann",
                   "total_return", "max_drawdown", "skew", "kurt", "config_hash", "notes"]


def forward_test_date() -> Optional[str]:
    spec = REPO_ROOT / "experiments" / "us" / "forward_c4.yaml"
    m = re.search(r"Do not run before (\d{4}-\d{2}-\d{2})", spec.read_text(encoding="utf-8")) if spec.exists() else None
    return m.group(1) if m else None


def export_us_research() -> Dict[str, Any]:
    runs = []
    for run_dir in sorted(RESULTS.glob("experiments/us_*/*/")):
        manifest = run_dir / "manifest.json"
        if not manifest.exists():
            continue
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        runs.append({
            "experiment": meta["experiment"],
            "protocol": meta.get("protocol"),
            "run_id": run_dir.name,
            "summary": pick(read_rows(run_dir / "summary.csv"), RUN_SUMMARY),
            "comparisons": pick(_optional(run_dir / "comparisons.csv", read_rows, []), RUN_COMPARISON),
            "folds": pick(read_rows(run_dir / "folds.csv"), RUN_FOLD),
            "curves": {p.stem: returns_curve(p) for p in sorted((run_dir / "returns").glob("*.csv"))},
        })

    # Stage A: aggregate statistics only (the per-event table is never exported).
    stage_a = []
    for path in sorted(RESULTS.glob("experiments/us_*_stage_a/*/stage_a.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        stage_a.append({"run_id": path.parent.name, **doc})

    diag = sorted(RESULTS.glob("us_diagnostics/*/"))
    diagnostics = None
    if diag:
        d = diag[-1]
        vol = {r[""]: r["0"] for r in read_rows(d / "volatility.csv")}
        diagnostics = {
            "agent_stats": pick(
                read_rows(d / "agent_stats.csv"),
                ["market", "agent", "symbol_days", "activity_rate", "buy_share_of_active", "conf_q50", "conf_q95",
                 "alone_crosses_aggressive", "alone_crosses_balanced"],
            ),
            "dev_grid": pick(read_rows(d / "us_dev_grid.csv"), ["market", "mode", "min_confidence"] + METRICS),
            "median_ann_vol": vol,
        }

    sens = sorted(RESULTS.glob("experiments/us_test_sensitivity/*/sensitivity.csv"))
    selection = json.loads((REPO_ROOT / "live" / "selection.json").read_text(encoding="utf-8"))
    return {
        "runs": runs,
        "stage_a": stage_a,
        "test_sensitivity": pick(
            read_rows(sens[-1]) if sens else [],
            ["execution", "slippage_bps", "sharpe", "total_return", "max_drawdown", "avg_exposure"],
        ),
        "diagnostics": diagnostics,
        "bot_selection": {
            "mode": selection["mode"],
            "min_confidence": selection["min_confidence"],
            "train_start": selection["train_start"],
            "train_end": selection["train_end"],
            "train_metrics": {k: round(v, DECIMALS) for k, v in selection["train_metrics"].items() if k in METRICS},
            "selected_utc": selection["selected_utc"],
        },
        "forward_test_not_before": forward_test_date(),
    }


def export_registry() -> Dict[str, Any]:
    rows = []
    for line in (RESULTS / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        row = {f: rec.get(f) for f in REGISTRY_FIELDS}
        extra = rec.get("extra") or {}
        row.update({"trades": extra.get("trades"), "avg_exposure": extra.get("avg_exposure"),
                    "folds": extra.get("folds")})
        rows.append({k: (round(v, DECIMALS) if isinstance(v, float) else v) for k, v in row.items()})
    return {"entries": rows}


# ---------------------------------------------------------------- main

def git_sha() -> Optional[str]:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_documents(include_us: bool) -> Dict[str, Dict[str, Any]]:
    docs = {f"paper_{m}.json": export_paper(m) for m in MARKETS}
    if include_us:
        docs["us_research.json"] = export_us_research()
        docs["registry.json"] = export_registry()
    docs["meta.json"] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "us_data": include_us,
        "files": sorted(docs),
    }
    for name, doc in docs.items():
        doc["schema_version"] = SCHEMA_VERSION
        assert_derived_only(doc, name)
    return docs


def write_documents(docs: Dict[str, Dict[str, Any]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.json"):  # e.g. US files left over from a preview export
        if stale.name not in docs and not (stale.name == "live.json" and "us_research.json" in docs):
            stale.unlink()
    for name, doc in docs.items():
        (out / name).write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def export_live(out: Path, live_config: str) -> Path:
    """live.json from the bot's journal (needs the local data and the full Python stack)."""
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from src.live.setup import build_context
    from src.live.web_export import build_live_document

    doc = build_live_document(build_context(REPO_ROOT / live_config), forward_test_date())
    doc["schema_version"] = SCHEMA_VERSION
    assert_derived_only(doc, "live.json")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "live.json"
    path.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(REPO_ROOT / "web" / "public" / "data"))
    parser.add_argument("--include-us", action="store_true", help="also export the Alpaca-based US results")
    parser.add_argument("--live", action="store_true", help="write only live.json from the bot's journal")
    parser.add_argument("--live-config", default="config_live_us.yaml")
    parser.add_argument("--check", metavar="JSON", help="only validate an existing file (e.g. a fetched live.json)")
    args = parser.parse_args()
    out = Path(args.out)

    if args.check:
        doc = json.loads(Path(args.check).read_text(encoding="utf-8"))
        assert_derived_only(doc, Path(args.check).name)
        print(f"{args.check}: derived output only")
        return
    if args.live:
        path = export_live(out, args.live_config)
        print(f"{path.name:20s} {path.stat().st_size / 1024:8.1f} KiB")
        return

    docs = build_documents(args.include_us)
    write_documents(docs, out)
    for name in sorted(docs):
        print(f"{name:20s} {(out / name).stat().st_size / 1024:8.1f} KiB")


if __name__ == "__main__":
    main()
