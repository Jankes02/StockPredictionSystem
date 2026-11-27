"""
Freeze the bot's decision parameters (mode, min_confidence).

Runs the paper's walk-forward grid (3 modes x 7 min_confidence values,
selection by in-sample total return) on ALL data available up to the
deployment date for the final system (research config + adopted overlays)
and writes live/selection.json. The selection is registered as a trial
(protocol "live_select") and must stay frozen during the forward test.

Usage:
    python scripts/select_live_params.py --config config_live_us.yaml [--data-dir data/daily_us]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import build_agents, get_engine_options, get_evaluation_options, get_signal_cache, load_data
from src.live.setup import REPO_ROOT, load_live_config, strategy_config
from src.utils import experiment_registry as registry
from src.utils.ab_compare import _simulator_kwargs
from src.utils.walk_forward import DEFAULT_MIN_CONFIDENCES, MODES, WalkForwardEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config_live_us.yaml")
    parser.add_argument("--data-dir", default=None, help="price folder (default: the research snapshot of base_config)")
    args = parser.parse_args()

    live = load_live_config(REPO_ROOT / args.config)
    cfg = strategy_config(live)
    if args.data_dir:
        cfg["data"]["daily_dir"] = (REPO_ROOT / args.data_dir).resolve()
    else:
        cfg["data"]["daily_dir"] = (REPO_ROOT / "data" / "daily_us").resolve()
    data = load_data(cfg)
    evaluator = WalkForwardEvaluator(
        agents=build_agents(cfg), data_by_symbol=data, simulator_kwargs=_simulator_kwargs(cfg),
        modes=get_evaluation_options(cfg)["modes"], min_confidences=DEFAULT_MIN_CONFIDENCES,
        engine=get_engine_options(cfg, data), signal_cache=get_signal_cache(cfg),
    )
    dates = evaluator.common_dates()
    grid = evaluator.run_grid_search(dates[0], dates[-1])
    best = max(grid, key=lambda r: r.train_metrics.get("total_return", float("-inf")))

    cfg_hash = registry.config_hash(cfg)
    selection = {
        "mode": best.mode,
        "min_confidence": best.min_confidence,
        "train_start": str(dates[0].date()),
        "train_end": str(dates[-1].date()),
        "train_metrics": best.train_metrics,
        "config_hash": cfg_hash,
        "data_hash": registry.data_hash(data),
        "overlays": live.get("overlays", []),
        "selected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = REPO_ROOT / live["selection_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selection, indent=2, default=str), encoding="utf-8")

    port = evaluator.run(mode=best.mode, min_confidence=best.min_confidence, start=dates[0], end=dates[-1])
    eq = pd.DataFrame(port.equity_curve).set_index("date")["equity"].pct_change().dropna()
    registry.append(registry.entry_from_returns(
        experiment="live_selection", variant="final", protocol="live_select", returns=eq,
        cfg_hash=cfg_hash, dat_hash=selection["data_hash"], notes=json.dumps(live.get("overlays", [])),
    ))
    print(json.dumps(selection, indent=2, default=str))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
