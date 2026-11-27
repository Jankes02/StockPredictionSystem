"""
Stage C sensitivity of the selected configuration on the one-shot test window.

Re-evaluates the configuration chosen by the stage-C walk-forward (fixed mode
and min_confidence, no re-selection) under different slippage assumptions and
with same-close execution, so the report can show how much of the result
depends on costs and on the execution assumption. These runs do not select
anything; they are logged in the registry as protocol "test_sensitivity".

Usage:
    python scripts/run_test_sensitivity.py --mode aggressive --min-confidence 0.15 \
        --override experiments/us/overlays/mode_aggressive.yaml
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import build_agents, get_engine_options, get_signal_cache, load_config, load_data
from src.utils import experiment_registry as registry
from src.utils.ab_compare import REPO_ROOT, _curve_returns, _max_drawdown, _simulator_kwargs
from src.utils.stats import sharpe_from_daily, total_return_from_daily
from src.utils.walk_forward import WalkForwardEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config_us.yaml")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--mode", required=True)
    parser.add_argument("--min-confidence", type=float, required=True)
    parser.add_argument("--slippage", default="0,2,5,10,20")
    args = parser.parse_args()

    rows = []
    scenarios = [("next_open", float(s)) for s in args.slippage.split(",")] + [("close", 5.0)]
    for execution, slip in scenarios:
        cfg = load_config(REPO_ROOT / args.config, overrides=[REPO_ROOT / o for o in args.override])
        cfg["costs"]["slippage_bps"] = slip
        cfg["backtest"]["execution"] = execution
        data = load_data(cfg)
        ev = WalkForwardEvaluator(build_agents(cfg), data, simulator_kwargs=_simulator_kwargs(cfg),
                                  engine=get_engine_options(cfg, data), signal_cache=get_signal_cache(cfg))
        test_start = ev.first_date_after(pd.Timestamp(cfg["evaluation"]["train_end"]))
        port = ev.run(mode=args.mode, min_confidence=args.min_confidence, start=test_start, end=ev.common_dates()[-1])
        r, x = _curve_returns(port.equity_curve)
        rows.append({"execution": execution, "slippage_bps": slip, "sharpe": sharpe_from_daily(r.to_numpy()),
                     "total_return": total_return_from_daily(r.to_numpy()), "max_drawdown": _max_drawdown(r),
                     "avg_exposure": float(x.mean()), "orders": len(port.trades)})
        registry.append(registry.entry_from_returns(
            experiment="us_test_sensitivity", variant=f"{execution}_slip{slip:g}", protocol="test_sensitivity",
            returns=r, cfg_hash=registry.config_hash(cfg), dat_hash=registry.data_hash(data),
            notes=f"fixed {args.mode}/{args.min_confidence}"))

    out = REPO_ROOT / "results" / "experiments" / "us_test_sensitivity" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sensitivity.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
