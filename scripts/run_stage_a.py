"""
Stage A (signal level, development window only) for the pre-registered
candidates C1 (regime filter) and C2 (PEAD).

Usage:
    python scripts/run_stage_a.py --spec experiments/us/dev_round1.yaml \
        --baseline-returns results/experiments/us_dev_round1/<run>/returns/baseline.csv

C2 needs only prices + events; C1 needs the baseline's dev out-of-sample
returns (from a dev run of run_ab_compare.py with --variants baseline).
Writes results/experiments/<experiment>_stage_a/<UTC timestamp>/.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import yaml

from config import load_config, load_data, resolve_path
from src.utils.ab_compare import REPO_ROOT, check_output_dir
from src.utils.stage_a import pead_event_table, pead_stage_a, regime_stage_a
from src.utils.universe import Universe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--baseline-returns", default=None, help="returns/baseline.csv of a dev run (for C1)")
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "experiments"))
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text(encoding="utf-8"))
    if spec["protocol"] != "dev":
        raise SystemExit("Stage A runs on the development window only")
    stage_cfg = spec.get("stage_a") or {}

    pead_overlays = [(REPO_ROOT / o) for o in spec["variants"].get("c2_pead", [])]
    cfg = load_config(REPO_ROOT / spec["base_config"], overrides=pead_overlays)
    dev_end = pd.Timestamp(cfg["evaluation"]["dev_end"])
    data = {s: df[df.index <= dev_end] for s, df in load_data(cfg).items()}
    universe = Universe.from_csv(resolve_path(cfg, cfg["universe"]["membership_file"]))
    spy = pd.read_csv(resolve_path(cfg, "{daily_dir}/spy.csv"), parse_dates=["Date"]).set_index("Date")["Close"]
    spy = spy[spy.index <= dev_end]

    report = {"experiment": spec["experiment"], "dev_end": str(dev_end.date())}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) / f"{spec['experiment']}_stage_a" / stamp
    check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if "c2_pead" in spec["variants"]:
        p = cfg["agents"]["pead"]
        events = pd.read_csv(resolve_path(cfg, p["events_path"]), parse_dates=["reaction_date"])
        c2 = stage_cfg.get("c2_pead", {})
        window = tuple(c2.get("car_window", [2, 61]))
        table = pead_event_table(
            events, data, spy, universe, end=dev_end,
            vol_lookback=int(p.get("vol_lookback", 60)), min_vol_obs=int(p.get("min_vol_obs", 40)),
            car_window=window,
        )
        table.to_csv(out_dir / "pead_event_table.csv", index=False)
        report["c2_pead"] = pead_stage_a(table, z_threshold=float(p.get("z_threshold", 1.0)),
                                         min_abs_t=float(c2.get("min_abs_t", 2.0)))
        report["c2_pead"]["car_window"] = list(window)

    if "c1_regime" in spec["variants"]:
        if not args.baseline_returns:
            report["c1_regime"] = {"skipped": "needs --baseline-returns"}
        else:
            base = pd.read_csv(args.baseline_returns, parse_dates=["date"]).set_index("date")["ret"]
            base = base[base.index <= dev_end]
            c1 = stage_cfg.get("c1_regime", {})
            window = 200
            for overlay in spec["variants"]["c1_regime"]:
                doc = yaml.safe_load((REPO_ROOT / overlay).read_text(encoding="utf-8")) or {}
                if (doc.get("filters") or {}).get("regime"):
                    window = int(doc["filters"]["regime"].get("window", 200))
            report["c1_regime"] = regime_stage_a(base, spy, window=window,
                                                 min_sharpe_gap=float(c1.get("min_sharpe_gap", 0.5)))

    (out_dir / "stage_a.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
