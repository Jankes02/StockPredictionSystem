"""
Derive manual corporate-action corrections from UNADJUSTED Alpaca prices.

For every event in data/universe/spinoffs.csv the economic ex-date return of
a holder of one pre-event share is

    r = (k * P_parent(ex) + sum_i ratio_i * P_spinco_i(ex)) / P_parent(prev) - 1

with raw closes (k = parent shares held per pre-event share, e.g. 0.5 after
a 1-for-2 reverse split; prev = the session before ex). The result is written
to data/universe/adjustments.csv as method "target_return", so the adjusted
research series gets exactly this return on the ex-date while all other
daily returns stay as the vendor provides them.

Usage:
    python scripts/derive_spinoff_adjustments.py --config config_us.yaml
"""
import argparse
import sys
from datetime import timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import get_data_dir, load_config_from_args, resolve_path
from src.data.alpaca_bars import fetch_daily_bars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--events", default="data/universe/spinoffs.csv")
    parser.add_argument("--out", default=None, help="default: universe.adjustments_file")
    args, _ = parser.parse_known_args()

    cfg = load_config_from_args()
    events = pd.read_csv(resolve_path(cfg, args.events), dtype=str, keep_default_na=False)
    calendar = pd.DatetimeIndex(pd.read_csv(get_data_dir(cfg) / "calendar.csv", parse_dates=["date"])["date"])

    rows = []
    for ev in events.to_dict("records"):
        ex = pd.Timestamp(ev["ex_date"])
        prev = calendar[calendar < ex][-1]
        dists = [(d.split(":")[0], float(d.split(":")[1])) for d in ev["distributions"].split(";") if d]
        symbols = [ev["parent_symbol"]] + [s for s, _ in dists]
        start = (prev - pd.Timedelta(days=7)).to_pydatetime().replace(tzinfo=timezone.utc)
        end = (ex + pd.Timedelta(days=2)).to_pydatetime().replace(tzinfo=timezone.utc)
        raw = fetch_daily_bars(symbols, start, end, adjustment="raw")
        parent = raw[ev["parent_symbol"]]["Close"]
        value = float(ev["parent_shares_per_old_share"]) * float(parent.loc[ex])
        value += sum(ratio * float(raw[s]["Close"].loc[ex]) for s, ratio in dists)
        r = value / float(parent.loc[prev]) - 1.0
        parts = ", ".join(f"{s} {float(raw[s]['Close'].loc[ex]):.2f} x {ratio}" for s, ratio in dists)
        rows.append({
            "entity": ev["entity"],
            "ex_date": str(ex.date()),
            "method": "target_return",
            "value": round(r, 6),
            "note": f"{ev['note']} | raw {ev['parent_symbol']} {float(parent.loc[prev]):.2f} ({prev.date()}) -> "
                    f"{float(parent.loc[ex]):.2f} x {ev['parent_shares_per_old_share']}; {parts}",
        })
        print(f"{ev['entity']:8s} {ex.date()}  economic ex-date return {r:+.4%}")

    out_rel = args.out or (cfg.get("universe") or {})["adjustments_file"]
    out = resolve_path(cfg, out_rel)
    pd.DataFrame(rows, columns=["entity", "ex_date", "method", "value", "note"]).to_csv(out, index=False)
    print(f"Wrote {len(rows)} adjustments to {out}")


if __name__ == "__main__":
    main()
