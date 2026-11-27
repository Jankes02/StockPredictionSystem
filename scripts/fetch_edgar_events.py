"""
Build `data/events/us_earnings.csv` from SEC EDGAR 8-K Item 2.02 filings for
every entity (CIK) in the universe membership file.

Usage:
    python scripts/fetch_edgar_events.py --config config_us.yaml [--out data/events/us_earnings.csv]

Requires SEC_USER_AGENT ("<name> <e-mail>", see .env.example) and the
trading calendar written by scripts/fetch_alpaca_bars.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import get_data_dir, load_config_from_args, resolve_path
from src.data.edgar_events import build_events, make_fetcher, sec_user_agent
from src.utils.universe import Universe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=str, default="data/events/us_earnings.csv")
    args, _ = parser.parse_known_args()

    cfg = load_config_from_args()
    universe = Universe.from_csv(resolve_path(cfg, cfg["universe"]["membership_file"]))
    calendar_path = resolve_path(cfg, cfg["data"]["calendar_file"])
    calendar = pd.read_csv(calendar_path, parse_dates=["date"])

    entities = []
    for entity in universe.entities():
        rows = universe.rows_for(entity)
        ciks = tuple(dict.fromkeys(c for r in rows for c in r.ciks))
        if not ciks:
            print(f"WARNING: no CIK for {entity}; skipped")
            continue
        entities.append({"entity": entity, "symbol": rows[0].symbol, "ciks": ciks})

    fetch = make_fetcher(sec_user_agent())
    events = build_events(entities, calendar, fetch)
    out = resolve_path(cfg, args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(out, index=False)

    per_entity = events.groupby("entity").size()
    print(f"Wrote {len(events)} earnings releases for {per_entity.size} entities to {out}")
    hours = pd.to_datetime(events["accepted_et"]).dt.hour
    print("Acceptance hour (ET) distribution:", hours.value_counts().sort_index().to_dict())
    years = pd.to_datetime(events["reaction_date"]).dt.year
    counts = events.assign(year=years).groupby(["entity", "year"]).size().unstack(fill_value=0)
    print(counts.to_string())


if __name__ == "__main__":
    main()
