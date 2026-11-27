"""
Audit the US research snapshot before any experiment uses it.

Checks, per universe entity:
  * coverage of its membership period against the NYSE calendar (missing sessions),
  * non-positive / NaN prices, OHLC consistency (Low <= Open, Close <= High),
  * suspicious daily moves (|close-to-close return| > --jump, default 20%),
    listed with the date for manual review (spin-offs, mergers, ticker reuse),
  * optional cross-check against an independent cache of Alpaca daily bars
    (e.g. the parquet cache in a sibling folder): daily-return differences.

Usage:
    python scripts/audit_us_data.py --config config_us.yaml [--reference DIR] [--jump 0.20]

Writes results/us_data_audit/<UTC timestamp>/{summary.csv, jumps.csv, reference.csv}
and exits with status 1 if an entity has missing sessions inside its membership.
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import get_data_dir, load_config_from_args, resolve_path
from src.utils.universe import Universe

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_reference(ref_dir: Path, symbol: str) -> pd.Series:
    """Close series from a cache laid out as <dir>/<SYMBOL>/<YYYY>.parquet or <dir>/<SYMBOL>.parquet."""
    paths = sorted((ref_dir / symbol).glob("*.parquet")) if (ref_dir / symbol).is_dir() else []
    if not paths and (ref_dir / f"{symbol}.parquet").exists():
        paths = [ref_dir / f"{symbol}.parquet"]
    if not paths:
        return pd.Series(dtype=float)
    df = pd.concat([pd.read_parquet(p) for p in paths]).sort_index()
    col = "close" if "close" in df.columns else "Close"
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return pd.Series(df[col].to_numpy(dtype=float), index=idx.normalize()).groupby(level=0).last()


def _longest_flat_run(close: pd.Series) -> int:
    """Longest run of consecutive bars with an unchanged close (filler bars)."""
    same = close.diff().eq(0).to_numpy()
    best = run = 0
    for flag in same:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=str, default=None)
    parser.add_argument("--jump", type=float, default=0.15)
    args, _ = parser.parse_known_args()

    cfg = load_config_from_args()
    data_dir = get_data_dir(cfg)
    universe = Universe.from_csv(resolve_path(cfg, cfg["universe"]["membership_file"]))
    calendar = pd.DatetimeIndex(pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])["date"])
    extra = [str(s) for s in (cfg.get("data") or {}).get("extra_symbols", [])]

    summary, jumps, ref_rows = [], [], []
    bad_coverage = []
    for entity in universe.entities() + extra:
        path = data_dir / f"{entity.lower()}.csv"
        row = {"entity": entity, "file": path.name, "exists": path.exists()}
        if not path.exists():
            summary.append(row)
            bad_coverage.append(entity)
            continue
        df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
        row.update({
            "rows": len(df), "first": df.index.min().date(), "last": df.index.max().date(),
            "duplicates": int(df.index.duplicated().sum()),
            "nonpositive": int((df[["Open", "High", "Low", "Close"]] <= 0).sum().sum()),
            "nan": int(df[["Open", "High", "Low", "Close"]].isna().sum().sum()),
            "ohlc_violations": int(((df["Low"] > df[["Open", "Close"]].min(axis=1) + 1e-9)
                                    | (df["High"] < df[["Open", "Close"]].max(axis=1) - 1e-9)).sum()),
            "zero_volume_bars": int((df["Volume"] <= 0).sum()) if "Volume" in df.columns else None,
            "longest_flat_close_run": int(_longest_flat_run(df["Close"])),
        })
        rows = universe.rows_for(entity)
        if rows:
            missing = 0
            for r in rows:
                end = r.end or calendar.max()
                sessions = calendar[(calendar >= r.start) & (calendar <= end)]
                missing += int(len(sessions.difference(df.index)))
            row["missing_member_sessions"] = missing
            if missing:
                bad_coverage.append(entity)
            row["zero_volume_member_bars"] = int(sum(
                ((df.index >= r.start) & (df.index <= (r.end or calendar.max())) & (df["Volume"] <= 0)).sum()
                for r in rows))
            if row["zero_volume_member_bars"]:
                bad_coverage.append(entity)
            row["warmup_sessions_before_start"] = int((df.index < rows[0].start).sum())
        ret = df["Close"].pct_change()
        for d, v in ret[ret.abs() > args.jump].items():
            jumps.append({"entity": entity, "date": d.date(), "return": float(v),
                          "member": universe.is_member(entity, d) if rows else None})
        if args.reference:
            sym = universe.alpaca_symbol(entity) if rows else entity
            ref = _load_reference(Path(args.reference), sym)
            if len(ref):
                common = df.index.intersection(ref.index)
                a = df["Close"].reindex(common).pct_change().dropna()
                b = ref.reindex(common).pct_change().dropna()
                diff = (a - b).abs()
                ref_rows.append({"entity": entity, "symbol": sym, "common_days": int(len(common)),
                                 "max_abs_return_diff": float(diff.max()) if len(diff) else np.nan,
                                 "days_diff_gt_1bp": int((diff > 1e-4).sum())})
        summary.append(row)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = REPO_ROOT / "results" / "us_data_audit" / stamp
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(jumps).to_csv(out / "jumps.csv", index=False)
    if ref_rows:
        pd.DataFrame(ref_rows).to_csv(out / "reference.csv", index=False)

    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(pd.DataFrame(summary).to_string(index=False))
        if jumps:
            print(f"\nDaily moves above {args.jump:.0%} (review for corporate actions):")
            print(pd.DataFrame(jumps).to_string(index=False))
        if ref_rows:
            print("\nCross-check against reference cache:")
            print(pd.DataFrame(ref_rows).to_string(index=False))
    print(f"\nWrote {out}")
    if bad_coverage:
        print(f"FAIL: missing files or member sessions for {bad_coverage}")
        sys.exit(1)


if __name__ == "__main__":
    main()
