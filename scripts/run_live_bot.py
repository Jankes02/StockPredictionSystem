"""
Daily paper-trading cycle on Alpaca (market-on-open orders for the next session).

Usage:
    python scripts/run_live_bot.py --config config_live_us.yaml --dry-run    # plan only, no orders
    python scripts/run_live_bot.py --config config_live_us.yaml              # submit paper orders

Safe to rerun: orders carry deterministic client ids and a submitted session
is not traded twice. Create live/STOP to halt trading. Exit code 0 on
success or a benign skip (outside the window / already done), 1 on error.
"""
import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import build_agents, get_backtest_options, get_engine_options, resolve_path
from src.data.adjustments import load_adjustments
from src.live.alpaca_broker import AlpacaBroker
from src.live.data_provider import AlpacaFramesProvider
from src.live.journal import Journal
from src.live.runner import run_daily_cycle
from src.live.setup import (
    REPO_ROOT,
    build_context,
    cost_model,
    decision_agent_from_selection,
    filters_factory,
    refresh_events,
    vols_factory,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config_live_us.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ignore-window", action="store_true", help="plan outside the submission window (dry runs)")
    args = parser.parse_args()

    ctx = build_context(REPO_ROOT / args.config)
    ctx.log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(ctx.log_dir / f"bot_{datetime.now():%Y%m%d}.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger("bot")
    if args.ignore_window and not args.dry_run:
        log.error("--ignore-window is only allowed together with --dry-run")
        return 1

    broker = AlpacaBroker()
    if ctx.live.get("refresh_events"):
        try:
            path = refresh_events(ctx, broker)
            log.info("refreshed earnings events: %s", path)
        except Exception:
            log.exception("could not refresh EDGAR events; aborting the cycle")
            return 1

    adj_file = (ctx.cfg.get("universe") or {}).get("adjustments_file")
    provider = AlpacaFramesProvider(
        ctx.universe, ctx.data_dir, extra_symbols=(ctx.cfg.get("data") or {}).get("extra_symbols", []),
        adjustments=load_adjustments(resolve_path(ctx.cfg, adj_file) if adj_file else None),
    )
    journal = Journal(ctx.journal_path)
    engine = get_engine_options(ctx.cfg, None)
    try:
        report = run_daily_cycle(
            broker=broker,
            frames_provider=provider,
            universe=ctx.universe,
            agents_factory=lambda: build_agents(ctx.cfg),
            decision_agent=decision_agent_from_selection(ctx.selection),
            decision_filters_factory=filters_factory(ctx.cfg),
            vols_factory=vols_factory(ctx.cfg, ctx.universe),
            sizing=engine.sizing,
            costs=cost_model(ctx.cfg),
            position_size=get_backtest_options(ctx.cfg)["position_size"],
            settings=ctx.settings,
            journal=journal,
            now=pd.Timestamp(datetime.now(timezone.utc)),
            dry_run=args.dry_run,
            selection=ctx.selection,
            ignore_window=args.ignore_window,
        )
    except Exception:
        log.exception("bot cycle failed")
        return 1
    finally:
        journal.close()

    log.info("status=%s decision=%s fill=%s orders=%d %s", report.status, report.decision_date,
             report.fill_date, len(report.orders), report.message)
    for o in report.orders:
        log.info("  %s %s %d %s (est %.2f, %s) -> %s", o["side"].upper(), o["symbol"], o["qty"], o["entity"],
                 o["est_price"], o["reason"], o["status"])
    print(json.dumps({"status": report.status, "decision_date": report.decision_date,
                      "fill_date": report.fill_date, "orders": report.orders, "message": report.message},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
