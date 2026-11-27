"""Assemble the bot's components from config_live_us.yaml (shared by the live scripts)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

from config import (
    build_agents,
    get_backtest_options,
    get_engine_options,
    load_config,
    resolve_path,
)
from src.agents.DecisionAgent import DecisionAgent
from src.live.runner import LiveSettings
from src.utils.sizing import CostModel
from src.utils.universe import Universe

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class LiveContext:
    live: dict
    cfg: dict
    universe: Universe
    settings: LiveSettings
    selection: dict
    data_dir: Path
    journal_path: Path
    log_dir: Path


def load_live_config(path: Path) -> dict:
    live = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["live"]
    return live


def strategy_config(live: dict) -> dict:
    """Research config + adopted overlays, with the data folder pointed at the live refresh."""
    cfg = load_config(REPO_ROOT / live["base_config"], overrides=[REPO_ROOT / o for o in live.get("overlays", [])])
    cfg["data"]["daily_dir"] = (REPO_ROOT / live["data_dir"]).resolve()
    # The bot takes sessions from the broker's calendar, not from a calendar file.
    cfg["data"].pop("calendar_file", None)
    return cfg


def sessions_frame(sessions) -> pd.DataFrame:
    """Broker sessions -> the calendar layout used by the EDGAR event builder."""
    return pd.DataFrame({
        "date": [pd.Timestamp(s.date) for s in sessions],
        "open": [s.open.strftime("%H:%M") for s in sessions],
        "close": [s.close.strftime("%H:%M") for s in sessions],
    })


def refresh_events(ctx: "LiveContext", broker) -> Path:
    """Rebuild the PEAD events file from SEC EDGAR (needs SEC_USER_AGENT)."""
    from src.data.edgar_events import build_events, make_fetcher, sec_user_agent

    pead = (ctx.cfg.get("agents") or {}).get("pead")
    if not pead:
        raise ValueError("refresh_events is set but the PEAD agent is not configured")
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    calendar = sessions_frame(broker.sessions(pd.Timestamp("2015-12-01"), today + pd.Timedelta(days=14)))
    entities = []
    for entity in ctx.universe.entities():
        rows = ctx.universe.rows_for(entity)
        ciks = tuple(dict.fromkeys(c for r in rows for c in r.ciks))
        if ciks:
            entities.append({"entity": entity, "symbol": rows[0].symbol, "ciks": ciks})
    events = build_events(entities, calendar, make_fetcher(sec_user_agent()))
    out = resolve_path(ctx.cfg, pead["events_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(out, index=False)
    return out


def read_selection(path: Path) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found: run scripts/select_live_params.py first to freeze (mode, min_confidence)"
        )
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_context(live_config: Path, *, need_selection: bool = True) -> LiveContext:
    live = load_live_config(live_config)
    cfg = strategy_config(live)
    universe = Universe.from_csv(resolve_path(cfg, cfg["universe"]["membership_file"]))
    settings = LiveSettings(
        strategy_id=str(live.get("strategy_id", "sps")),
        max_orders_per_run=int(live.get("max_orders_per_run", 40)),
        max_order_notional_pct=float(live.get("max_order_notional_pct", 0.25)),
        open_after=str(live.get("open_after", "19:00")),
        close_before=str(live.get("close_before", "09:20")),
        kill_switch=(REPO_ROOT / live["kill_switch"]) if live.get("kill_switch") else None,
    )
    selection = read_selection(REPO_ROOT / live["selection_file"]) if need_selection else {}
    return LiveContext(
        live=live, cfg=cfg, universe=universe, settings=settings, selection=selection,
        data_dir=(REPO_ROOT / live["data_dir"]).resolve(),
        journal_path=(REPO_ROOT / live["journal"]).resolve(),
        log_dir=(REPO_ROOT / live.get("log_dir", "live/logs")).resolve(),
    )


def decision_agent_from_selection(selection: dict) -> DecisionAgent:
    return DecisionAgent(mode=selection["mode"], min_confidence=float(selection["min_confidence"]))


def cost_model(cfg: dict) -> CostModel:
    bt = get_backtest_options(cfg)
    return CostModel(bt["commission_bps"], bt["slippage_bps"], bt["stamp_duty_bps"])


def filters_factory(cfg: dict):
    def factory(frames: Dict[str, pd.DataFrame]):
        return get_engine_options(cfg, None).decision_filters
    return factory


def vols_factory(cfg: dict, universe: Universe):
    def factory(frames: Dict[str, pd.DataFrame]):
        entities = {e: df for e, df in frames.items() if e in set(universe.entities())}
        return get_engine_options(cfg, entities).vols
    return factory
