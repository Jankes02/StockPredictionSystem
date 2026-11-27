"""Tests for the paper-trading bot (FakeBroker, no network)."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import load_config
from config import build_agents as build_cfg_agents
from src.agents.DecisionAgent import DecisionAgent
from src.live.broker import LiveTradingRefused, Session
from src.live.clock import cycle_dates, in_submission_window
from src.live.fake_broker import FakeBroker
from src.live.journal import Journal
from src.live.runner import LiveSettings, client_order_id, entity_for_symbol, run_daily_cycle
from src.utils.backtesting import backtest_portfolio_daily
from src.utils.engine import EngineOptions
from src.utils.sizing import CostModel, SizingConfig, realized_vol_series
from src.utils.universe import MembershipRow, Universe

REPO = Path(__file__).resolve().parents[2]
NY = "America/New_York"
N = 300
DATES = pd.bdate_range("2023-01-02", periods=N)
ENTITIES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def _sessions(dates=DATES):
    return [Session(d, pd.Timestamp(f"{d.date()} 09:30").tz_localize(NY),
                    pd.Timestamp(f"{d.date()} 16:00").tz_localize(NY)) for d in dates]


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(7)
    frames = {}
    for i, e in enumerate(ENTITIES):
        vol = 0.012 + 0.004 * i
        close = 40 * np.exp(np.cumsum(rng.normal(0.0004, vol, N)))
        open_ = close * (1 + rng.normal(0, 0.004, N))
        frames[e] = pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.003,
                                  "Low": np.minimum(open_, close) * 0.997, "Close": close, "Volume": 1e6},
                                 index=DATES)
    universe = Universe([
        MembershipRow("AAA", "AAA", "AAA", (), DATES[0], None),
        MembershipRow("BBB", "BBB", "BBB", (), DATES[0], DATES[260]),     # leaves mid-window
        MembershipRow("CCC", "CCC", "CCC", (), DATES[0], None),
        MembershipRow("DDD", "DDD", "DDD", (), DATES[0], None),
        MembershipRow("EEE", "EEE", "EEE", (), DATES[0], None),
        MembershipRow("FFF", "FFF", "FFF", (), DATES[240], None),         # joins mid-window
    ])
    agents = build_cfg_agents(load_config(REPO / "config.yaml"))
    return frames, universe, agents


def _replay(frames, universe, agents, sizing, *, start, slippage=5.0, vols=None, tmp_path):
    broker = FakeBroker(_sessions(), initial_cash=100_000.0, slippage_bps=slippage)
    journal = Journal(tmp_path / "journal.sqlite")
    decision_agent = DecisionAgent(mode="aggressive", min_confidence=0.05)
    for i in range(start, N):
        d = DATES[i]
        if i > start:
            broker.settle_open(d, {e: float(df.loc[d, "Open"]) for e, df in frames.items()})
        broker.mark_close(d, {e: float(df.loc[d, "Close"]) for e, df in frames.items()})
        if i == N - 1:
            break
        run_daily_cycle(
            broker=broker,
            frames_provider=lambda t: {e: df.loc[:t] for e, df in frames.items()},
            universe=universe, agents=agents, decision_agent=decision_agent,
            decision_filters_factory=lambda f: (),
            vols_factory=lambda f: (pd.DataFrame({e: realized_vol_series(df["Close"], sizing.vol_lookback)
                                                  for e, df in f.items()}) if vols else None),
            sizing=sizing, costs=CostModel(0.0, slippage, 0.0), position_size=0.1,
            settings=LiveSettings(max_orders_per_run=100, max_order_notional_pct=1.0),
            journal=journal, now=pd.Timestamp(f"{d.date()} 20:00").tz_localize(NY), dry_run=False,
        )
    journal.close()
    return broker


def _backtest(frames, universe, agents, sizing, *, start, slippage=5.0, vols=None):
    vol_frame = pd.DataFrame({e: realized_vol_series(df["Close"], sizing.vol_lookback) for e, df in frames.items()}) if vols else None
    return backtest_portfolio_daily(
        agents=agents, data_by_symbol=frames, decision_agent=DecisionAgent(mode="aggressive", min_confidence=0.05),
        initial_cash=100_000.0, position_size=0.1, slippage_bps=slippage,
        start_date=DATES[start],
        engine=EngineOptions(execution="next_open", calendar=DATES, universe=universe, sizing=sizing, vols=vol_frame),
    )


@pytest.mark.parametrize("sizing,vols", [
    (SizingConfig(), False),
    (SizingConfig(mode="inverse_vol", rank_by_score=True), True),
])
def test_bot_replay_parity(market, tmp_path, sizing, vols):
    frames, universe, agents = market
    bt = _backtest(frames, universe, agents, sizing, start=210, vols=vols)
    broker = _replay(frames, universe, agents, sizing, start=210, vols=vols, tmp_path=tmp_path)
    assert len(bt.trades) > 5
    assert broker.sim.trades == bt.trades
    assert broker.sim.equity_curve == bt.equity_curve
    # BBB left the universe after DATES[260]: any holding must have been sold at the next open
    assert "BBB" not in broker.sim.positions


def test_idempotent_rerun(market, tmp_path):
    frames, universe, agents = market
    broker = FakeBroker(_sessions(), initial_cash=100_000.0)
    journal = Journal(tmp_path / "j.sqlite")
    d = DATES[250]
    kwargs = dict(
        broker=broker, frames_provider=lambda t: {e: df.loc[:t] for e, df in frames.items()},
        universe=universe, agents=agents, decision_agent=DecisionAgent(mode="aggressive", min_confidence=0.0),
        decision_filters_factory=lambda f: (), vols_factory=lambda f: None,
        sizing=SizingConfig(), costs=CostModel(), position_size=0.1,
        settings=LiveSettings(max_orders_per_run=100, max_order_notional_pct=1.0), journal=journal,
        now=pd.Timestamp(f"{d.date()} 21:00").tz_localize(NY), dry_run=False,
    )
    first = run_daily_cycle(**kwargs)
    assert first.status == "submitted" and first.orders
    second = run_daily_cycle(**kwargs)
    assert second.status == "skipped_done"
    assert len(broker.orders) == len(first.orders)
    ids = [o["client_order_id"] for o in first.orders]
    assert len(set(ids)) == len(ids)
    assert ids[0].startswith(f"sps-{d:%Y%m%d}-")


def test_dry_run_places_no_orders(market, tmp_path):
    frames, universe, agents = market
    broker = FakeBroker(_sessions(), initial_cash=100_000.0)
    d = DATES[250]
    report = run_daily_cycle(
        broker=broker, frames_provider=lambda t: {e: df.loc[:t] for e, df in frames.items()},
        universe=universe, agents=agents, decision_agent=DecisionAgent(mode="aggressive", min_confidence=0.0),
        decision_filters_factory=lambda f: (), vols_factory=lambda f: None,
        sizing=SizingConfig(), costs=CostModel(), position_size=0.1,
        settings=LiveSettings(max_orders_per_run=100, max_order_notional_pct=1.0),
        journal=Journal(tmp_path / "j.sqlite"), now=pd.Timestamp(f"{d.date()} 21:00").tz_localize(NY),
        dry_run=True,
    )
    assert report.status == "dry_run" and report.orders
    assert broker.orders == {}


class _LiveBroker(FakeBroker):
    is_paper = False


def test_paper_guard(market, tmp_path):
    frames, universe, agents = market
    with pytest.raises(LiveTradingRefused):
        run_daily_cycle(
            broker=_LiveBroker(_sessions()), frames_provider=lambda t: {}, universe=universe, agents=agents,
            decision_agent=DecisionAgent(), decision_filters_factory=lambda f: (), vols_factory=lambda f: None,
            sizing=SizingConfig(), costs=CostModel(), position_size=0.1, settings=LiveSettings(),
            journal=Journal(tmp_path / "j.sqlite"), now=pd.Timestamp("2023-06-01 21:00", tz=NY),
        )


def test_alpaca_broker_refuses_live_keys():
    from src.live.alpaca_broker import AlpacaBroker

    with pytest.raises(LiveTradingRefused):
        AlpacaBroker(key="AKLIVEKEY123", secret="x")


def test_kill_switch(market, tmp_path):
    frames, universe, agents = market
    stop = tmp_path / "STOP"
    stop.write_text("halt")
    report = run_daily_cycle(
        broker=FakeBroker(_sessions()), frames_provider=lambda t: {}, universe=universe, agents=agents,
        decision_agent=DecisionAgent(), decision_filters_factory=lambda f: (), vols_factory=lambda f: None,
        sizing=SizingConfig(), costs=CostModel(), position_size=0.1, settings=LiveSettings(kill_switch=stop),
        journal=Journal(tmp_path / "j.sqlite"), now=pd.Timestamp("2023-06-01 21:00", tz=NY),
    )
    assert report.status == "killed"


def test_outside_window_is_skipped(market, tmp_path):
    frames, universe, agents = market
    d = DATES[250]
    report = run_daily_cycle(
        broker=FakeBroker(_sessions()), frames_provider=lambda t: {}, universe=universe, agents=agents,
        decision_agent=DecisionAgent(), decision_filters_factory=lambda f: (), vols_factory=lambda f: None,
        sizing=SizingConfig(), costs=CostModel(), position_size=0.1, settings=LiveSettings(),
        journal=Journal(tmp_path / "j.sqlite"), now=pd.Timestamp(f"{d.date()} 17:30").tz_localize(NY),
    )
    assert report.status == "skipped_window"


def test_submission_window_across_dst():
    # Friday 2026-03-06 (EST) -> Monday 2026-03-09 (EDT, clocks moved forward on 03-08)
    days = pd.DatetimeIndex(["2026-03-05", "2026-03-06", "2026-03-09", "2026-03-10"])
    sessions = _sessions(days)
    friday_evening = pd.Timestamp("2026-03-07 00:30", tz="UTC")       # Fri 19:30 EST
    dates = cycle_dates(friday_evening, sessions)
    assert dates.decision_date == pd.Timestamp("2026-03-06") and dates.fill_date == pd.Timestamp("2026-03-09")
    assert in_submission_window(friday_evening, dates)
    assert in_submission_window(pd.Timestamp("2026-03-09 13:15", tz="UTC"), dates)       # 09:15 EDT
    assert not in_submission_window(pd.Timestamp("2026-03-09 13:25", tz="UTC"), dates)   # 09:25 EDT
    # Warsaw 09:00 CET on Monday 03-09 = 04:00 EDT: inside
    assert in_submission_window(pd.Timestamp("2026-03-09 09:00", tz="Europe/Warsaw"), dates)
    # Friday 16:30 EST: decision date is Friday, but before the 19:00 opening of the window
    early = pd.Timestamp("2026-03-06 21:30", tz="UTC")
    d2 = cycle_dates(early, sessions)
    assert d2.decision_date == pd.Timestamp("2026-03-06") and not in_submission_window(early, d2)


def test_entity_for_symbol_prefers_current_member():
    uni = Universe([
        MembershipRow("DD_OLD", "DD", "DD", (), pd.Timestamp("2016-01-04"), pd.Timestamp("2017-08-31")),
        MembershipRow("DWDP", "DWDP", "DD", (), pd.Timestamp("2017-09-01"), pd.Timestamp("2019-04-01")),
        MembershipRow("AAPL", "AAPL", "AAPL", (), pd.Timestamp("2016-01-04"), None),
    ])
    assert entity_for_symbol(uni, "AAPL", pd.Timestamp("2026-01-05")) == "AAPL"
    assert entity_for_symbol(uni, "DD", pd.Timestamp("2018-01-05")) == "DWDP"
    assert entity_for_symbol(uni, "DD", pd.Timestamp("2026-01-05")) == "DWDP"   # most recent membership
    assert entity_for_symbol(uni, "ZZZ", pd.Timestamp("2026-01-05")) is None


def test_client_order_id_format():
    assert client_order_id("sps", pd.Timestamp("2026-11-25"), "AAPL", "BUY") == "sps-20261125-AAPL-buy"
