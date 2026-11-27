"""
Order planning shared by the backtest engine and the live bot.

`plan_orders` turns one day's decisions into concrete orders (side, whole
share quantity) given the current holdings, cash and reference prices. The
backtester and the paper-trading bot both call it, so the two cannot drift
apart. With `price_buffer_bps=0`, close-price marks and `cash_fraction`
sizing it reproduces `PortfolioSimulator.process_day` exactly (same float
operations in the same order).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

BPS = 1e-4
SIZING_MODES = ("cash_fraction", "equity_fraction", "inverse_vol")


@dataclass(frozen=True)
class CostModel:
    commission_bps: float = 0.0
    slippage_bps: float = 0.0
    stamp_duty_bps: float = 0.0

    def buy_fill(self, price: float) -> float:
        return price * (1.0 + self.slippage_bps * BPS)

    def sell_fill(self, price: float) -> float:
        return price * (1.0 - self.slippage_bps * BPS)

    @property
    def buy_rate(self) -> float:
        # Same operation order as PortfolioSimulator._buy (sum, then scale).
        return (self.commission_bps + self.stamp_duty_bps) * BPS

    @property
    def sell_rate(self) -> float:
        return self.commission_bps * BPS


@dataclass(frozen=True)
class SizingConfig:
    mode: str = "cash_fraction"     # cash_fraction | equity_fraction | inverse_vol
    position_size: float = 0.1      # fraction of cash / equity (base weight for inverse_vol)
    rank_by_score: bool = False     # buy candidates by decision score (desc), ties by symbol
    max_positions: Optional[int] = None  # cap on holdings after the day's trades
    price_buffer_bps: float = 0.0   # buys planned at mark*(1+b), sells at mark*(1-b)
    vol_target: float = 0.25        # inverse_vol: annualised reference volatility
    vol_lookback: int = 60          # inverse_vol: sessions for realised volatility
    w_min: float = 0.02             # inverse_vol: weight floor (fraction of equity)
    w_max: float = 0.15             # inverse_vol: weight cap (fraction of equity)

    def __post_init__(self):
        if self.mode not in SIZING_MODES:
            raise ValueError(f"unknown sizing mode {self.mode!r}; expected one of {SIZING_MODES}")


@dataclass(frozen=True)
class PlannedOrder:
    symbol: str
    side: str            # "BUY" | "SELL"
    qty: int
    est_price: float     # planned fill price including slippage
    score: float
    reason: str = "signal"   # signal | universe_exit | stale_exit


def cash_fraction_qty(cash: float, position_size: float, fill_price: float, buy_rate: float) -> int:
    """Exact copy of the legacy sizing rule in PortfolioSimulator._buy."""
    allocation = cash * position_size
    max_spend = allocation / (1.0 + buy_rate)
    if max_spend <= 0:
        return 0
    quantity = int(max_spend // fill_price)
    return quantity if quantity > 0 else 0


def _spend_qty(spend: float, fill_price: float, buy_rate: float) -> int:
    max_spend = spend / (1.0 + buy_rate)
    if max_spend <= 0 or fill_price <= 0:
        return 0
    quantity = int(max_spend // fill_price)
    return quantity if quantity > 0 else 0


def inverse_vol_weight(sigma: float, sizing: SizingConfig) -> Optional[float]:
    if sigma is None or not math.isfinite(sigma) or sigma <= 0:
        return None
    w = sizing.position_size * sizing.vol_target / sigma
    return float(min(max(w, sizing.w_min), sizing.w_max))


def realized_vol_series(close: pd.Series, lookback: int = 60) -> pd.Series:
    """Annualised rolling std of daily log returns, known at the close of t."""
    log_ret = np.log(close.astype(float)).diff()
    return log_ret.rolling(lookback, min_periods=lookback).std() * np.sqrt(252.0)


def plan_orders(
    decisions: Sequence[Mapping],
    positions: Mapping[str, int],
    cash: float,
    marks: Mapping[str, float],
    *,
    sizing: SizingConfig,
    costs: CostModel,
    vols: Optional[Mapping[str, float]] = None,
    buy_eligible: Optional[Iterable[str]] = None,
    forced_sells: Optional[Mapping[str, str]] = None,
) -> List[PlannedOrder]:
    """
    Plan the day's orders.

    decisions     DecisionAgent output (after filters), in decision order.
    positions     symbol -> held quantity (whole shares).
    cash          cash before the day's trades.
    marks         reference prices (close of the decision day).
    vols          symbol -> annualised volatility (inverse_vol sizing only).
    buy_eligible  if given, BUYs are restricted to these symbols.
    forced_sells  symbol -> reason; held symbols to exit regardless of signals.
    """
    buffer = sizing.price_buffer_bps * BPS
    held = {s: int(q) for s, q in positions.items() if int(q) > 0}
    forced = dict(forced_sells or {})

    orders: List[PlannedOrder] = []
    proj_cash = cash
    sold = set()

    def _plan_sell(symbol: str, score: float, reason: str) -> None:
        nonlocal proj_cash
        if symbol in sold or symbol not in held:
            return
        mark = marks.get(symbol)
        if mark is None:
            if reason == "signal":
                return
            est = float("nan")
        else:
            est = costs.sell_fill(mark * (1.0 - buffer)) if buffer else costs.sell_fill(mark)
        qty = held[symbol]
        if math.isfinite(est):
            notional = qty * est
            commission = notional * costs.sell_rate
            proj_cash += notional - commission
        orders.append(PlannedOrder(symbol, "SELL", qty, est, score, reason))
        sold.add(symbol)

    for d in decisions:
        if d["action"] == "SELL":
            _plan_sell(d["symbol"], float(d.get("score", 0.0)), "signal")
    for symbol, reason in forced.items():
        _plan_sell(symbol, 0.0, reason)

    equity_est = cash
    for symbol, qty in held.items():
        mark = marks.get(symbol)
        if mark is not None:
            equity_est += qty * mark

    eligible = set(buy_eligible) if buy_eligible is not None else None
    candidates = [
        d for d in decisions
        if d["action"] == "BUY"
        and d["symbol"] not in held
        and d["symbol"] not in forced
        and (eligible is None or d["symbol"] in eligible)
        and marks.get(d["symbol"]) is not None
    ]
    if sizing.rank_by_score:
        candidates = sorted(candidates, key=lambda d: (-float(d.get("score", 0.0)), d["symbol"]))
    if sizing.max_positions is not None:
        free = sizing.max_positions - (len(held) - len(sold))
        candidates = candidates[: max(0, free)]

    for d in candidates:
        symbol = d["symbol"]
        mark = marks[symbol]
        est = costs.buy_fill(mark * (1.0 + buffer)) if buffer else costs.buy_fill(mark)
        buy_rate = costs.buy_rate
        if sizing.mode == "cash_fraction":
            qty = cash_fraction_qty(proj_cash, sizing.position_size, est, buy_rate)
        elif sizing.mode == "equity_fraction":
            spend = min(sizing.position_size * equity_est, proj_cash)
            qty = _spend_qty(spend, est, buy_rate)
        else:  # inverse_vol
            w = inverse_vol_weight((vols or {}).get(symbol), sizing)
            if w is None:
                continue
            spend = min(w * equity_est, proj_cash)
            qty = _spend_qty(spend, est, buy_rate)
        if qty <= 0:
            continue
        notional = qty * est
        entry_charge = notional * buy_rate
        total_cost = notional + entry_charge
        if total_cost > proj_cash:
            continue
        proj_cash -= total_cost
        orders.append(PlannedOrder(symbol, "BUY", qty, est, float(d.get("score", 0.0)), "signal"))

    return orders
