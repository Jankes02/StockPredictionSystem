from typing import Dict, List, Literal, Optional, TypedDict

import pandas as pd

from src.agents.base.Decision import Decision


class Position(TypedDict):
    symbol: str
    quantity: int
    entry_price: float
    entry_date: pd.Timestamp
    entry_commission: float


class Trade(TypedDict):
    symbol: str
    action: Literal["BUY", "SELL"]
    price: float
    quantity: int
    date: pd.Timestamp
    pnl: Optional[float]


BPS = 1e-4


class PortfolioSimulator:
    def __init__(
        self,
        initial_cash: float = 100_000,
        position_size: float = 0.1,  # How much capital should be invested
        commission_bps: float = 0.0,
        slippage_bps: float = 0.0,
        stamp_duty_bps: float = 0.0,
    ):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.position_size = position_size
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps
        # One-way tax charged on purchases only (e.g. UK Stamp Duty Reserve Tax).
        # Sells are not charged. Kept separate from commission so the two legs
        # can carry asymmetric rates.
        self.stamp_duty_bps = stamp_duty_bps

        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[dict] = []

        # Extended-engine bookkeeping (unused by the published process_day path).
        self.last_prices: Dict[str, float] = {}
        self.cash_min: float = initial_cash
        self.dropped_orders: List[tuple] = []

    # ---------- MAIN API ----------

    def process_day(
        self,
        date: pd.Timestamp,
        prices: Dict[str, float],
        decisions: List[Decision],
    ) -> None:
        for d in decisions:
            if d["action"] == "SELL":
                self._sell(d["symbol"], prices.get(d["symbol"]), date)

        for d in decisions:
            if d["action"] == "BUY":
                self._buy(d["symbol"], prices.get(d["symbol"]), date)

        self._record_equity(date, prices)

    # ---------- TRADING ----------

    def _buy(self, symbol: str, price: Optional[float], date: pd.Timestamp) -> None:
        if price is None:
            return
        if symbol in self.positions:
            return

        fill_price = price * (1.0 + self.slippage_bps * BPS)
        # Purchases bear commission plus any one-way stamp duty.
        buy_charge_rate = (self.commission_bps + self.stamp_duty_bps) * BPS

        # Size the position against cash capacity inclusive of entry charges
        allocation = self.cash * self.position_size
        max_spend = allocation / (1.0 + buy_charge_rate)
        if max_spend <= 0:
            return

        quantity = int(max_spend // fill_price)
        if quantity <= 0:
            return

        notional = quantity * fill_price
        entry_charge = notional * buy_charge_rate
        total_cost = notional + entry_charge
        if total_cost > self.cash:
            return

        self.cash -= total_cost

        self.positions[symbol] = {
            "symbol": symbol,
            "quantity": quantity,
            "entry_price": fill_price,
            "entry_date": date,
            "entry_commission": entry_charge,
        }

        self.trades.append({
            "symbol": symbol,
            "action": "BUY",
            "price": fill_price,
            "quantity": quantity,
            "date": date,
            "pnl": None,
        })

    def _sell(self, symbol: str, price: Optional[float], date: pd.Timestamp) -> None:
        if price is None:
            return
        if symbol not in self.positions:
            return

        fill_price = price * (1.0 - self.slippage_bps * BPS)
        commission_rate = self.commission_bps * BPS

        pos = self.positions.pop(symbol)
        quantity = pos["quantity"]
        notional = quantity * fill_price
        commission = notional * commission_rate
        proceeds = notional - commission
        self.cash += proceeds

        pnl = (fill_price - pos["entry_price"]) * quantity - commission - pos["entry_commission"]

        self.trades.append({
            "symbol": symbol,
            "action": "SELL",
            "price": fill_price,
            "quantity": quantity,
            "date": date,
            "pnl": pnl,
        })

    # ---------- EXTENDED ENGINE: FIXED-QUANTITY EXECUTION ----------

    def execute_orders(
        self,
        date: pd.Timestamp,
        orders: List,
        fill_prices: Dict[str, float],
        *,
        fallback_prices: Optional[Dict[str, float]] = None,
        buy_shortfall: str = "skip",
    ) -> None:
        """
        Execute planned orders (`src.utils.sizing.PlannedOrder`) with fixed
        quantities: all sells first, then buys, in plan order.

        `fill_prices` are the reference prices of the fill (close of t for
        close execution, open of t+1 for next_open); slippage and charges are
        applied exactly as in `_buy`/`_sell`. Forced exits (reason other than
        "signal") without a fill price fall back to `fallback_prices` (the
        last known close). With `buy_shortfall="allow"` a buy may overdraw
        cash (a market-on-open order sized on the previous close); the lowest
        cash balance is tracked in `cash_min`.
        """
        fallback = fallback_prices or {}
        for o in orders:
            if o.side != "SELL":
                continue
            price = fill_prices.get(o.symbol)
            if price is None and o.reason != "signal":
                price = fallback.get(o.symbol)
            if price is None or o.symbol not in self.positions:
                self.dropped_orders.append((date, o, "no_price" if price is None else "not_held"))
                continue
            self._sell(o.symbol, price, date)

        for o in orders:
            if o.side != "BUY":
                continue
            price = fill_prices.get(o.symbol)
            if price is None:
                self.dropped_orders.append((date, o, "no_price"))
                continue
            if o.symbol in self.positions:
                self.dropped_orders.append((date, o, "already_held"))
                continue
            self._buy_quantity(o.symbol, int(o.qty), price, date, allow_shortfall=(buy_shortfall == "allow"))

    def _buy_quantity(
        self,
        symbol: str,
        quantity: int,
        price: float,
        date: pd.Timestamp,
        *,
        allow_shortfall: bool,
    ) -> None:
        if quantity <= 0:
            return
        # Same float operations as _buy, with the quantity fixed by the planner.
        fill_price = price * (1.0 + self.slippage_bps * BPS)
        buy_charge_rate = (self.commission_bps + self.stamp_duty_bps) * BPS
        notional = quantity * fill_price
        entry_charge = notional * buy_charge_rate
        total_cost = notional + entry_charge
        if total_cost > self.cash and not allow_shortfall:
            self.dropped_orders.append((date, symbol, "insufficient_cash"))
            return

        self.cash -= total_cost
        self.cash_min = min(self.cash_min, self.cash)

        self.positions[symbol] = {
            "symbol": symbol,
            "quantity": quantity,
            "entry_price": fill_price,
            "entry_date": date,
            "entry_commission": entry_charge,
        }

        self.trades.append({
            "symbol": symbol,
            "action": "BUY",
            "price": fill_price,
            "quantity": quantity,
            "date": date,
            "pnl": None,
        })

    def mark(self, date: pd.Timestamp, prices: Dict[str, float]) -> None:
        """
        Record end-of-day equity. Unlike `_record_equity`, a held symbol
        without a price today is valued at its last known price.
        """
        self.last_prices.update(prices)
        value = self.cash
        for pos in self.positions.values():
            price = prices.get(pos["symbol"])
            if price is None:
                price = self.last_prices.get(pos["symbol"])
            if price is not None:
                value += pos["quantity"] * price

        self.equity_curve.append({
            "date": date,
            "equity": value,
            "cash": self.cash,
            "positions": len(self.positions),
        })

    # ---------- EQUITY ----------

    def _record_equity(self, date: pd.Timestamp, prices: Dict[str, float]) -> None:
        value = self.cash
        for pos in self.positions.values():
            price = prices.get(pos["symbol"])
            if price is not None:
                value += pos["quantity"] * price

        self.equity_curve.append({
            "date": date,
            "equity": value,
            "cash": self.cash,
            "positions": len(self.positions),
        })

    # ---------- METRICS ----------

    def summary(self) -> dict:
        realized_pnl = sum(
            t["pnl"] for t in self.trades
            if t["pnl"] is not None
        )

        return {
            "initial_cash": self.initial_cash,
            "final_equity": self.equity_curve[-1]["equity"]
            if self.equity_curve else self.initial_cash,
            "realized_pnl": realized_pnl,
            "num_trades": len(self.trades),
        }