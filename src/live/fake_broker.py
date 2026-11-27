"""
In-memory broker for tests and replays.

Market-on-open orders are queued and filled by `settle_open(date, opens)`
through `PortfolioSimulator.execute_orders`, i.e. with exactly the same
arithmetic (slippage, charges, shortfall policy) as the backtester's
next_open path, so a day-by-day bot replay can be compared bit-for-bit with
a backtest.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set

import pandas as pd

from src.live.broker import AccountSnapshot, BrokerOrder, BrokerPosition, Session
from src.utils.PortfolioSimulator import PortfolioSimulator
from src.utils.sizing import PlannedOrder


class FakeBroker:
    is_paper = True

    def __init__(self, sessions: List[Session], *, initial_cash: float = 100_000.0,
                 commission_bps: float = 0.0, slippage_bps: float = 0.0, buy_shortfall: str = "allow"):
        self._sessions = sorted(sessions, key=lambda s: s.date)
        self.sim = PortfolioSimulator(initial_cash=initial_cash, commission_bps=commission_bps,
                                      slippage_bps=slippage_bps)
        self.buy_shortfall = buy_shortfall
        self.queue: List[BrokerOrder] = []
        self.orders: Dict[str, BrokerOrder] = {}
        self.split_symbols: Dict[pd.Timestamp, Set[str]] = {}

    # ---------- Broker protocol ----------

    def account(self) -> AccountSnapshot:
        equity = self.sim.cash + sum(
            p["quantity"] * self.sim.last_prices.get(s, p["entry_price"]) for s, p in self.sim.positions.items()
        )
        return AccountSnapshot(cash=self.sim.cash, equity=equity, buying_power=2 * equity)

    def positions(self) -> Dict[str, BrokerPosition]:
        out = {}
        for s, p in self.sim.positions.items():
            price = self.sim.last_prices.get(s, p["entry_price"])
            out[s] = BrokerPosition(s, int(p["quantity"]), float(p["entry_price"]), float(p["quantity"] * price))
        return out

    def sessions(self, start: pd.Timestamp, end: pd.Timestamp) -> List[Session]:
        return [s for s in self._sessions if pd.Timestamp(start) <= s.date <= pd.Timestamp(end)]

    def submit_market_on_open(self, symbol: str, qty: int, side: str, client_order_id: str) -> BrokerOrder:
        if client_order_id in self.orders:
            return self.orders[client_order_id]
        if side == "sell":
            held = self.sim.positions.get(symbol, {}).get("quantity", 0)
            if qty > held:
                order = BrokerOrder(client_order_id, symbol, side, qty, "rejected")
                self.orders[client_order_id] = order
                return order
        order = BrokerOrder(client_order_id, symbol, side, int(qty), "accepted", broker_order_id=f"fake-{len(self.orders)}")
        self.orders[client_order_id] = order
        self.queue.append(order)
        return order

    def order_by_client_id(self, client_order_id: str) -> Optional[BrokerOrder]:
        return self.orders.get(client_order_id)

    def corporate_action_symbols(self, date: pd.Timestamp, symbols: Iterable[str]) -> Set[str]:
        return set(self.split_symbols.get(pd.Timestamp(date), set())) & set(symbols)

    # ---------- simulation hooks ----------

    def settle_open(self, date: pd.Timestamp, opens: Dict[str, float]) -> None:
        """Fill queued market-on-open orders at `date`'s opening prices."""
        planned = [PlannedOrder(o.symbol, o.side.upper(), o.qty, float("nan"), 0.0, "signal") for o in self.queue]
        n_trades = len(self.sim.trades)
        self.sim.execute_orders(date, planned, opens, fallback_prices=self.sim.last_prices,
                                buy_shortfall=self.buy_shortfall)
        filled = {(t["symbol"], t["action"]): t for t in self.sim.trades[n_trades:]}
        for o in self.queue:
            t = filled.get((o.symbol, o.side.upper()))
            if t is None:
                o.status = "expired"
            else:
                o.status = "filled"
                o.filled_qty = int(t["quantity"])
                o.filled_avg_price = float(t["price"])
                o.filled_at = str(pd.Timestamp(date).date())
        self.queue = []

    def mark_close(self, date: pd.Timestamp, closes: Dict[str, float]) -> None:
        self.sim.mark(date, closes)
