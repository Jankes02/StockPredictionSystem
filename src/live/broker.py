"""Broker abstraction used by the daily paper-trading bot."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Protocol, Set

import pandas as pd

FINAL_ORDER_STATUSES = {"filled", "canceled", "cancelled", "expired", "rejected", "done_for_day", "replaced"}


class LiveTradingRefused(RuntimeError):
    """Raised when a broker connection is not a paper account."""


@dataclass(frozen=True)
class AccountSnapshot:
    cash: float
    equity: float
    buying_power: float
    currency: str = "USD"


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    qty: int
    avg_entry_price: float
    market_value: float


@dataclass
class BrokerOrder:
    client_order_id: str
    symbol: str
    side: str            # "buy" | "sell"
    qty: int
    status: str          # new | accepted | filled | partially_filled | canceled | expired | rejected ...
    broker_order_id: str = ""
    filled_qty: int = 0
    filled_avg_price: Optional[float] = None
    filled_at: Optional[str] = None


@dataclass(frozen=True)
class Session:
    date: pd.Timestamp       # session date (naive)
    open: pd.Timestamp       # tz-aware America/New_York
    close: pd.Timestamp      # tz-aware America/New_York


class Broker(Protocol):
    is_paper: bool

    def account(self) -> AccountSnapshot: ...

    def positions(self) -> Dict[str, BrokerPosition]: ...

    def sessions(self, start: pd.Timestamp, end: pd.Timestamp) -> List[Session]: ...

    def submit_market_on_open(self, symbol: str, qty: int, side: str, client_order_id: str) -> BrokerOrder: ...

    def order_by_client_id(self, client_order_id: str) -> Optional[BrokerOrder]: ...

    def corporate_action_symbols(self, date: pd.Timestamp, symbols: Iterable[str]) -> Set[str]: ...
