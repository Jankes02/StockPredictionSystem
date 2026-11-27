"""
Alpaca paper-trading adapter (the only module that talks to the trading API).

Hard guarantees:
  * the client is always constructed with `paper=True`;
  * API key ids that do not start with "PK" (Alpaca paper keys) are refused.
"""
from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Set

import pandas as pd

from src.data.alpaca_bars import load_alpaca_keys
from src.live.broker import (
    AccountSnapshot,
    BrokerOrder,
    BrokerPosition,
    LiveTradingRefused,
    Session,
)

log = logging.getLogger(__name__)
NY_TZ = "America/New_York"


def _enum_value(x) -> str:
    return str(getattr(x, "value", x)).lower()


def _to_order(o) -> BrokerOrder:
    return BrokerOrder(
        client_order_id=str(o.client_order_id),
        symbol=str(o.symbol),
        side=_enum_value(o.side),
        qty=int(float(o.qty or 0)),
        status=_enum_value(o.status),
        broker_order_id=str(o.id),
        filled_qty=int(float(o.filled_qty or 0)),
        filled_avg_price=float(o.filled_avg_price) if o.filled_avg_price is not None else None,
        filled_at=str(o.filled_at) if o.filled_at is not None else None,
    )


class AlpacaBroker:
    is_paper = True

    def __init__(self, key: Optional[str] = None, secret: Optional[str] = None):
        from alpaca.trading.client import TradingClient

        if key is None or secret is None:
            key, secret = load_alpaca_keys()
        if not str(key).startswith("PK"):
            raise LiveTradingRefused("refusing a non-paper Alpaca key (paper key ids start with 'PK')")
        self.client = TradingClient(api_key=key, secret_key=secret, paper=True)
        self._key, self._secret = key, secret

    def account(self) -> AccountSnapshot:
        a = self.client.get_account()
        return AccountSnapshot(cash=float(a.cash), equity=float(a.equity),
                               buying_power=float(a.buying_power), currency=str(a.currency))

    def positions(self) -> Dict[str, BrokerPosition]:
        out = {}
        for p in self.client.get_all_positions():
            qty = float(p.qty)
            if qty != int(qty) or qty < 0:
                raise RuntimeError(f"unexpected position {p.symbol} qty={p.qty} (fractional or short)")
            out[str(p.symbol)] = BrokerPosition(str(p.symbol), int(qty), float(p.avg_entry_price),
                                                float(p.market_value or 0.0))
        return out

    def sessions(self, start: pd.Timestamp, end: pd.Timestamp) -> List[Session]:
        from alpaca.trading.requests import GetCalendarRequest

        days = self.client.get_calendar(GetCalendarRequest(start=pd.Timestamp(start).date(),
                                                           end=pd.Timestamp(end).date()))
        out = []
        for d in days:
            open_ts = pd.Timestamp(d.open)
            close_ts = pd.Timestamp(d.close)
            open_ts = open_ts.tz_localize(NY_TZ) if open_ts.tzinfo is None else open_ts.tz_convert(NY_TZ)
            close_ts = close_ts.tz_localize(NY_TZ) if close_ts.tzinfo is None else close_ts.tz_convert(NY_TZ)
            out.append(Session(pd.Timestamp(d.date), open_ts, close_ts))
        return out

    def submit_market_on_open(self, symbol: str, qty: int, side: str, client_order_id: str) -> BrokerOrder:
        from alpaca.common.exceptions import APIError
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        if int(qty) <= 0:
            raise ValueError("quantity must be a positive whole number of shares")
        request = MarketOrderRequest(
            symbol=symbol,
            qty=int(qty),
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.OPG,
            client_order_id=client_order_id,
        )
        try:
            return _to_order(self.client.submit_order(request))
        except APIError as exc:
            existing = self.order_by_client_id(client_order_id)
            if existing is not None:   # rerun of the same cycle: idempotent no-op
                log.info("order %s already exists (%s)", client_order_id, existing.status)
                return existing
            raise exc

    def order_by_client_id(self, client_order_id: str) -> Optional[BrokerOrder]:
        from alpaca.common.exceptions import APIError

        try:
            return _to_order(self.client.get_order_by_client_id(client_order_id))
        except APIError:
            return None

    def corporate_action_symbols(self, date: pd.Timestamp, symbols: Iterable[str]) -> Set[str]:
        """Symbols with a split / spin-off / merger effective on `date` (best effort)."""
        symbols = sorted(set(symbols))
        if not symbols:
            return set()
        try:
            from alpaca.data.historical.corporate_actions import CorporateActionsClient
            from alpaca.data.requests import CorporateActionsRequest

            client = CorporateActionsClient(api_key=self._key, secret_key=self._secret)
            day = pd.Timestamp(date).date()
            result = client.get_corporate_actions(CorporateActionsRequest(symbols=symbols, start=day, end=day))
            data = getattr(result, "data", {}) or {}
            hit = set()
            for kind, items in data.items():
                if "dividend" in str(kind):
                    continue  # cash dividends do not change share counts
                for item in items or []:
                    for attr in ("symbol", "old_symbol", "source_symbol", "acquiree_symbol", "target_symbol"):
                        s = getattr(item, attr, None)
                        if s in symbols:
                            hit.add(s)
            return hit
        except Exception as exc:  # pragma: no cover - network / SDK differences
            log.warning("corporate-action check failed (%s); continuing without it", exc)
            return set()
