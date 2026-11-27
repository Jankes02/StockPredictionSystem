"""
Engine options for the extended backtest path.

`EngineOptions()` (all defaults) means "legacy": `backtest_portfolio_daily`
then runs the published loop verbatim, which keeps the paper's results
reproducible bit-for-bit. Any non-default option routes the backtest through
the planner/executor path (`plan_orders` + `PortfolioSimulator.execute_orders`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import pandas as pd

from src.utils.sizing import SizingConfig
from src.utils.universe import Universe

DecisionFilter = Callable[[pd.Timestamp, List[Mapping]], List[Mapping]]
EXECUTIONS = ("close", "next_open")
SHORTFALL_POLICIES = ("allow", "skip")


@dataclass(frozen=True, eq=False)
class EngineOptions:
    execution: str = "close"                       # close | next_open
    calendar: Optional[pd.DatetimeIndex] = None    # None -> intersection of symbol dates (legacy)
    universe: Optional[Universe] = None            # None -> every loaded symbol always eligible
    sizing: SizingConfig = field(default_factory=SizingConfig)
    decision_filters: Tuple[DecisionFilter, ...] = ()
    vols: Optional[pd.DataFrame] = None            # dates x symbols, annualised (inverse_vol)
    buy_shortfall: str = "allow"                   # next_open buys costing more than cash
    stale_exit_sessions: int = 5                   # force-exit a holding with no bar for > N sessions
    force_engine: bool = False                     # run the planner path even with legacy settings (tests)

    def __post_init__(self):
        if self.execution not in EXECUTIONS:
            raise ValueError(f"execution must be one of {EXECUTIONS}")
        if self.buy_shortfall not in SHORTFALL_POLICIES:
            raise ValueError(f"buy_shortfall must be one of {SHORTFALL_POLICIES}")

    def is_legacy(self) -> bool:
        # position_size is taken from portfolio.position_size at run time, so it
        # does not by itself require the extended path.
        default_sizing = replace(SizingConfig(), position_size=self.sizing.position_size)
        return (
            not self.force_engine
            and self.execution == "close"
            and self.calendar is None
            and self.universe is None
            and not self.decision_filters
            and self.vols is None
            and self.sizing == default_sizing
        )


def intersection_calendar(data_by_symbol: Mapping[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """The legacy calendar: dates on which every symbol has a bar."""
    symbols = list(data_by_symbol.keys())
    common = data_by_symbol[symbols[0]].index
    for sym in symbols[1:]:
        common = common.intersection(data_by_symbol[sym].index)
    return common.sort_values()


def trading_calendar(
    data_by_symbol: Mapping[str, pd.DataFrame],
    calendar: Optional[pd.DatetimeIndex] = None,
) -> pd.DatetimeIndex:
    if calendar is None:
        return intersection_calendar(data_by_symbol)
    cal = pd.DatetimeIndex(calendar).unique().sort_values()
    if data_by_symbol:
        first = min(df.index.min() for df in data_by_symbol.values())
        last = max(df.index.max() for df in data_by_symbol.values())
        cal = cal[(cal >= first) & (cal <= last)]
    return cal
