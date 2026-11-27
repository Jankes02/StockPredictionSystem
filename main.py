from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from config import (
    load_config_from_args,
    get_data_dir,
    build_agents,
    build_decision_agent,
    get_backtest_options,
    get_symbols,
)
from src.utils.backtesting import backtest_portfolio_daily
from src.utils.benchmark import (
    build_buy_and_hold_wig20_curve,
    buy_and_hold_wig20_total_return,
)
from src.utils.MetricsCalculator import MetricsCalculator
from src.utils.plotting import plot_equity_with_drawdown


def load_price_data(
    folder: Path,
    symbols: List[str],
    *,
    date_col: str = "Date",
    required_columns: Optional[List[str]] = None,
    strict: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Load CSV price data for symbols that have a file in the given folder.

    By default symbols without a (valid) file are skipped, as in the
    published pipeline. With `strict=True` a missing or malformed file raises
    instead (silently dropping a symbol would bias a point-in-time universe),
    rows are sorted by date and duplicate dates are rejected.
    """
    if required_columns is None:
        required_columns = ["Date", "Close"]
    loaded: Dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        path = folder / f"{symbol.lower()}.csv"
        if not path.exists():
            if strict:
                raise FileNotFoundError(f"price file missing for {symbol}: {path}")
            continue
        try:
            df = pd.read_csv(path, parse_dates=[date_col])
            if not all(c in df.columns for c in required_columns):
                if strict:
                    raise ValueError(f"{path}: missing one of {required_columns}")
                continue
            df = df.dropna(subset=required_columns)
            df = df.set_index(date_col)
            if strict:
                df = df.sort_index()
                if df.index.has_duplicates:
                    raise ValueError(f"{path}: duplicate dates")
            loaded[symbol] = df
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
            if strict:
                raise
            continue
    return loaded


if __name__ == "__main__":
    cfg = load_config_from_args()
    data_dir = get_data_dir(cfg)
    symbols = get_symbols(cfg)
    agents = build_agents(cfg)
    decision_agent = build_decision_agent(cfg)
    opts = get_backtest_options(cfg)

    data_by_symbol = load_price_data(data_dir, symbols)

    portfolio = backtest_portfolio_daily(
        agents=agents,
        data_by_symbol=data_by_symbol,
        initial_cash=opts["initial_cash"],
        position_size=opts["position_size"],
        decision_agent=decision_agent,
        commission_bps=opts["commission_bps"],
        slippage_bps=opts["slippage_bps"],
        stamp_duty_bps=opts["stamp_duty_bps"],
    )

    metrics = MetricsCalculator(
        portfolio.equity_curve,
        portfolio.trades,
    )
    summary = metrics.summary()

    benchmark_curve = build_buy_and_hold_wig20_curve(
        portfolio.equity_curve,
        data_dir,
        opts["initial_cash"],
    )
    if benchmark_curve is not None:
        bh_return = buy_and_hold_wig20_total_return(benchmark_curve, opts["initial_cash"])
        if bh_return is not None:
            print(f"Buy-and-hold WIG20 total return: {round(bh_return, 2)}")

    print(summary)
    plot_equity_with_drawdown(portfolio.equity_curve, benchmark_curve=benchmark_curve)
