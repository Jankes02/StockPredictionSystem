"""
Bootstrap helpers for attaching 95 percent CIs and bootstrap p-values to the
headline strategy-vs-benchmark comparisons (Section V-F).

All helpers operate on daily return series, stay on NumPy, and use a fixed
random seed by default for reproducibility.
"""
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_N_BOOT = 10_000
DEFAULT_SEED = 20260421
TRADING_DAYS_PER_YEAR = 252


@dataclass
class BootstrapSummary:
    point: float
    ci_low: float
    ci_high: float
    n_boot: int
    alpha: float


def equity_to_returns(equity_curve: Sequence[dict]) -> np.ndarray:
    """Convert an equity-curve list-of-dicts into daily simple returns."""
    if not equity_curve:
        return np.array([], dtype=float)
    s = pd.DataFrame(equity_curve).set_index("date")["equity"].astype(float)
    return s.pct_change().dropna().to_numpy()


def total_return_from_daily(returns: np.ndarray) -> float:
    if returns.size == 0:
        return 0.0
    return float(np.prod(1.0 + returns) - 1.0)


def sharpe_from_daily(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    if returns.size == 0:
        return 0.0
    std = returns.std(ddof=1)
    if std == 0:
        return 0.0
    excess = returns - risk_free_rate / TRADING_DAYS_PER_YEAR
    return float(np.sqrt(TRADING_DAYS_PER_YEAR) * excess.mean() / std)


def bootstrap_summary(
    returns: np.ndarray,
    statistic,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> BootstrapSummary:
    """
    Percentile bootstrap CI for an arbitrary statistic over daily returns.

    Sampling is with replacement, preserving the length of the series. This
    treats daily returns as exchangeable, which is a standard working
    assumption for bootstrap CIs on trading-strategy metrics.
    """
    if returns.size == 0:
        return BootstrapSummary(0.0, 0.0, 0.0, n_boot, alpha)

    rng = np.random.default_rng(seed)
    n = returns.size
    samples = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[i] = statistic(returns[idx])

    low = float(np.quantile(samples, alpha / 2))
    high = float(np.quantile(samples, 1 - alpha / 2))
    return BootstrapSummary(
        point=float(statistic(returns)),
        ci_low=low,
        ci_high=high,
        n_boot=n_boot,
        alpha=alpha,
    )


def bootstrap_p_value(
    strategy_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    *,
    statistic=total_return_from_daily,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:
    """
    Paired bootstrap test of `statistic(strategy) > statistic(benchmark)`.

    Returns `(observed_difference, p_value)`. The two return series are
    aligned by position (they must share the same length, i.e. same trading
    dates). The p-value is the fraction of bootstrap resamples in which the
    difference is <= 0, giving a one-sided test in favour of the strategy.
    """
    if strategy_returns.size != benchmark_returns.size:
        raise ValueError("strategy and benchmark return series must be aligned")
    if strategy_returns.size == 0:
        return 0.0, 1.0

    observed = float(statistic(strategy_returns) - statistic(benchmark_returns))

    rng = np.random.default_rng(seed)
    n = strategy_returns.size
    le_zero = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diff = statistic(strategy_returns[idx]) - statistic(benchmark_returns[idx])
        if diff <= 0:
            le_zero += 1

    p_value = (le_zero + 1) / (n_boot + 1)
    return observed, p_value


def align_returns(
    curve_a: Sequence[dict], curve_b: Sequence[dict]
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Return aligned daily returns for two equity curves on their shared dates."""
    a = pd.DataFrame(curve_a).set_index("date")["equity"].astype(float)
    b = pd.DataFrame(curve_b).set_index("date")["equity"].astype(float)
    idx = a.index.intersection(b.index).sort_values()
    a = a.reindex(idx).pct_change().dropna()
    b = b.reindex(idx).pct_change().dropna()
    idx = a.index.intersection(b.index).sort_values()
    return a.reindex(idx).to_numpy(), b.reindex(idx).to_numpy(), idx


# ---------------------------------------------------------------------------
# Additions for the US extension (paired block bootstrap, PSR/DSR, Holm).
# The functions above are left untouched so the published stats.csv files
# keep reproducing bit-for-bit.
# ---------------------------------------------------------------------------

EULER_GAMMA = 0.5772156649015329


@dataclass
class PairedBootstrapResult:
    """Paired block-bootstrap comparison of statistic(a) - statistic(b)."""
    observed: float
    ci_low: float
    ci_high: float
    p_value: float          # one-sided, H1: statistic(a) > statistic(b)
    n_boot: int
    block: int
    method: str
    alpha: float


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices for one circular block-bootstrap resample of length n."""
    if n <= 0:
        return np.array([], dtype=int)
    block = max(1, min(int(block), n))
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def stationary_block_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """
    Indices for one stationary-bootstrap resample (Politis & Romano, 1994):
    block lengths are geometric with the given mean, wrapping around the end.
    """
    if n <= 0:
        return np.array([], dtype=int)
    p = 1.0 / max(1.0, float(mean_block))
    new_block = rng.random(n) < p
    new_block[0] = True
    random_starts = rng.integers(0, n, size=n)
    # Vectorised form of: idx[i] = start if a block begins at i else idx[i-1] + 1
    positions = np.arange(n)
    block_start_pos = np.flatnonzero(new_block)[np.cumsum(new_block) - 1]
    return (random_starts[block_start_pos] + positions - block_start_pos) % n


def paired_block_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    statistic=sharpe_from_daily,
    *,
    block: int = 10,
    method: str = "stationary",
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> PairedBootstrapResult:
    """
    Paired block bootstrap of `statistic(a) - statistic(b)` for two aligned
    daily return series. The same resampled indices are applied to both
    series, which preserves their cross-correlation, and blocks preserve
    short-range autocorrelation.

    The p-value tests H0: delta <= 0 against H1: delta > 0 with the
    bootstrap distribution re-centred on the null:
        p = (1 + #{delta* - delta_hat >= delta_hat}) / (B + 1).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must be aligned return series of equal length")
    if method not in ("stationary", "circular"):
        raise ValueError(f"unknown bootstrap method: {method}")
    n = a.size
    observed = float(statistic(a) - statistic(b)) if n else 0.0
    if n == 0:
        return PairedBootstrapResult(0.0, 0.0, 0.0, 1.0, n_boot, block, method, alpha)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        if method == "stationary":
            idx = stationary_block_indices(n, block, rng)
        else:
            idx = circular_block_indices(n, block, rng)
        deltas[i] = statistic(a[idx]) - statistic(b[idx])

    exceed = int(np.sum(deltas - observed >= observed))
    p_value = (1 + exceed) / (n_boot + 1)
    return PairedBootstrapResult(
        observed=observed,
        ci_low=float(np.quantile(deltas, alpha / 2)),
        ci_high=float(np.quantile(deltas, 1 - alpha / 2)),
        p_value=float(p_value),
        n_boot=n_boot,
        block=int(block),
        method=method,
        alpha=alpha,
    )


def return_moments(returns: np.ndarray) -> Tuple[float, float, float, int]:
    """Daily Sharpe (ddof=1, no annualisation), skewness, non-excess kurtosis, n."""
    from scipy import stats as _st

    r = np.asarray(returns, dtype=float)
    n = r.size
    if n < 3 or r.std(ddof=1) == 0:
        return 0.0, 0.0, 3.0, n
    sr = float(r.mean() / r.std(ddof=1))
    return sr, float(_st.skew(r)), float(_st.kurtosis(r, fisher=False)), n


def probabilistic_sharpe_ratio(
    sr: float, sr_benchmark: float, n_obs: int, skew: float, kurt: float
) -> float:
    """
    Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012). All Sharpe
    ratios are per-period (daily, not annualised); `kurt` is non-excess.
    """
    from scipy.stats import norm

    if n_obs < 2:
        return float("nan")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """
    Expected maximum per-period Sharpe ratio among `n_trials` independent
    trials with zero true Sharpe and cross-trial variance `var_sr`
    (Bailey & Lopez de Prado, 2014). Returns 0 for a single trial.
    """
    from scipy.stats import norm

    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    n = float(n_trials)
    return float(
        np.sqrt(var_sr)
        * ((1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n) + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n * np.e)))
    )


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int, var_sr: float) -> float:
    """
    Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014): the PSR of the
    observed daily Sharpe against the expected maximum Sharpe of `n_trials`
    unskilled trials. `var_sr` is the variance of the per-period Sharpe
    ratios across all trials recorded in the experiment registry.
    """
    sr, skew, kurt, n = return_moments(returns)
    sr0 = expected_max_sharpe(n_trials, var_sr)
    return probabilistic_sharpe_ratio(sr, sr0, n, skew, kurt)


def holm_adjust(p_values) -> dict:
    """
    Holm-Bonferroni step-down adjusted p-values. Accepts a mapping
    name -> p or a sequence; returns a dict keyed by name (or position).
    """
    items = list(p_values.items()) if isinstance(p_values, dict) else list(enumerate(p_values))
    m = len(items)
    order = sorted(items, key=lambda kv: kv[1])
    adjusted = {}
    running = 0.0
    for rank, (key, p) in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(p)))
        adjusted[key] = running
    return {key: adjusted[key] for key, _ in items}
