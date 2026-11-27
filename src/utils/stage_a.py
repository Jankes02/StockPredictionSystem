"""
Stage A (signal-level) diagnostics on the development window.

* PEAD (C2): event study of cumulative abnormal returns (stock - SPY) over
  sessions [r+2, r+61] after earnings releases of point-in-time index
  members, grouped by the sign of the EAR surprise (|z| > threshold), with
  standard errors clustered by calendar month of the reaction session.
* Regime (C1): Sharpe ratio of the baseline's out-of-sample daily returns on
  days following a risk-on vs a risk-off close (state known before the day).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.regime_filter import SmaRegimeFilter
from src.utils.universe import Universe


def clustered_mean_t(values: np.ndarray, clusters: np.ndarray) -> Tuple[float, float, int]:
    """Mean, cluster-robust (CR0) t-statistic and number of clusters."""
    x = np.asarray(values, dtype=float)
    g = np.asarray(clusters)
    n = x.size
    if n < 2:
        return float("nan"), float("nan"), 0
    mean = float(x.mean())
    resid = x - mean
    sums = pd.Series(resid).groupby(g).sum().to_numpy()
    n_clusters = sums.size
    var = float(np.sum(sums ** 2)) / (n * n)
    if n_clusters > 1:
        var *= n_clusters / (n_clusters - 1)  # small-sample correction
    se = math.sqrt(var) if var > 0 else float("nan")
    return mean, (mean / se if se and se > 0 else float("nan")), int(n_clusters)


def clustered_diff_t(a: np.ndarray, ga: np.ndarray, b: np.ndarray, gb: np.ndarray) -> Tuple[float, float]:
    """Difference of group means with a cluster-robust t (independent-groups approximation)."""
    ma, ta, _ = clustered_mean_t(a, ga)
    mb, tb, _ = clustered_mean_t(b, gb)
    if not (np.isfinite(ta) and np.isfinite(tb)) or ta == 0 or tb == 0:
        return ma - mb, float("nan")
    se_a, se_b = abs(ma / ta), abs(mb / tb)
    se = math.sqrt(se_a ** 2 + se_b ** 2)
    return ma - mb, (ma - mb) / se if se > 0 else float("nan")


def pead_event_table(
    events: pd.DataFrame,
    data_by_symbol: Dict[str, pd.DataFrame],
    market_close: pd.Series,
    universe: Optional[Universe],
    *,
    end: pd.Timestamp,
    vol_lookback: int = 60,
    min_vol_obs: int = 40,
    car_window: Tuple[int, int] = (2, 61),
) -> pd.DataFrame:
    """One row per member event with EAR z-score and post-event CAR (all dated <= end)."""
    rows = []
    market_close = market_close.astype(float).sort_index()
    for rec in events.itertuples(index=False):
        entity = getattr(rec, "entity")
        r = pd.Timestamp(getattr(rec, "reaction_date"))
        df = data_by_symbol.get(entity)
        if df is None or (universe is not None and not universe.is_member(entity, r)):
            continue
        idx = df.index
        pos_r = int(idx.searchsorted(r, side="left"))
        last = pos_r + car_window[1]
        lo = pos_r - vol_lookback - 1
        if lo < 0 or last >= len(idx) or idx[last] > end:
            continue
        dates = idx[lo: last + 1]
        stock = df["Close"].iloc[lo: last + 1].astype(float).to_numpy()
        mkt = market_close.reindex(dates).to_numpy(dtype=float)
        ar = (stock[1:] / stock[:-1] - 1.0) - (mkt[1:] / mkt[:-1] - 1.0)
        # ar[k] is the abnormal return on dates[k+1]; dates[pos] for pos_r is at offset vol_lookback+1
        off = vol_lookback + 1
        pre = ar[: off - 1]
        pre = pre[np.isfinite(pre)]
        ear = ar[off - 1] + ar[off]
        car = ar[off - 1 + car_window[0]: off - 1 + car_window[1] + 1]
        if pre.size < min_vol_obs or not np.isfinite(ear) or not np.all(np.isfinite(car)):
            continue
        sigma = float(np.std(pre, ddof=1))
        if not sigma > 0:
            continue
        rows.append({
            "entity": entity,
            "reaction_date": r,
            "z": float(ear) / (sigma * math.sqrt(2.0)),
            "ear": float(ear),
            "car": float(np.sum(car)),
            "month": r.strftime("%Y-%m"),
        })
    return pd.DataFrame(rows)


def pead_stage_a(table: pd.DataFrame, z_threshold: float = 1.0, min_abs_t: float = 2.0) -> Dict:
    pos = table[table["z"] > z_threshold]
    neg = table[table["z"] < -z_threshold]
    mid = table[table["z"].abs() <= z_threshold]
    m_pos, t_pos, c_pos = clustered_mean_t(pos["car"].to_numpy(), pos["month"].to_numpy())
    m_neg, t_neg, c_neg = clustered_mean_t(neg["car"].to_numpy(), neg["month"].to_numpy())
    m_mid, t_mid, _ = clustered_mean_t(mid["car"].to_numpy(), mid["month"].to_numpy())
    spread, t_spread = clustered_diff_t(pos["car"].to_numpy(), pos["month"].to_numpy(),
                                        neg["car"].to_numpy(), neg["month"].to_numpy())
    go = bool((np.isfinite(t_spread) and t_spread >= min_abs_t) or (np.isfinite(t_neg) and t_neg <= -min_abs_t))
    return {
        "n_events": int(len(table)),
        "n_pos": int(len(pos)), "mean_car_pos": m_pos, "t_pos": t_pos,
        "n_neg": int(len(neg)), "mean_car_neg": m_neg, "t_neg": t_neg,
        "n_mid": int(len(mid)), "mean_car_mid": m_mid, "t_mid": t_mid,
        "spread_pos_minus_neg": spread, "t_spread": t_spread,
        "clusters_pos": c_pos, "clusters_neg": c_neg,
        "go": go,
    }


def regime_stage_a(baseline_returns: pd.Series, spy_close: pd.Series, window: int = 200,
                   min_sharpe_gap: float = 0.5) -> Dict:
    """Baseline Sharpe on days after risk-on vs risk-off closes."""
    flt = SmaRegimeFilter(spy_close, window=window)
    r = baseline_returns.dropna().sort_index()
    cal = flt.close.index
    prev_state = []
    for d in r.index:
        pos = int(cal.searchsorted(d, side="left")) - 1   # last close strictly before day d
        prev_state.append(flt.risk_off(cal[pos]) if pos >= 0 else False)
    state = pd.Series(prev_state, index=r.index)
    on, off = r[~state], r[state]

    def _sharpe(x: pd.Series) -> float:
        return float(np.sqrt(252) * x.mean() / x.std(ddof=1)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")

    s_on, s_off = _sharpe(on), _sharpe(off)
    gap = s_on - s_off if np.isfinite(s_on) and np.isfinite(s_off) else float("nan")
    return {
        "days_on": int(len(on)), "days_off": int(len(off)),
        "mean_on": float(on.mean()) if len(on) else float("nan"),
        "mean_off": float(off.mean()) if len(off) else float("nan"),
        "sharpe_on": s_on, "sharpe_off": s_off, "sharpe_gap": gap,
        "go": bool(np.isfinite(gap) and gap >= min_sharpe_gap),
    }
