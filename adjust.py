import numpy as np
import pandas as pd
from vol_estimators import (
    RETURN_SCALING, intraday_realized_measures, estimate_periodicity_factors,
)
    
def split_ratio(x: pd.Series) -> float:
    """Return the daily cumulative split ratio."""
    vals = x.dropna()
    vals = vals[vals != 0]
    if vals.empty:
        return 1.0
    return float(vals.prod())

def build_daily_table(
    df: pd.DataFrame,
    compute_intraday: bool = True,
    adjust_periodicity: bool = False,
) -> pd.DataFrame:
    """Aggregate intraday bars to daily quantities.

    Parameters
    ----------
    compute_intraday : bool
        Set False to skip the (slow) per-day intraday realized measures when
        none of the intraday vol estimators are needed.
    adjust_periodicity : bool
        When True, divide each bar return by its intraday periodicity factor
        before computing realized measures.  Factors are estimated from
        cross-day mean squared returns at each bar position (Andersen-Bollerslev
        style), using only full-length trading days.  Has no effect when
        compute_intraday is False.
    """
    required = {"Open", "High", "Low", "Close", "date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    work = df.copy()
    work["log_close"] = np.log(work["Close"])

    daily_basic = (
        work.groupby("date")
        .agg(
            day_open=("Open", "first"),
            day_high=("High", "max"),
            day_low=("Low", "min"),
            day_close=("Close", "last"),
            n_bars=("Close", "size"),
            dividends=("Dividends", "sum"),
            capital_gains=("Capital Gains", "sum"),
            split_ratio=("Stock Splits", split_ratio),
        )
        .sort_index()
    )

    if not compute_intraday:
        return daily_basic

    work["bar_log_ret"] = RETURN_SCALING * work.groupby("date")["log_close"].diff()

    if adjust_periodicity:
        factors = estimate_periodicity_factors(work)
        bar_pos = work.groupby("date").cumcount().to_numpy()
        safe_pos = np.clip(bar_pos, 0, len(factors) - 1)
        denom = np.where(factors[safe_pos] > 0, factors[safe_pos], 1.0)
        work["bar_log_ret"] = work["bar_log_ret"] / denom

    intraday = work.groupby("date")[["bar_log_ret", "High", "Low"]].apply(
        intraday_realized_measures)
    return daily_basic.join(intraday)

def add_adjustment_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """Add back-adjustment factors for splits and distributions."""
    out = daily.copy()

    prev_close = out["day_close"].shift(1)
    cash_dist = out["dividends"].fillna(0.0) + out["capital_gains"].fillna(0.0)
    split = out["split_ratio"].fillna(1.0).replace(0.0, 1.0)

    event_factor = pd.Series(1.0, index=out.index, dtype=float)
    mask = prev_close.notna() & (prev_close != 0.0)
    event_factor.loc[mask] = (
        (prev_close.loc[mask] - cash_dist.loc[mask]) / prev_close.loc[mask]
    ) / split.loc[mask]
    event_factor = event_factor.clip(lower=1.0e-12)

    adj_factor = np.ones(len(out), dtype=float)
    ef = event_factor.to_numpy()
    for i in range(len(out) - 2, -1, -1):
        adj_factor[i] = adj_factor[i + 1] * ef[i + 1]

    out["event_factor"] = event_factor
    out["adj_factor"] = adj_factor
    return out
