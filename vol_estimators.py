""" intraday volatility estimators """
import numpy as np
import pandas as pd

RETURN_SCALING = 100.0
TRADING_DAYS = 252.0
YZ_WINDOW = 21          # rolling window for Yang-Zhang estimator
TSRV_K = 5             # number of subgrids for TSRV / Subsampled RV
RK_EXPONENT = 0.6      # bandwidth exponent for Realized Kernel (H ~ n^0.6)


# ---------------------------------------------------------------------------
# Intraday variation functions
# ---------------------------------------------------------------------------

def bipower_variation(r: np.ndarray) -> float:
    """Return daily bipower variation from intraday returns."""
    n = r.size
    if n < 2:
        return np.nan
    return (np.pi / 2.0) * (n / (n - 1.0)) * np.sum(np.abs(r[1:]) * np.abs(r[:-1]))


def medrv_variation(r: np.ndarray) -> float:
    """Return daily MedRV from intraday returns."""
    n = r.size
    if n < 3:
        return np.nan
    med = np.median(np.vstack([np.abs(r[:-2]), np.abs(r[1:-1]), np.abs(r[2:])]), axis=0)
    scale = np.pi / (6.0 - 4.0 * np.sqrt(3.0) + np.pi)
    return scale * (n / (n - 2.0)) * np.sum(med**2)


def realized_range_variation(high: pd.Series, low: pd.Series) -> float:
    """Return daily realized range from intraday highs and lows."""
    valid = high.notna() & low.notna() & (high > 0.0) & (low > 0.0)
    if not valid.any():
        return np.nan
    log_range = RETURN_SCALING * np.log(high.loc[valid] / low.loc[valid])
    return float(np.sum(log_range.to_numpy() ** 2) / (4.0 * np.log(2.0)))


def subsampled_rv_variation(r: np.ndarray, K: int = TSRV_K) -> float:
    """Subsampled RV: average RV over K skip-K subgrids.

    Uses cumulative log-prices reconstructed from bar returns to form
    K-step returns on each subgrid.
    """
    n = len(r)
    if n < K + 1:
        return np.nan
    p = np.concatenate([[0.0], np.cumsum(r)])
    rv_total = 0.0
    count = 0
    for k in range(K):
        indices = np.arange(k, len(p), K)
        if len(indices) < 2:
            continue
        sub_ret = np.diff(p[indices])
        rv_total += float(np.sum(sub_ret**2))
        count += 1
    return rv_total / count if count else np.nan


def tsrv_variation(r: np.ndarray, K: int = TSRV_K) -> float:
    """Two-Scale Realized Volatility (Zhang et al. 2005).

    TSRV = RV_slow - (n_slow / n_fast) * RV_all
    where RV_slow is the average subsampled RV over K subgrids.
    """
    n = len(r)
    if n < K + 1:
        return np.nan
    p = np.concatenate([[0.0], np.cumsum(r)])
    rv_slow_total = 0.0
    n_slow_total = 0
    count = 0
    for k in range(K):
        indices = np.arange(k, len(p), K)
        if len(indices) < 2:
            continue
        sub_ret = np.diff(p[indices])
        rv_slow_total += float(np.sum(sub_ret**2))
        n_slow_total += len(sub_ret)
        count += 1
    if count == 0:
        return np.nan
    rv_slow = rv_slow_total / count
    n_slow = n_slow_total / count
    rv_all = float(np.sum(r**2))
    return rv_slow - (n_slow / n) * rv_all


def realized_kernel_variation(r: np.ndarray) -> float:
    """Realized kernel with Parzen weights (Barndorff-Nielsen et al. 2008).

    RK = γ_0 + 2 * Σ_{h=1}^{H} k(h/(H+1)) * γ_h
    where γ_h = Σ_t r_t * r_{t-h} and H = ceil(n^RK_EXPONENT).
    """
    n = len(r)
    if n < 2:
        return np.nan
    H = max(1, int(np.ceil(n ** RK_EXPONENT)))

    def parzen(x: float) -> float:
        if x <= 0.5:
            return 1.0 - 6.0 * x**2 + 6.0 * x**3
        elif x <= 1.0:
            return 2.0 * (1.0 - x)**3
        return 0.0

    rk = float(np.sum(r**2))
    for h in range(1, H + 1):
        gamma_h = float(np.dot(r[h:], r[:-h]))
        rk += 2.0 * parzen(h / (H + 1)) * gamma_h
    return rk


# ---------------------------------------------------------------------------
# Intraday periodicity estimation
# ---------------------------------------------------------------------------

def estimate_periodicity_factors(df: pd.DataFrame) -> np.ndarray:
    """Estimate intraday periodicity scaling factors from cross-day averages.

    For each bar position s within the trading day (0-indexed), the factor
    f[s] = sqrt(E[r_{t,s}^2] / mean_s E[r_{t,s}^2]) measures how much more
    volatile bar s is relative to the average bar.  Normalized so that
    mean_s f[s]^2 = 1, which preserves expected total RV after adjustment.

    Position 0 always has NaN return (first bar of day, no prior close) and
    is assigned factor 1.0.  Only complete days (modal bar count) are used
    so that half-days do not distort the intraday shape.

    Parameters
    ----------
    df : raw intraday DataFrame with columns 'date' and 'Close'.

    Returns
    -------
    factors : ndarray of length n_bars (modal bars per day)
    """
    work = df[['date', 'Close']].copy()
    work['log_close'] = np.log(work['Close'])
    work['bar_log_ret'] = (
        RETURN_SCALING * work.groupby('date')['log_close'].diff()
    )
    work['bar_pos'] = work.groupby('date').cumcount()

    # Modal bar count (excludes half-days)
    n_bars_per_day = work.groupby('date')['bar_pos'].max() + 1
    n_bars = int(n_bars_per_day.mode().iloc[0])

    # Keep only full-length days
    full_days = n_bars_per_day[n_bars_per_day == n_bars].index
    full = work[work['date'].isin(full_days)]

    # Mean squared return per bar position (nanmean ignores the NaN at pos 0)
    def _mean_sq(x: pd.Series) -> float:
        v = x.dropna().to_numpy()
        return float(np.mean(v ** 2)) if len(v) > 0 else 0.0

    mean_sq = (
        full.groupby('bar_pos')['bar_log_ret']
        .apply(_mean_sq)
        .reindex(range(n_bars), fill_value=0.0)
    )
    mean_sq.iloc[0] = 0.0  # position 0 is always NaN

    # Normalise so that mean of f^2 over positions 1..n_bars-1 equals 1
    denom = mean_sq.iloc[1:].mean()
    factors = np.ones(n_bars)
    if denom > 0:
        factors[1:] = np.sqrt(mean_sq.iloc[1:].to_numpy() / denom)

    return factors


# ---------------------------------------------------------------------------
# Per-day intraday realized measures (called once per trading day)
# ---------------------------------------------------------------------------

def intraday_realized_measures(day: pd.DataFrame) -> pd.Series:
    """Return realized intraday variation measures for one day."""
    r = day["bar_log_ret"].dropna().to_numpy(dtype=float)
    rv = float(np.sum(r**2))
    rsv_pos = float(np.sum(r[r > 0.0] ** 2))
    rsv_neg = float(np.sum(r[r < 0.0] ** 2))
    bv = bipower_variation(r)
    medrv = medrv_variation(r)
    rr = realized_range_variation(day["High"], day["Low"])
    sub_rv = subsampled_rv_variation(r)
    tsrv = tsrv_variation(r)
    rk = realized_kernel_variation(r)

    if np.isnan(bv):
        jump_var = np.nan
    else:
        jump_var = max(rv - bv, 0.0)

    return pd.Series(
        {
            "intraday_rv": rv,
            "intraday_rsv_pos": rsv_pos,
            "intraday_rsv_neg": rsv_neg,
            "intraday_bv": bv,
            "intraday_jump_var": jump_var,
            "intraday_medrv": medrv,
            "intraday_realized_range": rr,
            "intraday_subsampled_rv": sub_rv,
            "intraday_tsrv": tsrv,
            "intraday_rk": rk,
        }
    )


# Columns that require the intraday realized measures pass in build_daily_table
INTRADAY_VOL_COLS: frozenset[str] = frozenset({
    "vol_intraday_rv_ann",
    "vol_rsv_pos_ann",
    "vol_rsv_neg_ann",
    "vol_bv_ann",
    "vol_jump_ann",
    "vol_medrv_ann",
    "vol_realized_range_ann",
    "vol_subsampled_rv_ann",
    "vol_tsrv_ann",
    "vol_rk_ann",
})


# ---------------------------------------------------------------------------
# Daily vol measure computation (vectorised over the full daily DataFrame)
# ---------------------------------------------------------------------------

def compute_daily_vol_measures(
    daily: pd.DataFrame,
    selected_cols: set[str] | None = None,
) -> pd.DataFrame:
    """Compute adjusted daily annualized volatility measures.

    If selected_cols is provided, only the requested measures are computed.
    Pass selected_cols=None (default) to compute everything.
    """
    want = (lambda col: True) if selected_cols is None else (lambda col: col in selected_cols)
    out = daily.copy()

    out["day_open_adj"] = out["day_open"] * out["adj_factor"]
    out["day_high_adj"] = out["day_high"] * out["adj_factor"]
    out["day_low_adj"]  = out["day_low"]  * out["adj_factor"]
    out["day_close_adj"] = out["day_close"] * out["adj_factor"]

    o = out["day_open_adj"]
    h = out["day_high_adj"]
    l = out["day_low_adj"]
    c = out["day_close_adj"]
    c_prev = c.shift(1)

    # ---- Close-to-close and open/close returns (cheap; shared by multiple groups) ----
    need_cc  = any(want(x) for x in ("vol_cc_ann", "vol_cc_pos_ann", "vol_cc_neg_ann"))
    need_oco = any(want(x) for x in ("vol_co_oc_ann", "vol_co_ann", "vol_oc_ann",
                                      "vol_yz_ann"))
    if need_cc or need_oco:
        out["ret_cc"] = RETURN_SCALING * np.log(c).diff()
        out["ret_co"] = RETURN_SCALING * np.log(o / c_prev)
        out["ret_oc"] = RETURN_SCALING * np.log(c / o)

    if need_cc:
        out["vol_cc_ann"]     = np.sqrt(TRADING_DAYS) * out["ret_cc"].abs()
        out["vol_cc_pos_ann"] = np.sqrt(TRADING_DAYS) * out["ret_cc"].clip(lower=0)
        out["vol_cc_neg_ann"] = np.sqrt(TRADING_DAYS) * (-out["ret_cc"].clip(upper=0))

    if need_oco:
        out["vol_co_oc_ann"] = np.sqrt(
            TRADING_DAYS * (out["ret_co"].pow(2) + out["ret_oc"].pow(2))
        )
        out["vol_co_ann"] = np.sqrt(TRADING_DAYS) * out["ret_co"].abs()
        out["vol_oc_ann"] = np.sqrt(TRADING_DAYS) * out["ret_oc"].abs()

    # ---- Intraday realized measures ----
    if any(want(x) for x in INTRADAY_VOL_COLS):
        mapping = {
            "vol_intraday_rv_ann":    "intraday_rv",
            "vol_rsv_pos_ann":        "intraday_rsv_pos",
            "vol_rsv_neg_ann":        "intraday_rsv_neg",
            "vol_bv_ann":             "intraday_bv",
            "vol_jump_ann":           "intraday_jump_var",
            "vol_medrv_ann":          "intraday_medrv",
            "vol_realized_range_ann": "intraday_realized_range",
            "vol_subsampled_rv_ann":  "intraday_subsampled_rv",
            "vol_tsrv_ann":           "intraday_tsrv",
            "vol_rk_ann":             "intraday_rk",
        }
        for vol_col, intra_col in mapping.items():
            if want(vol_col) and intra_col in out.columns:
                out[vol_col] = np.sqrt(
                    TRADING_DAYS * out[intra_col].clip(lower=0.0))

    # ---- Rogers-Satchell and Yang-Zhang ----
    need_rs = want("vol_rs_ann")
    need_yz = want("vol_yz_ann")
    if need_rs or need_yz:
        lho = np.log(h / o)
        lhc = np.log(h / c)
        llo = np.log(l / o)
        llc = np.log(l / c)
        rs_var_daily = RETURN_SCALING**2 * (lho * lhc + llo * llc)
        if need_rs:
            out["vol_rs_ann"] = np.sqrt(
                (TRADING_DAYS * rs_var_daily).clip(lower=0.0))
        if need_yz:
            n_yz = YZ_WINDOW
            k_yz = 0.34 / (1.34 + (n_yz + 1) / (n_yz - 1))
            var_o  = out["ret_co"].rolling(n_yz).var()
            var_c  = out["ret_oc"].rolling(n_yz).var()
            var_rs = rs_var_daily.rolling(n_yz).mean()
            var_yz = (var_o + k_yz * var_c + (1.0 - k_yz) * var_rs).clip(lower=0.0)
            out["vol_yz_ann"] = np.sqrt(TRADING_DAYS * var_yz)

    # ---- Parkinson and Garman-Klass ----
    need_pk = want("vol_parkinson_ann")
    need_gk = want("vol_gk_ann")
    if need_pk or need_gk:
        hl = RETURN_SCALING * np.log(h / l)
        oc = RETURN_SCALING * np.log(c / o)
        if need_pk:
            out["vol_parkinson_ann"] = np.sqrt(
                (TRADING_DAYS * hl.pow(2) / (4.0 * np.log(2.0))).clip(lower=0.0))
        if need_gk:
            var_gk = (TRADING_DAYS * (
                0.5 * hl.pow(2) - (2.0 * np.log(2.0) - 1.0) * oc.pow(2)
            )).clip(lower=0.0)
            out["vol_gk_ann"] = np.sqrt(var_gk)

    return out
