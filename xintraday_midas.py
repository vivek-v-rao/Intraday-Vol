"""
xintraday_midas.py

HAR-RV and MIDAS-RV volatility forecasting models.

Models
------
  AR(1)  : y_t = mu + b * y_{t-1} + eps
  HAR    : y_t = mu + b_d*y_{t-1} + b_w*avg(y_{t-1..t-5}) + b_m*avg(y_{t-1..t-22}) + eps
  MIDAS  : y_t = mu + phi * sum_{k=1}^K w_k(th1,th2) * y_{t-k} + eps
           w_k = Beta polynomial weights (normalized, positive, sum to 1)

y_t is either the realized vol measure (levels) or its log (--log flag).
For horizon h>1, y_t is the h-day forward average of the vol series.

All models estimated by OLS (AR, HAR) or profile NLS (MIDAS: optimize
theta over a 2-D grid then refine with L-BFGS-B, with mu/phi by OLS
at each evaluation).

References
----------
Corsi (2009): "A Simple Approximate Long-Memory Model of Realized Volatility"
Ghysels, Santa-Clara, Valkanov (2006): "Predicting Volatility: Getting the
  Most out of Return Data Sampled at Different Frequencies"

Usage
-----
  python xintraday_midas.py spy.csv
  python xintraday_midas.py spy.csv --vol-col vol_bv_ann --K 44 --horizon 5
  python xintraday_midas.py spy.csv --log
"""

from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from io_intraday import read_intraday_csv
from adjust import add_adjustment_factors, build_daily_table
from vol_estimators import compute_daily_vol_measures
from report import clean_vol_label

HAR_D  =  1   # daily lag
HAR_W  =  5   # weekly lag
HAR_M  = 22   # monthly lag


# ---------------------------------------------------------------------------
# Beta polynomial weights
# ---------------------------------------------------------------------------

def beta_weights(K: int, th1: float, th2: float) -> np.ndarray:
    """Normalized Beta polynomial weights for lags k=1,...,K.

    w_k proportional to (k/K)^(th1-1) * (1 - k/K)^(th2-1).
    Both theta parameters must be > 0. Returns array of shape (K,).
    """
    k = np.arange(1, K + 1, dtype=float)
    x = k / K
    # Use log-space to avoid underflow with large K or extreme theta
    log_w = (th1 - 1.0) * np.log(np.maximum(x, 1e-15)) + \
            (th2 - 1.0) * np.log(np.maximum(1.0 - x, 1e-15))
    log_w -= log_w.max()         # shift for numerical stability
    w = np.exp(log_w)
    total = w.sum()
    return w / total if total > 0 else np.ones(K) / K


def effective_mean_lag(w: np.ndarray) -> float:
    """Weighted average lag (sum of k*w_k, k=1..K)."""
    K = len(w)
    return float(np.dot(np.arange(1, K + 1), w))


# ---------------------------------------------------------------------------
# Regressor builders
# ---------------------------------------------------------------------------

def build_forward_avg(y: np.ndarray, h: int) -> np.ndarray:
    """h-day forward average: out[t] = mean(y[t], ..., y[t+h-1]).

    Returns array of length len(y)-h+1.
    """
    cs = np.concatenate([[0.0], y.cumsum()])
    n = len(y) - h + 1
    return (cs[h : h + n] - cs[:n]) / h


def build_har_regressors(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (endog, exog) for HAR with max lag HAR_M=22.

    endog : (n,)      y_{t}
    exog  : (n, 4)    [1, y_{t-1}, avg(y_{t-1..t-5}), avg(y_{t-1..t-22})]
    Aligned so first valid row is at index HAR_M in the original series.
    """
    T = len(y)
    n = T - HAR_M

    def lag_avg(lag_from: int, lag_to: int) -> np.ndarray:
        """Mean of y[t-lag_to], ..., y[t-lag_from] aligned to t=HAR_M,...,T-1."""
        cs = np.concatenate([[0.0], y.cumsum()])
        starts = np.arange(HAR_M - lag_to, T - lag_to)
        ends   = np.arange(HAR_M - lag_from + 1, T - lag_from + 1)
        return (cs[ends] - cs[starts]) / (lag_to - lag_from + 1)

    y_d = y[HAR_M - 1 : T - 1]                 # y_{t-1}
    y_w = lag_avg(1, HAR_W)                     # mean(y_{t-1},...,y_{t-5})
    y_m = lag_avg(1, HAR_M)                     # mean(y_{t-1},...,y_{t-22})
    endog = y[HAR_M:]                           # y_t
    exog  = np.column_stack([np.ones(n), y_d, y_w, y_m])
    return endog, exog


def build_almon_regressors(
    y: np.ndarray, K: int, p: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build Almon polynomial distributed lag regressors.

    Constrains the K individual lag coefficients to lie on a degree-p polynomial:
        beta_k = c_0 + c_1*k + ... + c_p*k^p    k = 1,...,K

    The K lag regressors collapse to p+1 composite regressors:
        Z_s[t] = sum_{k=1}^K k^s * y_{t-k}      s = 0,...,p

    OLS on [1, Z_0, ..., Z_p] then gives smooth implied betas across all lags.

    Returns (endog, exog) where endog has length T-K and exog has p+2 columns.
    """
    T = len(y)
    n = T - K
    endog = y[K:]
    ks = np.arange(1, K + 1, dtype=float)
    Z = np.zeros((n, p + 1))
    for s in range(p + 1):
        weights = ks ** s           # (K,)
        Z[:, s] = sum(
            weights[k - 1] * y[K - k : T - k] for k in range(1, K + 1)
        )
    exog = np.column_stack([np.ones(n), Z])
    return endog, exog


def recover_almon_betas(coef: np.ndarray, K: int, p: int) -> np.ndarray:
    """Recover individual lag betas from Almon PDL OLS coefficients.

    coef = [mu, c_0, c_1, ..., c_p]
    Returns beta_k for k = 1,...,K.
    """
    c = coef[1:]                             # [c_0, ..., c_p]
    k = np.arange(1, K + 1, dtype=float)
    return sum(c[s] * k ** s for s in range(p + 1))


def build_midas_lag_matrix(y: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Build (endog, lag_matrix) for MIDAS with K lags.

    endog      : (n,)      y_t,  n = T-K
    lag_matrix : (n, K)    columns are y_{t-1}, y_{t-2}, ..., y_{t-K}
    """
    T = len(y)
    n = T - K
    endog = y[K:]
    lags  = np.column_stack([y[K - k : T - k] for k in range(1, K + 1)])
    return endog, lags


# ---------------------------------------------------------------------------
# OLS helpers
# ---------------------------------------------------------------------------

def ols_fit(endog: np.ndarray, exog: np.ndarray) -> np.ndarray:
    coef, _, _, _ = np.linalg.lstsq(exog, endog, rcond=None)
    return coef


def ols_stats(endog: np.ndarray, exog: np.ndarray, coef: np.ndarray
              ) -> tuple[np.ndarray, float, float]:
    """Return (standard errors, R², RMSE)."""
    n, k = exog.shape
    resid  = endog - exog @ coef
    sse    = float(resid @ resid)
    sst    = float(((endog - endog.mean()) ** 2).sum())
    r2     = 1.0 - sse / sst if sst > 0 else float("nan")
    sigma2 = sse / max(n - k, 1)
    try:
        cov = sigma2 * np.linalg.inv(exog.T @ exog)
        se  = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    rmse = np.sqrt(sse / n)
    return se, r2, rmse


# ---------------------------------------------------------------------------
# MIDAS profile NLS
# ---------------------------------------------------------------------------

def _midas_ssr(theta: np.ndarray, endog: np.ndarray, lags: np.ndarray) -> float:
    """SSR at given (th1, th2), profiling out mu and phi by OLS."""
    th1, th2 = float(theta[0]), float(theta[1])
    if th1 <= 0 or th2 <= 0:
        return 1e18
    K  = lags.shape[1]
    w  = beta_weights(K, th1, th2)
    x  = lags @ w                              # (n,) weighted lag
    X  = np.column_stack([np.ones(len(endog)), x])
    coef, _, _, _ = np.linalg.lstsq(X, endog, rcond=None)
    resid = endog - X @ coef
    return float(resid @ resid)


def fit_midas(endog: np.ndarray, lags: np.ndarray) -> dict:
    """Fit MIDAS by profile NLS over (th1, th2).

    Strategy: coarse grid search over (th1, th2) in [0.5, 8]^2,
    then L-BFGS-B refinement from the best grid point.

    Returns dict with keys: th1, th2, mu, phi, se_mu, se_phi, r2, rmse, weights.
    """
    K  = lags.shape[1]

    # Coarse grid
    grid = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    best_ssr = np.inf
    best_th  = np.array([1.0, 2.0])
    for t1 in grid:
        for t2 in grid:
            ssr = _midas_ssr([t1, t2], endog, lags)
            if ssr < best_ssr:
                best_ssr = ssr
                best_th  = np.array([t1, t2])

    # Refinement
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(
            _midas_ssr,
            best_th,
            args=(endog, lags),
            method="L-BFGS-B",
            bounds=[(0.1, 20.0), (0.1, 20.0)],
        )
    th1, th2 = float(res.x[0]), float(res.x[1])

    # Recover mu and phi by OLS at optimum
    w    = beta_weights(K, th1, th2)
    x    = lags @ w
    X    = np.column_stack([np.ones(len(endog)), x])
    coef = ols_fit(endog, X)
    se, r2, rmse = ols_stats(endog, X, coef)

    return {
        "th1":    th1,
        "th2":    th2,
        "mu":     coef[0],
        "phi":    coef[1],
        "se_mu":  se[0],
        "se_phi": se[1],
        "r2":     r2,
        "rmse":   rmse,
        "weights": w,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_har_table(coef: np.ndarray, se: np.ndarray, r2: float, rmse: float,
                    label: str) -> None:
    names = ["const", "daily (lag 1)", "weekly (lag 1-5)", "monthly (lag 1-22)"]
    print(f"  {'':24}{'coef':>10}{'std err':>10}{'t stat':>10}")
    print("  " + "-" * 54)
    for name, c, s in zip(names, coef, se):
        tstat = c / s if s > 0 else float("nan")
        print(f"  {name:<24}{c:>10.4f}{s:>10.4f}{tstat:>10.2f}")
    print(f"\n  R^2  = {r2:.4f}   RMSE = {rmse:.4f}  ({label})")


def print_midas_table(fit: dict, label: str, K: int) -> None:
    w    = fit["weights"]
    eml  = effective_mean_lag(w)

    rows = [
        ("theta1",           fit["th1"],    None),
        ("theta2",           fit["th2"],    None),
        ("mu",               fit["mu"],     fit["se_mu"]),
        ("phi",              fit["phi"],    fit["se_phi"]),
    ]
    print(f"  {'':24}{'value':>10}{'std err':>10}{'t stat':>10}")
    print("  " + "-" * 54)
    for name, val, se in rows:
        if se is not None and se > 0:
            tstat = f"{val/se:>10.2f}"
        else:
            tstat = f"{'':>10}"
        se_str = f"{se:>10.4f}" if se is not None else f"{'':>10}"
        print(f"  {name:<24}{val:>10.4f}{se_str}{tstat}")

    print(f"\n  R^2  = {fit['r2']:.4f}   RMSE = {fit['rmse']:.4f}  ({label})")
    print(f"  Effective mean lag = {eml:.2f}  (out of K={K})")

    # Print top-5 weights by position
    top_k = min(5, K)
    top_idx = np.argsort(w)[::-1][:top_k]
    wt_str = "  Largest weights: " + "  ".join(
        f"lag {i+1}: {w[i]:.3f}" for i in sorted(top_idx)
    )
    print(wt_str)


def print_weight_profile(w: np.ndarray, K: int, n_print: int = 22) -> None:
    """Print weights as a mini bar chart."""
    max_w = w.max()
    bar_len = 30
    print(f"\n  {'lag':>4}  {'weight':>8}  {'':30}")
    print(f"  {'-'*4}  {'-'*8}  {'-'*30}")
    step = max(1, K // n_print)
    for k in range(0, K, step):
        bar = "#" * int(round(w[k] / max_w * bar_len))
        print(f"  {k+1:>4}  {w[k]:>8.4f}  {bar}")


def print_almon_table(
    coef: np.ndarray, se: np.ndarray, r2: float, rmse: float,
    betas: np.ndarray, label: str, p: int,
) -> None:
    names = ["const"] + [f"Z_{s}  (sum k^{s}*y_{{t-k}})" for s in range(p + 1)]
    print(f"  {'':32}{'coef':>10}{'std err':>10}{'t stat':>10}")
    print("  " + "-" * 62)
    for name, c, s in zip(names, coef, se):
        tstat = c / s if s > 0 else float("nan")
        print(f"  {name:<32}{c:>10.4f}{s:>10.4f}{tstat:>10.2f}")
    print(f"\n  R^2  = {r2:.4f}   RMSE = {rmse:.4f}  ({label})")

    # Implied lag betas
    pos = (betas >= 0).sum()
    neg = (betas <  0).sum()
    print(f"\n  Implied lag betas  (positive: {pos}, negative: {neg}):")
    print(f"  {'lag':>5}  {'beta':>10}   " * 4)
    K = len(betas)
    rows = (K + 3) // 4
    for row in range(rows):
        parts = []
        for col in range(4):
            idx = row + col * rows
            if idx < K:
                parts.append(f"  {idx+1:>5}  {betas[idx]:>10.4f}   ")
            else:
                parts.append(" " * 22)
        print("".join(parts))


def print_model_comparison(results: dict[str, tuple[float, float]]) -> None:
    """Print R^2 and RMSE summary across models."""
    print(f"\n  {'model':<20}{'R^2':>10}{'RMSE':>10}")
    print("  " + "-" * 40)
    for name, (r2, rmse) in results.items():
        print(f"  {name:<20}{r2:>10.4f}{rmse:>10.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit HAR-RV and MIDAS-RV models to daily realized volatility."
    )
    parser.add_argument("csv_file", help="path to intraday CSV")
    parser.add_argument(
        "--vol-col", default="vol_intraday_rv_ann",
        help="vol column to model (default: vol_intraday_rv_ann)"
    )
    parser.add_argument(
        "--K", type=int, default=22,
        help="number of MIDAS lags (default: 22)"
    )
    parser.add_argument(
        "--horizon", type=int, default=1,
        help="forecast horizon in days (default: 1)"
    )
    parser.add_argument(
        "--log", action="store_true",
        help="work in log(vol) space"
    )
    parser.add_argument(
        "--degree", type=int, default=3,
        help="polynomial degree for Almon PDL model (default: 3)"
    )
    parser.add_argument(
        "--no-weights", action="store_true",
        help="skip the MIDAS weight profile printout"
    )
    args = parser.parse_args()

    K = max(args.K, HAR_M)    # need at least 22 lags for HAR comparison

    # ---- Load data --------------------------------------------------------
    raw = read_intraday_csv(args.csv_file)
    daily0 = add_adjustment_factors(build_daily_table(raw, compute_intraday=True))
    daily  = compute_daily_vol_measures(daily0)

    col = args.vol_col
    if col not in daily.columns:
        raise ValueError(f"Column '{col}' not in daily table. "
                         f"Available: {[c for c in daily.columns if 'vol' in c]}")

    series = daily[col].dropna()
    label  = clean_vol_label(col)
    space  = "log" if args.log else "levels"
    h      = args.horizon

    print(f"Data file  : {args.csv_file}")
    print(f"Series     : {label}  ({col})")
    print(f"Space      : {space}")
    print(f"Horizon    : h = {h}")
    print(f"MIDAS lags : K = {K}")
    print(f"Almon deg  : p = {args.degree}")
    print(f"Obs        : {len(series)}  ({series.index[0]} to {series.index[-1]})\n")

    y_raw = series.to_numpy(dtype=float)

    # ---- Forward average for h > 1 ----------------------------------------
    if h > 1:
        y_fwd = build_forward_avg(y_raw, h)
        # The corresponding regressors use lags of y_raw starting at index h-1
        # so that regressor at position t uses y_raw[t+h-1], y_raw[t+h-2], ...
        # Simplest: trim y_raw for regressors, trim y_fwd for endog
        y_endog_base = y_fwd                       # length T - h + 1
        y_lag_base   = y_raw[:len(y_fwd) + K - 1] # enough raw values for K lags
        # Rebuild with aligned y
        # The forward-averaged endog starts at t=0; the lag at t=0 uses y_{-1}.
        # We drop the first K observations for which lags are not available.
        # More precisely: endog[i] = fwd_avg starting at i+K,
        #                 lags   [i] = y_raw[i+K-1], ..., y_raw[i]
        n_full = len(y_raw) - K - h + 1
        if n_full < 10:
            raise ValueError(f"Too few observations ({n_full}) for K={K}, h={h}.")
        y_reg_endog = np.array([y_fwd[i + K] for i in range(n_full)])
        y_for_lags  = y_raw
    else:
        y_reg_endog = None   # built per model below
        y_for_lags  = y_raw

    # ---- Log transform ----------------------------------------------------
    if args.log:
        y_for_lags = np.log(np.maximum(y_for_lags, 1e-8))
        if h > 1:
            y_reg_endog = np.log(np.maximum(y_reg_endog, 1e-8))

    # ---- AR(1) ------------------------------------------------------------
    ar_endog = y_for_lags[1:]
    ar_exog  = np.column_stack([np.ones(len(ar_endog)), y_for_lags[:-1]])
    ar_coef  = ols_fit(ar_endog, ar_exog)
    ar_se, ar_r2, ar_rmse = ols_stats(ar_endog, ar_exog, ar_coef)

    print("=" * 60)
    print("AR(1)")
    print("=" * 60)
    for name, c, s in zip(["const", "lag 1"], ar_coef, ar_se):
        tst = c / s if s > 0 else float("nan")
        print(f"  {name:<24}{c:>10.4f}{s:>10.4f}{tst:>10.2f}")
    print(f"\n  R^2  = {ar_r2:.4f}   RMSE = {ar_rmse:.4f}")

    # ---- HAR --------------------------------------------------------------
    har_endog_full, har_exog_full = build_har_regressors(y_for_lags)

    if h > 1:
        # Align HAR endog to h-day forward average
        # har_exog_full[i] uses info at t = HAR_M + i;
        # forward average starts at t = HAR_M + i + 1 (h=1) or later
        n_har = len(har_endog_full)
        # fwd_avg[i] = avg(y[i], ..., y[i+h-1])
        y_fwd_all = build_forward_avg(y_for_lags, h)
        # align: exog row i corresponds to t = HAR_M+i; endog = fwd avg of t+1..t+h
        har_y = np.array([
            y_fwd_all[HAR_M + i] if (HAR_M + i) < len(y_fwd_all) else np.nan
            for i in range(n_har)
        ])
        valid = ~np.isnan(har_y)
        har_endog = har_y[valid]
        har_exog  = har_exog_full[valid]
    else:
        har_endog = har_endog_full
        har_exog  = har_exog_full

    har_coef = ols_fit(har_endog, har_exog)
    har_se, har_r2, har_rmse = ols_stats(har_endog, har_exog, har_coef)

    print("\n" + "=" * 60)
    print("HAR-RV")
    print("=" * 60)
    print_har_table(har_coef, har_se, har_r2, har_rmse, label)

    # ---- Almon PDL --------------------------------------------------------
    p = args.degree
    almon_endog_full, almon_exog_full = build_almon_regressors(y_for_lags, K, p)

    if h > 1:
        y_fwd_all = build_forward_avg(y_for_lags, h)
        n_a = len(almon_endog_full)
        almon_y = np.array([
            y_fwd_all[K + i] if (K + i) < len(y_fwd_all) else np.nan
            for i in range(n_a)
        ])
        valid = ~np.isnan(almon_y)
        almon_endog = almon_y[valid]
        almon_exog  = almon_exog_full[valid]
    else:
        almon_endog = almon_endog_full
        almon_exog  = almon_exog_full

    almon_coef = ols_fit(almon_endog, almon_exog)
    almon_se, almon_r2, almon_rmse = ols_stats(almon_endog, almon_exog, almon_coef)
    almon_betas = recover_almon_betas(almon_coef, K, p)

    print("\n" + "=" * 60)
    print(f"Almon PDL  (K={K} lags, degree p={p})")
    print("=" * 60)
    print_almon_table(almon_coef, almon_se, almon_r2, almon_rmse,
                      almon_betas, label, p)

    # ---- MIDAS ------------------------------------------------------------
    midas_endog_full, midas_lags_full = build_midas_lag_matrix(y_for_lags, K)

    if h > 1:
        y_fwd_all = build_forward_avg(y_for_lags, h)
        n_m = len(midas_endog_full)
        midas_y = np.array([
            y_fwd_all[K + i] if (K + i) < len(y_fwd_all) else np.nan
            for i in range(n_m)
        ])
        valid = ~np.isnan(midas_y)
        midas_endog = midas_y[valid]
        midas_lags  = midas_lags_full[valid]
    else:
        midas_endog = midas_endog_full
        midas_lags  = midas_lags_full

    print("\n" + "=" * 60)
    print(f"MIDAS-RV  (K={K} lags, Beta polynomial weights)")
    print("=" * 60)
    print("  Optimizing ... ", end="", flush=True)
    midas_fit = fit_midas(midas_endog, midas_lags)
    print("done")
    print()
    print_midas_table(midas_fit, label, K)

    if not args.no_weights:
        print("\n  MIDAS weight profile:")
        print_weight_profile(midas_fit["weights"], K)

    # ---- Summary comparison -----------------------------------------------
    print("\n" + "=" * 60)
    print(f"Model comparison  (h={h}, {space})")
    print("=" * 60)
    print_model_comparison({
        "AR(1)":         (ar_r2,            ar_rmse),
        "HAR":           (har_r2,           har_rmse),
        f"Almon (p={p})": (almon_r2,        almon_rmse),
        "MIDAS":         (midas_fit["r2"],  midas_fit["rmse"]),
    })
    print()


if __name__ == "__main__":
    import time
    t0 = time.time()
    main()
    print(f"time elapsed (s): {time.time() - t0:.2f}")
