"""
xintraday_garch.py

Compare daily volatility estimators and GARCH(1,1) models on the basis of
the log-likelihood of close-to-close returns.

For each realized vol estimator x_t = vol(t-1), three forecast methods are
compared:

  Raw        : sigma_t = x_t  (lag-1, no correction)
  Affine     : sigma_t = a + b * x_t              (vol space)
               sigma_t = sqrt(a + b * x_t^2)      (var space)
  EWMA-affine: sigma_t = a + b * ewma_t           (vol space)
               sigma_t = sqrt(a + b * ewma_t^2)   (var space)
               where ewma_t = lam*ewma_{t-1} + (1-lam)*x_t

Both Normal and Student-t (nu estimated by MLE) distributions are evaluated.

EWMA startup: initialized from mean of first startup_n values of x, where
startup_n = max(21, ceil(log(0.05)/log(lam))) so the initial value
contributes less than 5 percent of the total EWMA weight.

GARCH(1,1)-N and GARCH(1,1)-t are fitted via the arch package.

Parameter counts for AIC / BIC:
  GARCH-N                 : 3  (omega, alpha, beta)
  GARCH-t                 : 4  (omega, alpha, beta, nu)
  Raw, Normal             : 0
  Raw, t                  : 1  (nu)
  Affine, Normal          : 2  (a, b)
  Affine, t               : 3  (a, b, nu)
  EWMA-affine, Normal     : 3  (lam, a, b)
  EWMA-affine, t          : 4  (lam, a, b, nu)
"""

from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter

from io_intraday import read_intraday_csv
from adjust import add_adjustment_factors, build_daily_table
from vol_estimators import (
    compute_daily_vol_measures, INTRADAY_VOL_COLS, TRADING_DAYS, RETURN_SCALING,
)
from report import ALL_VOL_COLS, clean_vol_label

try:
    from arch import arch_model as _arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False

GARCH_N_PARAMS = 3
GARCH_T_PARAMS = 4


# ---------------------------------------------------------------------------
# Core likelihood functions
# ---------------------------------------------------------------------------

def _valid(r: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(r) & np.isfinite(sigma) & (sigma > 0)
    return r[mask], sigma[mask]


def gaussian_loglik(r: np.ndarray, sigma: np.ndarray) -> float:
    r, sigma = _valid(r, sigma)
    if len(r) == 0:
        return np.nan
    return float(
        -0.5 * len(r) * np.log(2 * np.pi)
        - np.sum(np.log(sigma))
        - 0.5 * np.sum((r / sigma) ** 2)
    )


def student_t_loglik(r: np.ndarray, sigma: np.ndarray, nu: float) -> float:
    r, sigma = _valid(r, sigma)
    if len(r) == 0 or nu <= 2:
        return np.nan
    n = len(r)
    return float(
        n * (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2)))
        - np.sum(np.log(sigma))
        - (nu + 1) / 2 * np.sum(np.log(1 + r ** 2 / ((nu - 2) * sigma ** 2)))
    )


def fit_nu_scalar(r: np.ndarray, sigma: np.ndarray) -> float:
    res = minimize_scalar(
        lambda nu: -student_t_loglik(r, sigma, nu),
        bounds=(2.05, 100.0), method='bounded',
    )
    return float(res.x)


def _aic(ll: float, k: int) -> float:
    return -2.0 * ll + 2.0 * k


def _bic(ll: float, k: int, n: int) -> float:
    return -2.0 * ll + np.log(n) * k


# ---------------------------------------------------------------------------
# Affine forecast functions
# ---------------------------------------------------------------------------

def _sigma_vol(a: float, b: float, x: np.ndarray) -> np.ndarray:
    return a + b * x


def _sigma_var(a: float, b: float, x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(a + b * x ** 2, 1e-16))


def _init_ab(r: np.ndarray, x: np.ndarray, space: str) -> list[float]:
    """OLS-based starting point for (a, b)."""
    y = np.abs(r) if space == 'vol' else r ** 2
    xp = x if space == 'vol' else x ** 2
    cov = np.cov(y, xp)
    b0 = max(cov[0, 1] / (cov[1, 1] + 1e-16), 1e-4)
    a0 = max(np.mean(y) - b0 * np.mean(xp), 1e-4)
    return [a0, b0]


def fit_affine(
    r: np.ndarray,
    x: np.ndarray,
    dist: str = 'N',
    space: str = 'vol',
) -> dict:
    """Fit a + b*x (vol) or sqrt(a + b*x^2) (var) by MLE on x >= 0 sample."""
    mask = np.isfinite(r) & np.isfinite(x) & (x >= 0)
    r_f, x_f = r[mask], x[mask]
    n = len(r_f)
    nan = np.nan
    if n < 5:
        return dict(a=nan, b=nan, nu=nan, ll=nan, n=0,
                    n_params=2 if dist == 'N' else 3)

    sig_fn = _sigma_vol if space == 'vol' else _sigma_var

    def neg_ll(params: np.ndarray) -> float:
        sigma = sig_fn(params[0], params[1], x_f)
        ll = (gaussian_loglik(r_f, sigma) if dist == 'N'
              else student_t_loglik(r_f, sigma, params[2]))
        return -ll if np.isfinite(ll) else 1e10

    ab0 = _init_ab(r_f, x_f, space)
    x0 = ab0 if dist == 'N' else ab0 + [8.0]
    bounds = [(1e-8, None), (1e-8, None)]
    if dist == 't':
        bounds.append((2.05, 100.0))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(neg_ll, x0, method='L-BFGS-B', bounds=bounds)

    a, b = res.x[0], res.x[1]
    nu = res.x[2] if dist == 't' else nan
    ll = (gaussian_loglik(r_f, sig_fn(a, b, x_f)) if dist == 'N'
          else student_t_loglik(r_f, sig_fn(a, b, x_f), nu))

    return dict(a=a, b=b, nu=nu, ll=ll, n=n,
                n_params=2 if dist == 'N' else 3)


# ---------------------------------------------------------------------------
# EWMA forecast + affine correction
# ---------------------------------------------------------------------------

def _ewma_startup(lam: float) -> int:
    """Number of obs to discard so initial value weight < 5 percent."""
    return max(21, int(np.ceil(np.log(0.05) / np.log(lam))))


def _compute_ewma(x_f: np.ndarray, lam: float, startup_n: int) -> np.ndarray:
    """EWMA of x_f initialized from mean of first startup_n values.

    Uses scipy lfilter for speed.  Returns full-length array; first
    startup_n values should be discarded by the caller.
    """
    init_mean = float(np.mean(x_f[:startup_n]))
    # IIR filter: y[n] = lam*y[n-1] + (1-lam)*x[n]
    # scipy lfilter state zi[0] = lam * prev_output
    zi = np.array([lam * init_mean])
    ewma, _ = lfilter([1.0 - lam], [1.0, -lam], x_f, zi=zi)
    return ewma


def fit_ewma_affine(
    r: np.ndarray,
    x: np.ndarray,
    dist: str = 'N',
    space: str = 'vol',
) -> dict:
    """Fit EWMA + affine correction by MLE.

    ewma_t = lam * ewma_{t-1} + (1-lam) * x_t
    Vol space: sigma_t = a + b * ewma_t
    Var space: sigma_t = sqrt(a + b * ewma_t^2)

    Startup period: max(21, ceil(log(0.05)/log(lam))) obs discarded.
    Params: (lam, a, b) Normal; (lam, a, b, nu) t.
    """
    mask = np.isfinite(r) & np.isfinite(x) & (x >= 0)
    r_f, x_f = r[mask], x[mask]
    n_total = len(r_f)
    nan = np.nan
    if n_total < 42:
        return dict(lam=nan, a=nan, b=nan, nu=nan, ll=nan, n=0,
                    n_params=3 if dist == 'N' else 4)

    sig_fn = _sigma_vol if space == 'vol' else _sigma_var

    def neg_ll(params: np.ndarray) -> float:
        lam, a, b = params[0], params[1], params[2]
        if not (0.5 < lam < 1.0) or a <= 0 or b <= 0:
            return 1e10
        startup_n = _ewma_startup(lam)
        if startup_n >= n_total - 5:
            return 1e10
        ewma = _compute_ewma(x_f, lam, startup_n)
        r_use = r_f[startup_n:]
        sigma = sig_fn(a, b, ewma[startup_n:])
        if dist == 'N':
            ll = gaussian_loglik(r_use, sigma)
        else:
            nu = params[3]
            ll = student_t_loglik(r_use, sigma, nu)
        return -ll if np.isfinite(ll) else 1e10

    ab0 = _init_ab(r_f, x_f, space)
    x0 = [0.94] + ab0 if dist == 'N' else [0.94] + ab0 + [8.0]
    bounds = [(0.5, 0.9999), (1e-8, None), (1e-8, None)]
    if dist == 't':
        bounds.append((2.05, 100.0))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(neg_ll, x0, method='L-BFGS-B', bounds=bounds)

    lam, a, b = res.x[0], res.x[1], res.x[2]
    nu = res.x[3] if dist == 't' else nan
    startup_n = _ewma_startup(lam)
    ewma = _compute_ewma(x_f, lam, startup_n)
    r_use = r_f[startup_n:]
    sigma = sig_fn(a, b, ewma[startup_n:])
    ll = (gaussian_loglik(r_use, sigma) if dist == 'N'
          else student_t_loglik(r_use, sigma, nu))
    n_use = len(r_use)

    return dict(lam=lam, a=a, b=b, nu=nu, ll=ll, n=n_use,
                n_params=3 if dist == 'N' else 4)


# ---------------------------------------------------------------------------
# GARCH fitting
# ---------------------------------------------------------------------------

def fit_garch_models(r_pct: pd.Series) -> dict:
    if not HAS_ARCH:
        return {}
    out = {}
    for dist, name in [('normal', 'GARCH-N'), ('t', 'GARCH-t')]:
        am = _arch_model(r_pct.dropna(), mean='Zero', vol='Garch', p=1, q=1, dist=dist)
        out[name] = am.fit(disp='off')
    return out


def _garch_nu(res) -> float:
    for key in ('nu', 'eta'):
        if key in res.params.index:
            return float(res.params[key])
    return np.nan


# ---------------------------------------------------------------------------
# Build comparison table
# ---------------------------------------------------------------------------

def _make_realized_row(
    n_raw: int,
    ll_n_raw: float, ll_t_raw: float, nu_raw: float,
    vN: dict, vT: dict, sN: dict, sT: dict,
    evN: dict, evT: dict, esN: dict, esT: dict,
) -> dict:
    nan = np.nan

    def lln(d): return d['ll'] / d['n'] if d['n'] > 0 else nan
    def aicf(d): return _aic(d['ll'], d['n_params']) if d['n'] > 0 else nan
    def bicf(d): return _bic(d['ll'], d['n_params'], d['n']) if d['n'] > 0 else nan

    return dict(
        n_raw=n_raw,
        n_aff=vN['n'],
        n_ewma=evN['n'],
        # --- Normal ---
        raw_N_ll_n=ll_n_raw / n_raw,
        raw_N_aic=_aic(ll_n_raw, 0), raw_N_bic=_bic(ll_n_raw, 0, n_raw),
        vol_N_a=vN['a'], vol_N_b=vN['b'],
        vol_N_ll_n=lln(vN), vol_N_aic=aicf(vN), vol_N_bic=bicf(vN),
        var_N_a=sN['a'], var_N_b=sN['b'],
        var_N_ll_n=lln(sN), var_N_aic=aicf(sN), var_N_bic=bicf(sN),
        ewma_vol_N_lam=evN['lam'], ewma_vol_N_a=evN['a'], ewma_vol_N_b=evN['b'],
        ewma_vol_N_ll_n=lln(evN), ewma_vol_N_aic=aicf(evN), ewma_vol_N_bic=bicf(evN),
        ewma_var_N_lam=esN['lam'], ewma_var_N_a=esN['a'], ewma_var_N_b=esN['b'],
        ewma_var_N_ll_n=lln(esN), ewma_var_N_aic=aicf(esN), ewma_var_N_bic=bicf(esN),
        # --- t ---
        raw_t_nu=nu_raw,
        raw_t_ll_n=ll_t_raw / n_raw,
        raw_t_aic=_aic(ll_t_raw, 1), raw_t_bic=_bic(ll_t_raw, 1, n_raw),
        vol_t_a=vT['a'], vol_t_b=vT['b'], vol_t_nu=vT['nu'],
        vol_t_ll_n=lln(vT), vol_t_aic=aicf(vT), vol_t_bic=bicf(vT),
        var_t_a=sT['a'], var_t_b=sT['b'], var_t_nu=sT['nu'],
        var_t_ll_n=lln(sT), var_t_aic=aicf(sT), var_t_bic=bicf(sT),
        ewma_vol_t_lam=evT['lam'], ewma_vol_t_a=evT['a'], ewma_vol_t_b=evT['b'], ewma_vol_t_nu=evT['nu'],
        ewma_vol_t_ll_n=lln(evT), ewma_vol_t_aic=aicf(evT), ewma_vol_t_bic=bicf(evT),
        ewma_var_t_lam=esT['lam'], ewma_var_t_a=esT['a'], ewma_var_t_b=esT['b'], ewma_var_t_nu=esT['nu'],
        ewma_var_t_ll_n=lln(esT), ewma_var_t_aic=aicf(esT), ewma_var_t_bic=bicf(esT),
    )


def build_comparison_table(
    daily: pd.DataFrame,
    vol_cols: list[str],
    garch_results: dict,
) -> pd.DataFrame:
    nan = np.nan
    rows: dict[str, dict] = {}

    # ---- GARCH (no affine or EWMA correction) -------------------------------
    for name, res in garch_results.items():
        cond_vol = res.conditional_volatility
        df = pd.DataFrame({'r': daily['ret_cc'], 'sigma': cond_vol}).dropna()
        r, sigma = df['r'].to_numpy(), df['sigma'].to_numpy()
        n = len(r)
        ll_n = gaussian_loglik(r, sigma)
        nu = _garch_nu(res) if name == 'GARCH-t' else fit_nu_scalar(r, sigma)
        ll_t = student_t_loglik(r, sigma, nu)
        k_n = GARCH_N_PARAMS if name == 'GARCH-N' else GARCH_T_PARAMS
        k_t = GARCH_T_PARAMS
        row = {k: nan for k in [
            'n_raw', 'n_aff', 'n_ewma',
            'raw_N_ll_n', 'raw_N_aic', 'raw_N_bic',
            'vol_N_a', 'vol_N_b', 'vol_N_ll_n', 'vol_N_aic', 'vol_N_bic',
            'var_N_a', 'var_N_b', 'var_N_ll_n', 'var_N_aic', 'var_N_bic',
            'ewma_vol_N_lam', 'ewma_vol_N_a', 'ewma_vol_N_b', 'ewma_vol_N_ll_n', 'ewma_vol_N_aic', 'ewma_vol_N_bic',
            'ewma_var_N_lam', 'ewma_var_N_a', 'ewma_var_N_b', 'ewma_var_N_ll_n', 'ewma_var_N_aic', 'ewma_var_N_bic',
            'raw_t_nu', 'raw_t_ll_n', 'raw_t_aic', 'raw_t_bic',
            'vol_t_a', 'vol_t_b', 'vol_t_nu', 'vol_t_ll_n', 'vol_t_aic', 'vol_t_bic',
            'var_t_a', 'var_t_b', 'var_t_nu', 'var_t_ll_n', 'var_t_aic', 'var_t_bic',
            'ewma_vol_t_lam', 'ewma_vol_t_a', 'ewma_vol_t_b', 'ewma_vol_t_nu', 'ewma_vol_t_ll_n', 'ewma_vol_t_aic', 'ewma_vol_t_bic',
            'ewma_var_t_lam', 'ewma_var_t_a', 'ewma_var_t_b', 'ewma_var_t_nu', 'ewma_var_t_ll_n', 'ewma_var_t_aic', 'ewma_var_t_bic',
        ]}
        row.update(
            n_raw=n,
            raw_N_ll_n=ll_n / n, raw_N_aic=_aic(ll_n, k_n), raw_N_bic=_bic(ll_n, k_n, n),
            raw_t_nu=nu, raw_t_ll_n=ll_t / n, raw_t_aic=_aic(ll_t, k_t), raw_t_bic=_bic(ll_t, k_t, n),
        )
        rows[name] = row

    # ---- Realized estimators ------------------------------------------------
    for col in vol_cols:
        if col not in daily.columns:
            continue
        label = clean_vol_label(col)
        x_daily = (daily[col] / np.sqrt(TRADING_DAYS)).shift(1)
        df = pd.DataFrame({'r': daily['ret_cc'], 'x': x_daily}).dropna()
        r_arr = df['r'].to_numpy()
        x_arr = df['x'].to_numpy()

        # Raw (x > 0 only)
        mask_pos = x_arr > 0
        r_raw, x_raw = r_arr[mask_pos], x_arr[mask_pos]
        n_raw = len(r_raw)
        if n_raw < 5:
            continue
        ll_n_raw = gaussian_loglik(r_raw, x_raw)
        nu_raw = fit_nu_scalar(r_raw, x_raw)
        ll_t_raw = student_t_loglik(r_raw, x_raw, nu_raw)

        # Affine (full x >= 0 sample)
        vN  = fit_affine(r_arr, x_arr, 'N', 'vol')
        vT  = fit_affine(r_arr, x_arr, 't', 'vol')
        sN  = fit_affine(r_arr, x_arr, 'N', 'var')
        sT  = fit_affine(r_arr, x_arr, 't', 'var')

        # EWMA-affine (full x >= 0 sample, startup discarded internally)
        evN = fit_ewma_affine(r_arr, x_arr, 'N', 'vol')
        evT = fit_ewma_affine(r_arr, x_arr, 't', 'vol')
        esN = fit_ewma_affine(r_arr, x_arr, 'N', 'var')
        esT = fit_ewma_affine(r_arr, x_arr, 't', 'var')

        rows[label] = _make_realized_row(
            n_raw, ll_n_raw, ll_t_raw, nu_raw,
            vN, vT, sN, sT, evN, evT, esN, esT,
        )

    return pd.DataFrame(rows).T.astype(float)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _fmt(x: float, w: int = 9, d: int = 3) -> str:
    return f"{x:{w}.{d}f}" if np.isfinite(x) else ' ' * (w - 2) + '--'


def print_ll_table(tbl: pd.DataFrame, dist: str) -> None:
    """Log-lik/obs for all forecast methods, sorted by EWMA-var column."""
    if dist == 'N':
        cols = ['n_raw', 'n_aff', 'n_ewma',
                'raw_N_ll_n', 'vol_N_ll_n', 'var_N_ll_n',
                'ewma_vol_N_ll_n', 'ewma_var_N_ll_n']
        sort_col = 'ewma_var_N_ll_n'
    else:
        cols = ['n_raw', 'n_aff', 'n_ewma',
                'raw_t_ll_n', 'vol_t_ll_n', 'var_t_ll_n',
                'ewma_vol_t_ll_n', 'ewma_var_t_ll_n']
        sort_col = 'ewma_var_t_ll_n'

    sub = tbl[cols].sort_values(sort_col, ascending=False)
    hdr = (f"{'':25s} {'n_raw':>6} {'n_aff':>6} {'n_ewma':>6}"
           f"  {'raw':>9} {'vol-aff':>9} {'var-aff':>9}"
           f"  {'ewma-vol':>9} {'ewma-var':>9}")
    print(hdr)
    for idx, row in sub.iterrows():
        nr   = int(row.iloc[0]) if np.isfinite(row.iloc[0]) else 0
        na   = f"{int(row.iloc[1]):>6}" if np.isfinite(row.iloc[1]) else '    --'
        ne   = f"{int(row.iloc[2]):>6}" if np.isfinite(row.iloc[2]) else '    --'
        vals = '  '.join(_fmt(row.iloc[i]) for i in range(3, 8))
        print(f"  {idx:25s} {nr:>6} {na} {ne}  {vals}")


def print_coef_table(tbl: pd.DataFrame, space: str) -> None:
    """Print (a, b[, nu]) for affine and (lam, a, b[, nu]) for EWMA-affine."""
    pref_vol = 'vol' if space == 'vol' else 'var'

    cols_N   = [f'{pref_vol}_N_a',       f'{pref_vol}_N_b']
    cols_t   = [f'{pref_vol}_t_a',       f'{pref_vol}_t_b',  f'{pref_vol}_t_nu']
    cols_eN  = [f'ewma_{pref_vol}_N_lam', f'ewma_{pref_vol}_N_a', f'ewma_{pref_vol}_N_b']
    cols_et  = [f'ewma_{pref_vol}_t_lam', f'ewma_{pref_vol}_t_a', f'ewma_{pref_vol}_t_b', f'ewma_{pref_vol}_t_nu']

    hdr  = (f"{'':25s}  {'-- Affine Normal --':>19}    {'-- Affine t --':>28}"
            f"    {'-- EWMA-Affine Normal --':>28}    {'-- EWMA-Affine t --':>38}")
    hdr2 = (f"{'':25s}  {'a':>9} {'b':>9}    {'a':>9} {'b':>9} {'nu':>9}"
            f"    {'lam':>9} {'a':>9} {'b':>9}    {'lam':>9} {'a':>9} {'b':>9} {'nu':>9}")
    print(hdr)
    print(hdr2)

    sort_col = cols_eN[0]  # sort by EWMA lambda
    sub = tbl.dropna(subset=[sort_col]).sort_values(sort_col, ascending=False)
    for idx, row in sub.iterrows():
        aN, bN = _fmt(row[cols_N[0]]), _fmt(row[cols_N[1]])
        at, bt, nut = _fmt(row[cols_t[0]]), _fmt(row[cols_t[1]]), _fmt(row[cols_t[2]])
        eNl, eNa, eNb = _fmt(row[cols_eN[0]]), _fmt(row[cols_eN[1]]), _fmt(row[cols_eN[2]])
        etl, eta, etb, etnu = (_fmt(row[cols_et[0]]), _fmt(row[cols_et[1]]),
                                _fmt(row[cols_et[2]]), _fmt(row[cols_et[3]]))
        print(f"  {idx:25s}  {aN} {bN}    {at} {bt} {nut}"
              f"    {eNl} {eNa} {eNb}    {etl} {eta} {etb} {etnu}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare vol estimators and GARCH(1,1) on return log-likelihood "
            "using raw lag-1, affine, and EWMA-affine forecasts."
        )
    )
    parser.add_argument("csv_file", help="path to intraday csv file")
    args = parser.parse_args()

    need_intraday = bool(set(ALL_VOL_COLS) & INTRADAY_VOL_COLS)
    daily0 = add_adjustment_factors(
        build_daily_table(read_intraday_csv(args.csv_file),
                          compute_intraday=need_intraday)
    )
    print("data file:", args.csv_file)
    daily = compute_daily_vol_measures(daily0)

    if 'ret_cc' not in daily.columns:
        c = daily['day_close_adj']
        daily['ret_cc'] = RETURN_SCALING * np.log(c / c.shift(1))

    pd.set_option('display.width', 300)

    if HAS_ARCH:
        print("\nFitting GARCH(1,1)-N and GARCH(1,1)-t ...")
        garch_results = fit_garch_models(daily['ret_cc'])
    else:
        print("\nWarning: arch package not found -- GARCH models skipped.")
        garch_results = {}

    print("Fitting affine and EWMA-affine corrections for all estimators ...")
    tbl = build_comparison_table(daily, ALL_VOL_COLS, garch_results)

    print(
        "\nVol estimator likelihood comparison  (LogLik/obs, higher = better)\n"
        "Raw: x > 0 sample only.  Affine/EWMA: full x >= 0 sample (n_aff).\n"
        "EWMA: startup discarded so initial weight < 5 pct  (n_ewma <= n_aff).\n"
        "Params -- raw: 0/1(nu)  affine: 2(N)/3(t)  ewma-affine: 3(N)/4(t)"
        "  GARCH-N: 3  GARCH-t: 4"
    )

    print("\n--- Normal distribution ---\n")
    print_ll_table(tbl, 'N')

    print("\n--- Student-t distribution ---\n")
    print_ll_table(tbl, 't')

    print("\n--- Coefficients: vol space  (sigma = a + b*x  or  a + b*ewma) ---\n")
    print_coef_table(tbl, 'vol')

    print("\n--- Coefficients: var space  (sigma = sqrt(a + b*x^2)  or  sqrt(a + b*ewma^2)) ---\n")
    print_coef_table(tbl, 'var')


if __name__ == '__main__':
    import time
    t0 = time.time()
    main()
    print('\ntime elapsed (s):', '%0.2f' % (time.time() - t0))
