"""
xintraday_sv.py

Realized stochastic volatility model with leverage, estimated by quasi-ML
via the Kalman filter.

Model
-----
State: h_t = log daily variance (latent)

Observations (two per day):
  y1_t = ln(r_t^2) + 1.2704       ~ h_t + N(0, pi^2/2)         [quasi-ML]
  y2_t = ln(RV_t)                  ~ alpha + h_t + N(0, sig_xi^2)

  r_t  = close-to-close return (overnight + intraday combined)
  RV_t = realized variance from 5-min open-to-close returns
  1.2704 = -E[ln(chi^2_1)] corrects the mean of log(eps^2)
  alpha  = log(intraday fraction of total variance); estimated freely
  pi^2/2 = Var[ln(chi^2_1)] is fixed (quasi-ML approximation)

Transition (leverage via r_t as predetermined input):
  h_{t+1} = (1-phi)*mu + phi*h_t + rho_lev*r_t + w_t
  w_t ~ N(0, sig_eta^2)

  rho_lev < 0: negative return today -> higher vol tomorrow (leverage)

Parameters: phi, mu, sig_eta, sig_xi, alpha, rho_lev

Quasi-ML means we approximate ln(eps_t^2) as Gaussian. This loses some
efficiency relative to MCMC but is fast and gives consistent estimates.
"""

from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.mlemodel import MLEModel

from io_intraday import read_intraday_csv
from adjust import add_adjustment_factors, build_daily_table
from vol_estimators import compute_daily_vol_measures, TRADING_DAYS, RETURN_SCALING
from report import clean_vol_label

# E[ln(chi^2_1)] = digamma(0.5) + ln(2) ~ -1.2704
CHI2_MEAN = -1.2704
# Var[ln(chi^2_1)] = pi^2/2
SIGMA1_SQ = np.pi ** 2 / 2


# ---------------------------------------------------------------------------
# State space model
# ---------------------------------------------------------------------------

class RealizedSVLeverage(MLEModel):
    """
    Realized SV with leverage, quasi-ML via Kalman filter.

    State vector: [h_t]  (scalar log-variance)

    Observation equations:
      y1_t = h_t + u1_t,            u1_t ~ N(0, pi^2/2)   [fixed]
      y2_t = alpha + h_t + u2_t,    u2_t ~ N(0, sig_xi^2)

    Transition:
      h_{t+1} = c_t + phi*h_t + w_t,   w_t ~ N(0, sig_eta^2)
      c_t = (1-phi)*mu + rho_lev*r_t    (time-varying, leverage)
    """

    param_names = ['phi', 'mu', 'sig_eta', 'sig_xi', 'alpha', 'rho_lev']

    def __init__(self, r: np.ndarray, rv: np.ndarray, **kwargs):
        """
        r  : close-to-close returns, shape (T,), in RETURN_SCALING units
        rv : intraday realized variance, shape (T,), same squared units
             NaN on days without intraday data
        """
        self._r = r.copy()

        # y1: log-squared return, mean-corrected
        y1 = np.log(np.where(r ** 2 > 1e-12, r ** 2, 1e-12)) - CHI2_MEAN

        # y2: log realized variance (NaN -> missing, handled by Kalman filter)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y2 = np.where(rv > 1e-12, np.log(rv), np.nan)

        endog = np.column_stack([y1, y2])  # (T, 2)

        super().__init__(endog, k_states=1, k_posdef=1, **kwargs)

        # Fixed design matrix Z = [[1],[1]]
        self['design'] = np.array([[1.0], [1.0]])

        # Selection matrix R = [[1]]
        self['selection'] = np.array([[1.0]])

        # Time-varying state intercept (leverage): initialise to zero
        self['state_intercept'] = np.zeros((1, self.nobs))

        # Approximate diffuse initialisation (large prior variance)
        self.initialize_approximate_diffuse(variance=1e6)

    # ---- Parameter transformations ----------------------------------------

    @property
    def start_params(self) -> np.ndarray:
        # mu0: log of average squared return
        mu0 = float(np.nanmean(np.log(np.maximum(self._r ** 2, 1e-12))))
        return np.array([0.95, mu0, 0.15, 0.50, -0.30, -0.05])

    def transform_params(self, params: np.ndarray) -> np.ndarray:
        out = params.copy()
        out[0] = np.tanh(params[0])       # phi in (-1, 1)
        out[2] = np.exp(params[2])        # sig_eta > 0
        out[3] = np.exp(params[3])        # sig_xi  > 0
        return out

    def untransform_params(self, params: np.ndarray) -> np.ndarray:
        out = params.copy()
        out[0] = np.arctanh(np.clip(params[0], -0.9999, 0.9999))
        out[2] = np.log(max(params[2], 1e-10))
        out[3] = np.log(max(params[3], 1e-10))
        return out

    # ---- Update Kalman filter matrices ------------------------------------

    def update(self, params: np.ndarray, **kwargs):
        params = super().update(params, **kwargs)
        phi, mu, sig_eta, sig_xi, alpha, rho_lev = params

        # Transition matrix phi
        self['transition', 0, 0] = phi

        # State noise covariance
        self['state_cov', 0, 0] = sig_eta ** 2

        # Observation intercept d = [0, alpha]'
        self['obs_intercept'] = np.array([[0.0], [alpha]])

        # Observation noise covariance (y1 noise fixed; y2 noise estimated)
        self['obs_cov'] = np.array([
            [SIGMA1_SQ, 0.0],
            [0.0,       sig_xi ** 2],
        ])

        # Time-varying state intercept: c_t = (1-phi)*mu + rho_lev*r_t
        c_t = (1.0 - phi) * mu + rho_lev * self._r
        self['state_intercept'] = c_t.reshape(1, -1)  # (1, nobs)


# ---------------------------------------------------------------------------
# Fitting and reporting
# ---------------------------------------------------------------------------

def fit_sv(r: np.ndarray, rv: np.ndarray) -> tuple:
    """Fit RealizedSVLeverage. Returns (model, result)."""
    mod = RealizedSVLeverage(r, rv)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = mod.fit(disp=False, maxiter=200)
    return mod, res


def print_params(res) -> None:
    """Print parameter table with estimates, SEs, t-stats, p-values."""
    tbl = pd.DataFrame({
        'param':    res.params,
        'std err':  res.bse,
        't stat':   res.tvalues,
        'p-value':  res.pvalues,
    }, index=res.model.param_names)
    print(tbl.to_string(float_format=lambda x: f"{x:10.4f}"))


def smoothed_vol_table(res, index: pd.Index) -> pd.DataFrame:
    """Return DataFrame with smoothed log-vol and annualised vol."""
    smoothed = res.smoother_results
    h_smooth = smoothed.smoothed_state[0]            # shape (nobs,)
    h_var    = smoothed.smoothed_state_cov[0, 0]     # shape (nobs,)
    h_se     = np.sqrt(np.maximum(h_var, 0))

    # Annualised vol: exp(h_t/2) * sqrt(252), h_t in log(pct^2) units
    vol_ann  = np.exp(h_smooth / 2) * np.sqrt(TRADING_DAYS)

    return pd.DataFrame({
        'h_smooth':   h_smooth,
        'h_se':       h_se,
        'vol_ann':    vol_ann,
    }, index=index)


def compare_with_realized(sv_tbl: pd.DataFrame, daily: pd.DataFrame,
                           vol_cols: list[str]) -> None:
    """Correlate smoothed SV vol with realized estimators."""
    sv_vol = sv_tbl['vol_ann']
    rows = {}
    for col in vol_cols:
        if col not in daily.columns:
            continue
        label = clean_vol_label(col)
        rv_col = daily[col]
        both = pd.concat([sv_vol, rv_col], axis=1).dropna()
        if len(both) < 10:
            continue
        corr = both.iloc[:, 0].corr(both.iloc[:, 1])
        ratio = (both.iloc[:, 1] / both.iloc[:, 0]).median()
        rows[label] = {'corr(SV, realized)': corr,
                       'median ratio realized/SV': ratio}
    tbl = pd.DataFrame(rows).T.sort_values('corr(SV, realized)', ascending=False)
    print(tbl.to_string(float_format=lambda x: f"{x:8.4f}"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit realized SV model with leverage (quasi-ML) to daily returns "
            "and intraday realized variance."
        )
    )
    parser.add_argument("csv_file", help="path to intraday csv file")
    parser.add_argument("--head", type=int, default=20,
                        help="rows of smoothed vol table to print (default 20)")
    parser.add_argument("--no-compare", action="store_true",
                        help="skip correlation comparison with realized estimators")
    parser.add_argument("--adjust-periodicity", action="store_true",
                        help="divide bar returns by intraday periodicity factors "
                             "before computing realized variance")
    _RV_CHOICES = [
        "intraday_rv", "intraday_realized_range", "intraday_bv",
        "intraday_medrv", "intraday_rk", "intraday_subsampled_rv", "intraday_tsrv",
    ]
    parser.add_argument(
        "--rv-measure", default="intraday_rv", choices=_RV_CHOICES,
        metavar="MEASURE",
        help=(
            "intraday column to use as the realized variance observation y2. "
            f"Choices: {', '.join(_RV_CHOICES)}. Default: intraday_rv"
        ),
    )
    args = parser.parse_args()

    # ---- Load data --------------------------------------------------------
    daily0 = add_adjustment_factors(
        build_daily_table(
            read_intraday_csv(args.csv_file),
            compute_intraday=True,
            adjust_periodicity=args.adjust_periodicity,
        )
    )
    if args.adjust_periodicity:
        print("Periodicity adjustment: ON")
    print("RV measure (y2):", args.rv_measure)
    print("data file:", args.csv_file)
    daily = compute_daily_vol_measures(daily0)

    # Ensure ret_cc exists
    if 'ret_cc' not in daily.columns:
        c = daily['day_close_adj']
        daily['ret_cc'] = RETURN_SCALING * np.log(c / c.shift(1))

    # Align series: drop rows where return or RV is NaN
    rv_col = args.rv_measure
    if rv_col not in daily0.columns:
        raise ValueError(f"Column '{rv_col}' not found in daily table. "
                         "Ensure compute_intraday=True.")
    data = pd.DataFrame({
        'r':  daily['ret_cc'],
        'rv': daily0[rv_col],
    }).dropna()

    r  = data['r'].to_numpy()
    rv = data['rv'].to_numpy()
    T  = len(r)
    print(f"Sample: {data.index[0]} to {data.index[-1]},  T = {T} days")

    pd.set_option('display.width', 120)
    pd.set_option('display.float_format', '{:.4f}'.format)

    # ---- Fit model --------------------------------------------------------
    print("\nFitting realized SV model with leverage (quasi-ML) ...")
    mod, res = fit_sv(r, rv)

    # ---- Results ----------------------------------------------------------
    phi, mu, sig_eta, sig_xi, alpha, rho_lev = res.params

    print(f"\nLog-likelihood : {res.llf:.2f}")
    print(f"AIC            : {res.aic:.2f}")
    print(f"BIC            : {res.bic:.2f}")
    print(f"Observations   : {T}")

    print("\nParameter estimates\n")
    print_params(res)

    # Derived quantities
    h_bar    = mu                                         # unconditional log-var
    vol_lr   = float(np.exp(mu / 2) * np.sqrt(TRADING_DAYS))  # long-run ann vol
    half_life = np.log(0.5) / np.log(abs(phi)) if abs(phi) < 1 else np.inf

    print(f"\nDerived quantities:")
    print(f"  Long-run log-variance (mu)    : {mu:.4f}")
    print(f"  Long-run annualised vol       : {vol_lr:.2f} pct")
    print(f"  Persistence (phi)             : {phi:.4f}")
    print(f"  Vol half-life                 : {half_life:.1f} days")
    print(f"  Vol-of-vol (sig_eta)          : {sig_eta:.4f}")
    print(f"  RV measurement noise (sig_xi) : {sig_xi:.4f}")
    print(f"  Overnight offset (alpha)      : {alpha:.4f}  "
          f"(intraday frac ~ {100*np.exp(alpha):.1f} pct of total var)")
    print(f"  Leverage (rho_lev)            : {rho_lev:.4f}")

    # ---- Smoothed volatility ----------------------------------------------
    sv_tbl = smoothed_vol_table(res, data.index)

    print(f"\nSmoothed log-vol and annualised vol (first {args.head} rows)\n")
    print(sv_tbl.head(args.head).to_string(
        float_format=lambda x: f"{x:.4f}"))

    summary = sv_tbl['vol_ann'].describe()
    print(f"\nSmoothed annualised vol summary (pct):\n{summary.to_string(float_format=lambda x: f'{x:.2f}')}")

    # ---- Comparison with realized estimators ------------------------------
    if not args.no_compare:
        vol_cols = [
            'vol_cc_ann', 'vol_intraday_rv_ann', 'vol_bv_ann', 'vol_medrv_ann',
            'vol_rsv_pos_ann', 'vol_rsv_neg_ann', 'vol_realized_range_ann',
            'vol_parkinson_ann', 'vol_gk_ann', 'vol_rs_ann', 'vol_yz_ann',
        ]
        # Re-align daily to the same index as data
        daily_aligned = daily.loc[data.index]
        sv_aligned = sv_tbl.loc[data.index]

        print("\nCorrelation of smoothed SV vol with realized estimators\n")
        compare_with_realized(sv_aligned, daily_aligned, vol_cols)


if __name__ == '__main__':
    import time
    t0 = time.time()
    main()
    print('\ntime elapsed (s):', '%0.2f' % (time.time() - t0))
