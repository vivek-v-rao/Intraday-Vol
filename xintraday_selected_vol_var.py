"""
Like xintraday_vol_var.py but only computes and analyses the volatility
measures listed in selected_vol_cols.  Measures not in that list are never
computed, so the intraday realized-measures pass is skipped entirely when
none of those estimators are selected.

Usage
-----
Edit selected_vol_cols below, or pass clean labels on the command line:

    python xintraday_selected_vol_var.py SPY.csv --vol-measures close-to-close intraday_rv

Run with --list-measures to print all available measure names and exit.
"""

from __future__ import annotations
import argparse
import sys
import numpy as np
import pandas as pd
from io_intraday import read_intraday_csv
from adjust import add_adjustment_factors, build_daily_table
from vol_estimators import compute_daily_vol_measures, INTRADAY_VOL_COLS
from report import ALL_VOL_COLS, clean_vol_label, label_to_col
from xintraday_vol import print_results
from vector_autoreg import (
    companion_matrix, spectral_radius,
    build_regressors, build_regressors_single, forward_endog,
    fit_ols, fit_nnls_var, coef_to_lag_list, n_negative_lag_coefs,
    print_coef_comparison, print_rmse_comparison,
    print_restricted_coefs, print_restricted_rmse_tables,
    print_ic_comparison,
)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute and analyse selected daily volatility measures, "
            "then fit OLS and/or non-negative VAR models to them."
        )
    )
    parser.add_argument("csv_file", nargs="?",
                        help="path to intraday csv file")
    parser.add_argument("--list-measures", action="store_true",
                        help="print available measure names and exit")
    parser.add_argument("--vol-measures", nargs="+", metavar="LABEL",
                        help="clean labels of measures to use, e.g. close-to-close intraday_rv"
                             " (overrides selected_vol_cols in the script)")
    parser.add_argument("--nlags", type=int, default=20,
                        help="number of autocorrelation / lead-lag lags")
    parser.add_argument("--head", type=int, default=10,
                        help="rows to print from the daily measures table")
    parser.add_argument("--print-daily", action="store_true",
                        help="print the daily volatility measures table")
    parser.add_argument("--nlags-var", type=int, default=None,
                        help="VAR lag order (overrides nlags_var in the script)")
    parser.add_argument("--ols-var", default=True,
                        action=argparse.BooleanOptionalAction,
                        help="fit full unrestricted OLS VAR (default: on)")
    parser.add_argument("--nnls-var", default=True,
                        action=argparse.BooleanOptionalAction,
                        help="fit full non-negative NNLS VAR (default: on)")
    parser.add_argument("--ols-var-restr", default=True,
                        action=argparse.BooleanOptionalAction,
                        help="fit restricted OLS VAR, one predictor at a time (default: on)")
    parser.add_argument("--nnls-var-restr", default=True,
                        action=argparse.BooleanOptionalAction,
                        help="fit restricted NNLS VAR, one predictor at a time (default: on)")
    return parser.parse_args()


def resolve_vol_cols(labels: list[str]) -> list[str]:
    """Convert clean labels to internal column names, erroring on unknowns."""
    cols = []
    for lab in labels:
        col = label_to_col(lab)
        if col is None:
            sys.exit(
                f"Unknown measure '{lab}'. "
                f"Run with --list-measures to see available names."
            )
        cols.append(col)
    return cols


# ---------------------------------------------------------------------------
# VAR fit and print  (same logic as xintraday_vol_var.py)
# ---------------------------------------------------------------------------

def fit_and_print_var(
    daily: pd.DataFrame,
    var_cols: list[str],
    p: int,
    forward_horizons: list[int],
    fit_ols_var: bool,
    fit_nnls_var_: bool,
    fit_ols_var_restr: bool,
    fit_nnls_var_restr: bool,
) -> None:
    if not any([fit_ols_var, fit_nnls_var_, fit_ols_var_restr, fit_nnls_var_restr]):
        return

    var_labels = [clean_vol_label(c) for c in var_cols]
    Y = daily[var_cols].dropna().values
    T, k = Y.shape

    _, exog_full = build_regressors(Y, p)
    exog_single = [build_regressors_single(Y, p, j)[1] for j in range(k)]

    print(f"\nVAR({p}) fit to {k} volatility measures, T={T} obs")

    for h in forward_horizons:
        endog_h = forward_endog(Y, p, h)
        n_h = len(endog_h)
        exog_f_h = exog_full[:n_h]

        print(f"\n{'='*70}")
        print(f"Forward horizon: {h} day{'s' if h > 1 else ''}")
        print(f"{'='*70}")

        full_models: dict[str, np.ndarray] = {}
        if fit_ols_var or fit_nnls_var_:
            if fit_ols_var:
                full_models["OLS"] = fit_ols(endog_h, exog_f_h)
            if fit_nnls_var_:
                full_models["NNLS"] = fit_nnls_var(endog_h, exog_f_h)

            print("\nFull VAR")
            for name, coef in full_models.items():
                lag_list = coef_to_lag_list(coef, k, p)
                sr = spectral_radius(companion_matrix(lag_list))
                n_neg = n_negative_lag_coefs(coef)
                print(f"  {name}: spectral radius={sr:.4f}  negative lag coefs={n_neg}")

            print("\nFull VAR coefficients\n")
            print_coef_comparison(full_models, var_labels, p)
            print("\nFull VAR in-sample RMSE by equation\n")
            print_rmse_comparison(endog_h, exog_f_h, full_models, var_labels)

        if fit_ols_var_restr or fit_nnls_var_restr:
            restr_rmse: dict[str, np.ndarray] = {}
            if fit_ols_var_restr:
                restr_rmse["OLS"] = np.zeros((k, k))
            if fit_nnls_var_restr:
                restr_rmse["NNLS"] = np.zeros((k, k))

            print("\nRestricted VAR coefficients (one predictor at a time)\n")
            for j, pred_label in enumerate(var_labels):
                exog_j_h = exog_single[j][:n_h]
                ols_coef_j  = fit_ols(endog_h, exog_j_h)      if fit_ols_var_restr  else None
                nnls_coef_j = fit_nnls_var(endog_h, exog_j_h) if fit_nnls_var_restr else None
                if fit_ols_var_restr:
                    resid = endog_h - exog_j_h @ ols_coef_j
                    restr_rmse["OLS"][j] = np.sqrt((resid ** 2).mean(axis=0))
                if fit_nnls_var_restr:
                    resid = endog_h - exog_j_h @ nnls_coef_j
                    restr_rmse["NNLS"][j] = np.sqrt((resid ** 2).mean(axis=0))
                print_restricted_coefs(ols_coef_j, nnls_coef_j, pred_label, var_labels, p)

            full_rmse: dict[str, np.ndarray] = {
                name: np.sqrt(((endog_h - exog_f_h @ coef) ** 2).mean(axis=0))
                for name, coef in full_models.items()
            }
            print_restricted_rmse_tables(restr_rmse, full_rmse, var_labels)

            print("\nInformation criteria: full VAR vs best single-predictor restricted VAR")
            print_ic_comparison(endog_h, exog_f_h, full_models, restr_rmse, var_labels, p)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.list_measures:
        print("Available volatility measures (use these with --vol-measures):\n")
        for col in ALL_VOL_COLS:
            print(f"  {clean_vol_label(col)}")
        return

    if args.csv_file is None:
        sys.exit("error: csv_file is required (or use --list-measures)")

    # ---- Select which measures to compute ----------------------------------
    # Edit this list to choose measures; --vol-measures on the CLI overrides it.
    selected_vol_cols: list[str] = [
        "vol_cc_ann",
        "vol_intraday_rv_ann",
        "vol_rsv_pos_ann",
        "vol_rsv_neg_ann",
        "vol_subsampled_rv_ann",
        "vol_tsrv_ann",
        "vol_rk_ann",
        "vol_parkinson_ann",
        "vol_gk_ann",
        "vol_rs_ann",
        "vol_yz_ann",
    ]

    if args.vol_measures:
        selected_vol_cols = resolve_vol_cols(args.vol_measures)

    # Validate all selected cols are known
    unknown = set(selected_vol_cols) - set(ALL_VOL_COLS)
    if unknown:
        sys.exit(f"Unknown column(s): {unknown}")

    need_intraday = bool(set(selected_vol_cols) & INTRADAY_VOL_COLS)

    # ---- Load and compute --------------------------------------------------
    daily0 = add_adjustment_factors(
        build_daily_table(read_intraday_csv(args.csv_file),
                          compute_intraday=need_intraday)
    )
    print("data file:", args.csv_file)
    print("selected measures:", ", ".join(clean_vol_label(c) for c in selected_vol_cols))
    daily = compute_daily_vol_measures(daily0, selected_cols=set(selected_vol_cols))

    # Lag-correlation target cols: intersection of desired targets and selected
    lag_target_cols = [c for c in ["vol_cc_ann", "vol_intraday_rv_ann"]
                       if c in selected_vol_cols]
    forward_horizons = np.array([1, 5, 21])
    nlags_var = 5
    if args.nlags_var is not None:
        nlags_var = args.nlags_var

    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.float_format", "{:.6f}".format)

    print_results(
        daily,
        selected_vol_cols,
        nlags=args.nlags,
        head=args.head,
        print_daily_measures=args.print_daily,
        lag_target_cols=lag_target_cols,
        forward_horizons=forward_horizons,
    )

    fit_and_print_var(
        daily,
        var_cols=selected_vol_cols,
        p=nlags_var,
        forward_horizons=list(forward_horizons),
        fit_ols_var=args.ols_var,
        fit_nnls_var_=args.nnls_var,
        fit_ols_var_restr=args.ols_var_restr,
        fit_nnls_var_restr=args.nnls_var_restr,
    )


if __name__ == "__main__":
    import time
    t0 = time.time()
    main()
    print("\ntime elapsed (s):", "%0.2f" % (time.time() - t0))
