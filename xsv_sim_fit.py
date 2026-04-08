"""
xsv_sim_fit.py

Simulate from the realized SV model with leverage, fit it, and compare
estimated parameters with the true values.

The simulation matches the model equations exactly:

  h_{t+1} = (1-phi)*mu + phi*h_t + rho_lev*r_t + w_t,  w_t ~ N(0, sig_eta^2)
  r_t      ~ N(0, exp(h_t))                              [close-to-close]
  log_rv_t  = alpha + h_t + xi_t,   xi_t ~ N(0, sig_xi^2)  [log realized var]

so that the fitted model sees exactly the data it assumes.

Usage
-----
  python xsv_sim_fit.py                          # T=2000, default params
  python xsv_sim_fit.py --T 500                 # smaller sample
  python xsv_sim_fit.py --phi 0.95 --rho-lev -0.10 --seed 7
  python xsv_sim_fit.py --T 2000 --rho-lev 0.0  # no leverage
"""

from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd
from xintraday_sv import RealizedSVLeverage

TRADING_DAYS = 252.0


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate(
    T: int,
    phi: float,
    mu: float,
    sig_eta: float,
    sig_xi: float,
    alpha: float,
    rho_lev: float,
    seed: int,
    burnin: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (r_cc, rv) arrays of length T simulated from the SV model."""
    rng = np.random.default_rng(seed)

    # Clip h to avoid overflow from the leverage term (rho_lev*r_t has variance
    # proportional to exp(h_t), which can explode on long simulations).
    # Use +/- 8 stationary standard deviations as bounds.
    h_std = sig_eta / np.sqrt(max(1.0 - phi ** 2, 1e-6))
    h_lo, h_hi = mu - 8.0 * h_std, mu + 8.0 * h_std

    h = float(mu)
    r_store  = np.zeros(T)
    rv_store = np.zeros(T)

    for t in range(T + burnin):
        var_t  = np.exp(h)
        r_t    = rng.normal(0.0, np.sqrt(var_t))
        xi_t   = rng.normal(0.0, sig_xi)
        log_rv = alpha + h + xi_t
        w_t    = rng.normal(0.0, sig_eta)
        h_new  = (1.0 - phi) * mu + phi * h + rho_lev * r_t + w_t
        h      = float(np.clip(h_new, h_lo, h_hi))

        if t >= burnin:
            idx = t - burnin
            r_store[idx]  = r_t
            rv_store[idx] = np.exp(log_rv)

    return r_store, rv_store


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def fit(r: np.ndarray, rv: np.ndarray):
    """Fit RealizedSVLeverage. Returns statsmodels result object."""
    mod = RealizedSVLeverage(r, rv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mod.fit(disp=False, maxiter=300)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_comparison(res, true_params: dict) -> None:
    """Print true vs estimated parameters with standard errors and bias t-stats."""
    param_names = RealizedSVLeverage.param_names
    true_vals   = [true_params[n] for n in param_names]
    fitted_vals = list(res.params)
    se_vals     = list(res.bse)

    col_w = 12
    hdr = (f"{'':16}"
           f"{'true':>{col_w}}"
           f"{'fitted':>{col_w}}"
           f"{'std err':>{col_w}}"
           f"{'(fit-true)/se':>{col_w}}")
    print(hdr)
    print("-" * len(hdr))

    for name, tv, est, se in zip(param_names, true_vals, fitted_vals, se_vals):
        bias_t = (est - tv) / se if se > 0 else float("nan")
        print(f"  {name:<14}"
              f"{tv:{col_w}.4f}"
              f"{est:{col_w}.4f}"
              f"{se:{col_w}.4f}"
              f"{bias_t:{col_w}.2f}")

    phi_t = true_params["phi"]
    mu_t  = true_params["mu"]
    phi_f, mu_f = res.params[0], res.params[1]
    print()
    print("Derived quantities:")
    print(f"  {'':16}{'true':>{col_w}}{'fitted':>{col_w}}")
    print(f"  {'long-run vol':<16}"
          f"{np.exp(mu_t/2)*np.sqrt(TRADING_DAYS):{col_w}.2f}"
          f"{np.exp(mu_f/2)*np.sqrt(TRADING_DAYS):{col_w}.2f}")
    hl_true   = np.log(0.5) / np.log(abs(phi_t)) if abs(phi_t) < 1 else np.inf
    hl_fitted = np.log(0.5) / np.log(abs(phi_f)) if abs(phi_f) < 1 else np.inf
    print(f"  {'half-life (days)':<16}{hl_true:{col_w}.1f}{hl_fitted:{col_w}.1f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate SV model, fit it, compare true vs estimated params."
    )
    parser.add_argument("--T",       type=int,   default=2000,  help="trading days (default 2000)")
    parser.add_argument("--burnin",  type=int,   default=500,   help="burn-in days (default 500)")
    parser.add_argument("--seed",    type=int,   default=42,    help="RNG seed (default 42)")
    parser.add_argument("--phi",     type=float, default=0.89,  help="persistence (default 0.89)")
    parser.add_argument("--mu",      type=float, default=-0.66, help="long-run log-var (default -0.66)")
    parser.add_argument("--sig-eta", type=float, default=0.22,  help="vol-of-vol (default 0.22)")
    parser.add_argument("--sig-xi",  type=float, default=0.20,  help="RV measurement noise (default 0.20)")
    parser.add_argument("--alpha",   type=float, default=-0.46, help="log intraday fraction (default -0.46)")
    parser.add_argument("--rho-lev", type=float, default=-0.24, help="leverage (default -0.24)")
    args = parser.parse_args()

    true_params = {
        "phi":     args.phi,
        "mu":      args.mu,
        "sig_eta": args.sig_eta,
        "sig_xi":  args.sig_xi,
        "alpha":   args.alpha,
        "rho_lev": args.rho_lev,
    }

    pd.set_option("display.width", 120)

    print(f"T={args.T}  burnin={args.burnin}  seed={args.seed}\n")

    # ---- Simulate ---------------------------------------------------------
    r, rv = simulate(
        T=args.T,
        phi=args.phi,
        mu=args.mu,
        sig_eta=args.sig_eta,
        sig_xi=args.sig_xi,
        alpha=args.alpha,
        rho_lev=args.rho_lev,
        seed=args.seed,
        burnin=args.burnin,
    )

    vol_ann = float(np.std(r) * np.sqrt(TRADING_DAYS))
    print(f"Simulated: r_cc std={np.std(r):.4f} pct  (ann {vol_ann:.2f} pct)"
          f"  mean(rv)={np.mean(rv):.4f} pct^2\n")

    # ---- Fit --------------------------------------------------------------
    print("Fitting ...")
    res = fit(r, rv)
    print(f"Log-likelihood: {res.llf:.2f}   AIC: {res.aic:.2f}   T: {len(r)}\n")

    # ---- Compare ----------------------------------------------------------
    print_comparison(res, true_params)


if __name__ == "__main__":
    import time
    t0 = time.time()
    main()
    print(f"\ntime elapsed (s): {time.time() - t0:.2f}")
