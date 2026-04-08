"""
simulate_sv.py

Simulate daily data from the realized SV model with leverage and intraday
periodicity, then (optionally) fit the model and compare estimated to true
parameters.

Simulation model
----------------
  h_t    : latent log-variance (in RETURN_SCALING^2 = pct^2 units)
  r_t    : close-to-close return (pct)

  State transition (leverage):
    h_{t+1} = (1-phi)*mu + phi*h_t + rho_lev*r_t + w_t,  w_t ~ N(0, sig_eta^2)

  Daily return split into overnight and intraday:
    f_intra = exp(alpha)          (intraday share of daily variance)
    r_on,t  ~ N(0, (1-f_intra)*exp(h_t))
    r_{t,s} ~ N(0, f_intra*exp(h_t)/n_bars * g_s^2)   s=0,...,n_bars-1
    r_t     = r_on,t + sum_s r_{t,s}

  g_s = intraday periodicity factor, normalized so mean_s(g_s^2) = 1.

Periodicity pattern
-------------------
  U-shaped: g_s proportional to
    1 + (open_scale-1)*exp(-decay*s) + (close_scale-1)*exp(-decay*(n_bars-1-s))

Output
------
  CSV with columns: Datetime (UTC), Open, High, Low, Close, Volume,
                    Dividends, Stock Splits, Capital Gains
  Compatible with read_intraday_csv / build_daily_table in this project.

Usage examples
--------------
  # Simulate 2000 days, write CSV, then fit and compare
  python simulate_sv.py --T 2000 --out-csv sim.csv --fit

  # Vary seed, fit only
  python simulate_sv.py --T 1000 --seed 7 --fit

  # Use non-default true parameters
  python simulate_sv.py --T 2000 --phi 0.95 --rho-lev -0.10 --fit

  # After writing the CSV, run the full pipeline with periodicity adjustment:
  python xintraday_sv.py sim.csv --adjust-periodicity
"""

from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd

RETURN_SCALING = 100.0   # returns stored in percent
TRADING_DAYS   = 252.0
N_BARS_DEFAULT = 78      # 5-min bars: 09:30-15:55 (6.5 h * 12 = 78)

# Market open: 09:30 ET = 14:30 UTC (EST) or 13:30 UTC (EDT).
# We use a fixed 14:30 UTC offset (EST) for simplicity; read_intraday_csv
# converts UTC -> ET so the date extraction is always correct.
OPEN_HOUR_UTC  = 14
OPEN_MIN_UTC   = 30


# ---------------------------------------------------------------------------
# Intraday periodicity
# ---------------------------------------------------------------------------

def make_periodicity_pattern(
    n_bars: int,
    open_scale: float,
    close_scale: float,
    decay: float,
) -> np.ndarray:
    """Return U-shaped intraday periodicity factors, normalized so mean(g^2)=1.

    Parameters
    ----------
    open_scale  : factor at bar 0 relative to midday (>1 for higher open vol)
    close_scale : factor at bar n_bars-1 relative to midday (>1 for higher close vol)
    decay       : exponential decay rate away from open/close
    """
    s = np.arange(n_bars, dtype=float)
    raw = (
        1.0
        + (open_scale  - 1.0) * np.exp(-decay * s)
        + (close_scale - 1.0) * np.exp(-decay * (n_bars - 1 - s))
    )
    raw = np.maximum(raw, 0.01)
    return raw / np.sqrt(np.mean(raw ** 2))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_sv_days(
    T: int,
    phi: float,
    mu: float,
    sig_eta: float,
    alpha: float,
    rho_lev: float,
    n_bars: int,
    period_factors: np.ndarray,
    seed: int,
    burnin: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate T trading days from the SV model.

    Returns
    -------
    h         : (T,) latent log-variance at start of each day
    r_on      : (T,) overnight returns (pct)
    bar_ret   : (T, n_bars) intraday 5-min log-returns (pct)
    bar_sigma : (T, n_bars) true bar-level sigma used (pct)
    """
    rng = np.random.default_rng(seed)
    f_intra = float(np.clip(np.exp(alpha), 1e-4, 1.0 - 1e-4))
    f_on    = 1.0 - f_intra

    h = float(mu)  # start at unconditional mean

    h_store        = np.zeros(T)
    r_on_store     = np.zeros(T)
    bar_ret_store  = np.zeros((T, n_bars))
    bar_sig_store  = np.zeros((T, n_bars))

    for t in range(T + burnin):
        var_t = max(np.exp(h), 1e-10)  # pct^2

        sigma_on  = np.sqrt(f_on * var_t)
        sigma_bar = np.sqrt(f_intra * var_t / n_bars) * period_factors  # (n_bars,)

        r_on  = rng.normal(0.0, sigma_on)
        b_ret = rng.normal(0.0, sigma_bar)
        r_t   = r_on + b_ret.sum()

        h_new = (1.0 - phi) * mu + phi * h + rho_lev * r_t + rng.normal(0.0, sig_eta)

        if t >= burnin:
            idx = t - burnin
            h_store[idx]       = h
            r_on_store[idx]    = r_on
            bar_ret_store[idx] = b_ret
            bar_sig_store[idx] = sigma_bar

        h = h_new

    return h_store, r_on_store, bar_ret_store, bar_sig_store


# ---------------------------------------------------------------------------
# Build OHLC DataFrame
# ---------------------------------------------------------------------------

def _bar_hl(
    bar_open: np.ndarray,
    bar_close: np.ndarray,
    bar_sigma: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate bar High and Low via a Brownian bridge midpoint approximation.

    Conditions on (Open, Close) and generates an intermediate price by drawing
    from the Brownian bridge midpoint distribution:
        midpoint_log_ret ~ N(r/2, sigma^2/4)
    Then H = max(O, mid, C),  L = min(O, mid, C) in price space.

    Parameters
    ----------
    bar_open, bar_close, bar_sigma : (n_bars,) arrays in price / pct units
    """
    log_r   = np.log(bar_close / bar_open)          # log-return from open (dimensionless)
    sigma_d = bar_sigma / RETURN_SCALING             # in same dimensionless units
    mid_log = log_r / 2.0 + rng.normal(0.0, sigma_d / 2.0, size=len(log_r))

    h_log = np.maximum(0.0, np.maximum(mid_log, log_r))
    l_log = np.minimum(0.0, np.minimum(mid_log, log_r))

    high = bar_open * np.exp(h_log)
    low  = bar_open * np.exp(l_log)
    return high, low


def build_intraday_df(
    h_arr: np.ndarray,
    r_on_arr: np.ndarray,
    bar_ret_arr: np.ndarray,
    bar_sig_arr: np.ndarray,
    start_date: str = "2020-01-02",
    start_price: float = 100.0,
    seed_hl: int = 0,
) -> pd.DataFrame:
    """Convert simulation arrays to an intraday OHLC DataFrame.

    Datetime column is UTC (ISO format). All days are consecutive weekdays.
    """
    T, n_bars = bar_ret_arr.shape
    rng_hl = np.random.default_rng(seed_hl)

    # Generate T consecutive weekday dates
    dates: list[pd.Timestamp] = []
    day = pd.Timestamp(start_date)
    while len(dates) < T:
        if day.weekday() < 5:
            dates.append(day)
        day += pd.Timedelta(days=1)

    rows: list[dict] = []
    prev_close = start_price

    for t, date in enumerate(dates):
        # Overnight move → first bar opens here
        day_open = prev_close * np.exp(r_on_arr[t] / RETURN_SCALING)

        # Bar closes (cumulative product of 5-min returns)
        bar_log_moves = bar_ret_arr[t] / RETURN_SCALING
        bar_close_prices = day_open * np.cumprod(np.exp(bar_log_moves))
        bar_open_prices  = np.concatenate([[day_open], bar_close_prices[:-1]])

        high_prices, low_prices = _bar_hl(
            bar_open_prices, bar_close_prices, bar_sig_arr[t], rng_hl
        )

        # UTC timestamps: 09:30 ET = 14:30 UTC (EST, no DST adjustment for sim)
        base_utc = pd.Timestamp(
            year=date.year, month=date.month, day=date.day,
            hour=OPEN_HOUR_UTC, minute=OPEN_MIN_UTC, tz="UTC"
        )
        bar_times = [base_utc + pd.Timedelta(minutes=5 * s) for s in range(n_bars)]

        for s in range(n_bars):
            rows.append({
                "Datetime":      str(bar_times[s]),
                "Open":          float(bar_open_prices[s]),
                "High":          float(high_prices[s]),
                "Low":           float(low_prices[s]),
                "Close":         float(bar_close_prices[s]),
                "Volume":        1_000_000,
                "Dividends":     0.0,
                "Stock Splits":  0.0,
                "Capital Gains": 0.0,
            })

        prev_close = float(bar_close_prices[-1])

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fit and compare
# ---------------------------------------------------------------------------

def fit_and_compare(
    r_cc: np.ndarray,
    rv: np.ndarray,
    true_params: dict,
    n_bars: int,
) -> None:
    """Fit the SV model and print true vs estimated parameters."""
    from xintraday_sv import fit_sv, RealizedSVLeverage

    print("Fitting realized SV model ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = RealizedSVLeverage(r_cc, rv)
        res = mod.fit(disp=False, maxiter=300)

    param_names = RealizedSVLeverage.param_names
    fitted = dict(zip(param_names, res.params))
    bse    = dict(zip(param_names, res.bse))

    print(f"\nLog-likelihood : {res.llf:.2f}")
    print(f"AIC            : {res.aic:.2f}")
    print(f"Observations   : {len(r_cc)}\n")

    # Derived true quantities
    phi_t   = true_params["phi"]
    mu_t    = true_params["mu"]
    alpha_t = true_params["alpha"]

    true_extras = {
        "vol_lr (pct)":  np.exp(mu_t / 2) * np.sqrt(TRADING_DAYS),
        "half_life":     np.log(0.5) / np.log(abs(phi_t)) if abs(phi_t) < 1 else np.inf,
        "intra_frac":    np.exp(alpha_t),
        "implied_sig_xi (chi2 sampling)": np.sqrt(2.0 / n_bars),  # approx from chi^2_n
    }

    header = f"{'parameter':<16} {'true':>10} {'fitted':>10} {'std err':>10} {'t stat':>10}"
    print(header)
    print("-" * len(header))

    # Parameters with true values
    for name in param_names:
        tv  = true_params.get(name, float("nan"))
        est = fitted[name]
        se  = bse[name]
        tst = (est - tv) / se if se > 0 else float("nan")
        print(f"  {name:<14} {tv:>10.4f} {est:>10.4f} {se:>10.4f} {tst:>10.2f}")

    # sig_xi true value from chi2 sampling (approximate)
    print()
    print("Derived / reference values:")
    for k, v in true_extras.items():
        print(f"  {k:<30} {v:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate SV model with leverage + intraday periodicity."
    )

    # True SV parameters (defaults match fitted SPY estimates)
    sv = parser.add_argument_group("true SV parameters")
    sv.add_argument("--phi",     type=float, default=0.89,  help="vol persistence (default 0.89)")
    sv.add_argument("--mu",      type=float, default=-0.66, help="long-run log-variance (default -0.66)")
    sv.add_argument("--sig-eta", type=float, default=0.22,  help="vol-of-vol (default 0.22)")
    sv.add_argument("--alpha",   type=float, default=-0.46, help="log intraday variance fraction (default -0.46)")
    sv.add_argument("--rho-lev", type=float, default=-0.24, help="leverage coefficient (default -0.24)")

    # Periodicity
    per = parser.add_argument_group("intraday periodicity pattern")
    per.add_argument("--open-scale",  type=float, default=2.5,
                     help="vol factor at bar 0 vs midday (default 2.5)")
    per.add_argument("--close-scale", type=float, default=1.5,
                     help="vol factor at last bar vs midday (default 1.5)")
    per.add_argument("--decay",       type=float, default=0.08,
                     help="exponential decay of open/close vol bump (default 0.08)")
    per.add_argument("--no-periodicity", action="store_true",
                     help="disable intraday periodicity (flat pattern)")

    # Simulation settings
    sim = parser.add_argument_group("simulation settings")
    sim.add_argument("--T",      type=int, default=2000, help="trading days to simulate (default 2000)")
    sim.add_argument("--n-bars", type=int, default=N_BARS_DEFAULT,
                     help=f"5-min bars per day (default {N_BARS_DEFAULT})")
    sim.add_argument("--burnin", type=int, default=500,  help="burn-in days (default 500)")
    sim.add_argument("--seed",   type=int, default=42,   help="RNG seed (default 42)")

    # Output
    out = parser.add_argument_group("output")
    out.add_argument("--out-csv", default=None, metavar="FILE",
                     help="write simulated intraday CSV to this file")
    out.add_argument("--fit", action="store_true",
                     help="fit the SV model to simulated data and compare with true params")
    out.add_argument("--head", type=int, default=10,
                     help="rows of simulated data to preview (0 = skip, default 10)")

    args = parser.parse_args()

    # ---- True parameters --------------------------------------------------
    true_params = {
        "phi":     args.phi,
        "mu":      args.mu,
        "sig_eta": args.sig_eta,
        "alpha":   args.alpha,
        "rho_lev": args.rho_lev,
    }

    # ---- Periodicity pattern ----------------------------------------------
    if args.no_periodicity:
        period_factors = np.ones(args.n_bars)
        print("Periodicity: OFF (flat intraday pattern)")
    else:
        period_factors = make_periodicity_pattern(
            args.n_bars, args.open_scale, args.close_scale, args.decay
        )
        print(
            f"Periodicity: ON  open_scale={args.open_scale}  "
            f"close_scale={args.close_scale}  decay={args.decay}"
        )
        print(
            f"  g factors  min={period_factors.min():.3f}  "
            f"mean={period_factors.mean():.3f}  max={period_factors.max():.3f}"
        )

    # ---- Print true parameters -------------------------------------------
    f_intra = np.exp(args.alpha)
    half_life = (np.log(0.5) / np.log(abs(args.phi))
                 if abs(args.phi) < 1 else np.inf)
    vol_lr = np.exp(args.mu / 2) * np.sqrt(TRADING_DAYS)

    print(f"\nTrue SV parameters:")
    print(f"  phi          : {args.phi:.4f}  (half-life {half_life:.1f} days)")
    print(f"  mu           : {args.mu:.4f}  (long-run ann vol {vol_lr:.2f} pct)")
    print(f"  sig_eta      : {args.sig_eta:.4f}")
    print(f"  alpha        : {args.alpha:.4f}  (intraday share {100*f_intra:.1f}%)")
    print(f"  rho_lev      : {args.rho_lev:.4f}")
    print(f"  (sig_xi approx from chi2 sampling: {np.sqrt(2/args.n_bars):.4f})")

    # ---- Simulate ---------------------------------------------------------
    print(f"\nSimulating {args.T} days (burn-in {args.burnin}) with seed {args.seed} ...")
    h, r_on, bar_ret, bar_sig = simulate_sv_days(
        T=args.T,
        phi=args.phi,
        mu=args.mu,
        sig_eta=args.sig_eta,
        alpha=args.alpha,
        rho_lev=args.rho_lev,
        n_bars=args.n_bars,
        period_factors=period_factors,
        seed=args.seed,
        burnin=args.burnin,
    )

    # Close-to-close return and intraday RV (raw, no periodicity adjustment)
    r_cc = r_on + bar_ret.sum(axis=1)
    rv   = (bar_ret ** 2).sum(axis=1)

    # Quick summary
    vol_cc_ann = float(np.std(r_cc) * np.sqrt(TRADING_DAYS))
    rv_mean    = float(np.mean(rv))
    print(f"  r_cc std     : {np.std(r_cc):.4f} pct  (annualised {vol_cc_ann:.2f} pct)")
    print(f"  mean RV      : {rv_mean:.4f} pct^2")
    print(f"  h range      : [{h.min():.3f}, {h.max():.3f}]")

    # ---- Preview ----------------------------------------------------------
    if args.head > 0:
        idx = range(min(args.head, args.T))
        preview = pd.DataFrame({
            "h_true":  h[idx],
            "r_cc":    r_cc[idx],
            "r_on":    r_on[idx],
            "r_intra": bar_ret[idx].sum(axis=1),
            "rv":      rv[idx],
        })
        print(f"\nSimulated data (first {args.head} days):\n")
        print(preview.to_string(float_format=lambda x: f"{x:9.4f}"))

    # ---- Write CSV --------------------------------------------------------
    if args.out_csv:
        print(f"\nBuilding intraday OHLC DataFrame ...")
        df_sim = build_intraday_df(
            h, r_on, bar_ret, bar_sig,
            start_date="2020-01-02",
            start_price=100.0,
            seed_hl=args.seed + 1000,
        )
        df_sim.to_csv(args.out_csv, index=False)
        n_rows = len(df_sim)
        print(f"Written {n_rows} bars ({args.T} days) to {args.out_csv}")

    # ---- Fit and compare --------------------------------------------------
    if args.fit:
        print()
        fit_and_compare(r_cc, rv, true_params, args.n_bars)


if __name__ == "__main__":
    import time
    t0 = time.time()
    main()
    print(f"\ntime elapsed (s): {time.time() - t0:.2f}")
