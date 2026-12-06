"""Monte Carlo pricer for a USD quanto put on the SX5E with a quarterly SOFR range barrier.

The contract has four parts, each with its own role:

* a USD notional N, which scales the payoff;
* the SX5E price return S(T)/S(0), a EUR index paid in USD without FX conversion (quanto);
* the fixing dates T_i = i * delta, i = 1..n, at which the 3M forward rate must stay inside
  [L_min, L_max] for the put to survive, with the last fixing at equity maturity T;
* USD settlement at T + delta, one fixing period after maturity.

Example::

    from pricing import price, load_market_data
    market = load_market_data("market_data_20261120.json")
    result = price(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12, market_data=market)
    result["price_usd"], result["se_usd"]

Command line, with the brief's example terms as defaults::

    python pricing.py market_data_20261120.json --T 2 --n 8 --k 1.1

Requires NumPy only. See price() for every argument, input key and output.
"""
import json
from pathlib import Path

import numpy as np

__all__ = ["price", "simulate", "load_market_data", "REPORT_PATHS", "REPORT_SEED"]

# Settings behind every number in the report.
REPORT_PATHS = 400_000
REPORT_SEED = 888
GAUSS_LEGENDRE_POINTS = 24  # quadrature nodes per quarter for the Hull-White integrals


def load_market_data(source):
    """Load the calibrated market inputs.

    Parameters
    ----------
    source : dict or str or pathlib.Path
        A market-data dict, returned unchanged, or the path of a JSON file holding one.

    Returns
    -------
    dict
        The market data, with the keys listed in price().
    """
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text())


def price(T, delta, k, L_min, L_max, n, market_data, *, notional=1_000_000,
          paths=REPORT_PATHS, seed=REPORT_SEED):
    """Price the range-barrier quanto put by Monte Carlo.

    The payoff, paid in USD at T + delta, is

        N * max(k - S(T)/S(0), 0) * 1{L_min <= L(T_i) <= L_max for every i = 1..n},

    where L(T_i) is the 3M forward rate fixed at T_i for [T_i, T_i + delta].

    Model: the USD short rate is r = x + phi, with dx = -a x dt + eta(t) dW_r (one-factor
    Hull-White, phi fitted to today's curve). The SX5E is lognormal under the USD measure
    with the quanto drift r_EUR - q - rho_SX sigma_S sigma_X, and dW_S dW_r = rho_Sr dt.
    Each quarter is simulated exactly, the fixings are closed form in x, and the payment
    delay is discounted with the bond P(T, T + delta).

    Parameters
    ----------
    T : float
        Equity maturity and last fixing date, in years. Must equal n * delta.
    delta : float
        Fixing tenor and payment delay, in years (0.25 = 3 months).
    k : float
        Relative strike on S(T)/S(0), e.g. 1.00 for at the money.
    L_min, L_max : float
        Corridor on the 3M forward fixing, as decimals (0.02 = 2%). Both bounds are inside.
    n : int
        Number of fixings, at T_i = i * delta.
    market_data : dict or str or pathlib.Path
        Calibrated inputs, or the path of a JSON file holding them, with keys

        usd_discount_curve
            [[t, P(0, t)], ...] from t = 0 to at least T + delta; log-linear between nodes.
        mean_reversion
            Hull-White a, per year. Must be nonzero.
        rate_vol
            Hull-White factor vol eta, rate per sqrt(year). A scalar, or a list whose
            value j covers [j * rate_vol_step, (j + 1) * rate_vol_step).
        rate_vol_step
            Length of each rate_vol period, in years. Optional, default 0.25.
        fixing_accrual_factor
            Accrual of one fixing period is delta times this factor (365/360 quotes the
            fixing ACT/360 on the ACT/365 model clock). Optional, default 1.
        equity_vol
            SX5E lognormal vol sigma_S, per sqrt(year).
        eur_equity_carry
            Continuously compounded EUR carry r_EUR - q of the SX5E, per year.
        fx_vol
            Vol sigma_X of USD per EUR, per sqrt(year).
        rho_equity_fx
            Correlation of the SX5E and USD per EUR.
        rho_equity_rate
            Correlation of the SX5E and the Hull-White rate factor.
    notional : float, optional
        USD notional N. Default 1,000,000.
    paths : int, optional
        Number of Monte Carlo paths. Default REPORT_PATHS.
    seed : int, optional
        Seed of NumPy's default generator. Default REPORT_SEED.

    Returns
    -------
    dict
        price_usd, se_usd
            Value and Monte Carlo standard error, USD.
        ungated_usd, ungated_se_usd
            The same put with no range barrier, on the same paths, USD.
        survival_by_quarter
            Share of paths with every fixing so far inside the corridor, one per T_i.
        in_band_by_quarter
            Share of paths whose fixing at T_i alone is inside, one per T_i.
        mean_fixing_by_quarter
            Mean simulated fixing at each T_i.
        mean_settlement_weight
            Mean of exp(-int_0^T r dt) P(T, T + delta); equals P(0, T + delta) up to
            sampling error.

    Raises
    ------
    ValueError
        If the deal terms, path count or market data are invalid, with the reason.
    """
    paths_out = simulate(T, delta, k, L_min, L_max, n, market_data, notional=notional, paths=paths, seed=seed)
    knock_out_value, ungated_value = paths_out["knock_out_value"], paths_out["ungated_value"]
    return {"price_usd": float(knock_out_value.mean()),
            "se_usd": float(knock_out_value.std(ddof=1) / np.sqrt(paths)),
            "ungated_usd": float(ungated_value.mean()),
            "ungated_se_usd": float(ungated_value.std(ddof=1) / np.sqrt(paths)),
            "survival_by_quarter": paths_out["survival_by_quarter"],
            "in_band_by_quarter": paths_out["in_band_by_quarter"],
            "mean_fixing_by_quarter": paths_out["mean_fixing_by_quarter"],
            "mean_settlement_weight": float(paths_out["settlement_weight"].mean())}


def simulate(T, delta, k, L_min, L_max, n, market_data, *, notional=1_000_000,
             paths=REPORT_PATHS, seed=REPORT_SEED, normal_draws=None):
    """Simulate the paths behind price() and return per-path discounted payoffs.

    Use this for variance reduction and quasi-Monte Carlo: pass normal_draws to replace
    the random numbers while keeping the same model code.

    Parameters
    ----------
    T, delta, k, L_min, L_max, n, market_data, notional, paths, seed
        As in price().
    normal_draws : callable, optional
        normal_draws(i, paths) returns an array of shape (3, paths) of standard normals for
        quarter i = 1..n. By default they come from np.random.default_rng(seed), as in price().

    Returns
    -------
    dict
        knock_out_value, ungated_value
            Discounted payoff on each path with and without the range barrier, USD.
        settlement_weight
            exp(-int_0^T r dt) P(T, T + delta) on each path, USD today per USD at T + delta.
        fixings
            Array of shape (n, paths): the 3M fixing on every path at every T_i.
        survival_by_quarter, in_band_by_quarter, mean_fixing_by_quarter
            Per-quarter lists, as in price().

    Raises
    ------
    ValueError
        If the deal terms, path count or market data are invalid, with the reason.
    """
    market_data = load_market_data(market_data)

    # ---- deal terms
    if not isinstance(n, (int, np.integer)) or n < 1 or delta <= 0 or not np.isclose(T, n * delta):
        raise ValueError("Require positive quarterly grid ending at T")
    if not all(np.isfinite([T, delta, k, L_min, L_max, notional])) or k < 0 or L_min > L_max or notional < 0:
        raise ValueError("Invalid contract terms")
    if not isinstance(paths, (int, np.integer)) or paths < 2:
        raise ValueError("Need at least two independent paths")

    # ---- market data
    curve_times, curve_discount_factors = np.asarray(market_data["usd_discount_curve"], dtype=float).T
    if (len(curve_times) < 2 or not np.all(np.isfinite([curve_times, curve_discount_factors]))
            or curve_times[0] != 0 or curve_discount_factors[0] != 1 or np.any(curve_discount_factors <= 0)
            or np.any(np.diff(curve_times) <= 0) or curve_times[-1] < T + delta - 1e-12):
        raise ValueError("Supply positive discount factors from t=0 through settlement")
    mean_reversion, equity_vol, fx_vol, eur_carry, rho_equity_rate, rho_equity_fx = (
        float(market_data[key]) for key in ("mean_reversion", "equity_vol",
        "fx_vol", "eur_equity_carry", "rho_equity_rate", "rho_equity_fx"))
    rate_vols = np.atleast_1d(np.asarray(market_data["rate_vol"], dtype=float))
    if rate_vols.size > 1:
        vol_step = float(market_data.get("rate_vol_step", 0.25))
        if not np.isclose(delta, vol_step):
            raise ValueError(f"rate_vol holds one value per {vol_step:g}-year period and cannot be used "
                             f"with delta = {delta:g}. Pass a scalar rate_vol or recalibrate on the deal grid")
        if rate_vols.size < n + 1:
            raise ValueError(f"rate_vol covers {rate_vols.size * vol_step:g} years, but the deal needs "
                             f"{(n + 1) * delta:g} (through settlement at T + delta)")
    rate_vols = np.full(n + 1, rate_vols[0]) if rate_vols.size == 1 else rate_vols
    fixing_accrual = delta * float(market_data.get("fixing_accrual_factor", 1.0))
    if (not all(np.isfinite([mean_reversion, equity_vol, fx_vol, eur_carry, rho_equity_rate,
                             rho_equity_fx, fixing_accrual]))
            or rate_vols.size < n + 1 or not np.all(np.isfinite(rate_vols)) or np.any(rate_vols < 0)
            or mean_reversion == 0 or min(equity_vol, fx_vol) < 0 or fixing_accrual <= 0
            or max(abs(rho_equity_rate), abs(rho_equity_fx)) > 1):
        raise ValueError("Invalid model parameters")

    # ---- Hull-White building blocks (report Appendix B.2)
    def bond_loading(h):
        """B(h) = (1 - exp(-a h)) / a: sensitivity of log P(t, t + h) to x(t)."""
        return -np.expm1(-mean_reversion * h) / mean_reversion

    unit_nodes, unit_weights = np.polynomial.legendre.leggauss(GAUSS_LEGENDRE_POINTS)
    quad_times = delta * (unit_nodes + 1) / 2
    quad_weights = unit_weights * delta / 2

    def integrated_variance(quarters):
        """V(0, t) = Var(int_0^t x ds) at t = quarters * delta, by quadrature per vol period."""
        return sum(rate_vols[j]**2 * np.dot(quad_weights, bond_loading(quarters * delta - (j * delta + quad_times))**2)
                   for j in range(quarters))

    def integrated_shift(quarters):
        """Psi(t) = int_0^t phi ds = -ln P(0, t) + V(0, t) / 2 at t = quarters * delta (fits the curve)."""
        log_discount = np.interp(quarters * delta, curve_times, np.log(curve_discount_factors))
        return -log_discount + integrated_variance(quarters) / 2

    def conditional_variance(quarter):
        """V(T_i, T_i + delta) = Var(int_{T_i}^{T_i + delta} x ds | x(T_i)), for the bond P(T_i, T_i + delta)."""
        return rate_vols[quarter]**2 * np.dot(quad_weights, bond_loading(quad_times)**2)

    def quarter_shock_matrix(rate_vol):
        """Matrix R with R R' = covariance of (x increment, its integral, equity Brownian increment) over one quarter.

        Built from the eigendecomposition, with each eigenvector's largest entry made positive,
        so the factor does not depend on the sign that eigh happens to return.
        """
        kernels = np.array([rate_vol * np.exp(-mean_reversion * quad_times), rate_vol * bond_loading(quad_times),
                            np.ones_like(quad_times)])
        covariance = (kernels * quad_weights) @ kernels.T
        covariance[:2, 2] *= rho_equity_rate
        covariance[2, :2] = covariance[:2, 2]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        largest = eigenvectors[np.argmax(np.abs(eigenvectors), axis=0), np.arange(3)]
        eigenvectors = eigenvectors * np.where(largest < 0, -1.0, 1.0)
        return eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))

    # ---- simulation, one quarter at a time (report Appendix B.8)
    if normal_draws is None:
        rng = np.random.default_rng(seed)
        normal_draws = lambda quarter, size: rng.standard_normal((3, size))  # noqa: E731
    rate_factor = np.zeros(paths)
    rate_factor_integral = np.zeros(paths)
    log_equity_ratio = np.zeros(paths)
    alive = np.ones(paths, dtype=bool)
    survival_by_quarter, in_band_by_quarter, mean_fixing_by_quarter = [], [], []
    fixings = np.empty((n, paths))
    equity_log_drift = eur_carry - rho_equity_fx * equity_vol * fx_vol - equity_vol**2 / 2
    for i in range(1, n + 1):
        shock_matrix, normals = quarter_shock_matrix(rate_vols[i - 1]), normal_draws(i, paths)
        factor_step, factor_integral_step, equity_shock = (
            shock_matrix[r, 0] * normals[0] + shock_matrix[r, 1] * normals[1] + shock_matrix[r, 2] * normals[2]
            for r in range(3))
        rate_factor_integral += bond_loading(delta) * rate_factor + factor_integral_step
        rate_factor = np.exp(-mean_reversion * delta) * rate_factor + factor_step
        log_equity_ratio += equity_log_drift * delta + equity_vol * equity_shock
        log_bond_price = (-(integrated_shift(i + 1) - integrated_shift(i)) - bond_loading(delta) * rate_factor
                          + conditional_variance(i) / 2)
        fixing = np.expm1(-log_bond_price) / fixing_accrual
        fixings[i - 1] = fixing
        inside = (fixing >= L_min) & (fixing <= L_max)
        alive &= inside
        survival_by_quarter.append(float(alive.mean()))
        in_band_by_quarter.append(float(inside.mean()))
        mean_fixing_by_quarter.append(float(fixing.mean()))

    # ---- payoff at T, discounted to today: exp(-int_0^T r) P(T, T + delta) (k - S_T/S_0)^+
    settlement_weight = np.exp(-integrated_shift(n) - rate_factor_integral + log_bond_price)
    ungated_value = settlement_weight * notional * np.maximum(k - np.exp(log_equity_ratio), 0)
    knock_out_value = ungated_value * alive
    return {"knock_out_value": knock_out_value, "ungated_value": ungated_value,
            "settlement_weight": settlement_weight, "fixings": fixings, "survival_by_quarter": survival_by_quarter,
            "in_band_by_quarter": in_band_by_quarter, "mean_fixing_by_quarter": mean_fixing_by_quarter}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Price the USD quanto SX5E put with a SOFR range knock-out. "
                                                 "Defaults are the example terms of the brief.")
    parser.add_argument("market_json", type=Path, help="market data file, e.g. market_data_20261120.json")
    parser.add_argument("--T", type=float, default=3.0, help="maturity in years (default 3)")
    parser.add_argument("--delta", type=float, default=0.25, help="fixing tenor in years (default 0.25)")
    parser.add_argument("--k", type=float, default=1.0, help="relative strike (default 1.00)")
    parser.add_argument("--L-min", type=float, default=0.02, help="lower corridor (default 0.02)")
    parser.add_argument("--L-max", type=float, default=0.05, help="upper corridor (default 0.05)")
    parser.add_argument("--n", type=int, default=12, help="number of fixings (default 12)")
    parser.add_argument("--notional", type=float, default=1_000_000, help="USD notional (default 1,000,000)")
    parser.add_argument("--paths", type=int, default=REPORT_PATHS, help=f"Monte Carlo paths (default {REPORT_PATHS:,})")
    parser.add_argument("--seed", type=int, default=REPORT_SEED, help=f"random seed (default {REPORT_SEED})")
    args = parser.parse_args()
    market = load_market_data(args.market_json)
    result = price(args.T, args.delta, args.k, args.L_min, args.L_max, args.n, market,
                   notional=args.notional, paths=args.paths, seed=args.seed)
    terms = dict(T=args.T, delta=args.delta, k=args.k, L_min=args.L_min, L_max=args.L_max, n=args.n,
                 notional=args.notional)
    print(json.dumps({"input_label": market.get("label", str(args.market_json)), "terms": terms,
                      "paths": args.paths, "seed": args.seed, **result}, indent=2))
