"""Quoting layer on top of pricing.py: re-offer and client prices, and solving for a deal term.

A desk does not quote the model mid. It adds the issuer margin m and the distributor fee f,
both in basis points of the USD notional N:

    re-offer price = fair value + m N      (what the distributor pays the issuer)
    client price   = re-offer price + f N  (what the end client pays)

It often runs this backwards: the client has a budget, and the desk finds the strike or
barrier that fits it. solve_term() does this with Brent's method on common random numbers.

Example::

    from quoting import quote, solve_term
    terms = dict(T=3, delta=0.25, k=1.0, L_min=0.02, L_max=0.05, n=12)
    quote(terms, market, margin_bp=50, fee_bp=25)
    solve_term(25_000, "k", terms, market, margin_bp=50, fee_bp=25)

Nothing here changes pricing.py, so the reported fair value is unaffected. Requires SciPy.
"""

from scipy.optimize import brentq

from pricing import REPORT_PATHS, REPORT_SEED, load_market_data, price

__all__ = ["quote", "solve_term", "implied_margin", "SOLVABLE", "DEFAULT_BRACKETS"]

# Terms solve_term() can solve for, and the search interval for each (None = 1 bp inside the other bound).
SOLVABLE = ("k", "L_min", "L_max")
DEFAULT_BRACKETS = {"k": (0.50, 1.50), "L_min": (-0.05, None), "L_max": (None, 0.15)}


def _bracket(solve_for, terms):
    """Default Brent bracket for solve_for, keeping the corridor at least 1 bp wide."""
    lo, hi = DEFAULT_BRACKETS[solve_for]
    if solve_for == "L_min":
        hi = terms["L_max"] - 1e-4
    if solve_for == "L_max":
        lo = terms["L_min"] + 1e-4
    return lo, hi


def _check_fees(margin_bp, fee_bp):
    """Raise ValueError if the margin or fee is negative."""
    if not (margin_bp >= 0 and fee_bp >= 0):
        raise ValueError("margin_bp and fee_bp are basis points of notional and cannot be negative")


def quote(terms, market_data, *, margin_bp, fee_bp, notional=1_000_000, paths=REPORT_PATHS, seed=REPORT_SEED):
    """Fair value, re-offer price and client price for fixed deal terms.

    Parameters
    ----------
    terms : dict
        T, delta, k, L_min, L_max and n, as in pricing.price().
    market_data : dict or str or pathlib.Path
        Market inputs, as in pricing.price().
    margin_bp : float
        Issuer margin, bp of notional, added to the fair value.
    fee_bp : float
        Distributor fee, bp of notional, added on top of the re-offer price.
    notional, paths, seed : optional
        As in pricing.price().

    Returns
    -------
    dict
        fair_usd, se_usd, margin_usd, fee_usd, reoffer_usd, client_usd in USD; fair_pct,
        reoffer_pct, client_pct in % of notional; survival, the share of paths alive at T;
        and the terms and notional used.

    Raises
    ------
    ValueError
        If margin_bp or fee_bp is negative, or the terms are invalid.
    """
    _check_fees(margin_bp, fee_bp)
    market_data = load_market_data(market_data)
    result = price(**terms, market_data=market_data, notional=notional, paths=paths, seed=seed)
    fair = result["price_usd"]
    margin_usd, fee_usd = margin_bp * 1e-4 * notional, fee_bp * 1e-4 * notional
    reoffer, client = fair + margin_usd, fair + margin_usd + fee_usd
    return {"terms": dict(terms), "notional": notional, "fair_usd": fair, "se_usd": result["se_usd"],
            "margin_usd": margin_usd, "fee_usd": fee_usd, "reoffer_usd": reoffer, "client_usd": client,
            "fair_pct": 100 * fair / notional, "reoffer_pct": 100 * reoffer / notional,
            "client_pct": 100 * client / notional, "survival": result["survival_by_quarter"][-1]}


def implied_margin(client_usd, terms, market_data, *, fee_bp, notional=1_000_000, paths=REPORT_PATHS, seed=REPORT_SEED):
    """Issuer margin left in a client price after the fee, for fixed terms.

    Parameters
    ----------
    client_usd : float
        Price the client pays, USD.
    terms, market_data, notional, paths, seed
        As in quote().
    fee_bp : float
        Distributor fee, bp of notional.

    Returns
    -------
    float
        Margin in bp of notional: (client_usd - fee - fair value) / N * 1e4. Negative if the
        client price is below fair value plus fee.
    """
    _check_fees(0, fee_bp)
    fair = price(**terms, market_data=load_market_data(market_data), notional=notional, paths=paths, seed=seed)["price_usd"]
    return (client_usd - fee_bp * 1e-4 * notional - fair) / notional * 1e4


def solve_term(client_usd, solve_for, terms, market_data, *, margin_bp, fee_bp, bracket=None, xtol=1e-6,
               notional=1_000_000, paths=REPORT_PATHS, seed=REPORT_SEED):
    """Solve for the strike or one corridor bound that makes the client price equal client_usd.

    The target fair value is client_usd minus margin and fee. Brent's method
    (scipy.optimize.brentq) finds the root of fair value minus target inside the bracket.
    Every price uses the same paths and seed, so the fair value is a deterministic function
    of the term. In k it is continuous and increasing; in L_min or L_max it moves in small
    steps, and Brent returns the step within xtol.

    Parameters
    ----------
    client_usd : float
        Client's budget, USD.
    solve_for : {"k", "L_min", "L_max"}
        The term to solve for. The other terms stay as given.
    terms, market_data, margin_bp, fee_bp, notional, paths, seed
        As in quote().
    bracket : tuple of float, optional
        Search interval (lo, hi). Defaults to DEFAULT_BRACKETS, with the open end 1 bp inside
        the other corridor bound. Fair value minus target must change sign across it.
    xtol : float, optional
        Absolute tolerance on the solved term. Default 1e-6.

    Returns
    -------
    dict
        value, the solved term; quote, the quote() at it; iterations and price_calls;
        slope_usd_per_unit, the central-difference slope of the fair value in the term on the
        same paths; term_se, the term's Monte Carlo uncertainty SE / |slope|; and the targets.

    Raises
    ------
    ValueError
        If solve_for is not solvable, the price does not cover margin and fee, or the
        bracket holds no root.
    """
    if solve_for not in SOLVABLE:
        raise ValueError(f"can solve for one of {SOLVABLE}, not {solve_for!r}")
    _check_fees(margin_bp, fee_bp)
    market_data = load_market_data(market_data)
    target_fair = client_usd - (margin_bp + fee_bp) * 1e-4 * notional
    if target_fair <= 0:
        raise ValueError("the client price does not cover the margin and fee")
    lo, hi = bracket or _bracket(solve_for, terms)
    calls = []

    def gap(x):
        """Fair value at term value x minus the target, logging each call."""
        fair = price(**{**terms, solve_for: x}, market_data=market_data, notional=notional, paths=paths, seed=seed)
        calls.append((x, fair["price_usd"]))
        return fair["price_usd"] - target_fair

    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo * g_hi > 0:
        raise ValueError(f"no root in [{lo}, {hi}]: the fair value runs from {g_lo + target_fair:,.0f} to "
                         f"{g_hi + target_fair:,.0f} USD against a target of {target_fair:,.0f}; widen the bracket")
    value, info = brentq(gap, lo, hi, xtol=xtol, full_output=True)
    q = quote({**terms, solve_for: value}, market_data, margin_bp=margin_bp, fee_bp=fee_bp,
              notional=notional, paths=paths, seed=seed)
    h = 0.01 if solve_for == "k" else 0.0010
    up = price(**{**terms, solve_for: value + h}, market_data=market_data, notional=notional, paths=paths, seed=seed)
    dn = price(**{**terms, solve_for: value - h}, market_data=market_data, notional=notional, paths=paths, seed=seed)
    slope = (up["price_usd"] - dn["price_usd"]) / (2 * h)
    return {"solve_for": solve_for, "value": value, "target_client_usd": client_usd, "target_fair_usd": target_fair,
            "quote": q, "iterations": info.iterations, "price_calls": len(calls) + 3,
            "slope_usd_per_unit": slope, "term_se": q["se_usd"] / abs(slope) if slope else float("inf")}

