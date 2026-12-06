# quanto-range-put

Monte Carlo pricer for a USD quanto put on the EURO STOXX 50 (SX5E) that is cancelled if any quarterly 3M SOFR forward fixing leaves a corridor. Rates follow one-factor Hull-White with time-dependent volatility, and the index is lognormal with a quanto drift.

The code comes from the final project for IEOR 4735 (Structured and Hybrid Products) at Columbia, Fall 2026. The report priced one example trade on public market data as of 20 November 2026. This package holds the pricing engine from that project. The calibration, data and report are not included.

```bash
pip install quanto-range-put
```

Requires Python 3.10+, NumPy and SciPy.

## The contract

The trade has four parts, each with its own role:

| Part | Role | Example terms |
|---|---|---|
| USD notional N | scales the payoff | USD 1,000,000 |
| SX5E price return S(T)/S(0) | EUR index, paid in USD with no FX conversion (quanto) | strike k = 1.00, T = 3 years |
| Fixing dates T_i = i Δ, i = 1..n | the 3M forward rate L(T_i) must stay in [L_min, L_max] at every date | Δ = 0.25, n = 12, [2%, 5%] |
| Settlement | USD payment one period after maturity, at T + Δ | 3.25 years |

The payoff paid at T + Δ is

```
N * max(k - S(T)/S(0), 0) * 1{ L_min <= L(T_i) <= L_max for every i }
```

The last fixing falls on the equity maturity date, and settlement follows one period later. The investor gets downside protection on European equity only while US rates stay in the corridor. If one fixing leaves it, the put is gone.

## Model

- **USD rates.** One-factor Hull-White, r = x + φ with dx = -a x dt + η(t) dW_r. φ fits today's discount curve exactly, and η(t) is piecewise constant by quarter.
- **SX5E.** Lognormal under the USD measure with the quanto drift r_EUR - q - ρ_SX σ_S σ_X. FX is not simulated, because the payoff never converts currency and so FX only enters through this drift.
- **Dependence.** The equity and rate Brownian motions are correlated with ρ_Sr.
- **Simulation.** Each quarter is drawn from the exact Gaussian transition of (x, ∫x, W_S), not an Euler step. The fixings are closed form in x, and the payment delay is discounted with the bond P(T, T + Δ).

## Usage

The example below uses an illustrative flat market. These numbers are not calibrated to any date.

```python
import numpy as np
from pricing import price

# Illustrative flat market, not calibrated to any date
market = {
    "usd_discount_curve": [[t, float(np.exp(-0.04 * t))] for t in np.arange(0, 3.51, 0.25)],
    "mean_reversion": 0.03,
    "rate_vol": 0.01,
    "equity_vol": 0.20,
    "eur_equity_carry": 0.01,
    "fx_vol": 0.07,
    "rho_equity_fx": 0.15,
    "rho_equity_rate": 0.0,
}

result = price(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12, market_data=market)
print(f"knock-out put  USD {result['price_usd']:,.0f} +/- {result['se_usd']:,.0f}")
print(f"no barrier     USD {result['ungated_usd']:,.0f}")
print(f"survival       {result['survival_by_quarter'][-1]:.1%}")
```

```
knock-out put  USD 40,614 +/- 160
no barrier     USD 111,521
survival       35.9%
```

The defaults are 400,000 paths and seed 888. The seed is fixed, so a bumped input reprices on the same paths and the change measures the bump alone. `help(price)` lists every argument and market-data key with units. `rate_vol` can also be a list with one value per quarter, and `market_data` can be the path of a JSON file with the same keys.

`simulate()` takes the same arguments and returns the per-path discounted payoffs and fixings. Its optional `normal_draws` replaces the random numbers, which is how antithetic and Sobol runs reuse the same model code.

From the command line, with a JSON market file:

```bash
python -m pricing market.json --T 2 --n 8 --k 1.1
```

### Quoting

`quoting.py` adds the desk layer: an issuer margin and a distributor fee in bp of notional on top of fair value. It can also run the calculation backwards, solving for the strike or a corridor bound that fits a client's budget with Brent's method on common random numbers. On the same illustrative market:

```python
from quoting import quote, solve_term

terms = dict(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12)
q = quote(terms, market, margin_bp=50, fee_bp=25)   # fair 40,614, re-offer 45,614, client 48,114
s = solve_term(40_000, "k", terms, market, margin_bp=50, fee_bp=25)   # k = 0.9505
```

The margin and fee are examples, not market quotes. A real quote would also carry hedging, funding and credit charges, which are not computed here.

## What the report found

These figures come from the project report, priced on public data as of 20 November 2026. They are per USD 1 million notional, with 400,000 paths and seed 888.

The rate model was calibrated to CME SOFR futures and options settlements, and the index vol and forward to Eurex SX5E option settlements. FX vol and the two correlations were estimated from two years of daily ECB, SX5E index and FRED data.

| Quantity | Value |
|---|---|
| Range-barrier quanto put | USD 17,068, standard error USD 107 (1.71% of notional) |
| Same put with no barrier, same paths | USD 107,768 |
| Paths that survive all 12 fixings | 15.6% |
| Value removed by the corridor | about 84%, mostly through the 5% upper bound |
| Price across one-at-a-time model sensitivities | USD 9,879 to USD 22,115 |

Two independent checks agreed with the Monte Carlo:
- The no-barrier put against a closed form under the forward measure (USD 108,182).
- The barrier price against a Gauss-Legendre quadrature with no sampling error (USD 17,062).

The sensitivity range is far wider than the standard error, so the model inputs, not the Monte Carlo noise, are the real uncertainty in the price.

## Limitations

The report measured each of these where it could:

- **Mean reversion.** One rate factor, with a floored at 1e-4. The 1Y mid-curve options imply a < 0, which would raise the price. One factor also fixes how the 12 fixings move together.
- **No rate smile.** The corridor bounds sit away from the money but are priced off ATM vols.
- **One SX5E vol.** It is taken at the strike, although the knock-out weights other strikes.
- **Correlations.** They are constant, and the estimate moves with the lookback window.
- **Forward rate.** The fixing is the OIS forward, not Term SOFR. Dates are unadjusted, with no fixing lag.
- **SR3 options.** They are treated as European, so the implied vols are too high and the price too low, by an amount not measured.

Negative Gaussian rates do not matter here, because those paths are knocked out at the 2% floor first.

## License

No license has been chosen yet. All rights reserved until one is added.
