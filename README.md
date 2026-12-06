# quanto-range-put

Monte Carlo pricer for a **USD quanto put on the EURO STOXX 50** that is cancelled if any quarterly **3M SOFR fixing** leaves a corridor. Rates follow one-factor Hull-White, and the index is lognormal with a quanto drift.

The code comes from the IEOR 4735 (Structured and Hybrid Products) final project at Columbia, Fall 2026.

```bash
pip install quanto-range-put
```

## The trade

```
pays at T + Δ (USD):   N · max(k − S(T)/S(0), 0) · 1{ 2% ≤ L(Tᵢ) ≤ 5% at every quarter i = 1..12 }
```

The investor gets protection on European equity, paid in USD with no FX conversion, but only while US rates stay in the corridor.

## Toy example

This uses an illustrative flat market, not calibrated to any date. [`examples/toy.py`](https://github.com/nl2992/quanto-range-put/blob/main/examples/toy.py) runs it and draws the figure.

```python
from math import exp
from pricing import price

market = {"usd_discount_curve": [[i / 4, exp(-0.01 * i)] for i in range(15)],
          "mean_reversion": 0.03, "rate_vol": 0.01, "equity_vol": 0.20, "eur_equity_carry": 0.01,
          "fx_vol": 0.07, "rho_equity_fx": 0.15, "rho_equity_rate": 0.0}

price(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12, market_data=market)
```

```
knock-out put  USD 40,614 ± 160      (per USD 1m)
no barrier     USD 111,521
survival       35.9%
```

![Toy run: fixing paths against the corridor, survival by quarter, price against strike](https://raw.githubusercontent.com/nl2992/quanto-range-put/main/docs/toy.png)

About two in three paths leave the corridor before maturity, so the barrier removes most of the put's value.

## API

| Function | Does |
|---|---|
| `price(T, delta, k, L_min, L_max, n, market_data)` | value, standard error, no-barrier put, survival by quarter |
| `simulate(...)` | per-path payoffs and fixings; `normal_draws` swaps the random numbers (antithetic, Sobol) |
| `quoting.quote(terms, market, margin_bp, fee_bp)` | re-offer and client price on top of fair value |
| `quoting.solve_term(budget, "k", terms, market, ...)` | strike or corridor bound that fits a budget (Brent) |

The defaults are 400,000 paths and seed 888, so a bumped input reprices on the same paths. `help(price)` lists every input with units. There is also a command line: `python -m pricing market.json --k 1.1`.

## Results from the report

These were priced on public CME, Eurex, ECB, NY Fed and FRED data as of 20 Nov 2026, per USD 1m notional:

| | |
|---|---|
| Range-barrier put | **USD 17,068** ± 107 |
| No-barrier put | USD 107,768 |
| Paths surviving all 12 fixings | 15.6% |
| Model sensitivity range | USD 9,879 to 22,115 |

The Monte Carlo price matched a quadrature check (USD 17,062) and a forward-measure closed form for the no-barrier put. The inputs, not sampling noise, drive the uncertainty.

## Limitations

- **Rates:** one rate factor (mean reversion floored at 1e-4) and no rate smile.
- **Equity:** a single SX5E vol at the strike.
- **Correlation:** held constant.
- **Fixings:** the OIS forward is used in place of Term SOFR.

No license has been chosen yet.
