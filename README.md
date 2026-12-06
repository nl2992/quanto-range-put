# quanto-range-put

Monte Carlo pricer for a **USD quanto put on the EURO STOXX 50** that is cancelled if any quarterly **3M SOFR fixing** leaves [2%, 5%]. The code is from the IEOR 4735 (Structured and Hybrid Products) final project at Columbia, Fall 2026.

```bash
pip install quanto-range-put
```

![How the pricer works: calibration, Monte Carlo, one simulated quarter, payoff](https://raw.githubusercontent.com/nl2992/quanto-range-put/main/docs/schematic.png)

<sub>**a** Market data are calibrated into one input file. The engine then simulates rates and the SX5E together and discounts the payoff. Panel **a** shows the report's 20 Nov 2026 price. **b** In each quarter, three correlated shocks move the rate factor and the index, and the new fixing is checked against the corridor. **c** The put pays only if every fixing stays inside.</sub>

## The trade

![Contract timeline](https://raw.githubusercontent.com/nl2992/quanto-range-put/main/docs/timeline.png)

```
pays at T + Δ (USD):   N · max(k − S(T)/S(0), 0) · 1{ 2% ≤ L(Tᵢ) ≤ 5% for i = 1..12 }
```

## Toy example

This uses an illustrative flat market, not calibrated to any date. [`examples/toy.py`](https://github.com/nl2992/quanto-range-put/blob/main/examples/toy.py) runs it and draws the charts.

```python
from math import exp
from pricing import price

market = {"usd_discount_curve": [[i / 4, exp(-0.01 * i)] for i in range(15)],
          "mean_reversion": 0.03, "rate_vol": 0.01, "equity_vol": 0.20, "eur_equity_carry": 0.01,
          "fx_vol": 0.07, "rho_equity_fx": 0.15, "rho_equity_rate": 0.0}

price(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12, market_data=market)
# knock-out put USD 40,614 ± 160 per USD 1m | no barrier USD 111,521 | survival 35.9%
```

![Toy fixings and the fate of each path](https://raw.githubusercontent.com/nl2992/quanto-range-put/main/docs/toy.png)

![Toy price against strike, with and without the barrier](https://raw.githubusercontent.com/nl2992/quanto-range-put/main/docs/strike.png)

## API

| Function | Does |
|---|---|
| `price(T, delta, k, L_min, L_max, n, market_data)` | value, standard error, no-barrier put, survival by quarter |
| `simulate(...)` | per-path payoffs and fixings; `normal_draws` swaps the random numbers |
| `quoting.quote(terms, market, margin_bp, fee_bp)` | re-offer and client price on top of fair value |
| `quoting.solve_term(budget, "k", terms, market, ...)` | strike or corridor bound that fits a budget (Brent) |

The defaults are 400,000 paths and seed 888. `help(price)` lists every input with units. From the command line: `python -m pricing market.json --k 1.1`.

## Results from the report

Priced on public CME, Eurex, ECB, NY Fed and FRED data as of 20 Nov 2026, per USD 1m:

| Range-barrier put | No-barrier put | Survive all 12 fixings | Sensitivity range |
|---|---|---|---|
| **USD 17,068** ± 107 | USD 107,768 | 15.6% | USD 9,879 to 22,115 |

**Limitations:** one rate factor, no rate smile, a single SX5E vol, constant correlations, and the OIS forward used in place of Term SOFR.

No license has been chosen yet.
