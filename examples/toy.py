"""Toy run of quanto-range-put on an illustrative flat market (not calibrated to any date).

    python examples/toy.py

Prints the price and saves docs/toy.png: sample fixing paths against the corridor,
survival by quarter, and the price with and without the range barrier across strikes.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import price, simulate

MARKET = {  # illustrative flat market
    "usd_discount_curve": [[t, float(np.exp(-0.04 * t))] for t in np.arange(0, 3.51, 0.25)],
    "mean_reversion": 0.03,
    "rate_vol": 0.01,
    "equity_vol": 0.20,
    "eur_equity_carry": 0.01,
    "fx_vol": 0.07,
    "rho_equity_fx": 0.15,
    "rho_equity_rate": 0.0,
}
TERMS = dict(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12)
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#bdbdbd", "#191919", "#666666"

result = price(**TERMS, market_data=MARKET)
print(f"knock-out put  USD {result['price_usd']:,.0f} +/- {result['se_usd']:,.0f}")
print(f"no barrier     USD {result['ungated_usd']:,.0f}")
print(f"survival       {result['survival_by_quarter'][-1]:.1%}")

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.6), facecolor="white")
quarters = np.arange(1, 13)

# 1. Fixing paths against the corridor
fixings = simulate(**TERMS, market_data=MARKET, paths=60, seed=1)["fixings"] * 100
ax1.axhspan(2, 5, color="#eef4fc", zorder=0)
for path in fixings.T:
    inside = (path >= 2) & (path <= 5)
    out = np.argmax(~inside) if not inside.all() else None
    if out is None:
        ax1.plot(quarters, path, color=BLUE, lw=1.2, alpha=0.9)
    else:
        ax1.plot(quarters[:out + 1], path[:out + 1], color=GREY, lw=0.8)
        ax1.plot(quarters[out], path[out], "o", color=ORANGE, ms=4)
ax1.set(title="3M SOFR fixings: blue survive, orange knock out", xlabel="quarter", ylabel="fixing (%)",
        xticks=[1, 4, 8, 12])
ax1.text(12.3, 3.5, "corridor\n2%-5%", color=MUTED, va="center", fontsize=8)

# 2. Survival by quarter
survival = 100 * np.array(result["survival_by_quarter"])
ax2.plot(quarters, survival, color=BLUE, lw=2, marker="o", ms=4)
ax2.set(title="Paths still alive", xlabel="quarter", ylabel="% of paths", ylim=(0, 100), xticks=[1, 4, 8, 12])
ax2.annotate(f"{survival[-1]:.0f}% reach maturity", (12, survival[-1]), (6.5, survival[-1] + 25),
             color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))

# 3. Price against strike, with and without the barrier
strikes = np.linspace(0.8, 1.2, 9)
runs = [price(**{**TERMS, "k": k}, market_data=MARKET, paths=100_000) for k in strikes]
ax3.plot(strikes, [r["ungated_usd"] / 1e3 for r in runs], color="#8a8a8a", lw=2, marker="o", ms=4)
ax3.plot(strikes, [r["price_usd"] / 1e3 for r in runs], color=BLUE, lw=2, marker="o", ms=4)
ax3.text(1.2, runs[-1]["ungated_usd"] / 1e3, "  no barrier", color=INK, va="center")
ax3.text(1.2, runs[-1]["price_usd"] / 1e3, "  range barrier", color=INK, va="center")
ax3.set(title="Price per USD 1m notional", xlabel="strike k", ylabel="USD thousands", ylim=(0, None))

for ax in (ax1, ax2, ax3):
    ax.title.set(color=INK, fontsize=10, ha="left", x=0)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
fig.tight_layout()
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/toy.png", dpi=150, facecolor="white", bbox_inches="tight")
