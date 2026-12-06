"""Toy run of quanto-range-put on an illustrative flat market (not calibrated to any date).

    python examples/toy.py

Prints the price and saves three figures to docs/:
    timeline.png  the contract: 12 quarterly fixings, equity maturity, USD settlement
    toy.png       where the 3M fixings go, and what happens to each path
    strike.png    price with and without the range barrier across strikes
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import price, simulate

MARKET = {  # illustrative flat market, not calibrated to any date
    "usd_discount_curve": [[i / 4, float(np.exp(-0.01 * i))] for i in range(15)],
    "mean_reversion": 0.03,
    "rate_vol": 0.01,
    "equity_vol": 0.20,
    "eur_equity_carry": 0.01,
    "fx_vol": 0.07,
    "rho_equity_fx": 0.15,
    "rho_equity_rate": 0.0,
}
TERMS = dict(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, RULE, BAND = "#191919", "#666666", "#d9d9d9", "#eaf2fc"
OUT = Path("docs")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
})

result = price(**TERMS, market_data=MARKET)
print(f"knock-out put  USD {result['price_usd']:,.0f} +/- {result['se_usd']:,.0f}")
print(f"no barrier     USD {result['ungated_usd']:,.0f}")
print(f"survival       {result['survival_by_quarter'][-1]:.1%}")

# ---- 1. Timeline of the contract
fig, ax = plt.subplots(figsize=(10, 1.9))
ax.axis("off")
ax.set_xlim(-0.35, 3.55)
ax.set_ylim(-1, 1.25)
ax.plot([0, 3.25], [0, 0], color=RULE, lw=2, zorder=1)
for i in range(1, 13):
    ax.plot(0.25 * i, 0, "o", ms=9, color=BLUE, mec="white", mew=2, zorder=3)
ax.plot(0, 0, "o", ms=9, color=INK, mec="white", mew=2, zorder=3)
ax.plot(3.25, 0, "D", ms=10, color=ORANGE, mec="white", mew=2, zorder=3)
ax.text(0, -0.45, "today\nS(0) set", ha="center", va="top", color=INK, fontsize=9)
ax.text(1.625, 0.42, "12 quarterly fixings: 3M SOFR must stay in [2%, 5%] at every one",
        ha="center", color=BLUE, fontsize=10, weight="bold")
ax.text(3.0, -0.45, "T = 3y\nlast fixing,\nput struck on S(T)/S(0)", ha="center", va="top", color=INK, fontsize=9)
ax.text(3.25, 0.42, "T + 3m\nUSD paid", ha="center", color=ORANGE, fontsize=9, weight="bold")
for q in (1, 4, 8):
    ax.text(0.25 * q, -0.45, f"q{q}", ha="center", va="top", color=MUTED, fontsize=8)
fig.savefig(OUT / "timeline.png")
plt.close(fig)

# ---- 2. Where the fixings go, and the fate of each path
sim = simulate(**TERMS, market_data=MARKET, paths=100_000, seed=888)
fixings = 100 * sim["fixings"]                      # (12, paths), in %
quarters = np.arange(1, 13)
above, below = fixings > 5, fixings < 2
outside = above | below
first_out = np.where(outside.any(axis=0), outside.argmax(axis=0), 99)
out_high = np.array([(first_out <= q) & above[np.minimum(first_out, 11), np.arange(fixings.shape[1])]
                     for q in range(12)]).mean(axis=1) * 100
out_low = np.array([(first_out <= q) for q in range(12)]).mean(axis=1) * 100 - out_high
alive = 100 - out_high - out_low

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"wspace": 0.28})
p5, p25, p50, p75, p95 = np.percentile(fixings, [5, 25, 50, 75, 95], axis=1)
ax1.axhspan(2, 5, color=BAND, zorder=0)
ax1.fill_between(quarters, p5, p95, color=MUTED, alpha=0.12, lw=0)
ax1.fill_between(quarters, p25, p75, color=MUTED, alpha=0.18, lw=0)
ax1.plot(quarters, p50, color=MUTED, lw=1.5, ls="--")
picks = {"survives": (np.flatnonzero(first_out == 99), BLUE),
         "breaks 5%": (np.flatnonzero((first_out >= 5) & (first_out < 99) & above.any(axis=0)), ORANGE),
         "breaks 2%": (np.flatnonzero((first_out >= 5) & (first_out < 99) & below.any(axis=0)), AQUA)}
for label, (idx, colour) in picks.items():
    path = fixings[:, idx[3]]
    stop = 12 if label == "survives" else first_out[idx[3]] + 1
    ax1.plot(quarters[:stop], path[:stop], color=colour, lw=2.2, zorder=4)
    end = (quarters[stop - 1], path[stop - 1])
    ax1.plot(*end, "X" if stop < 12 else "o", ms=9, color=colour, mec="white", mew=1.5, zorder=5)
    ax1.annotate(label, end, xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
ax1.text(0.75, 5.08, "upper barrier 5%", color=MUTED, fontsize=8, va="bottom")
ax1.text(0.75, 1.92, "lower barrier 2%", color=MUTED, fontsize=8, va="top")
ax1.set(title="Simulated 3M SOFR fixings", xlabel="quarter", ylabel="fixing (%)", xticks=[1, 4, 8, 12],
        xlim=(0.6, 13.6), ylim=(0.5, 7.5))
ax1.text(13.5, p95[-1], "5–95%\nof paths", color=MUTED, fontsize=8, va="center", ha="right")

ax2.stackplot(quarters, alive, out_high, out_low, colors=[BLUE, ORANGE, AQUA], alpha=0.9,
              edgecolor="white", linewidth=1.5)
ax2.text(1.4, alive[0] / 2, f"alive\n{alive[-1]:.0f}% at maturity", color="white", fontsize=10, weight="bold",
         va="center")
ax2.text(11.8, alive[-1] + out_high[-1] / 2, f"out above 5%\n{out_high[-1]:.0f}%", color="white", fontsize=10,
         weight="bold", va="center", ha="right")
ax2.text(11.8, 100 - out_low[-1] / 2, f"out below 2%  {out_low[-1]:.0f}%", color="white", fontsize=9,
         weight="bold", va="center", ha="right")
ax2.set(title="What happens to each path", xlabel="quarter", ylabel="% of paths", xticks=[1, 4, 8, 12],
        xlim=(1, 12), ylim=(0, 100))
fig.savefig(OUT / "toy.png")
plt.close(fig)

# ---- 3. Price against strike
strikes = np.linspace(0.8, 1.2, 9)
runs = [price(**{**TERMS, "k": k}, market_data=MARKET, paths=100_000) for k in strikes]
gated = np.array([r["price_usd"] for r in runs]) / 1e3
ungated = np.array([r["ungated_usd"] for r in runs]) / 1e3
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.fill_between(strikes, gated, ungated, color=MUTED, alpha=0.12, lw=0)
ax.plot(strikes, ungated, color=MUTED, lw=2, marker="o", ms=5, mec="white")
ax.plot(strikes, gated, color=BLUE, lw=2.5, marker="o", ms=6, mec="white")
ax.text(1.205, ungated[-1], "no barrier", color=INK, va="center")
ax.text(1.205, gated[-1], "range barrier", color=BLUE, va="center", weight="bold")
ax.text(1.115, (gated[6] + ungated[6]) / 2, "value lost\nto the corridor", color=MUTED, ha="center", va="center")
i = 4
ax.annotate(f"USD {result['price_usd'] / 1e3:.1f}k at the money", (1.0, gated[i]), xytext=(1.04, gated[i] - 28),
            color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.set(title="Price per USD 1m notional", xlabel="strike k (put on S(T)/S(0))", ylabel="USD thousands",
       ylim=(0, None), xlim=(0.78, 1.32))
ax.grid(axis="y", color="#f0f0f0")
fig.savefig(OUT / "strike.png")
plt.close(fig)
