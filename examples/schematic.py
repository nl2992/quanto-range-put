"""Process schematic of quanto-range-put, saved as docs/schematic.png.

    python examples/schematic.py

a: market data -> calibrated inputs -> Monte Carlo -> price, with the independent checks.
b: one simulated quarter, from three normals to the corridor check and the equity step.
c: the payoff, a put on S(T)/S(0) switched off by any fixing outside the corridor.
The figures in panel a are the report's 20 November 2026 results; the small plots are toys.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrow, FancyArrowPatch, FancyBboxPatch, Polygon

GREEN, GREEN_E, GREEN_T = "#dde8cb", "#7f9a5a", "#4f6b2e"
BLUE, BLUE_E, BLUE_T = "#cce3f7", "#5b8fc7", "#1f4e8c"
YELLOW, YELLOW_E, YELLOW_T = "#fbefc4", "#c9a43a", "#8a6a12"
LILAC, LILAC_E, LILAC_T = "#e6d6ea", "#8e6a9a", "#5a2d6b"
RED_T, INK, MUTED = "#a33a35", "#1a1a1a", "#6b6b6b"

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm", "savefig.dpi": 220,
                     "savefig.facecolor": "white"})


def box(ax, x, y, w, h, fill, edge, text="", size=12, color=INK, weight="normal", r=1.2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge,
                                lw=1.8, ls=ls, zorder=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
                weight=weight, zorder=3, linespacing=1.35)


def fat_arrow(ax, x0, y0, x1, y1, colour, width=2.0):
    """Block arrow filled with a white-to-colour gradient, in the style of figures4papers."""
    dx, dy = x1 - x0, y1 - y0
    arrow = FancyArrow(x0, y0, dx, dy, width=width, head_width=width * 2.1, head_length=width * 1.4,
                       length_includes_head=True, fc="none", ec="#3a3a3a", lw=1.2, zorder=4)
    ax.add_patch(arrow)
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    angle = np.degrees(np.arctan2(dy, dx))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#f4f4f4", colour])
    xs, ys = arrow.get_xy()[:, 0], arrow.get_xy()[:, 1]
    img = ax.imshow(grad if abs(angle) < 45 or abs(angle) > 135 else grad.T[::-1], cmap=cmap, aspect="auto",
                    extent=(xs.min(), xs.max(), ys.min(), ys.max()), zorder=3, interpolation="bicubic")
    if abs(angle) > 135:
        img.set_data(grad[:, ::-1])
    img.set_clip_path(arrow)


def line_arrow(ax, p0, p1, colour=INK, ls="-", rad=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=16, color=colour, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def letter(ax, x, y, s):
    ax.text(x, y, s, fontsize=30, weight="bold", color=INK, va="top")


fig = plt.figure(figsize=(17, 9.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 170)
ax.set_ylim(0, 96)
ax.axis("off")

# ================= a: pipeline
letter(ax, 1, 95.5, "a")
rows = [(80, "SOFR futures\n& options", "CME", BLUE, BLUE_E, BLUE_T, "Rate model",
         "Hull-White\n$a$,  $\\eta(t)$ by quarter"),
        (66, "SX5E options", "Eurex", GREEN, GREEN_E, GREEN_T, "Equity",
         "lognormal SX5E\n$\\sigma_S$,  $r_{EUR}-q$"),
        (52, "FX, rates and\nSX5E history", "ECB, FRED", YELLOW, YELLOW_E, YELLOW_T, "Quanto & correlation",
         "$\\sigma_X$,  $\\rho_{S,X}$,  $\\rho_{S,r}$")]
for y, src, venue, fill, edge, tcol, title, body in rows:
    box(ax, 6, y - 4.5, 21, 9, fill, edge)
    ax.text(16.5, y + 0.9, src, ha="center", va="center", fontsize=12.5, color=INK, zorder=3, linespacing=1.3)
    ax.text(16.5, y - 3.2, venue, ha="center", va="center", fontsize=9.5, color=MUTED, style="italic", zorder=3)
    fat_arrow(ax, 28.5, y, 38, y, edge, width=2.2)
    ax.text(51, y + 6.2, title, ha="center", fontsize=13, weight="bold", color=tcol)
    box(ax, 40, y - 4.5, 22, 9, fill, edge, body, size=12.5)
    line_arrow(ax, (62.5, y), (70.6, 66 + (y - 66) * 0.35))

# stacked input vector, like a concatenated embedding
for k, (fill, edge) in enumerate([(YELLOW, YELLOW_E), (GREEN, GREEN_E), (BLUE, BLUE_E)]):
    ax.add_patch(plt.Rectangle((71, 55.5 + 7 * k), 2.6, 7, fc=fill, ec="#3a3a3a", lw=1.4, zorder=3))
ax.text(72.3, 53.6, "market_data\n.json", ha="center", va="top", fontsize=9.5, color=MUTED, family="monospace")
fat_arrow(ax, 75, 66, 83, 66, LILAC_E, width=2.2)

# Monte Carlo engine with a toy fan inside
ax.text(98.5, 82.6, "Monte Carlo engine", ha="center", fontsize=14, weight="bold", color=LILAC_T)
box(ax, 85, 50.5, 27, 30, LILAC, LILAC_E)
ax.text(98.5, 77.3, "400,000 paths · exact draws", ha="center", fontsize=10.5, color=INK)
inset = fig.add_axes([86.8 / 170, 53.2 / 96, 23.4 / 170, 20.5 / 96])
rng = np.random.default_rng(7)
q = np.arange(0, 13)
inset.axhspan(2, 5, color="white", alpha=0.9)
for j in range(14):
    path = 3.6 + np.cumsum(np.r_[0, rng.normal(0, 0.42, 12)])
    out = np.flatnonzero((path < 2) | (path > 5))
    stop = out[0] + 1 if out.size else 13
    colour = BLUE_E if not out.size else "#b9b9b9"
    inset.plot(q[:stop], path[:stop], color=colour, lw=1.4 if not out.size else 1.0)
    if out.size:
        inset.plot(q[out[0]], path[out[0]], "x", color=RED_T, ms=5, mew=1.8)
inset.set(xlim=(0, 12.4), ylim=(0.6, 6.6), xticks=[], yticks=[])
inset.text(0.3, 5.15, "5%", fontsize=8, color=MUTED)
inset.text(0.3, 1.45, "2%", fontsize=8, color=MUTED)
for s in inset.spines.values():
    s.set_color(LILAC_E)
inset.patch.set_facecolor("#f3ecf5")

fat_arrow(ax, 113.5, 66, 120.5, 66, LILAC_E, width=2.2)
box(ax, 122, 57, 23, 18, "#f7f2e8", "#b89b6a",
    "payoff at $T+\\Delta$\n$N\\,(k-S_T/S_0)^+$\n$\\times\\ \\mathbf{1}\\{$all 12 fixings\nin the corridor$\\}$", size=11)
fat_arrow(ax, 146, 66, 152, 66, LILAC_E, width=2.2)
ax.text(160.5, 69.5, "Price", ha="center", fontsize=15, weight="bold", color=LILAC_T)
ax.text(160.5, 64.5, "USD 17,068", ha="center", fontsize=15, weight="bold", color=INK)
ax.text(160.5, 60.8, "± 107 per USD 1m", ha="center", fontsize=10.5, color=MUTED)

# independent checks, as a dashed loop over the top
ax.plot([160.5, 160.5, 98.5, 98.5], [73, 90.5, 90.5, 85.8], color=RED_T, ls=(0, (4, 3)), lw=1.6, zorder=1)
line_arrow(ax, (98.5, 87), (98.5, 85.6), RED_T)
ax.text(129.5, 91.6, "Checks: quadrature USD 17,062,  forward-measure closed form,  limit cases",
        ha="center", fontsize=11.5, color=RED_T, style="italic")
ax.plot([3, 167], [45.5, 45.5], color="#e2e2e2", lw=1.2)

# ================= b: one quarter of the simulation
letter(ax, 1, 43.5, "b")
ax.text(52, 41.5, "One simulated quarter,  $T_{i-1}\\to T_i$", ha="center", fontsize=14, weight="bold", color=INK)
box(ax, 5, 20, 11, 12, "#f1f1f1", "#9a9a9a", "3 normals\n$\\varepsilon\\sim N(0,I)$", size=11)
fat_arrow(ax, 17, 26, 23.5, 26, "#9a9a9a", width=1.8)
box(ax, 25, 20, 13, 12, LILAC, LILAC_E, "exact\ncovariance\n$R\\,R^\\top$", size=11)
line_arrow(ax, (38.5, 29), (46, 33.5))
line_arrow(ax, (38.5, 23), (46, 13.5))
box(ax, 46.5, 28, 18, 10, BLUE, BLUE_E, "rate factor\n$x(T_i)$  and  $\\int\\, x\\,\\mathrm{d}t$", size=11)
box(ax, 46.5, 7.5, 18, 10, GREEN, GREEN_E, "SX5E step\nquanto drift", size=11)
fat_arrow(ax, 65.5, 33, 71.5, 33, BLUE_E, width=1.8)
box(ax, 73, 28, 15, 10, BLUE, BLUE_E, "fixing\n$L(T_i)$  closed form", size=10.5)
fat_arrow(ax, 89, 33, 95, 33, BLUE_E, width=1.8)
ax.add_patch(Polygon([[103, 39], [111, 33], [103, 27], [95, 33]], closed=True, fc="white", ec=BLUE_E, lw=1.8,
                     zorder=3))
ax.text(103, 33, "in\n[2%, 5%]?", ha="center", va="center", fontsize=10, zorder=4)
line_arrow(ax, (111, 33), (119, 37.5), GREEN_T)
ax.text(119.5, 37.8, "yes: path alive", fontsize=10.5, color=GREEN_T, weight="bold", va="center")
line_arrow(ax, (103, 27), (103, 21), RED_T)
ax.text(103, 19.8, "no: knocked out,\npays 0", fontsize=10.5, color=RED_T, weight="bold", ha="center", va="top")
line_arrow(ax, (65.5, 12.5), (80, 12.5))
ax.text(81, 12.5, "$\\ln S_{T_i}$ updated", fontsize=11, va="center")
ax.plot([125, 125, 22, 22], [35.8, 4, 4, 18.5], color=MUTED, lw=1.3, ls=(0, (3, 3)))
line_arrow(ax, (22, 17), (22, 19.6), MUTED)
ax.text(74, 2.2, "repeat for 12 quarters", ha="center", fontsize=10.5, color=MUTED, style="italic")

# ================= c: the payoff
letter(ax, 131, 43.5, "c")
ax.text(151, 41.5, "Payoff at $T+\\Delta$", ha="center", fontsize=14, weight="bold", color=INK)
pay = fig.add_axes([137.5 / 170, 9 / 96, 28 / 170, 27 / 96])
xs = np.linspace(0.5, 1.5, 200)
pay.fill_between(xs, 0, np.maximum(1 - xs, 0), color=BLUE, lw=0)
pay.plot(xs, np.maximum(1 - xs, 0), color=BLUE_T, lw=2.5, label="all 12 fixings inside")
pay.plot(xs, np.zeros_like(xs), color=RED_T, lw=2.5, ls=(0, (5, 3)), label="any fixing outside")
pay.axvline(1, color=MUTED, lw=1, ls=":")
pay.text(1.02, 0.28, "$k=1$", color=MUTED, fontsize=11)
pay.set_xlabel("$S(T)/S(0)$", fontsize=12)
pay.set_ylabel("USD per USD 1 of $N$", fontsize=10.5)
pay.set(xlim=(0.5, 1.5), ylim=(-0.03, 0.52), yticks=[0, 0.25, 0.5])
pay.legend(frameon=False, fontsize=9.5, loc="upper right")
for side in ("top", "right"):
    pay.spines[side].set_visible(False)

out = Path("docs")
out.mkdir(exist_ok=True)
fig.savefig(out / "schematic.png", bbox_inches="tight", pad_inches=0.15)
