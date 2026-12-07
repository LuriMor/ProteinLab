"""Render medians over the shared SUMO1/acylphosphatase benchmark panel."""

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    "Simulated\nannealing",
    "Genetic\nalgorithm",
    "Replica\nexchange",
    "GA → REMC\n→ SA",
    "RosettaCM",
    "Rosetta\nAbinitio",
    "QUARK\nQE",
    "CASP Classical\nprofile",
    "CASP Hybrid\ndirect v8",
    "CASP Hybrid\nfusion¹",
]
# Two exact experimental masks. Each ProteinLab value is a three-seed mean.
# Native-engine values are their single selected endpoints.
VALUES = [None] * 5 + [
    [29.81, 26.02],
    [63.78, 53.32],
    [22.01, 17.18],
    [64.10, 68.20],
    [65.06, 65.82],
]
BG, TEXT, MUTED = "#0d141c", "#edf5fa", "#a6bac8"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)
fig, ax = plt.subplots(figsize=(17, 9), facecolor=BG)
fig.subplots_adjust(left=0.075, right=0.97, bottom=0.28, top=0.81)
ax.set_facecolor(BG)
fig.text(0.075, 0.94, "ProteinLab | algorithm benchmark comparison", fontsize=25, weight="bold")
fig.text(
    0.075, 0.895, "Median selected-model GDT-TS across two shared targets", fontsize=16, color=MUTED
)
fig.text(
    0.075,
    0.855,
    "SUMO1 1A5R A20–97 + acylphosphatase 1APS A1–98 · experimental model 1",
    fontsize=12,
    color=MUTED,
)
ax.set_ylim(0, 100)
ax.set_xlim(-0.5, len(METHODS) - 0.5)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_ylabel("Median GDT-TS · higher is better", fontsize=13, labelpad=14)
ax.set_xticks(range(len(METHODS)), METHODS, fontsize=10)
ax.tick_params(axis="x", length=0, pad=15)
ax.grid(axis="y", color="#293743", linewidth=0.8)
for side in ["top", "right", "bottom"]:
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color("#435361")
medians = []
for i, values in enumerate(VALUES):
    if values is None:
        ax.axvspan(i - 0.43, i + 0.43, ymin=0, ymax=0.95, color="#15212c", alpha=0.5)
        ax.text(
            i,
            45,
            "Awaiting\nmatched\nbenchmark",
            ha="center",
            va="center",
            fontsize=10,
            color=MUTED,
        )
        continue
    median = float(np.median(values))
    medians.append((METHODS[i].replace("\n", " "), median))
    color = "#75dfc3" if i >= 7 else "#55afdc"
    ax.plot([i, i], [min(values), max(values)], color=color, linewidth=3, alpha=0.5)
    ax.scatter([i, i], values, facecolors=BG, edgecolors=color, s=42, zorder=4)
    ax.scatter(i, median, color=color, s=160, marker="D", zorder=5)
    ax.annotate(
        str(
            (sum(Decimal(str(v)) for v in values) / 2).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        ),
        (i, median),
        xytext=(0, 19),
        textcoords="offset points",
        ha="center",
        fontsize=15,
        weight="bold",
        color=color,
    )
fig.text(
    0.075,
    0.16,
    "◆ Median     ○ Individual target scores     Horizontal position identifies methods.",
    fontsize=12,
    color=MUTED,
)
fig.text(
    0.075,
    0.12,
    "¹ Fusion is an experimental prepared input. ProteinLab uses 3 seeds × 512 evaluations per target.",
    fontsize=12,
    color=MUTED,
)
fig.text(
    0.075,
    0.08,
    "Rosetta and QUARK use their native budgets. Two-target medians provide limited accuracy evidence.",
    fontsize=12,
    color=MUTED,
)
fig.text(
    0.075, 0.04, "Sources and limitations · docs/PROTEINLAB_CASP_GUIDE.md", fontsize=11, color=MUTED
)
fig.savefig(ROOT / "docs/assets/benchmark-medians.png", dpi=150, facecolor=BG)
print(medians)
assert np.allclose([m[1] for m in medians], [27.915, 58.55, 19.595, 66.15, 65.44])
