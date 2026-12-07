"""Render the documented benchmark summary with Matplotlib (optional tooling)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/assets/benchmark-overview.png"
BENCHMARK = json.loads((ROOT / "docs/benchmarks/shared-target-results-v1.json").read_text())
SHARED = {method["id"]: method["scores"] for method in BENCHMARK["methods"]}
BY_TARGET = {row["target"]: row for row in BENCHMARK["grouped_comparison"]}
# Ubiquitin and villin scores come from the exact-mask tables in the guide.
METHODS = [
    "CASP Classical · profile",
    "CASP Classical · donor packet¹",
    "CASP Hybrid · direct",
    "CASP Hybrid · donor fusion¹",
    "Rosetta Abinitio",
    "QUARK QE",
    "RosettaCM",
    "Simulated annealing²",
    "Genetic algorithm²",
    "Replica exchange²",
    "Staged hybrid²",
]
DATA = np.array(
    [
        [20.94, 43.33, *SHARED["casp-classical"]],
        [61.18, 53.57, 63.78, np.nan],
        [85.86, 73.57, *SHARED["casp-hybrid"]],
        [np.nan, np.nan, *SHARED["casp-hybrid-fusion"]],
        [34.54, 45.71, *SHARED["rosetta"]],
        [BY_TARGET["1UBQ"]["quark"], BY_TARGET["1VII"]["quark"], *SHARED["quark"]],
        [np.nan, np.nan, *SHARED["rosetta-cm"]],
        *[[np.nan, np.nan, *SHARED[method]] for method in ("sa", "ga", "remc", "hybrid")],
    ],
    dtype=float,
)
BG, PANEL, TEXT, MUTED = "#0d141c", "#15212c", "#edf5fa", "#a6bac8"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
    }
)
fig = plt.figure(figsize=(15, 15), facecolor=BG)
fig.text(0.055, 0.966, "ProteinLab | structural accuracy", fontsize=24, weight="bold")
fig.text(0.055, 0.94, "Selected-model GDT-TS · 0–100 · higher is better", fontsize=13, color=MUTED)
ax = fig.add_axes([0.30, 0.465, 0.65, 0.42], facecolor=PANEL)
cmap = plt.get_cmap("YlGnBu").copy()
cmap.set_bad(PANEL)
ax.imshow(np.ma.masked_invalid(DATA), cmap=cmap, vmin=0, vmax=100, aspect="auto")
ax.set_xticks(
    range(4),
    [
        "Ubiquitin\n1UBQ A1–76",
        "Villin\n1VII A42–76",
        "SUMO1\n1A5R A20–97",
        "Acylphosphatase\n1APS A1–98",
    ],
)
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=12)
ax.set_yticks(range(len(METHODS)), METHODS)
for i, row in enumerate(DATA):
    for j, val in enumerate(row):
        ax.text(
            j,
            i,
            f"{val:.2f}" if np.isfinite(val) else "—",
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            color=TEXT if val > 65 or not np.isfinite(val) else "#09202b",
        )
ax.set_xticks(np.arange(-0.5, 4), minor=True)
ax.set_yticks(np.arange(-0.5, len(METHODS)), minor=True)
ax.grid(which="minor", color=BG, linewidth=3)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.text(
    0.055,
    0.425,
    "¹ Experimental prepared inputs. Classical donor row uses 10-mers for ubiquitin/villin and 20-mers for SUMO1.",
    fontsize=11,
    color=MUTED,
)
fig.text(
    0.055,
    0.403,
    "² Research runs with a length override. — No selected result for this target and protocol.",
    fontsize=11,
    color=MUTED,
)
fig.text(
    0.055,
    0.381,
    "ProteinLab cells use three seeds and 512 evaluations. Native budgets and input preparation differ.",
    fontsize=11,
    color=MUTED,
)

ax2 = fig.add_axes([0.30, 0.185, 0.65, 0.125], facecolor=PANEL)
casps = np.array(
    [[29.89, 28.57, 16.91], [33.70, 30.84, 21.93], [np.nan, 92.53, np.nan], [62.50, np.nan, np.nan]]
)
ax2.imshow(np.ma.masked_invalid(casps), cmap=cmap, vmin=0, vmax=100, aspect="auto")
ax2.set_xticks(range(3), ["T1152-D1", "T1006-D1", "T0815-D1"])
ax2.xaxis.tick_top()
ax2.set_yticks(
    range(4), ["CASP Classical v4", "Rosetta Abinitio", "RosettaCM · template", "QUARK QE"]
)
ax2.tick_params(length=0, pad=9)
for i, row in enumerate(casps):
    for j, val in enumerate(row):
        ax2.text(
            j,
            i,
            f"{val:.2f}" if np.isfinite(val) else "—",
            ha="center",
            va="center",
            color=TEXT if val > 65 or not np.isfinite(val) else "#09202b",
            fontsize=12,
            weight="bold",
        )
for spine in ax2.spines.values():
    spine.set_visible(False)
fig.text(
    0.055,
    0.344,
    "Historical CASP target panel · different constructs from the native controls above",
    fontsize=12,
    weight="bold",
)
fig.text(
    0.055,
    0.155,
    "RosettaCM admitted a template on T1006. QUARK T1006/T0815 have no scored endpoint in this summary.",
    fontsize=10,
    color=MUTED,
)
fig.text(
    0.055,
    0.115,
    "Published AlphaFold references · different cohorts and selection protocols",
    fontsize=14,
    weight="bold",
)
fig.text(
    0.055, 0.084, "AlphaFold 1     CASP13 first-place entry (A7D)", fontsize=12, color="#8fd3c6"
)
fig.text(
    0.055, 0.058, "AlphaFold 2     CASP14 median domain GDT-TS 92.4", fontsize=12, color="#8fd3c6"
)
fig.text(
    0.055,
    0.025,
    "Sources, masks, versions and limitations · docs/PROTEINLAB_CASP_GUIDE.md",
    fontsize=10,
    color=MUTED,
)
fig.savefig(OUTPUT, dpi=160, facecolor=BG)
print(OUTPUT)
