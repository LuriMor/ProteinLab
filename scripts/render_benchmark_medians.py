"""Render the README's shared-target medians and per-target native-engine comparisons."""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/benchmarks/shared-target-results-v1.json"
BG, TRACK, TEXT, MUTED = "#111b1f", "#1f3036", "#edf6f6", "#aac0c3"
COLORS = {"search": "#4ca5b0", "native": "#59abc6", "casp": "#6bd4bf"}
COMPARATORS = [
    ("proteinlab", "ProteinLab", "#6bd4bf"),
    ("quark", "QUARK QE", "#87b7ef"),
    ("rosetta", "Rosetta Abinitio", "#a1aeb9"),
]


def progress_bar(ax, y, width, color):
    ax.add_patch(
        FancyBboxPatch(
            (0, y - 0.21),
            width,
            0.42,
            boxstyle="round,pad=0,rounding_size=0.9",
            mutation_aspect=0.13,
            linewidth=0,
            facecolor=color,
        )
    )


def render_medians(methods):
    fig = plt.figure(figsize=(12, 6.65), dpi=150, facecolor=BG)
    fig.text(
        0.05, 0.907, "ProteinLab / shared-target benchmark", color=TEXT, fontsize=22, weight="bold"
    )
    fig.text(
        0.05,
        0.862,
        "Median GDT-TS · SUMO1 and acylphosphatase · higher is better",
        color=MUTED,
        fontsize=12,
    )

    ax = fig.add_axes((0.365, 0.112, 0.582, 0.69), facecolor=BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=12, labelsize=10, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#2a3c40", linewidth=0.75)

    row_transform = fig.transFigure + ax.transAxes.inverted()
    label_x = row_transform.transform((0.05, 0))[0]
    for y, method in enumerate(methods):
        ax.text(
            label_x,
            y,
            method["label"],
            transform=ax.get_yaxis_transform(),
            va="center",
            color=TEXT,
            fontsize=12,
        )
        progress_bar(ax, y, 100, TRACK)
        scores = method["scores"]
        if any(score is None for score in scores):
            ax.text(1.6, y, "No model", va="center", fontsize=10, color=MUTED)
            continue
        assert len(scores) == 2 and all(0 <= score <= 100 for score in scores)
        midpoint = (sum(scores, Decimal(0)) / 2).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        progress_bar(ax, y, float(midpoint), COLORS[method["group"]])
        ax.text(
            float(midpoint) + 1.6,
            y,
            f"{midpoint:.2f}",
            va="center",
            fontsize=11,
            weight="bold",
            color=TEXT,
        )

    fig.savefig(ROOT / "docs/assets/benchmark-medians.png", facecolor=BG)
    plt.close(fig)


def render_targets(targets):
    fig = plt.figure(figsize=(12, 9), dpi=150, facecolor=BG)
    fig.text(0.05, 0.933, "ProteinLab, QUARK and Rosetta", fontsize=22, weight="bold", color=TEXT)
    fig.text(
        0.05,
        0.895,
        "Selected-model GDT-TS · matching residue masks, different inputs and search budgets",
        fontsize=12,
        color=MUTED,
    )
    for index, (_, label, color) in enumerate(COMPARATORS):
        x = 0.05 + 0.16 * index
        fig.text(x, 0.853, "●", color=color, fontsize=10)
        fig.text(x + 0.017, 0.853, label, color=TEXT, fontsize=10)

    ax = fig.add_axes((0.238, 0.06, 0.71, 0.76), facecolor=BG)
    ax.set_xlim(0, 111)
    ax.set_ylim(4.2 * len(targets) - 0.1, -0.4)
    ax.set_axis_off()
    label_x = (fig.transFigure + ax.transAxes.inverted()).transform((0.05, 0))[0]
    label_transform = ax.get_yaxis_transform()
    for index, target in enumerate(targets):
        top = 4.2 * index
        ax.text(
            label_x,
            top,
            target["title"],
            transform=label_transform,
            va="center",
            color=TEXT,
            fontsize=13,
            weight="bold",
        )
        for row, (key, label, color) in enumerate(COMPARATORS):
            y = top + 1 + 0.84 * row
            ax.text(
                label_x,
                y,
                label,
                transform=label_transform,
                va="center",
                color=MUTED,
                fontsize=10.5,
            )
            score = target[key]
            progress_bar(ax, y, 100, TRACK)
            if score is None:
                ax.text(1.6, y, "No scored run", va="center", color=MUTED, fontsize=10)
            else:
                progress_bar(ax, y, float(score), color)
            ax.text(
                111,
                y,
                "—" if score is None else f"{score:.2f}",
                ha="right",
                va="center",
                color=color if score is not None else MUTED,
                fontsize=11,
                weight="bold",
            )

    fig.savefig(ROOT / "docs/assets/benchmark-targets.png", facecolor=BG)
    plt.close(fig)


def main():
    data = json.loads(DATA.read_text(), parse_float=Decimal)
    plt.rcParams["font.family"] = "DejaVu Sans"
    render_medians(data["methods"])
    render_targets(data["grouped_comparison"])


if __name__ == "__main__":
    main()
