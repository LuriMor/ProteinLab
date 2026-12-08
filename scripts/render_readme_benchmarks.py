"""Render current and historical README panels from recorded benchmark results.

Optional tooling: Python with Matplotlib. No folding or inference is performed.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BG, TRACK, TEXT, MUTED = "#111b1f", "#1f3036", "#edf6f6", "#aac0c3"
COLORS = {
    "Learned guidance": "#6bd4bf",
    "Generated guidance": "#59abc6",
    "Classical fallback": "#dab87b",
    "search": "#4ca5b0",
    "native": "#59abc6",
    "casp": "#6bd4bf",
}


def bars(fig, rect, rows, *, labels_at=0.05):
    ax = fig.add_axes(rect, facecolor=BG)
    ax.set_xlim(0, 104)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=9, labelsize=11, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#2a3c40", linewidth=0.75)
    label_x = (fig.transFigure + ax.transAxes.inverted()).transform((labels_at, 0))[0]
    for index, (label, score, color) in enumerate(rows):
        ax.text(
            label_x,
            index,
            label,
            transform=ax.get_yaxis_transform(),
            va="center",
            color=TEXT,
            fontsize=12,
        )
        ax.barh(index, 100, height=0.43, color=TRACK)
        if score is None:
            ax.text(1.6, index, "No model", va="center", color=MUTED, fontsize=11)
        else:
            ax.barh(index, score, height=0.43, color=color)
            ax.text(
                score + 1.3,
                index,
                f"{score:.2f}",
                va="center",
                color=TEXT,
                fontsize=11,
                weight="bold",
            )


def render_current(data):
    fig = plt.figure(figsize=(13, 9), dpi=150, facecolor=BG)
    fig.text(
        0.05,
        0.943,
        "ProteinLab / current workspace benchmarks",
        fontsize=23,
        weight="bold",
        color=TEXT,
    )
    fig.text(
        0.05,
        0.903,
        "Hybrid v11 · experimental GDT-TS · 0–100 · 8 December 2026",
        fontsize=12,
        color=MUTED,
    )
    fig.text(0.05, 0.851, "Guided CASP panel", fontsize=14, weight="bold", color=TEXT)
    fig.text(
        0.52,
        0.851,
        f"Mean {data['guided_mean_gdt_ts']:.2f} · 3 seeds per target · 512 evaluations",
        fontsize=11,
        color=COLORS["Learned guidance"],
    )
    guided = [r for r in data["rows"] if r["panel"] == "guided_casp"]
    bars(
        fig,
        (0.39, 0.63, 0.56, 0.18),
        [(r["label"], r["mean_gdt_ts"], COLORS[r["mode"]]) for r in guided],
    )
    fig.text(
        0.05,
        0.545,
        "Additional controls · 2,048 evaluations",
        fontsize=14,
        weight="bold",
        color=TEXT,
    )
    for x, mode in ((0.05, "Generated guidance"), (0.32, "Classical fallback")):
        fig.text(x, 0.505, "● " + mode, color=COLORS[mode], fontsize=11)
    controls = [r for r in data["rows"] if r["panel"] == "additional_control"]
    bars(
        fig,
        (0.39, 0.135, 0.56, 0.33),
        [
            (
                f"{r['label']} · {r['seed_count']} seed" + ("s" if r["seed_count"] != 1 else ""),
                r["mean_gdt_ts"],
                COLORS[r["mode"]],
            )
            for r in controls
        ],
    )
    fig.text(
        0.05,
        0.057,
        "Controls are outside the CASP mean. Retrospective targets; not a blind CASP entry.",
        color=MUTED,
        fontsize=11,
    )
    fig.text(
        0.05,
        0.026,
        "Source: docs/benchmarks/readme-results-2026-12-08.json · fixed Cα masks · selected predictions",
        color=MUTED,
        fontsize=10,
    )
    output = ROOT / "docs/assets/benchmark-workspace-v11-2026-12.png"
    fig.savefig(output, facecolor=BG)
    plt.close(fig)
    print(output)


def render_historical(data):
    fig = plt.figure(figsize=(13, 8), dpi=150, facecolor=BG)
    fig.text(
        0.05,
        0.94,
        "ProteinLab / earlier shared-target methods",
        fontsize=23,
        weight="bold",
        color=TEXT,
    )
    fig.text(
        0.05,
        0.895,
        "Historical SUMO1 + acylphosphatase · median of two target scores · GDT-TS",
        fontsize=12,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.853,
        "Different targets from current v11 CASP results; these measurements are unchanged.",
        fontsize=11,
        color=MUTED,
    )
    rows = [(m["label"], m["median_gdt_ts"], COLORS[m["group"]]) for m in data["methods"]]
    bars(fig, (0.425, 0.15, 0.525, 0.65), rows)
    fig.text(
        0.05,
        0.055,
        "ProteinLab: 3 seeds per target. Native inputs and budgets differ. RosettaCM found no template.",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.025,
        "Source: docs/benchmarks/shared-target-results-v1.json · no v11 score inferred for these two masks",
        fontsize=10,
        color=MUTED,
    )
    output = ROOT / "docs/assets/benchmark-methods-2026-12.png"
    fig.savefig(output, facecolor=BG)
    plt.close(fig)
    print(output)


def render_comparison(historical, current):
    fig = plt.figure(figsize=(13, 10), dpi=150, facecolor=BG)
    fig.text(
        0.05, 0.945, "ProteinLab / algorithm comparison", fontsize=24, weight="bold", color=TEXT
    )
    fig.text(
        0.05,
        0.905,
        "Selected-model GDT-TS · 0–100 · higher is better · updated 8 December 2026",
        fontsize=12,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.85,
        "Shared-target comparison · SUMO1 + acylphosphatase",
        fontsize=14,
        weight="bold",
        color=TEXT,
    )
    rows = [(m["label"], m["median_gdt_ts"], COLORS[m["group"]]) for m in historical["methods"]]
    bars(fig, (0.425, 0.29, 0.525, 0.52), rows)
    fig.text(
        0.05,
        0.205,
        "Latest Hybrid v11 · separate three-domain CASP panel",
        fontsize=14,
        weight="bold",
        color=TEXT,
    )
    bars(
        fig,
        (0.425, 0.125, 0.525, 0.045),
        [
            (
                "ProteinLab-CASP Hybrid · automatic v11",
                current["guided_mean_gdt_ts"],
                COLORS["Learned guidance"],
            )
        ],
    )
    fig.text(
        0.05,
        0.055,
        "Top: median of two target scores. Bottom: mean of three CASP domains. Cohorts differ.",
        fontsize=11,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.03,
        "ProteinLab: 3 seeds per target. Native inputs and budgets differ. No v11 score inferred for SUMO1/1APS.",
        fontsize=10,
        color=MUTED,
    )
    output = ROOT / "docs/assets/benchmark-all-algorithms-2026-12.png"
    fig.savefig(output, facecolor=BG)
    plt.close(fig)
    print(output)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    current = json.loads((ROOT / "docs/benchmarks/readme-results-2026-12-08.json").read_text())
    historical = json.loads((ROOT / "docs/benchmarks/shared-target-results-v1.json").read_text())
    render_current(current)
    render_historical(historical)
    render_comparison(historical, current)


if __name__ == "__main__":
    main()
