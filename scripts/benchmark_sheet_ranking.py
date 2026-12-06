#!/usr/bin/env python3
"""Ablate a β-ladder geometry bonus on immutable previously scored Cα trajectories."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from proteinlab.engine import sheet_geometry
from proteinlab.engine.sheet_geometry import sheet_ladder_support

WEIGHTS = (0.0, 1.0, 3.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ledger = (args.input / "rows.jsonl").read_bytes()
    measurements = []
    for row in map(json.loads, ledger.splitlines()):
        if row["status"] != "completed":
            measurements.append(
                {key: row[key] for key in ("construct", "algorithm", "seed", "status")}
            )
            continue
        case = f"{row['construct']}-{row['algorithm']}-{row['seed']}"
        saved_path = args.input / case / "candidates-ca.npz"
        with np.load(saved_path) as saved:
            coordinates, energy = saved["coordinates"], saved["energy"]
            calls, tm_scores = saved["score_call"], saved["tm_score"]
            unique, inverse = np.unique(coordinates, axis=0, return_inverse=True)
            support = np.asarray([sheet_ladder_support(ca) for ca in unique])[inverse]
            np.savez_compressed(
                args.output / f"{case}.npz", score_call=calls, sheet_support=support
            )
            index = {weight: int(np.argmin(energy - weight * support)) for weight in WEIGHTS}
            # Only after rank decisions access retrospective labels.
            selected = {
                weight: {
                    "score_call": int(calls[i]),
                    "tm_score": float(tm_scores[i]),
                    "stock_energy": float(energy[i]),
                    "sheet_support": float(support[i]),
                }
                for weight, i in index.items()
            }
            measurements.append(
                {
                    "construct": row["construct"],
                    "algorithm": row["algorithm"],
                    "seed": row["seed"],
                    "candidate_archive_sha256": sha256(saved_path.read_bytes()).hexdigest(),
                    "status": "completed",
                    "selected": selected,
                    "max_sheet_support": float(support.max()),
                    "registered_policy_tm_score": row["selected"]["tm_score"],
                    "best_generated_tm_score": row["best_generated_by_tm"]["tm_score"],
                }
            )
    completed = [r for r in measurements if r["status"] == "completed"]
    summaries = {}
    for construct in sorted({r["construct"] for r in completed}):
        cases = [r for r in completed if r["construct"] == construct]
        summaries[construct] = {
            "n": len(cases),
            "mean_selected_tm": {
                w: mean(r["selected"][w]["tm_score"] for r in cases) for w in WEIGHTS
            },
            "mean_max_sheet_support": mean(r["max_sheet_support"] for r in cases),
        }
    report = {
        "method": "ca-registered-ladder-v1",
        "raw_ledger_sha256": sha256(ledger).hexdigest(),
        "metric_source_sha256": sha256(Path(sheet_geometry.__file__).read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "weights": WEIGHTS,
        "summary_by_construct": summaries,
        "cases": measurements,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
