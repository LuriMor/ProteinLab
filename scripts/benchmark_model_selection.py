#!/usr/bin/env python3
"""Compare an energy minimum and a reference-blind consensus on the same candidates."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from proteinlab.engine.structural_metrics import kabsch_ca

TIME_BINS = 16
NEIGHBOR_QUANTILE = 0.25


def consensus_index(coordinates, energy, calls, total_calls):
    """Choose an actual candidate representative, using only predicted coordinates and scores."""
    bins = (calls - 1) * TIME_BINS // total_calls
    representatives = []
    for bin_id in np.unique(bins):
        indices = np.flatnonzero(bins == bin_id)
        representatives.append(int(indices[energy[indices].argmin()]))
    # Chronological bin coverage gives long-lived basins representation.
    # Exact repeats do not vote twice.
    _, unique = np.unique(coordinates[representatives], axis=0, return_index=True)
    representatives = np.asarray(representatives)[np.sort(unique)]
    if len(representatives) <= 2:
        return int(np.argmin(energy)), len(representatives), None
    distance = np.zeros((len(representatives), len(representatives)))
    for i, first in enumerate(representatives):
        for j, second in enumerate(representatives[:i]):
            fit = kabsch_ca(coordinates[first], coordinates[second])
            if fit is None:
                return int(np.argmin(energy)), len(representatives), None
            distance[i, j] = distance[j, i] = fit.rmsd_angstrom
    cutoff = np.quantile(distance[np.triu_indices(len(representatives), 1)], NEIGHBOR_QUANTILE)
    neighbors = distance <= cutoff
    local_mean = (distance * neighbors).sum(axis=1) / neighbors.sum(axis=1)
    index = np.lexsort(
        (calls[representatives], energy[representatives], local_mean, -neighbors.sum(axis=1))
    )[0]
    return int(representatives[index]), len(representatives), float(cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for line in (args.input / "rows.jsonl").read_text().splitlines():
        run = json.loads(line)
        if run["status"] != "completed":
            continue
        target, algorithm, seed = (run[key] for key in ("construct", "algorithm", "seed"))
        with np.load(args.input / f"{target}-{algorithm}-{seed}" / "candidates-ca.npz") as saved:
            index, count, cutoff = consensus_index(
                saved["coordinates"],
                saved["energy"],
                saved["score_call"],
                run["coarse_evaluations"],
            )
            # Reference-dependent scores enter here, after the prediction has been selected.
            rows.append(
                {
                    "construct": target,
                    "algorithm": algorithm,
                    "seed": seed,
                    "representatives": count,
                    "cutoff_angstrom": cutoff,
                    "selected_call": int(saved["score_call"][index]),
                    "selected_energy": float(saved["energy"][index]),
                    "tm_energy": run["selected"]["tm_score"],
                    "tm_consensus": float(saved["tm_score"][index]),
                    "tm_best_generated": run["best_generated_by_tm"]["tm_score"],
                }
            )
    with args.output.open("x") as stream:
        json.dump(
            {"time_bins": TIME_BINS, "neighbor_quantile": NEIGHBOR_QUANTILE, "rows": rows},
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    for key in ("tm_energy", "tm_consensus", "tm_best_generated"):
        print(key, mean(row[key] for row in rows))


if __name__ == "__main__":
    main()
