#!/usr/bin/env python3
"""Inspect score scales and ablations on frozen synthetic torsion decoys, without references.

This diagnoses a starting score; it does not measure native-fold discrimination.
"""

import argparse
import json
from dataclasses import replace
from math import pi
from statistics import median
from time import perf_counter

import numpy as np

from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.geometry import build_backbone
from proteinlab.engine.moves import seed_trans_proline
from proteinlab.engine.ramachandran import category_for, sample_favored

# Frozen before inspecting score outputs. These are synthetic diagnostic constructs,
# independent of the three product examples and all experimental/native structures.
SEQUENCES = (
    "ACDEFGHIKLMNPQRSTVWY",
    "GGGGAAAAKKKKDDDDEE",
    "APGVPGLPAPGVPGLP",
)
SEED = 20261205


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=int, default=24, help="Decoys per proposal family/sequence"
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    rng = np.random.Generator(np.random.PCG64(SEED))
    results = []
    for sequence in SEQUENCES:
        evaluator = MolecularEvaluator(sequence)
        base = build_backbone(sequence)
        angles = seed_trans_proline(sequence, base.torsions)
        cases = [("extended", angles)]
        for family in ("uniform_favored_centers", "uniform_torus"):
            for _ in range(args.samples):
                phi, psi = list(angles.phi), list(angles.psi)
                for index in range(len(sequence)):
                    if family == "uniform_favored_centers":
                        category = category_for(sequence, index, angles.omega[index])
                        if category is None:
                            continue
                        p, q = sample_favored(category, rng)
                    else:
                        p, q = rng.uniform(-pi, pi, size=2)
                    if phi[index] is not None and sequence[index] != "P":
                        phi[index] = float(p)
                    if psi[index] is not None:
                        psi[index] = float(q)
                cases.append((family, replace(angles, phi=tuple(phi), psi=tuple(psi))))
        records = []
        for index, (family, torsions) in enumerate(cases):
            started = perf_counter()
            model = build_backbone(sequence, torsions)
            scored = evaluator.evaluate(model)
            elapsed_ms = (perf_counter() - started) * 1000
            ca = model.coordinates[:, 1]
            centers = np.asarray(
                [
                    ca[i] if center is None else center
                    for i, center in enumerate(model.sidechain_centers)
                ]
            )
            first, second = np.triu_indices(len(sequence), 2)
            records.append(
                {
                    "id": index,
                    "family": family,
                    "elapsed_ms": elapsed_ms,
                    "ca_radius_of_gyration_angstrom": float(
                        np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1)))
                    ),
                    "minimum_non_neighbor_center_distance_angstrom": float(
                        np.linalg.norm(centers[first] - centers[second], axis=1).min()
                    ),
                    "invalid_reason": scored.invalid_reason,
                    "objective": scored.objective.model_dump(mode="json")
                    if scored.objective
                    else None,
                }
            )
        valid = [record for record in records if record["objective"] is not None]
        names = list(valid[0]["objective"]["weighted_components"]) if valid else []
        matrix = np.asarray(
            [
                [record["objective"]["weighted_components"][name] for name in names]
                for record in valid
            ]
        )
        summaries = {}
        for column, name in enumerate(names):
            values = matrix[:, column]
            summaries[name] = {
                "min": float(values.min()),
                "median": float(np.median(values)),
                "max": float(values.max()),
                "std": float(values.std()),
            }
        # Exact omission is a diagnostic ablation; all production terms stay enabled.
        ablations = {}
        for omitted in [None, *names]:
            best = (
                min(
                    valid,
                    key=lambda row: (
                        row["objective"]["total"]
                        - (row["objective"]["weighted_components"][omitted] if omitted else 0)
                    ),
                )
                if valid
                else None
            )
            ablations[omitted or "full"] = best["id"] if best else None
        correlations = {}
        for i, left in enumerate(names):
            for j in range(i + 1, len(names)):
                if len(valid) > 1 and matrix[:, i].std() > 0 and matrix[:, j].std() > 0:
                    correlations[f"{left}:{names[j]}"] = float(
                        np.corrcoef(matrix[:, i], matrix[:, j])[0, 1]
                    )
        results.append(
            {
                "sequence": sequence,
                "valid": len(valid),
                "attempted": len(records),
                "score_weights": evaluator.config.model_dump(mode="json"),
                "dataset_versions": evaluator.data.dataset_versions,
                "median_evaluation_ms": median(row["elapsed_ms"] for row in records),
                "weighted_scales": summaries,
                "weighted_correlations": correlations,
                "winner_by_omitted_term": ablations,
                "cases": records,
            }
        )
    print(
        json.dumps(
            {
                "method": "synthetic-score-diagnostics-v1",
                "seed": SEED,
                "samples_per_family": args.samples,
                "limitations": "Synthetic decoys; no native references, accuracy or calibrated free-energy claim.",
                "results": results,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
