#!/usr/bin/env python3
"""Generate matched T0181 trajectories under frozen sequence-only contact lists."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from benchmark_global_compaction import SEEDS
from benchmark_sampling import SOLVERS, digest, search, write_json

from proteinlab.engine import atomic_packing, energy
from proteinlab.engine.atomic import audit_atomic_geometry, validate_atomic_model
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.hybrid import evaluation_allocation
from proteinlab.engine.hybrid_solver import hybrid_library
from proteinlab.engine.structure import validate_geometry
from proteinlab.research.contact_restraints import ContactRestraints

ARMS = ("mi", "mj")
PAIR_COUNT = 12
POTENTIAL = {"cutoff": 8.0, "width": 16.0, "weight": 180.0}


def solve(job):
    sequence, algorithm, seed, arm, pairs, cap, output = job
    restraints = ContactRestraints(pairs, size=len(sequence), **POTENTIAL)
    ordinary_score_cap = energy.MAX_SCORE_RESIDUES
    ordinary_packing_cap = atomic_packing.MAX_SCORE_RESIDUES
    # The launcher admits only the pinned full-length research construct.
    energy.MAX_SCORE_RESIDUES = atomic_packing.MAX_SCORE_RESIDUES = len(sequence)
    try:
        result, columns, record = search(
            sequence,
            algorithm,
            seed,
            ExecutionBudget(max_evaluations=cap, max_wall_ms=600_000),
            0.25,
            energy.EnergyConfig(),
            False,
            True,
            "sequence",
            capture_backbones=True,
            size_pressure=0.5,
            contact_restraints=restraints,
        )
    finally:
        energy.MAX_SCORE_RESIDUES = ordinary_score_cap
        atomic_packing.MAX_SCORE_RESIDUES = ordinary_packing_cap
    coarse_cap = sum(evaluation_allocation(cap)[:-1]) if algorithm == "hybrid" else cap
    if record["coarse_evaluations"] != coarse_cap or record["evaluations"] > cap:
        raise ValueError(f"Unmatched evaluation accounting for {algorithm}/{seed}/{arm}")
    if not validate_geometry(result.best_model).valid:
        raise ValueError(f"Invalid selected backbone for {algorithm}/{seed}/{arm}")
    label = f"T0181-{algorithm}-{seed}-{arm}"
    path = output / f"{label}.npz"
    np.savez_compressed(path, **columns, selected=result.best_model.coordinates)
    packing = None
    if (atomic := getattr(result, "atomic", None)) is not None:
        library = hybrid_library()
        validate_atomic_model(atomic.best_model, library)
        audit = audit_atomic_geometry(atomic.best_model, library)
        packing = {
            "hard_clear": audit.hard_sterics.hard_steric_valid,
            "hard_intersections": audit.hard_sterics.hard_intersection_count,
            "evaluated": atomic.evaluations,
        }
    row = {
        "label": label,
        "construct": "T0181",
        "algorithm": algorithm,
        "seed": seed,
        "arm": arm,
        "outputs_sha256": digest(path),
        "packing": packing,
        **record,
    }
    write_json(output / f"{label}.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (target,) = json.loads(args.inputs.read_bytes())
    ranking = json.loads(args.rankings.read_bytes())
    sequence, cap = target["sequence"], target["cap"]
    if (
        target["id"] != "T0181"
        or ranking["target"] != "T0181"
        or sequence != ranking["query"]
        or len(sequence) != 111
        or cap != 1024
        or ranking["minimum_separation"] != 24
    ):
        raise ValueError("Expected the matching full T0181 sequence and frozen attempt cap")
    pairs = {
        arm: tuple((left, right) for left, right, _ in ranking["diverse"][arm][:PAIR_COUNT])
        for arm in ARMS
    }
    if any(
        len(contacts) != PAIR_COUNT or any(right - left < 24 for left, right in contacts)
        for contacts in pairs.values()
    ):
        raise ValueError("Both arms require twelve frozen long-range contact pairs")
    jobs = [
        (sequence, algorithm, seed, arm, pairs[arm], cap, args.output)
        for seed in SEEDS
        for algorithm in SOLVERS
        for arm in ARMS
    ]
    args.output.mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(solve, jobs))
    write_json(
        args.output / "sealed.json",
        {
            "inputs_sha256": digest(args.inputs),
            "rankings_sha256": digest(args.rankings),
            "potential": POTENTIAL,
            "budget": {"max_evaluations": cap},
            "pairs": pairs,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
