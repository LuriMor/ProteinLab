#!/usr/bin/env python3
"""Seal equal-cap pivot and soluble-size-pressure ablations on approved constructs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from benchmark_sampling import SOLVERS, digest, search, write_json

from proteinlab.engine import atomic_packing, energy
from proteinlab.engine.atomic import audit_atomic_geometry, validate_atomic_model
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.hybrid import evaluation_allocation
from proteinlab.engine.hybrid_solver import hybrid_library
from proteinlab.engine.structure import validate_geometry

ARMS = {
    "control": (0.0, 0.0),
    "pivot": (0.25, 0.0),
    "pressure": (0.0, 0.5),
    "both": (0.25, 0.5),
}
SEEDS = (0, 1, 2)


def solve(job):
    construct, algorithm, seed, arm, cap, output = job
    sequence = construct["sequence"]
    ordinary_cap = energy.MAX_SCORE_RESIDUES
    if len(sequence) > ordinary_cap:
        # Input records explicitly designate the existing research-only full CASP target.
        if construct["id"] != "T0181" or len(sequence) != 111:
            raise ValueError("The isolated longer-input assay only admits CASP5 T0181")
        energy.MAX_SCORE_RESIDUES = atomic_packing.MAX_SCORE_RESIDUES = len(sequence)
    try:
        pivot, pressure = ARMS[arm]
        result, columns, record = search(
            sequence,
            algorithm,
            seed,
            ExecutionBudget(max_evaluations=cap, max_wall_ms=300_000),
            0.25,
            energy.EnergyConfig(),
            False,
            True,
            "sequence",
            capture_backbones=True,
            broad_pivot_probability=pivot,
            size_pressure=pressure,
        )
    finally:
        energy.MAX_SCORE_RESIDUES = atomic_packing.MAX_SCORE_RESIDUES = ordinary_cap
    if not validate_geometry(result.best_model).valid:
        raise ValueError("Selected backbone failed molecular geometry validation")
    coarse_cap = sum(evaluation_allocation(cap)[:-1]) if algorithm == "hybrid" else cap
    if record["coarse_evaluations"] != coarse_cap or record["evaluations"] > cap:
        raise ValueError(f"Unexpected accounting for {construct['id']}/{algorithm}/{seed}/{arm}")
    label = f"{construct['id']}-{algorithm}-{seed}-{arm}"
    path = output / f"{label}.npz"
    np.savez_compressed(path, **columns, selected=result.best_model.coordinates)
    packing = None
    atomic = getattr(result, "atomic", None)
    if atomic is not None:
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
        "construct": construct["id"],
        "algorithm": algorithm,
        "seed": seed,
        "arm": arm,
        "outputs_sha256": digest(path),
        "packing": packing,
        **record,
    }
    write_json(output / f"{label}.json", row)
    return row


def reuse_historical(construct, control_path, output):
    prior = json.loads(control_path.read_bytes())
    prior_seq = sha256((construct["sequence"] + "\n").encode("ascii")).hexdigest()
    if (
        prior["budget"]["max_evaluations"] != construct["cap"]
        or construct["id"] != "T0181"
        or prior["input_sha256"] != prior_seq
    ):
        raise ValueError("Archived control has a different construct or budget")
    rows = []
    for row in prior["rows"]:
        if row["proposal"] != "segment":
            continue
        target_label = f"{construct['id']}-{row['algorithm']}-{row['seed']}-control"
        coordinates = control_path.parent / f"{row['label']}.npz"
        if digest(coordinates) != row["outputs_sha256"]:
            raise ValueError("Archived control candidate bytes changed")
        rows.append(
            {
                **row,
                "label": target_label,
                "construct": construct["id"],
                "arm": "control",
                "archive_path": str(coordinates),
            }
        )
        write_json(output / f"{target_label}.json", rows[-1])
    if len(rows) != len(SOLVERS) * len(SEEDS):
        raise ValueError("Missing archived matched controls")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-control", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_bytes())
    args.output.mkdir()
    jobs, reused = [], []
    for target in inputs:
        historical = target["id"] == "T0181" and args.historical_control is not None
        if historical:
            reused.extend(reuse_historical(target, args.historical_control, args.output))
        jobs.extend(
            (target, algorithm, seed, arm, target["cap"], args.output)
            for seed in SEEDS
            for algorithm in SOLVERS
            for arm in ARMS
            if not (historical and arm == "control")
        )
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(solve, jobs))
    write_json(
        args.output / "sealed.json",
        {
            "inputs_sha256": digest(args.inputs),
            "historical_control_sha256": digest(args.historical_control)
            if args.historical_control
            else None,
            "arms": ARMS,
            "rows": reused + rows,
        },
    )


if __name__ == "__main__":
    main()
