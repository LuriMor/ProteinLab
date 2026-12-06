#!/usr/bin/env python3
"""Convert sealed Cα targets into fixed-valence backbones with a separate cost ledger."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_contact_refinement import restore
from benchmark_sampling import digest, write_json
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine import energy
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.research.ca_target_fit import CATargetFitConfig, fit_ca_target, proper_ca_alignment
from proteinlab.research.size_restraint import relative_size_excess

CAP = 144
FIT = CATargetFitConfig(angle_bound_degrees=90, steric_weight=8.0, torsion_restraint=0.15)


def read(path):
    return json.loads(path.read_bytes())


def fit(source, target, scorer, config):
    calls = []
    stock_attempts = 0

    def judge(model):
        nonlocal stock_attempts
        stock_attempts += 1
        scored = scorer.evaluate(model)
        proline = scored.objective is not None and check_proline_feasibility(model).feasible
        if not proline:
            calls.append(None)
            return False
        pressure = scored.objective.total + 0.5 * len(model.sequence) * relative_size_excess(model)
        novelty = proper_ca_alignment(model.coordinates[:, 1], source.coordinates[:, 1])[0]
        calls.append((model.coordinates, pressure, novelty))
        return True

    solved = fit_ca_target(
        source,
        target,
        config=config,
        budget=ExecutionBudget(max_evaluations=CAP, max_wall_ms=120_000),
        is_physical=judge,
    )
    independent = []
    trace = [point for point in solved.trace if point.fixed_graph_clear]
    if len(trace) != solved.physical_evaluations or len(calls) != stock_attempts:
        raise ValueError("Stock/physical callback ledger disagrees with the fit")
    coordinates = []
    for point, candidate in zip(trace, calls, strict=True):
        if candidate is None:
            if point.physical:
                raise ValueError("Unsuccessful physical callbacks cannot admit a backbone")
            continue
        xyz, objective, novelty = candidate
        if not point.physical:
            raise ValueError("Admitted backbone was lost in the fit ledger")
        independent.append(
            {
                "call": point.evaluation,
                "mirrored": point.mirrored,
                "ca_rmsd_angstrom": point.ca_rmsd_angstrom,
                "pressure_score": objective,
                "start_ca_rmsd_angstrom": novelty,
            }
        )
        coordinates.append(xyz)
    meta = {
        "full_builds": solved.evaluations,
        "optimizer_calls": solved.optimizer_calls,
        "stock_attempts": stock_attempts,
        "termination": solved.termination,
        "fit_rmsd": solved.best_fit.ca_rmsd_angstrom,
        "best_fit_physical": solved.best_fit.physical,
        "mirror_of_best_fit": solved.best_fit.mirrored,
        "source_fit_rmsd": [
            point.ca_rmsd_angstrom
            for point in solved.trace
            if max(map(abs, point.torsion_deltas), default=0) == 0
        ],
        "arms": [asdict(arm) for arm in solved.arms],
        "admitted": independent,
    }
    meta["trials"] = [asdict(point) for point in solved.trace]
    return solved.best_fit.model.coordinates, np.asarray(coordinates), meta


def run(job):
    row, trace_source, sequence, output, config, only = job
    label = row["label"]
    if row.get("ineligible"):
        return row
    parent_archive = trace_source.parent / f"{label}.npz"
    if digest(parent_archive) != row["output_sha256"]:
        raise ValueError(f"The sealed trace archive changed for {label}")
    energy.MAX_SCORE_RESIDUES = len(sequence)
    scorer = energy.MolecularEvaluator(sequence)
    with np.load(parent_archive, allow_pickle=False) as saved:
        raw = saved["parent"]
        start = replace(restore(sequence, raw), coordinates=raw)
        original = scorer.evaluate(start)
        if original.objective is None or not check_proline_feasibility(start).feasible:
            raise ValueError("Expected the frozen physically clear start")
        baseline = original.objective.total + 0.5 * len(sequence) * relative_size_excess(start)
        data = {"parent": raw}
        results = {}
        for arm in row["arms"]:
            if only and arm not in only:
                continue
            before = process_time()
            rough_best, admitted, record = fit(start, saved[arm], scorer, config)
            candidates = record["admitted"]
            distinct = [
                k
                for k, candidate in enumerate(candidates)
                if candidate["start_ca_rmsd_angstrom"] >= 1.0
            ]
            stock_pool = [k for k in distinct if candidates[k]["pressure_score"] < baseline]
            record["stock_winner"] = min(
                stock_pool, key=lambda k: candidates[k]["pressure_score"], default=-1
            )
            record["target_winner"] = min(
                distinct, key=lambda k: candidates[k]["ca_rmsd_angstrom"], default=-1
            )
            record["physical_novel"] = len(distinct)
            record["cpu_seconds"] = process_time() - before
            data[f"{arm}_best_fit"] = rough_best
            data[f"{arm}_admitted"] = admitted
            results[arm] = record
    packed = output / f"{label}.npz"
    np.savez_compressed(packed, **data)
    return {
        "label": label,
        "construct": row["construct"],
        "algorithm": row["algorithm"],
        "seed": row["seed"],
        "parent_pressure": baseline,
        "output_sha256": digest(packed),
        "arms": results,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--traces", type=Path, required=True)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--steric-weight", type=float, default=FIT.steric_weight)
    cli.add_argument("--only", nargs="+")
    args = cli.parse_args()
    trace_data = read(args.traces)
    if trace_data["inputs_sha256"] != digest(args.inputs):
        raise ValueError("Sequence input no longer matches the sealed traces")
    sequence = {target["id"]: target["sequence"] for target in read(args.inputs)}
    config = replace(FIT, steric_weight=args.steric_weight)
    if args.only and any(
        not set(args.only) <= set(row["arms"]) for row in trace_data["rows"] if "arms" in row
    ):
        raise ValueError("Requested fit arm missing from sealed traces")
    args.output.mkdir()
    jobs = [
        (row, args.traces, sequence[row["construct"]], args.output, config, args.only)
        for row in trace_data["rows"]
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))
    write_json(
        args.output / "sealed.json",
        {
            "traces_sha256": digest(args.traces),
            "inputs_sha256": digest(args.inputs),
            "fit_config": asdict(config),
            "full_build_cap": CAP,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
