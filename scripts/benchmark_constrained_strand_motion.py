#!/usr/bin/env python3
"""Replay identical sealed strands with explicit anchored motion constraints."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_backbone_quality import load_protocol
from benchmark_contact_refinement import read_archive, restore
from benchmark_immutable_clash_repair import score_packing, write_json
from benchmark_sampling import digest
from benchmark_strand_linker import evidence
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.structure import export_mmcif
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_linker import (
    LinkerObjective,
    StrandPair,
    compatible_seed_index,
    optimize_linker,
)
from proteinlab.research.strand_trust import feasible_linker

BUDGET = ExecutionBudget(max_evaluations=32, max_wall_ms=10000)
POLICIES = {
    "original": (False, False, 4.0),
    "constrained": (True, False, 4.0),
    "arms": (True, True, 4.0),
    "reach": (True, True, 6.0),
}
FEASIBLE_POLICIES = {"descent": (False, False, 4.0), "descent_reach": (False, True, 6.0)}
ENERGY_POLICIES = {"energy_descent_reach": (False, True, 6.0)}


def decide_case(item):
    folder, original, raw_row, sequence, output, mode = item
    name, frames, energy, calls, winner = read_archive(folder, raw_row, sequence)
    if len(original["schedules"]["wide"]["probes"]) > 12:
        raise ValueError("The frozen register cap is twelve hypotheses")
    destination = output / name
    destination.mkdir()
    models = {"original": restore(sequence, frames[winner])}
    arrays = {"original": frames[winner]}
    evaluator = MolecularEvaluator(sequence)
    policies = mode[0]
    feasible_step, energy_parent = mode[1:]
    winners = dict.fromkeys(policies, "original")
    scores = dict.fromkeys(policies, float(energy[winner]))
    timings = dict.fromkeys(policies, 0.0)
    proposals = []
    for i, probe in enumerate(original["schedules"]["wide"]["probes"]):
        original_frame = np.flatnonzero(calls == probe["call"]).item()
        info = probe["pair"]
        pair = StrandPair(
            info["left"], info["right"], info["polarity"], tuple(map(tuple, info["bonds"]))
        )
        frame, admitted = (
            compatible_seed_index(frames, energy, pair, original_frame)
            if energy_parent
            else (original_frame, 1)
        )
        start = restore(sequence, frames[frame])
        arrays[f"seed_{i}"] = start.coordinates
        row = {
            "window": i,
            "call": int(calls[frame]),
            "pair": asdict(pair),
            "seed": evidence(start.coordinates, sequence),
            "seed_stock_score": float(energy[frame]),
            "arms": {},
        }
        if energy_parent:
            row.update(
                {
                    "prior_seed_call": int(calls[original_frame]),
                    "prior_seed_stock_score": float(energy[original_frame]),
                    "compatible_seed_count": admitted,
                }
            )
        for policy, (explicit, release, limit) in policies.items():
            started = process_time()
            objective = LinkerObjective(start, pair, directional=True, release_arms=release)
            result = (
                feasible_linker(objective, budget=BUDGET, max_drift=limit)
                if feasible_step
                else optimize_linker(
                    objective, budget=BUDGET, explicit_constraint=explicit, max_drift=limit
                )
            )
            timings[policy] += process_time() - started
            if result.drift_angstrom > limit or result.evaluations > BUDGET.max_evaluations:
                raise ValueError("Returned endpoint exceeded a stated constraint")
            endpoint = result.model
            label = f"{policy}_{i}"
            arrays[label] = endpoint.coordinates
            models[label] = endpoint
            evaluated = evaluator.evaluate(endpoint)
            score = evaluated.objective.total if evaluated.objective is not None else None
            coarse_pro_ok = score is not None and check_proline_feasibility(endpoint).feasible
            if coarse_pro_ok and score < scores[policy]:
                winners[policy], scores[policy] = label, score
            row["arms"][policy] = {
                "label": label,
                "calls": result.evaluations,
                "termination": result.termination,
                "starting_loss": result.initial_loss,
                "endpoint_loss": result.loss,
                "drift_angstrom": result.drift_angstrom,
                "max_trial_drift_angstrom": result.max_trial_drift_angstrom,
                "drift_violations": result.drift_violations,
                "unchanged": endpoint.torsions == start.torsions,
                "stock_score": score,
                "coarse_error": evaluated.invalid_reason,
                "proline_feasible": coarse_pro_ok,
                "fixed_intersections": immutable_intersection_count(endpoint),
                **evidence(endpoint.coordinates, sequence),
            }
        proposals.append(row)
    packing = {}
    for key in sorted({"original", *winners.values()}):
        (destination / f"{key}-backbone.mmcif").write_text(
            export_mmcif(models[key], optimized=True)
        )
        packing[key] = score_packing(models[key], destination, key)
    path = destination / "backbones.npz"
    np.savez_compressed(path, **arrays)
    return {
        "case": name,
        "construct": raw_row["construct"],
        "algorithm": raw_row["algorithm"],
        "seed": raw_row["seed"],
        "source": original["source"],
        "stock_call": int(calls[winner]),
        "coordinate_sha256": digest(path),
        "archive_sha256": raw_row["candidate_archive_sha256"],
        "original": original["original"],
        "selected": winners,
        "packed": packing,
        "cpu_seconds": timings,
        "proposals": proposals,
    }


def decide(seals, output, workers, mode):
    sources, items = {}, []
    for path in seals:
        document = json.loads(path.read_bytes())
        for name, source in document["sources"].items():
            if name in sources:
                raise ValueError("Supply one source seal for each archive")
            folder = Path(source["archive"])
            if (
                digest(folder / "manifest.json") != source["manifest_sha256"]
                or digest(folder / "rows.jsonl") != source["ledger_sha256"]
            ):
                raise ValueError("The original archives differ from the register seal")
            manifest, targets, rows = load_protocol(folder, Path(source["protocol"]))
            if manifest.get("trans_omega_limit_degrees") or manifest["geometry_library_sha256"]:
                raise ValueError("Expected a planar fixed-valence archive")
            by_case = {f"{r['construct']}-{r['algorithm']}-{r['seed']}": r for r in rows}
            for case in document["cases"]:
                if case["source"] != name:
                    continue
                original = by_case[case["case"]]
                if original["candidate_archive_sha256"] != case["archive_sha256"]:
                    raise ValueError("Seed trajectory differs from the register seal")
                items.append(
                    (
                        folder,
                        case,
                        original,
                        targets[case["construct"]]["sequence"],
                        output,
                        mode,
                    )
                )
            sources[name] = source
    names = [item[1]["case"] for item in items]
    if len(names) != len(set(names)):
        raise ValueError("The frozen seals have overlapping trajectories")
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(decide_case, items))
    write_json(
        output / "sealed.json",
        {
            "register_inputs": {str(p): digest(p) for p in seals},
            "sources": sources,
            "policies": mode[0],
            "budget": BUDGET.model_dump(),
            "cases": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--feasible-step", action="store_true")
    group.add_argument("--energy-compatible-seeds", action="store_true")
    args = parser.parse_args()
    mode = (
        (ENERGY_POLICIES, True, True)
        if args.energy_compatible_seeds
        else (FEASIBLE_POLICIES, True, False)
        if args.feasible_step
        else (POLICIES, False, False)
    )
    decide(args.seal, args.output, args.workers, mode)
