#!/usr/bin/env python3
"""Replay the same constructive targets with matched stock repulsion schedules."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_backbone_quality import load_protocol
from benchmark_contact_refinement import restore
from benchmark_immutable_clash_repair import score_packing, write_json
from benchmark_sampling import digest
from benchmark_strand_linker import evidence
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.research.directional_rigid_pose import assigned_directional_bonds
from proteinlab.research.guided_connector import (
    REPULSION_RESIDUAL_WEIGHT,
    fit_guided_connector,
)
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_linker import StrandPair
from proteinlab.research.strand_pose import StrandPose

BUDGET = ExecutionBudget(max_evaluations=48, max_wall_ms=10000)
SCHEDULES = ("rank", "late", "joint")
PLACEMENTS = ("geometric", "phase")


def _verified_arrays(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen coordinate bytes changed in {path}")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _old_packing(case, source, rolled):
    packed = case["packed"]
    entries = {}
    for label, result in packed.items():
        entry = dict(result)
        if "atomic_sha256" in entry and "export_path" not in entry:
            entry["export_path"] = str(source / f"{label}-heavy.mmcif")
        if (
            "atomic_sha256" in entry
            and digest(Path(entry["export_path"])) != entry["atomic_sha256"]
        ):
            raise ValueError("Frozen heavy structure changed before replay")
        entries[label] = entry
        if "packing_scores" in entry:
            key = sha256(rolled[label].tobytes()).hexdigest()
            entries[label]["backbone_sha256"] = key
    return entries


def decide_case(item):
    case, sequence, parent, raw_seed_path, raw_seed_sha, first_example, output = item
    name = case["case"]
    folder = output / name
    folder.mkdir()
    arrays = _verified_arrays(parent.parent / name / "backbones.npz", case["coordinate_sha256"])
    primary = parent.parent.parent.parent / parent.parent.name / name
    case["packed"] = packed = _old_packing(case, primary, arrays)
    raw_seeds = _verified_arrays(raw_seed_path, raw_seed_sha)
    existing = {
        row["backbone_sha256"]: name for name, row in packed.items() if "backbone_sha256" in row
    }
    winning = case["selected"]
    policies = tuple(f"{p}_{mode}" for p in PLACEMENTS for mode in SCHEDULES)
    winning.update(dict.fromkeys(policies, "original"))
    best_scores = dict.fromkeys(policies, case["original"]["stock_score"])
    evaluator = MolecularEvaluator(sequence)
    for probe in case["proposals"]:
        index = probe["window"]
        witness = first_example if index == 0 else probe["witness"]
        raw = raw_seeds[f"seed_{witness['parent_seed_array_index']}"]
        if sha256(raw.tobytes()).hexdigest() != witness["parent_array_sha256"]:
            raise ValueError("Original connector seed differs from the frozen starting archive")
        seed = restore(sequence, raw)
        if not np.array_equal(seed.coordinates, arrays[f"seed_{index}"]):
            raise ValueError("Connector seed does not exactly reproduce the parent coordinates")
        info = probe["pair"]
        pair = StrandPair(
            info["left"], info["right"], info["polarity"], tuple(map(tuple, info["bonds"]))
        )
        source = case["paired_partner_sources"].get(str(index))
        location = primary if index == 0 else Path(source["raw_directory"])
        checksum = case["primary_pose_sha256"] if index == 0 else source["pose_sha256"]
        targets = _verified_arrays(location / "poses.npz", checksum)
        probe["repulsion_fits"] = ledger = {}
        for placement in PLACEMENTS:
            certificate = probe["pose_fits"][placement]["certified_immutable_clashes"]
            pose = StrandPose(probe["first"], probe["attachment"], targets[placement])
            for mode in SCHEDULES:
                policy = f"{placement}_{mode}"
                if certificate:
                    ledger[policy] = {
                        "termination": "certified_immutable_clash",
                        "full_builds": 0,
                        "repulsion_trials": 0,
                    }
                    continue
                start = process_time()
                fit = fit_guided_connector(seed, pose, budget=BUDGET, repulsion=mode)
                ledger[policy] = {
                    "termination": fit.termination,
                    "full_builds": fit.attempted_builds,
                    "stage_builds": fit.stage_builds,
                    "repulsion_trials": fit.repulsion_trials,
                    "initial_anchor_error_angstrom": fit.initial_max_error,
                    "final_anchor_error_angstrom": fit.final_max_error,
                    "suffix_rmsd_angstrom": fit.suffix_rmsd,
                    "movable_hard_intersections": fit.movable_hard_intersections,
                    "movable_repulsion": fit.movable_repulsion,
                    "cpu_seconds": process_time() - start,
                }
                if mode == "rank":
                    original = probe["pose_fits"][placement]["arms"][f"{placement}_guided"]
                    if (fit.attempted_builds, list(fit.stage_builds), fit.termination) != (
                        original["full_builds"],
                        original["stage_builds"],
                        original["termination"],
                    ):
                        raise ValueError(
                            f"Rank-only trial path changed for {name} {index} {placement}"
                        )
                model = fit.model
                if model is None:
                    continue
                label = f"{policy}_{index}"
                arrays[label] = model.coordinates
                score = evaluator.evaluate(model)
                stock = None if score.objective is None else score.objective.total
                steric = (
                    None if score.objective is None else score.objective.raw_components["steric"]
                )
                fixed = immutable_intersection_count(model)
                pro = check_proline_feasibility(model).feasible
                probe["arms"][policy] = {
                    "label": label,
                    "stock_score": stock,
                    "stock_repulsion": steric,
                    "coarse_error": score.invalid_reason,
                    "proline_feasible": pro,
                    "fixed_intersections": fixed,
                    "assigned_closed_edges": assigned_directional_bonds(model.coordinates, pair),
                    **evidence(model.coordinates, sequence),
                }
                if fixed or not pro or stock is None:
                    continue
                fingerprint = sha256(model.coordinates.tobytes()).hexdigest()
                if fingerprint in existing:
                    packed[label] = {"alias": existing[fingerprint]}
                else:
                    result = score_packing(model, folder, label)
                    result["backbone_sha256"] = fingerprint
                    if "atomic_sha256" in result:
                        result["export_path"] = str(folder / f"{label}-heavy.mmcif")
                    packed[label] = result
                    existing[fingerprint] = label
                if stock < best_scores[policy]:
                    winning[policy] = label
                    best_scores[policy] = stock
    merged = folder / "backbones.npz"
    np.savez_compressed(merged, **arrays)
    case["coordinate_sha256"] = digest(merged)
    return case


def decide(parent, output, workers):
    doc = json.loads(parent.read_bytes())
    if doc["budgets"]["full_connector"] != BUDGET.model_dump():
        raise ValueError("Replay requires the original full-build cap")
    stage = parent.parent.name
    raw_stage = {"decisions": "angle-decisions", "transfer-decisions": "transfer-angle-decisions"}[
        stage
    ]
    previous = parent.parent.parent.parent
    raw_folder = previous.parent / "directional-rigid-pose-v1" / raw_stage
    raw_seal = raw_folder / "sealed.json"
    primary = previous / stage / "sealed.json"
    if digest(raw_seal) != doc["original_seed_sha256"] or digest(primary) != doc["primary_sha256"]:
        raise ValueError("Original seed or primary case seals changed before replay")
    raw_cases = {case["case"]: case for case in json.loads(raw_seal.read_bytes())["cases"]}
    examples_path = previous / "examples.json"
    if digest(examples_path) != json.loads(primary.read_bytes())["examples_sha256"]:
        raise ValueError("Original primary witnesses changed before replay")
    examples = json.loads(examples_path.read_bytes())
    sources = {}
    for name, metadata in doc["sources"].items():
        folder = Path(metadata["archive"])
        if (digest(folder / "manifest.json"), digest(folder / "rows.jsonl")) != (
            metadata["manifest_sha256"],
            metadata["ledger_sha256"],
        ):
            raise ValueError("Comparison archive changed since sealing")
        _, sources[name], _ = load_protocol(folder, Path(metadata["protocol"]))
    jobs = [
        (
            case,
            sources[case["source"]][case["construct"]]["sequence"],
            parent,
            raw_folder / case["case"] / "backbones.npz",
            raw_cases[case["case"]]["coordinate_sha256"],
            examples[f"{raw_stage}/{case['case']}"],
            output,
        )
        for case in doc["cases"]
    ]
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(decide_case, jobs))
    write_json(
        output / "sealed.json",
        {
            "sources": doc["sources"],
            "parent_sha256": digest(parent),
            "original_seed_sha256": digest(raw_seal),
            "primary_witnesses_sha256": digest(examples_path),
            "budget": BUDGET.model_dump(),
            "schedules": SCHEDULES,
            "repulsion_residual_weight": REPULSION_RESIDUAL_WEIGHT,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    decide(args.seal, args.output, args.workers)
