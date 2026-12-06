#!/usr/bin/env python3
"""Seal constructive β-partner placements and matched connector steric comparisons."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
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
from proteinlab.research.directional_rigid_pose import (
    AngularRigidPoseObjective,
    assigned_directional_bonds,
    fit_rigid_pose,
)
from proteinlab.research.guided_connector import fit_guided_connector
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_linker import StrandPair, _legal_patterns, _phase_loss
from proteinlab.research.strand_pose import StrandPose, certified_immutable_clashes

RIGID = ExecutionBudget(max_evaluations=24, max_wall_ms=10000)
CONNECTOR = ExecutionBudget(max_evaluations=48, max_wall_ms=10000)


def constructive_pose(seed, example):
    left, right, polarity = example["pair_center_zero_based_and_polarity"]
    first, anchor = left + 2, right - 1
    rotation = np.asarray(example["transform_matrix"])
    pivot = np.asarray(example["right_pivot_destination_A"])
    suffix = (seed.coordinates[anchor:] - seed.coordinates[right, 1]) @ rotation.T + pivot
    # This disconnected coordinate view is used only for contact and rigid-body geometry.
    xyz = np.concatenate((seed.coordinates[:anchor], suffix))
    candidates = tuple(
        bonds
        for bonds in _legal_patterns(seed.sequence, left, right, polarity)
        if all(0 < d < first and anchor <= a or anchor < d and a < first for a, d in bonds)
    )
    bonds = min(candidates, key=lambda attempt: (_phase_loss(xyz, attempt), attempt))
    pair = StrandPair(left, right, polarity, bonds)
    registers = np.asarray(pair.registers)
    gaps = np.linalg.norm(xyz[registers[:, 0], 1] - xyz[registers[:, 1], 1], axis=1)
    np.testing.assert_allclose(gaps, example["constructive_gaps_A"], rtol=0, atol=1e-8)
    clock = process_time()
    refined = fit_rigid_pose(
        AngularRigidPoseObjective(replace(seed, coordinates=xyz), pair), budget=RIGID
    )
    meta = {
        "rigid_calls": refined.calls,
        "cpu_seconds": process_time() - clock,
        "initial_loss": refined.initial_loss,
        "final_loss": refined.loss,
        "termination": refined.termination,
        "rotation_adjustment_radians": refined.rotation_radians,
        "translation_adjustment_angstrom": refined.translation_angstrom,
        "candidate_phase_count": len(candidates),
    }
    return pair, StrandPose(first, anchor, suffix), refined.pose, meta


def decide_case(item):
    raw_folder, raw_row, sequence, case, archived_seeds, example, output = item
    identifier, frames, stock_scores, calls, winner = read_archive(raw_folder, raw_row, sequence)
    if digest(archived_seeds) != case["coordinate_sha256"]:
        raise ValueError("Archived seed coordinates differ from the parent seal")
    index = example["parent_seed_array_index"]
    with np.load(archived_seeds, allow_pickle=False) as data:
        xyz = data[f"seed_{index}"]
    if sha256(xyz.tobytes()).hexdigest() != example["parent_array_sha256"]:
        raise ValueError("Constructive endpoint does not match its frozen parent")
    if case["proposals"][index]["call"] != example["parent_score_call"]:
        raise ValueError("Archived seed score-call mismatch")
    seed = restore(sequence, xyz)
    baseline = restore(sequence, frames[winner])
    pair, geometric, phase, placement = constructive_pose(seed, example)
    evaluator = MolecularEvaluator(sequence)
    folder = output / identifier
    folder.mkdir()
    coordinates = {"seed_0": seed.coordinates, "original": frames[winner]}
    arms, packed, poses, fits, selected = {}, {}, {}, {}, {}
    packed_coordinates = {}
    for stage, pose in (("geometric", geometric), ("phase", phase)):
        poses[stage] = pose.suffix_target
        certificate = certified_immutable_clashes(seed, pose)
        opened = np.concatenate((seed.coordinates[: pose.attachment], pose.suffix_target))
        fits[stage] = {
            "certified_immutable_clashes": certificate,
            "preclosure_assigned_edges": assigned_directional_bonds(opened, pair),
            "arms": {},
        }
        for guided in (False, True):
            label = f"{stage}_{'guided' if guided else 'anchor'}"
            selected[label] = "original"
            if certificate:
                fits[stage]["arms"][label] = {
                    "termination": "certified_immutable_clash",
                    "full_builds": 0,
                }
                continue
            clock = process_time()
            fit = fit_guided_connector(seed, pose, budget=CONNECTOR, use_sterics=guided)
            fits[stage]["arms"][label] = {
                "full_builds": fit.attempted_builds,
                "stage_builds": fit.stage_builds,
                "termination": fit.termination,
                "initial_anchor_error_angstrom": fit.initial_max_error,
                "final_anchor_error_angstrom": fit.final_max_error,
                "suffix_rmsd_angstrom": fit.suffix_rmsd,
                "movable_hard_intersections": fit.movable_hard_intersections,
                "cpu_seconds": process_time() - clock,
            }
            if fit.model is None:
                continue
            model = fit.model
            assessment = evaluator.evaluate(model)
            score = assessment.objective.total if assessment.objective is not None else None
            pro = check_proline_feasibility(model).feasible
            fixed = immutable_intersection_count(model)
            coordinates[label] = model.coordinates
            arms[label] = {
                "label": label,
                "stock_score": score,
                "coarse_error": assessment.invalid_reason,
                "proline_feasible": pro,
                "fixed_intersections": fixed,
                "assigned_closed_edges": assigned_directional_bonds(model.coordinates, pair),
                **evidence(model.coordinates, sequence),
            }
            if score is not None and pro and fixed == 0:
                fingerprint = sha256(model.coordinates.tobytes()).hexdigest()
                if fingerprint in packed_coordinates:
                    packed[label] = {"alias": packed_coordinates[fingerprint]}
                else:
                    packed_coordinates[fingerprint] = label
                    packed[label] = score_packing(model, folder, label)
                if score < stock_scores[winner]:
                    selected[label] = label
                    (folder / f"{label}-backbone.mmcif").write_text(
                        export_mmcif(model, optimized=True)
                    )
    packed["original"] = score_packing(baseline, folder, "original")
    candidates, target_path = folder / "backbones.npz", folder / "poses.npz"
    np.savez_compressed(candidates, **coordinates)
    np.savez_compressed(target_path, **poses)
    return {
        "case": identifier,
        "construct": raw_row["construct"],
        "seed": raw_row["seed"],
        "algorithm": raw_row["algorithm"],
        "source": case["source"],
        "stock_call": int(calls[winner]),
        "archive_sha256": raw_row["candidate_archive_sha256"],
        "coordinate_sha256": digest(candidates),
        "pose_sha256": digest(target_path),
        "original": case["original"],
        "selected": selected,
        "packed": packed,
        "proposals": [
            {
                "window": 0,
                "call": example["parent_score_call"],
                "pair": {
                    "left": pair.left,
                    "right": pair.right,
                    "polarity": pair.polarity,
                    "bonds": pair.bonds,
                },
                "first": geometric.first_connector,
                "attachment": geometric.attachment,
                "placement": placement,
                "pose_fits": fits,
                "seed": evidence(seed.coordinates, sequence),
                "arms": arms,
            }
        ],
    }


def decide(parent, examples_path, output, workers):
    parent_seal = json.loads(parent.read_bytes())
    examples = json.loads(examples_path.read_bytes())
    tasks = []
    for name, source in parent_seal["sources"].items():
        folder = Path(source["archive"])
        if (digest(folder / "manifest.json"), digest(folder / "rows.jsonl")) != (
            source["manifest_sha256"],
            source["ledger_sha256"],
        ):
            raise ValueError("Source archive differs from the parent seal")
        manifest, constructs, rows = load_protocol(folder, Path(source["protocol"]))
        if manifest.get("trans_omega_limit_degrees") or manifest["geometry_library_sha256"]:
            raise ValueError(
                "The certificate and fitted linker expect the planar fixed-valence builder"
            )
        by_case = {f"{r['construct']}-{r['algorithm']}-{r['seed']}": r for r in rows}
        for case in parent_seal["cases"]:
            if case["source"] != name:
                continue
            identifier = case["case"]
            raw = by_case[identifier]
            if raw["candidate_archive_sha256"] != case["archive_sha256"]:
                raise ValueError("Original archive differs from the comparison parent")
            tasks.append(
                (
                    folder,
                    raw,
                    constructs[case["construct"]]["sequence"],
                    case,
                    parent.parent / identifier / "backbones.npz",
                    examples[f"{parent.parent.name}/{identifier}"],
                    output,
                )
            )
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(decide_case, tasks))
    write_json(
        output / "sealed.json",
        {
            "sources": parent_seal["sources"],
            "cases": cases,
            "parent_sha256": digest(parent),
            "examples_sha256": digest(examples_path),
            "budgets": {"rigid": RIGID.model_dump(), "full_connector": CONNECTOR.model_dump()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    decide(args.seal, args.examples, args.output, args.workers)
