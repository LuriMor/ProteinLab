#!/usr/bin/env python3
"""Seal rigid placements and rebuilt linkers on identical registered hypotheses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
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
    RigidPoseObjective,
    assigned_directional_bonds,
    fit_rigid_pose,
)
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_ladder import neighboring_ladders
from proteinlab.research.strand_linker import StrandPair
from proteinlab.research.strand_pose import certified_immutable_clashes, fit_connector

RIGID = ExecutionBudget(max_evaluations=24, max_wall_ms=10000)
CONNECTOR = ExecutionBudget(max_evaluations=48, max_wall_ms=10000)
POLICIES = {"alpha": False, "directional": True}
ANGLE_POLICY = {"empirical_angles": False}
LADDER_POLICIES = {**ANGLE_POLICY, "neighboring_rung": False}


def decide_case(item):
    source, raw_row, frozen_row, sequence, out, policies = item
    case, frames, energy, calls, winner = read_archive(source, raw_row, sequence)
    folder = out / case
    folder.mkdir()
    baseline = restore(sequence, frames[winner])
    arrays = {"original": frames[winner]}
    models = {"original": baseline}
    targets = {}
    selected = dict.fromkeys(policies, "original")
    scores = dict.fromkeys(policies, float(energy[winner]))
    proposal_rows = []
    evaluator = MolecularEvaluator(sequence)
    for i, probe in enumerate(frozen_row["schedules"]["wide"]["probes"]):
        index = np.flatnonzero(calls == probe["call"]).item()
        seed = restore(sequence, frames[index])
        info = probe["pair"]
        pair = StrandPair(
            info["left"], info["right"], info["polarity"], tuple(map(tuple, info["bonds"]))
        )
        arrays[f"seed_{i}"] = seed.coordinates
        row = {
            "window": i,
            "call": int(calls[index]),
            "pair": info,
            "seed": evidence(seed.coordinates, sequence),
            "assigned_seed_edges": assigned_directional_bonds(seed.coordinates, pair),
            "seed_stock_score": float(energy[index]),
            "pose_fits": {},
            "arms": {},
        }
        extension = None
        if "neighboring_rung" in policies:
            choices = neighboring_ladders(seed, pair, first=pair.left + 2, anchor=pair.right - 1)
            if len(choices) > 1:
                raise ValueError("The frozen protected boundaries allow at most one adjacent rung")
            if choices:
                (extension,) = choices
            row["extension"] = (
                {"offsets": extension.offsets, "bonds": extension.bonds} if extension else None
            )
        for name, use_phase in policies.items():
            clock = process_time()
            bonds = extension.bonds if extension and name == "neighboring_rung" else None
            objective = (
                AngularRigidPoseObjective(seed, pair, bonds=bonds)
                if name in LADDER_POLICIES
                else RigidPoseObjective(seed, pair, directional=use_phase)
            )
            fit = fit_rigid_pose(objective, budget=RIGID)
            pose_time = process_time() - clock
            desired = np.concatenate(
                (seed.coordinates[: fit.pose.attachment], fit.pose.suffix_target)
            )
            target = f"{name}_{i}"
            targets[target] = fit.pose.suffix_target
            certificate = certified_immutable_clashes(seed, fit.pose)
            meta = {
                "calls": fit.calls,
                "termination": fit.termination,
                "initial_loss": fit.initial_loss,
                "post_pose_loss": fit.loss,
                "rotation_radians": fit.rotation_radians,
                "translation_angstrom": fit.translation_angstrom,
                "full_overlap_pairs": fit.full_overlap_pairs,
                "retained_overlap_pairs": fit.retained_overlap_pairs,
                "preclosure_edges": assigned_directional_bonds(desired, pair),
                "certified_clashes": certificate,
                "suffix_start": fit.pose.attachment,
                "cpu_seconds": pose_time,
            }
            if extension:
                meta["preclosure_extended_edges"] = assigned_directional_bonds(
                    desired, pair, bonds=extension.bonds
                )
            row["pose_fits"][name] = meta
            if certificate:
                meta["connector"] = {
                    "calls": 0,
                    "full_builds": 0,
                    "termination": "certified_immutable_clash",
                }
                continue
            clock = process_time()
            closed = fit_connector(seed, seed, fit.pose, start_from_donor=False, budget=CONNECTOR)
            meta["connector"] = {
                "calls": closed.attempted_builds,
                "full_builds": closed.full_builds,
                "termination": closed.termination,
                "initial_max_error": closed.initial_max_error,
                "final_max_error": closed.final_max_error,
                "suffix_rmsd": closed.suffix_rmsd,
                "cpu_seconds": process_time() - clock,
            }
            if closed.model is None:
                continue
            model = closed.model
            score = evaluator.evaluate(model)
            coarse = score.objective.total if score.objective is not None else None
            feasible = coarse is not None and check_proline_feasibility(model).feasible
            arrays[target] = model.coordinates
            models[target] = model
            row["arms"][name] = {
                "label": target,
                "stock_score": coarse,
                "coarse_error": score.invalid_reason,
                "proline_feasible": feasible,
                "fixed_intersections": immutable_intersection_count(model),
                "assigned_closed_edges": assigned_directional_bonds(model.coordinates, pair),
                **evidence(model.coordinates, sequence),
            }
            if extension:
                row["arms"][name]["extended_closed_edges"] = assigned_directional_bonds(
                    model.coordinates, pair, bonds=extension.bonds
                )
            if feasible and coarse < scores[name]:
                selected[name], scores[name] = target, coarse
        proposal_rows.append(row)
    packed = {}
    for label in sorted({"original", *selected.values()}):
        (folder / f"{label}-backbone.mmcif").write_text(export_mmcif(models[label], optimized=True))
        packed[label] = score_packing(models[label], folder, label)
    coords, desired = folder / "backbones.npz", folder / "poses.npz"
    np.savez_compressed(coords, **arrays)
    np.savez_compressed(desired, **targets)
    return {
        "case": case,
        "construct": raw_row["construct"],
        "seed": raw_row["seed"],
        "algorithm": raw_row["algorithm"],
        "source": frozen_row["source"],
        "stock_call": int(calls[winner]),
        "archive_sha256": raw_row["candidate_archive_sha256"],
        "coordinate_sha256": digest(coords),
        "pose_sha256": digest(desired),
        "original": frozen_row["original"],
        "selected": selected,
        "packed": packed,
        "proposals": proposal_rows,
    }


def decide(parent, output, workers, policies):
    document = json.loads(parent.read_bytes())
    items = []
    for key, source in document["sources"].items():
        folder = Path(source["archive"])
        if (
            digest(folder / "manifest.json") != source["manifest_sha256"]
            or digest(folder / "rows.jsonl") != source["ledger_sha256"]
        ):
            raise ValueError("Source archive differs from the registered parent")
        manifest, catalog, raw = load_protocol(folder, Path(source["protocol"]))
        if manifest.get("trans_omega_limit_degrees") or manifest["geometry_library_sha256"]:
            raise ValueError("The rigid fit requires the fixed planar builder")
        rows = {f"{r['construct']}-{r['algorithm']}-{r['seed']}": r for r in raw}
        for case in document["cases"]:
            if case["source"] != key:
                continue
            row = rows[case["case"]]
            if row["candidate_archive_sha256"] != case["archive_sha256"]:
                raise ValueError("Attempted frozen pose replay on different candidate bytes")
            items.append(
                (folder, row, case, catalog[row["construct"]]["sequence"], output, policies)
            )
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        summaries = list(pool.map(decide_case, items))
    write_json(
        output / "sealed.json",
        {
            "parent_sha256": digest(parent),
            "sources": document["sources"],
            "budgets": {"rigid": RIGID.model_dump(), "connector": CONNECTOR.model_dump()},
            "cases": summaries,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    alternatives = parser.add_mutually_exclusive_group()
    alternatives.add_argument(
        "--empirical-angles", action="store_const", dest="policies", const=ANGLE_POLICY
    )
    alternatives.add_argument(
        "--neighboring-rung", action="store_const", dest="policies", const=LADDER_POLICIES
    )
    parser.set_defaults(policies=POLICIES)
    args = parser.parse_args()
    decide(args.seal, args.output, args.workers, args.policies)
