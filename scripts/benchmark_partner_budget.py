#!/usr/bin/env python3
"""Replay a sealed familiar/novel split at the unchanged partner search budget."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_backbone_quality import load_protocol
from benchmark_constructive_connector import CONNECTOR, RIGID, constructive_pose
from benchmark_contact_refinement import restore
from benchmark_immutable_clash_repair import score_packing, write_json
from benchmark_repulsive_connector import PLACEMENTS, _verified_arrays
from benchmark_sampling import digest
from benchmark_strand_linker import evidence
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.research.directional_rigid_pose import assigned_directional_bonds
from proteinlab.research.guided_connector import REPULSION_RESIDUAL_WEIGHT, fit_guided_connector
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_pose import certified_immutable_clashes

SCHEDULES = ("late", "joint")
POLICIES = tuple(f"{p}_{s}" for p in PLACEMENTS for s in SCHEDULES)


def _near_center(a, b):
    return max(abs(x - y) for x, y in zip(a[:2], b[:2], strict=True)) <= 2


def _validate_slots(case, proposals):
    old = [p["witness"] for p in case["proposals"][1:]]
    if len(old) != len(proposals):
        raise ValueError(f"Unmatched partner slot budget in {case['case']}")
    retained = 0
    for previous, current in zip(old, proposals, strict=True):
        if previous != current:
            break
        retained += 1
    familiar = proposals[retained:]
    if len(familiar) > (len(old) + 1) // 2:
        raise ValueError(f"Exceeded familiar reservation in {case['case']}")
    first = case["proposals"][0]["pair"]
    used = [(first["left"], first["right"], first["polarity"])]
    used.extend(w["pair_center_zero_based_and_polarity"] for w in old[:retained])
    for witness in familiar:
        center = witness["pair_center_zero_based_and_polarity"]
        if max(witness["initial_gaps_A"]) > 12.0 + 1e-9 or any(
            _near_center(center, p) for p in used
        ):
            raise ValueError(f"Ineligible same-seed familiar partner in {case['case']}")
        used.append(center)
    return retained


def _resolve_old_pack(packed, label):
    record = packed[label]
    if "alias" in record:
        record = packed[record["alias"]]
    if "atomic_sha256" in record and digest(Path(record["export_path"])) != record["atomic_sha256"]:
        raise ValueError("An inherited heavy model no longer matches its sealed hash")
    return dict(record)


def _propose(seed, witness, slot, evaluator):
    pair, geometric, phase, placement = constructive_pose(seed, witness)
    proposal = {
        "window": slot,
        "call": witness["parent_score_call"],
        "first": geometric.first_connector,
        "attachment": geometric.attachment,
        "pair": {
            "left": pair.left,
            "right": pair.right,
            "polarity": pair.polarity,
            "bonds": pair.bonds,
        },
        "placement": placement,
        "pose_fits": {},
        "repulsion_fits": {},
        "arms": {},
        "seed": evidence(seed.coordinates, seed.sequence),
        "witness": witness,
        "partner_allocation": "familiar",
    }
    models = {}
    targets = {}
    for placement_name, pose in zip(PLACEMENTS, (geometric, phase), strict=True):
        targets[f"{placement_name}_{slot}"] = pose.suffix_target
        certificate = certified_immutable_clashes(seed, pose)
        opened = np.concatenate((seed.coordinates[: pose.attachment], pose.suffix_target))
        proposal["pose_fits"][placement_name] = {
            "certified_immutable_clashes": certificate,
            "preclosure_assigned_edges": assigned_directional_bonds(opened, pair),
        }
        for mode in SCHEDULES:
            policy = f"{placement_name}_{mode}"
            if certificate:
                proposal["repulsion_fits"][policy] = {
                    "termination": "certified_immutable_clash",
                    "full_builds": 0,
                    "repulsion_trials": 0,
                }
                continue
            started = process_time()
            fit = fit_guided_connector(seed, pose, budget=CONNECTOR, repulsion=mode)
            proposal["repulsion_fits"][policy] = {
                "termination": fit.termination,
                "full_builds": fit.attempted_builds,
                "stage_builds": fit.stage_builds,
                "repulsion_trials": fit.repulsion_trials,
                "initial_anchor_error_angstrom": fit.initial_max_error,
                "final_anchor_error_angstrom": fit.final_max_error,
                "suffix_rmsd_angstrom": fit.suffix_rmsd,
                "movable_hard_intersections": fit.movable_hard_intersections,
                "movable_repulsion": fit.movable_repulsion,
                "cpu_seconds": process_time() - started,
            }
            model = fit.model
            if model is None:
                continue
            label = f"{policy}_{slot}"
            models[label] = model
            score = evaluator.evaluate(model)
            obj = score.objective
            proposal["arms"][policy] = {
                "label": label,
                "stock_score": obj.total if obj is not None else None,
                "stock_repulsion": obj.raw_components["steric"] if obj is not None else None,
                "fixed_intersections": immutable_intersection_count(model),
                "coarse_error": score.invalid_reason,
                "proline_feasible": check_proline_feasibility(model).feasible,
                "assigned_closed_edges": assigned_directional_bonds(model.coordinates, pair),
                **evidence(model.coordinates, seed.sequence),
            }
    return proposal, models, targets


def _eligible(arm):
    score = arm["stock_score"]
    return score is not None and arm["proline_feasible"] and not arm["fixed_intersections"]


def _packing(record, raw):
    return sha256(raw[record].tobytes()).hexdigest()


def decide_case(job):
    case, sequence, archive, raw_case, raw_folder, proposals, output = job
    name = case["case"]
    retained = _validate_slots(case, proposals)
    folder = output / name
    folder.mkdir()
    raw = _verified_arrays(archive.parent / name / "backbones.npz", case["coordinate_sha256"])
    raw_seeds = _verified_arrays(raw_folder / name / "backbones.npz", raw_case["coordinate_sha256"])
    evaluator = MolecularEvaluator(sequence)
    arrays = {"original": raw["original"]}
    packed = {"original": _resolve_old_pack(case["packed"], "original")}
    selected = dict.fromkeys(POLICIES, "original")
    best = dict.fromkeys(POLICIES, case["original"]["stock_score"])
    records = []
    all_targets = {}
    pack_cache = {_packing("original", arrays): "original"}
    for slot, old in enumerate(case["proposals"]):
        if slot <= retained:
            p = {
                **old,
                "partner_allocation": "primary" if slot == 0 else "retained_novel",
                "arms": {k: arm for k, arm in old["arms"].items() if k in POLICIES},
                "repulsion_fits": {k: f for k, f in old["repulsion_fits"].items() if k in POLICIES},
            }
            arrays[f"seed_{slot}"] = raw[f"seed_{slot}"]
            for arm in p["arms"].values():
                label = arm["label"]
                arrays[label] = raw[label]
                if label in case["packed"]:
                    packed[label] = _resolve_old_pack(case["packed"], label)
                    pack_cache[_packing(label, arrays)] = label
        else:
            witness = proposals[slot - 1]
            index = witness["parent_seed_array_index"]
            coordinates = raw_seeds[f"seed_{index}"]
            if (
                sha256(coordinates.tobytes()).hexdigest() != witness["parent_array_sha256"]
                or raw_case["proposals"][index]["call"] != witness["parent_score_call"]
            ):
                raise ValueError(
                    "Familiar partner's original directional seed differs from its witness"
                )
            seed = restore(sequence, coordinates)
            p, models, targets = _propose(seed, witness, slot, evaluator)
            p["replaced_novel_witness"] = old["witness"]
            all_targets.update(targets)
            arrays[f"seed_{slot}"] = seed.coordinates
            for arm in p["arms"].values():
                label = arm["label"]
                model = models[label]
                arrays[label] = model.coordinates
                if not _eligible(arm):
                    continue
                fingerprint = _packing(label, arrays)
                if fingerprint in pack_cache:
                    packed[label] = {"alias": pack_cache[fingerprint]}
                    continue
                result = score_packing(model, folder, label)
                result["backbone_sha256"] = fingerprint
                if "atomic_sha256" in result:
                    result["export_path"] = str(folder / f"{label}-heavy.mmcif")
                packed[label] = result
                pack_cache[fingerprint] = label
        for policy, arm in p["arms"].items():
            score = arm["stock_score"]
            if _eligible(arm) and score < best[policy]:
                selected[policy], best[policy] = arm["label"], score
        records.append(p)
    coordinate_path = folder / "backbones.npz"
    target_path = folder / "new-poses.npz"
    np.savez_compressed(coordinate_path, **arrays)
    np.savez_compressed(target_path, **all_targets)
    return {
        **case,
        "coordinate_sha256": digest(coordinate_path),
        "new_pose_sha256": digest(target_path),
        "proposals": records,
        "selected": selected,
        "packed": packed,
        "retained_novel": retained,
        "familiar": len(proposals) - retained,
    }


def decide(control, raw, selection, output, workers):
    doc = json.loads(control.read_bytes())
    raw_doc = json.loads(raw.read_bytes())
    if doc["original_seed_sha256"] != digest(raw) or doc["budget"] != CONNECTOR.model_dump():
        raise ValueError("Control differs from the requested source seed or connector budget")
    if doc["repulsion_residual_weight"] != REPULSION_RESIDUAL_WEIGHT:
        raise ValueError("The matched WCA weight changed")
    choices = json.loads(selection.read_bytes())
    stage = raw.parent.name
    refs = {}
    for source, meta in doc["sources"].items():
        archive = Path(meta["archive"])
        if (digest(archive / "manifest.json"), digest(archive / "rows.jsonl")) != (
            meta["manifest_sha256"],
            meta["ledger_sha256"],
        ):
            raise ValueError("Requested sequence archive changed before replay")
        _, refs[source], _ = load_protocol(archive, Path(meta["protocol"]))
    raw_cases = {r["case"]: r for r in raw_doc["cases"]}
    jobs = [
        (
            r,
            refs[r["source"]][r["construct"]]["sequence"],
            control,
            raw_cases[r["case"]],
            raw.parent,
            choices[f"{stage}/{r['case']}"],
            output,
        )
        for r in doc["cases"]
    ]
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(decide_case, jobs))
    write_json(
        output / "sealed.json",
        {
            "sources": doc["sources"],
            "control_sha256": digest(control),
            "original_seed_sha256": digest(raw),
            "selection_sha256": digest(selection),
            "policies": POLICIES,
            "budgets": {"rigid": RIGID.model_dump(), "connector": CONNECTOR.model_dump()},
            "repulsion_residual_weight": REPULSION_RESIDUAL_WEIGHT,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    decide(args.control, args.seeds, args.selection, args.output, args.workers)
