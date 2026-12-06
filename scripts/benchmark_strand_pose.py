#!/usr/bin/env python3
"""Seal cross-seed strand transfers and independently score reconstructed connectors."""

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
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_linker import StrandPair
from proteinlab.research.strand_pose import (
    bounded_strand_pose,
    certified_immutable_clashes,
    fit_connector,
    graft_intact_block,
    placed_strand_block,
    receiving_frame,
    transfer_strand_pose,
)

BUDGET = ExecutionBudget(max_evaluations=48, max_wall_ms=10000)
POLICIES = {"receiver_start": False, "donor_start": True}
BOUNDED_POLICIES = {"translation": False, "translation_rotation": True}
BANDS = ((6, 10), (10, 18), (18, float("inf")))


def closure_row(fit):
    if fit is None:
        return None
    return {
        "calls": fit.attempted_builds,
        "full_builds": fit.full_builds,
        "termination": fit.termination,
        "initial_max_error": fit.initial_max_error,
        "final_max_error": fit.final_max_error,
        "suffix_rmsd": fit.suffix_rmsd,
        "contour_length": fit.contour_length,
        "target_distance": fit.target_distance,
    }


def decide_case(item):
    folder, receiving, donating, receiver_row, donor_row, sequence, output, mode, screen = item
    intact, bounded = mode == "block", mode == "bounded"
    name, frames, energy, calls, original = read_archive(folder, receiver_row, sequence)
    _, donor_frames, donor_energy, donor_calls, _ = read_archive(folder, donor_row, sequence)
    destination = output / name
    destination.mkdir()
    arrays = {"original": frames[original]}
    targets = {}
    models = {"original": restore(sequence, frames[original])}
    evaluator = MolecularEvaluator(sequence)
    policies = BOUNDED_POLICIES if bounded else POLICIES
    selected = dict.fromkeys(policies, "original")
    scores = dict.fromkeys(policies, float(energy[original]))
    proposals = []
    skipped = []
    for i, (lower, upper) in enumerate(BANDS):
        probe = next(
            (
                p
                for p in donating["schedules"]["wide"]["probes"]
                if lower <= p["pair"]["right"] - p["pair"]["left"] < upper
            ),
            None,
        )
        if probe is None:
            skipped.append({"band": i, "reason": "no_donor_pose"})
            continue
        key = probe["pair"]
        pair = StrandPair(
            key["left"], key["right"], key["polarity"], tuple(map(tuple, key["bonds"]))
        )
        donor_index = np.flatnonzero(donor_calls == probe["call"]).item()
        index = receiving_frame(frames, energy, donor_frames[donor_index], pair)
        if index is None:
            skipped.append({"band": i, "donor_call": probe["call"], "reason": "no_receiver"})
            continue
        receiver = restore(sequence, frames[index])
        donor = restore(sequence, donor_frames[donor_index])
        pose = transfer_strand_pose(receiver, donor, pair)
        if intact:
            target = placed_strand_block(receiver, donor, pair)
            targets[f"block_target_{i}"] = target
            shift = target[:, 1] - receiver.coordinates[pair.left - 1 : pair.right + 2, 1]
            first_connector = max(1, pair.left - 5)
            attachment = pair.left - 1
        else:
            targets[f"suffix_target_{i}"] = pose.suffix_target
            shift = pose.suffix_target[:, 1] - receiver.coordinates[pose.attachment :, 1]
            first_connector, attachment = pose.first_connector, pose.attachment
        arrays[f"seed_{i}"] = receiver.coordinates
        record = {
            "window": i,
            "call": int(calls[index]),
            "donor_call": probe["call"],
            "pair": key,
            "seed_stock_score": float(energy[index]),
            "donor_stock_score": float(donor_energy[donor_index]),
            "seed": evidence(receiver.coordinates, sequence),
            "donor": evidence(donor.coordinates, sequence),
            "pose_ca_lower_bound_angstrom": float(np.sqrt(np.sum(shift * shift) / len(sequence))),
            "first_connector": first_connector,
            "attachment": attachment,
            "closure": {},
            "arms": {},
        }
        for policy, option in policies.items():
            clock = process_time()
            motion_bound = None
            if intact:
                fit = graft_intact_block(
                    receiver, donor, pair, start_from_donor=option, budget=BUDGET
                )
                closed = {
                    "calls": fit.attempted_builds,
                    "full_builds": fit.full_builds,
                    "termination": fit.termination,
                    "block_rmsd": fit.block_rmsd,
                    "upstream": closure_row(fit.upstream),
                    "downstream": closure_row(fit.downstream),
                }
            else:
                intended = bounded_strand_pose(receiver, pose, rotate=option) if bounded else pose
                if bounded:
                    targets[f"{policy}_target_{i}"] = intended.suffix_target
                    delta = (
                        intended.suffix_target[:, 1]
                        - receiver.coordinates[intended.attachment :, 1]
                    )
                    motion_bound = float(np.sqrt(np.sum(delta * delta) / len(sequence)))
                clashes = certified_immutable_clashes(receiver, intended) if screen else 0
                if clashes:
                    record["closure"][policy] = {
                        "calls": 0,
                        "full_builds": 0,
                        "termination": "certified_immutable_clash",
                        "certified_clashes": clashes,
                        "cpu_seconds": process_time() - clock,
                    }
                    if motion_bound is not None:
                        record["closure"][policy]["intended_ca_lower_bound_angstrom"] = motion_bound
                    continue
                fit = fit_connector(
                    receiver,
                    donor,
                    intended,
                    start_from_donor=(option and not bounded),
                    budget=BUDGET,
                )
                closed = closure_row(fit)
            if motion_bound is not None:
                closed["intended_ca_lower_bound_angstrom"] = motion_bound
            closed["cpu_seconds"] = process_time() - clock
            record["closure"][policy] = closed
            endpoint = fit.model
            if endpoint is None:
                continue
            label = f"{policy}_{i}"
            arrays[label] = endpoint.coordinates
            models[label] = endpoint
            score_result = evaluator.evaluate(endpoint)
            score = score_result.objective.total if score_result.objective is not None else None
            feasible = score is not None and check_proline_feasibility(endpoint).feasible
            if feasible and score < scores[policy]:
                selected[policy], scores[policy] = label, score
            record["arms"][policy] = {
                "label": label,
                "stock_score": score,
                "coarse_error": score_result.invalid_reason,
                "proline_feasible": feasible,
                "fixed_intersections": immutable_intersection_count(endpoint),
                **evidence(endpoint.coordinates, sequence),
            }
        proposals.append(record)
    packed = {}
    for key in sorted({"original", *selected.values()}):
        (destination / f"{key}-backbone.mmcif").write_text(
            export_mmcif(models[key], optimized=True)
        )
        packed[key] = score_packing(models[key], destination, key)
    coords = destination / "backbones.npz"
    target_file = destination / "poses.npz"
    np.savez_compressed(coords, **arrays)
    np.savez_compressed(target_file, **targets)
    return {
        "case": name,
        "construct": receiver_row["construct"],
        "algorithm": receiver_row["algorithm"],
        "seed": receiver_row["seed"],
        "donor_case": donating["case"],
        "source": receiving["source"],
        "stock_call": int(calls[original]),
        "archive_sha256": receiver_row["candidate_archive_sha256"],
        "donor_archive_sha256": donor_row["candidate_archive_sha256"],
        "coordinate_sha256": digest(coords),
        "pose_sha256": digest(target_file),
        "original": receiving["original"],
        "selected": selected,
        "packed": packed,
        "proposals": proposals,
        "skipped": skipped,
    }


def decide(seal_paths, output, workers, mode, screen):
    items, sources = [], {}
    for seal_path in seal_paths:
        seal = json.loads(seal_path.read_bytes())
        for key, source in seal["sources"].items():
            if key in sources:
                raise ValueError("Provide a single parent seal for each source archive")
            folder = Path(source["archive"])
            if (
                digest(folder / "manifest.json") != source["manifest_sha256"]
                or digest(folder / "rows.jsonl") != source["ledger_sha256"]
            ):
                raise ValueError("Source archive integrity check failed")
            manifest, catalog, raw = load_protocol(folder, Path(source["protocol"]))
            if manifest.get("trans_omega_limit_degrees") or manifest["geometry_library_sha256"]:
                raise ValueError("Expected canonical planar geometry")
            case_rows = {f"{r['construct']}-{r['algorithm']}-{r['seed']}": r for r in raw}
            rows = {r["case"]: r for r in seal["cases"] if r["source"] == key}
            for row in rows.values():
                receiver = case_rows[row["case"]]
                donor_key = (
                    f"{receiver['construct']}-{receiver['algorithm']}-{(receiver['seed'] - 1) % 3}"
                )
                donor = rows[donor_key]
                source_row = case_rows[donor_key]
                if (
                    receiver["candidate_archive_sha256"] != row["archive_sha256"]
                    or source_row["candidate_archive_sha256"] != donor["archive_sha256"]
                ):
                    raise ValueError("A donor or receiver NPZ differs from the frozen archive")
                items.append(
                    (
                        folder,
                        row,
                        donor,
                        receiver,
                        source_row,
                        catalog[receiver["construct"]]["sequence"],
                        output,
                        mode,
                        screen,
                    )
                )
            sources[key] = source
    names = [item[1]["case"] for item in items]
    if len(set(names)) != len(names):
        raise ValueError("The two frozen inputs have overlapping runs")
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(decide_case, items))
    write_json(
        output / "sealed.json",
        {
            "sources": sources,
            "input_seals": {str(path): digest(path) for path in seal_paths},
            "budget": BUDGET.model_dump(),
            **(
                {"intact_block": True}
                if mode == "block"
                else {"bounded_pose": True}
                if mode == "bounded"
                else {}
            ),
            "cases": results,
            **({"immutable_screen": True} if screen else {}),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--intact-block", action="store_true")
    modes.add_argument("--bounded-pose", action="store_true")
    parser.add_argument("--screen-invariant-clashes", action="store_true")
    args = parser.parse_args()
    mode = "block" if args.intact_block else "bounded" if args.bounded_pose else "suffix"
    if args.intact_block and args.screen_invariant_clashes:
        parser.error("The invariant screen applies only to rigidly transported suffixes")
    decide(args.seal, args.output, args.workers, mode, args.screen_invariant_clashes)
