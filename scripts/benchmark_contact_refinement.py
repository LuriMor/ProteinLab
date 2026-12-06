#!/usr/bin/env python3
"""Select and refine candidates without references, then evaluate the frozen selections."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import median
from time import perf_counter

import mdtraj
import numpy as np
import scipy
from benchmark_geometry_rerank import reconstruct
from benchmark_reference_ensemble import reference_models
from benchmark_sampling import THREADS, digest, gdt_score, measure
from benchmark_secondary_structure import assign_dssp, beta_hbond_pairs, read_backbone
from check_proline_feasibility import check_proline_feasibility
from contact_relaxation import relax_contacts, seed_contact_pairs

from proteinlab.engine.atomic import audit_atomic_geometry
from proteinlab.engine.atomic_packing import InitialAtomicPackingUnavailable, pack_atomic
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy import EnergyConfig, MolecularEvaluator
from proteinlab.engine.geometry import build_backbone, extract_torsions
from proteinlab.engine.hybrid_solver import hybrid_library
from proteinlab.engine.structural_metrics import _tm_score_ca, kabsch_ca

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"unrestrained": 0.0, "restrained": 100.0}
MAX_CANDIDATES = 4
MAX_CALLS = 63
MAX_WALL_SECONDS = 5.0
BOUND_DEGREES = 5.0
DIVERSITY_ANGSTROM = 2.0
PACKING_CALLS = 51
SCORE_REPLAY_ABS_TOL = 1e-7
SCORE_REPLAY_REL_TOL = 1e-9


def shortlist(backbones, energy, calls, winner, contacts):
    _, representatives = np.unique(backbones, axis=0, return_index=True)
    ranked = representatives[np.lexsort((calls[representatives], energy[representatives]))]
    chosen = [winner]
    if best_contacts := max(map(len, contacts), default=0):
        best_contact = next(int(i) for i in ranked if len(contacts[i]) == best_contacts)
        if not np.array_equal(backbones[winner], backbones[best_contact]):
            chosen.append(best_contact)
    for index in ranked:
        if len(chosen) == MAX_CANDIDATES:
            break
        ca = backbones[index, :, 1]
        if all(
            (fit := kabsch_ca(ca, backbones[other, :, 1])) is not None
            and fit.rmsd_angstrom >= DIVERSITY_ANGSTROM
            for other in chosen
        ):
            chosen.append(int(index))
    return chosen


def read_archive(source, row, sequence):
    identifier = f"{row['construct']}-{row['algorithm']}-{row['seed']}"
    path = source / identifier / "candidates-ca.npz"
    if digest(path) != row["candidate_archive_sha256"]:
        raise ValueError(f"Candidate hash mismatch in {path}")
    with np.load(path, allow_pickle=False) as archive:
        positions = archive["backbone_coordinates"]
        energy = archive["energy"]
        calls = archive["score_call"]
        if not np.array_equal(positions[:, :, 1], archive["coordinates"]):
            raise ValueError(f"Cα archive differs from the captured backbone in {path}")
    if (
        positions.shape != (len(calls), len(sequence), 4, 3)
        or energy.shape != calls.shape
        or not len(calls)
        or not np.isfinite(positions).all()
        or not np.isfinite(energy).all()
        or not np.all(calls[1:] > calls[:-1])
        or calls[0] < 1
        or calls[-1] > row["coarse_evaluations"]
    ):
        raise ValueError(f"Invalid coordinate/energy/call ledger in {path}")
    winner = int(np.flatnonzero(calls == row["selected_score_call"]).item())
    if energy[winner] != energy.min():
        raise ValueError(f"Recorded winner is not a measured minimum in {path}")
    return identifier, positions, energy, calls, winner


def restore(sequence, coordinates, *, trans_omega_limit_degrees=None):
    if trans_omega_limit_degrees is None:
        model = reconstruct(sequence, coordinates, None)
    else:
        model = build_backbone(
            sequence,
            extract_torsions(coordinates),
            trans_omega_limit_degrees=trans_omega_limit_degrees,
        )
    if not np.allclose(model.coordinates, coordinates, atol=1e-9, rtol=0.0):
        raise ValueError("Captured coordinates did not round-trip through the declared builder")
    return model


def try_arm(models, indices, calls, energies, evaluator, proline_gate, weight):
    best_model, best_call, best_energy = models[0], int(calls[indices[0]]), energies[indices[0]]
    detail = []
    endpoints = []
    started = perf_counter()
    for model, index in zip(models, indices, strict=True):
        result = relax_contacts(
            model,
            contact_weight=weight,
            max_calls=MAX_CALLS,
            max_wall_seconds=MAX_WALL_SECONDS,
            bound_degrees=BOUND_DEGREES,
        )
        if not 1 <= result.evaluations <= MAX_CALLS:
            raise ValueError("Refinement function-call budget was violated")
        evaluation = evaluator.evaluate(result.best_model)
        endpoints.append(result.best_model.coordinates)
        score = evaluation.objective.total if evaluation.objective else None
        invalid = evaluation.invalid_reason
        if (
            score is not None
            and proline_gate
            and not check_proline_feasibility(result.best_model).feasible
        ):
            score, invalid = None, "fixed_backbone_proline_infeasible"
        call = int(calls[index])
        tied = score is not None and isclose(
            score, best_energy, abs_tol=SCORE_REPLAY_ABS_TOL, rel_tol=SCORE_REPLAY_REL_TOL
        )
        if score is not None and (
            (score < best_energy and not tied)
            or (tied and best_model is not models[0] and call < best_call)
        ):
            best_model, best_call, best_energy = result.best_model, call, score
        fit = kabsch_ca(model.coordinates[:, 1], result.best_model.coordinates[:, 1])
        detail.append(
            {
                "call": call,
                "start_score": float(energies[index]),
                "final_score": score,
                "initial_objective": result.initial_objective,
                "best_objective": result.best_objective,
                "termination": result.termination,
                "invalid": invalid,
                "optimizer_calls": result.evaluations,
                "seed_contacts": len(result.seed_pairs),
                "retained_contacts": len(result.retained_pairs),
                "drift_ca_angstrom": fit.rmsd_angstrom if fit else None,
            }
        )
    return (
        best_model,
        np.stack(endpoints),
        {
            "selected_source_call": best_call,
            "selected_score": float(best_energy),
            "refined": best_model is not models[0],
            "refinements": detail,
            "optimizer_calls": sum(item["optimizer_calls"] for item in detail),
            "endpoint_score_calls": len(detail),
            "elapsed_seconds": perf_counter() - started,
        },
    )


def run_case(task):
    source, output, row, target, proline_gate = task
    sequence = target["sequence"]
    keys = {key: row[key] for key in ("construct", "algorithm", "seed", "status")}
    if row["status"] != "completed":
        return {**keys, "reason": row.get("error")}
    identifier, positions, energies, calls, winner = read_archive(source, row, sequence)
    contacts = seed_contact_pairs(positions, sequence)
    indices = shortlist(positions, energies, calls, winner, contacts)
    models = [restore(sequence, positions[i]) for i in indices]
    evaluator = MolecularEvaluator(sequence)
    record = {
        **keys,
        "archive_sha256": row["candidate_archive_sha256"],
        "original_total_calls": row["evaluations"],
        "original_coarse_calls": row["coarse_evaluations"],
        "valid_candidates": len(calls),
        "candidates_with_seed_contacts": sum(bool(items) for items in contacts),
        "shortlist_calls": calls[indices].tolist(),
        "shortlist_contact_counts": [len(contacts[i]) for i in indices],
        "baseline_call": int(calls[winner]),
        "baseline_score": float(energies[winner]),
    }
    selected = {"baseline": positions[winner], "starts": positions[indices]}
    for name, weight in ARMS.items():
        model, selected[f"{name}_endpoints"], record[name] = try_arm(
            models, indices, calls, energies, evaluator, proline_gate, weight
        )
        selected[name] = model.coordinates if record[name]["refined"] else positions[winner]
    path = output / f"{identifier}-selected.npz"
    np.savez_compressed(path, **selected)
    return {**record, "selected_archive_sha256": digest(path)}


def run_blind(args):
    source = args.input
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    protocol_bytes = args.protocol.read_bytes()
    if sha256(protocol_bytes).hexdigest() != manifest["protocol_sha256"]:
        raise ValueError("The archive and target protocol differ")
    if (
        not manifest.get("capture_backbones")
        or manifest.get("geometry_library_sha256") is not None
        or manifest.get("local_prior_weight", 0.0) != 0.0
        or manifest.get("trans_omega_limit_degrees") is not None
        or manifest["hbond_model"] != "stock-dssp"
        or manifest["mj_taper_angstrom"] != 0.0
        or manifest["energy_weights"] != EnergyConfig().model_dump()
    ):
        raise ValueError("Use a full fixed-backbone archive with unmodified stock scores")
    targets = {target["id"]: target for target in json.loads(protocol_bytes)["constructs"]}
    ledger = source / "rows.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    cases = {
        (code, alg, seed)
        for code in targets
        for alg in manifest["algorithms"]
        for seed in manifest["seeds"]
    }
    found = {(row["construct"], row["algorithm"], row["seed"]) for row in rows}
    if cases != found or len(rows) != len(cases):
        raise ValueError("Archive does not contain exactly the planned cases")

    args.output.mkdir(parents=True, exist_ok=False)
    selection = {
        "method": "reference-free contact-preserving refinement",
        "source_manifest_sha256": digest(manifest_path),
        "source_ledger_sha256": digest(ledger),
        "protocol_sha256": digest(args.protocol),
        "experimental": manifest["experimental"],
        "usalign_sha256": manifest["usalign_sha256"],
        "tmscore_sha256": manifest["tmscore_sha256"],
        "candidate_limit": MAX_CANDIDATES,
        "minimum_diversity_angstrom": DIVERSITY_ANGSTROM,
        "objective_call_limit": MAX_CALLS,
        "wall_seconds_per_start": MAX_WALL_SECONDS,
        "bound_degrees": BOUND_DEGREES,
        "restraint_weights": ARMS,
        "runner_sha256": digest(Path(__file__)),
        "relaxation_sha256": digest(Path(__file__).with_name("contact_relaxation.py")),
        "mdtraj_version": mdtraj.__version__,
        "scipy_version": scipy.__version__,
        "numeric_threads": {key: os.environ.get(key) for key in THREADS},
    }
    (args.output / "manifest.json").write_text(json.dumps(selection, indent=2) + "\n")
    # Workers receive only fields used in blind selection. They never open the experimental cache.
    fields = (
        "construct",
        "algorithm",
        "seed",
        "status",
        "error",
        "coarse_evaluations",
        "evaluations",
        "selected_score_call",
        "candidate_archive_sha256",
    )
    tasks = [
        (
            source,
            args.output,
            {key: row[key] for key in fields if key in row},
            targets[row["construct"]],
            manifest["proline_gate"],
        )
        for row in rows
    ]
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        (args.output / "rows.jsonl").open("x") as file,
    ):
        for result in pool.map(run_case, tasks):
            print(
                result["construct"],
                result["algorithm"],
                result["seed"],
                result["status"],
                flush=True,
            )
            file.write(json.dumps(result, allow_nan=False) + "\n")
            file.flush()


def repack(sequence, positions, *, trans_omega_limit_degrees=None):
    model = restore(sequence, positions, trans_omega_limit_degrees=trans_omega_limit_degrees)
    library = hybrid_library()
    try:
        result = pack_atomic(
            model,
            library=library,
            residue_order="clash_priority",
            budget=ExecutionBudget(max_evaluations=PACKING_CALLS, max_wall_ms=30_000),
        )
    except InitialAtomicPackingUnavailable as error:
        return {"status": "failed", "reason": str(error), "evaluations": error.evaluations}
    return {
        "status": "completed",
        "evaluations": result.evaluations,
        "geometry": asdict(audit_atomic_geometry(result.best_model, library)),
    }


def packable_pool_winner(sequence, pools, row, cache):
    entries = []
    for index, call in enumerate(row["shortlist_calls"]):
        start_score = row["unrestrained"]["refinements"][index]["start_score"]
        entries.append((start_score, call, "start", pools["starts"][index]))
        for arm in ARMS:
            score = row[arm]["refinements"][index]["final_score"]
            if score is not None:
                entries.append((score, call, arm, pools[f"{arm}_endpoints"][index]))

    seen = set()
    packed = []
    selected = None
    for score, call, stage, model in sorted(entries, key=lambda item: item[:3]):
        key = model.tobytes()
        if key in seen:
            continue
        seen.add(key)
        if key not in cache:
            cache[key] = repack(sequence, model)
        result = cache[key]
        hard_clear = result.get("geometry", {}).get("hard_sterics", {}).get("hard_steric_valid")
        detail = {
            "coarse_score": score,
            "source_call": call,
            "stage": stage,
            "hard_clear": hard_clear,
            "status": result["status"],
            "calls": result["evaluations"],
        }
        if hard_clear and selected is None:
            selected = (model, detail)
        packed.append(detail)
    return selected, packed


def evaluate(args):
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    for key, source in (
        ("protocol", args.protocol),
        ("usalign", args.usalign),
        ("tmscore", args.tmscore),
    ):
        if digest(source) != manifest[f"{key}_sha256"]:
            raise ValueError(f"{key} does not match the selection manifest")
    refs = {}
    for target in json.loads(args.protocol.read_bytes())["constructs"]:
        code, sequence = target["id"], target["sequence"]
        path = args.experimental / f"{code}-experimental.pdb"
        if digest(path) != manifest["experimental"][code]["sha256"]:
            raise ValueError(f"Reference hash mismatch for {code}")
        coords = read_backbone(
            path,
            sequence,
            target["chain"],
            target["author_residue_start"],
            target["author_residue_end"],
        )
        assignment = assign_dssp(coords[None], sequence)
        (pairs,) = beta_hbond_pairs(coords[None], sequence, assignment)
        refs[code] = (
            sequence,
            coords[:, 1],
            assignment[0],
            pairs,
            reference_models(path, target) if args.ensemble else (),
        )
    rows = []
    ledger = args.input / "rows.jsonl"
    for line in ledger.read_text().splitlines():
        row = json.loads(line)
        if row["status"] != "completed":
            rows.append(row)
            continue
        code, algorithm, seed = (row[key] for key in ("construct", "algorithm", "seed"))
        path = args.input / f"{code}-{algorithm}-{seed}-selected.npz"
        if digest(path) != row["selected_archive_sha256"]:
            raise ValueError(f"Selected candidate archive mismatch in {path}")
        sequence, reference, native_dssp, native_pairs, ensemble = refs[code]
        with np.load(path, allow_pickle=False) as data:
            names = ("baseline", *ARMS)
            coordinates = np.stack([data[name] for name in names])
            pools = {
                name: data[name] for name in ("starts", *(f"{name}_endpoints" for name in ARMS))
            }
        original_model = restore(sequence, coordinates[0])
        replay = MolecularEvaluator(sequence).evaluate(original_model).objective
        if replay is None or not isclose(
            replay.total,
            row["baseline_score"],
            abs_tol=SCORE_REPLAY_ABS_TOL,
            rel_tol=SCORE_REPLAY_REL_TOL,
        ):
            raise ValueError(f"Could not replay the exact archived winner score for {path}")
        assignments = assign_dssp(coordinates, sequence)
        pairs = beta_hbond_pairs(coordinates, sequence, assignments)
        directional = seed_contact_pairs(coordinates, sequence)
        row["directional_native_hbonds_in_pool"] = {
            name: [
                len(native_pairs & {(pair.acceptor_index, pair.donor_index) for pair in contacts})
                for contacts in seed_contact_pairs(pool, sequence)
            ]
            for name, pool in pools.items()
        }
        packed = {}
        ensemble_scores = {}
        row["agreement"] = {}
        for name, model, assignment, bonds, qualified in zip(
            names, coordinates, assignments, pairs, directional, strict=True
        ):
            ca = model[:, 1]
            tm = _tm_score_ca(ca, reference, len(sequence), args.usalign).score
            candidate_agreement = measure(
                sequence, ca, reference, tm, gdt_score(ca, reference, args.tmscore)
            )
            candidate_agreement.update(
                {
                    "native_strand_sites": int(np.count_nonzero(native_dssp == "E")),
                    "native_strand_sites_recovered": int(
                        np.count_nonzero((native_dssp == "E") & (assignment == "E"))
                    ),
                    "native_strand_hbonds": len(native_pairs),
                    "native_strand_hbonds_recovered": len(native_pairs & bonds),
                    "native_directional_hbonds_recovered": len(
                        native_pairs
                        & {(pair.acceptor_index, pair.donor_index) for pair in qualified}
                    ),
                }
            )
            if ensemble:
                key = ca.tobytes()
                if key not in ensemble_scores:
                    ensemble_scores[key] = [
                        _tm_score_ca(ca, conformer, len(sequence), args.usalign).score
                        for conformer in ensemble
                    ]
                scores = ensemble_scores[key]
                candidate_agreement["ensemble_median_tm"] = median(scores)
                candidate_agreement["ensemble_tm_by_model"] = scores
            if args.repack_hybrids and algorithm == "hybrid":
                key = model.tobytes()
                if key not in packed:
                    packed[key] = repack(sequence, model)
                candidate_agreement["repack"] = packed[key]
            row["agreement"][name] = candidate_agreement
        if args.pack_pool and algorithm == "hybrid":
            selected, attempts = packable_pool_winner(sequence, pools, row, packed)
            row["pack_pool"] = {"attempts": attempts, "selected": None}
            if selected is not None:
                model, metadata = selected
                ca = model[:, 1]
                tm = _tm_score_ca(ca, reference, len(sequence), args.usalign).score
                row["pack_pool"]["selected"] = {
                    **metadata,
                    **measure(sequence, ca, reference, tm, gdt_score(ca, reference, args.tmscore)),
                }
        rows.append(row)
    with args.output.open("x") as file:
        json.dump(
            {
                "source_ledger_sha256": digest(ledger),
                "repacking_calls_per_candidate": PACKING_CALLS
                if args.repack_hybrids or args.pack_pool
                else None,
                "cases": rows,
            },
            file,
            indent=2,
            allow_nan=False,
        )
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("select", help="Blind shortlisting, refinement and selection")
    analysis = sub.add_parser(
        "evaluate", help="Read only frozen results and open experimental structures"
    )
    for step in (run, analysis):
        step.add_argument("--input", type=Path, required=True)
        step.add_argument("--output", type=Path, required=True)
        step.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--workers", type=int, default=4)
    analysis.add_argument("--experimental", type=Path, required=True)
    analysis.add_argument("--usalign", type=Path, default=ROOT / ".local/tools/USalign")
    analysis.add_argument("--tmscore", type=Path, default=ROOT / ".local/tools/TMscore")
    analysis.add_argument("--repack-hybrids", action="store_true")
    analysis.add_argument("--ensemble", action="store_true")
    analysis.add_argument("--pack-pool", action="store_true")
    args = parser.parse_args()
    if any(os.environ.get(key) != "1" for key in THREADS):
        parser.error("Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    if args.action == "select":
        run_blind(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
