#!/usr/bin/env python3
"""Re-rank exact archived backbone candidates without regenerating a search trajectory."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path
from statistics import mean, median

import mdtraj
import numpy as np
from audit_folding_score import ROOT, digest
from benchmark_secondary_structure import assign_dssp, dssp

from proteinlab.engine.atomic import audit_atomic_geometry, load_rotamer_library
from proteinlab.engine.atomic_packing import InitialAtomicPackingUnavailable, pack_atomic
from proteinlab.engine.contracts import ExecutionBudget, ExecutionDeadlineExceeded
from proteinlab.engine.energy import TERMS, MolecularEvaluator
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.geometry import (
    _frame,
    _place_proxy,
    _template_proxies,
    build_backbone,
    extract_torsions,
)

POLICIES = {
    "stock": (1.0, 1.0),
    "soft_steric": (0.25, 1.0),
    "half_torsion": (1.0, 0.5),
    "combined": (0.25, 0.5),
}
PARITY_ATOL = 1e-8
PACKING_BUDGET = ExecutionBudget(max_evaluations=51, max_wall_ms=30_000)


@cache
def reference_template(sequence):
    return build_backbone(sequence)


@cache
def stock_evaluator(sequence):
    return MolecularEvaluator(sequence)


def archived_model(sequence, coordinates):
    frames = [_frame(*atoms[:3]) for atoms in coordinates]
    local = [_template_proxies(code) for code in sequence]
    ca = coordinates[:, 1]
    centers = tuple(
        _place_proxy(p[0], frame, origin)
        for p, frame, origin in zip(local, frames, ca, strict=True)
    )
    cb = tuple(
        _place_proxy(p[1], frame, origin)
        for p, frame, origin in zip(local, frames, ca, strict=True)
    )
    return replace(
        reference_template(sequence),
        coordinates=coordinates,
        torsions=extract_torsions(coordinates),
        sidechain_centers=centers,
        cb_references=cb,
    )


def score_terms(sequence, frames):
    evaluator = stock_evaluator(sequence)
    totals, terms = [], []
    for frame in frames:
        result = evaluator.evaluate(archived_model(sequence, frame))
        if result.objective is None:
            raise ValueError(f"Captured valid frame failed stock scorer: {result.invalid_reason}")
        totals.append(result.objective.total)
        terms.append([result.objective.weighted_components[key] for key in TERMS])
    return np.asarray(totals), np.asarray(terms)


def averaged_ranks(values):
    _, reverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[reverse]


def rho(first, second):
    if len(np.unique(first)) < 2 or len(np.unique(second)) < 2:
        return None
    return float(np.corrcoef(averaged_ranks(first), averaged_ranks(second))[0, 1])


@cache
def rotamers():
    return load_rotamer_library()


def repack(sequence, coordinates):
    try:
        packed = pack_atomic(
            archived_model(sequence, coordinates),
            rotamers(),
            budget=PACKING_BUDGET,
            residue_order="clash_priority",
        )
        audit = audit_atomic_geometry(packed.best_model, rotamers())
        return {
            "status": "completed",
            "evaluations": packed.evaluations,
            "termination": packed.termination,
            "closure_rejections": packed.closure_rejections,
            "hard_intersection_count": audit.hard_sterics.hard_intersection_count,
            "hard_steric_valid": audit.hard_sterics.hard_steric_valid,
        }
    except (InitialAtomicPackingUnavailable, ValueError, ExecutionDeadlineExceeded) as exc:
        return {"status": "unavailable", "reason": str(exc), "hard_steric_valid": False}


def process_case(job):
    label, folder, ledger, target, native, out, pack = job
    code, algorithm, seed = (ledger[key] for key in ("construct", "algorithm", "seed"))
    info = {
        "run": label,
        "construct": code,
        "algorithm": algorithm,
        "seed": seed,
        "status": ledger["status"],
    }
    if ledger["status"] != "completed":
        return info
    case = f"{code}-{algorithm}-{seed}"
    archive = folder / case / "candidates-ca.npz"
    archived_sha = digest(archive)
    if archived_sha != ledger["candidate_archive_sha256"]:
        raise ValueError(f"Candidate archive hash mismatch: {archive}")
    with np.load(archive, allow_pickle=False) as saved:
        ca = saved["coordinates"]
        frames = saved["backbone_coordinates"]
        calls = saved["score_call"]
        measured = saved["energy"]
        tm_scores = saved["tm_score"]
    if (
        not np.array_equal(frames[:, :, 1], ca)
        or calls.shape != measured.shape
        or measured.shape != tm_scores.shape
        or len(frames) != len(calls)
        or np.any(np.diff(calls) <= 0)
        or not np.isfinite(measured).all()
        or not np.isfinite(tm_scores).all()
    ):
        raise ValueError(f"Inconsistent coordinates and score ledgers: {case}")
    invalid_calls = [row["call"] for row in ledger["invalid"]]
    if sorted([*calls, *invalid_calls]) != list(range(1, ledger["coarse_evaluations"] + 1)):
        raise ValueError(f"Coarse attempted score calls are missing or duplicated: {case}")
    stock_winner = int(np.argmin(measured))
    if (
        calls[stock_winner] != ledger["selected_score_call"]
        or measured[stock_winner] != ledger["selected_objective"]["total"]
    ):
        raise ValueError(f"Stock rank disagrees with the recorded selection: {case}")

    unique, representatives, reverse = np.unique(
        frames, axis=0, return_index=True, return_inverse=True
    )
    sequence = target["sequence"]
    rechecked, terms_unique = score_terms(sequence, unique)
    rechecked, terms = rechecked[reverse], terms_unique[reverse]
    errors = np.abs(rechecked - measured)
    if np.any(errors > PARITY_ATOL):
        worst = int(np.argmax(errors))
        raise ValueError(f"Stock scoring mismatch: {case} call {calls[worst]}, Δ={errors[worst]}")
    steric, torsion = (terms[:, TERMS.index(term)] for term in ("steric", "torsion"))
    # Anchor all new sums to the originally attempted measured objective.
    energies = {
        name: measured
        if name == "stock"
        else (measured + (w_steric - 1) * steric + (w_torsion - 1) * torsion)
        for name, (w_steric, w_torsion) in POLICIES.items()
    }
    np.testing.assert_array_equal(energies["stock"].view(np.uint64), measured.view(np.uint64))
    winners = {name: int(score.argmin()) for name, score in energies.items()}

    # Decisions are complete. Reference-dependent β and TM labels are descriptive.
    assignments = assign_dssp(unique, sequence)[reverse]
    native_mask = np.asarray(tuple(native)) == "E"
    native_sites = int(native_mask.sum())
    beta = assignments == "E"
    correct = np.count_nonzero(beta & native_mask, axis=1)
    predicted = np.count_nonzero(beta, axis=1)
    recall = correct / native_sites if native_sites else np.zeros(len(calls))
    denominator = native_sites + predicted
    f1 = np.divide(2 * correct, denominator, out=np.zeros(len(calls)), where=denominator > 0)
    oracle_tm = int(np.argmax(tm_scores))
    oracle_beta = int(np.lexsort((calls, -tm_scores, -f1))[0]) if native_sites else None

    def describe(index, energy):
        return {
            "score_call": int(calls[index]),
            "rank": int(np.count_nonzero(energy < energy[index])) + 1,
            "tm_score": float(tm_scores[index]),
            "native_beta_recall": float(recall[index]) if native_sites else None,
            "native_beta_f1": float(f1[index]) if native_sites else None,
            "native_beta_sites_recovered": (np.flatnonzero(beta[index] & native_mask) + 1).tolist(),
            "dssp": "".join(assignments[index]),
            "stock_energy": float(measured[index]),
            "ranked_energy": float(energy[index]),
            "stock_components": dict(zip(TERMS, terms[index].tolist(), strict=True)),
        }

    packing = {}
    if pack and algorithm == "hybrid" and label.endswith("-validation"):
        for index in sorted(set(winners.values())):
            packing[int(calls[index])] = repack(sequence, frames[index])
    metrics = {}
    for name, score in energies.items():
        index = winners[name]
        metrics[name] = {
            "selected": describe(index, score),
            "oracle_tm": describe(oracle_tm, score),
            "oracle_native_beta_f1": describe(oracle_beta, score)
            if oracle_beta is not None
            else None,
            "energy_tm_spearman_unique": rho(score[representatives], tm_scores[representatives]),
            "energy_beta_f1_spearman_unique": (
                rho(score[representatives], f1[representatives]) if native_sites else None
            ),
            "repacking": packing.get(int(calls[index])),
        }
    raw_path = out / f"{label}-{case}.npz"
    np.savez_compressed(
        raw_path,
        score_call=calls,
        attempted_energy=measured,
        replayed_total=rechecked,
        components=terms,
        tm_score=tm_scores,
        beta_recall=recall,
        beta_f1=f1,
        dssp=assignments,
        **{f"energy_{name}": score for name, score in energies.items()},
    )
    return {
        **info,
        "candidate_archive_sha256": archived_sha,
        "replayed_attempt_arrays_sha256": digest(raw_path),
        "coarse_attempted": ledger["coarse_evaluations"],
        "valid_attempted": len(calls),
        "invalid_reasons": dict(Counter(row["reason"] for row in ledger["invalid"])),
        "unique_backbones": len(unique),
        "bitwise_equal_stock_scores": int(
            np.count_nonzero(measured.view(np.uint64) == rechecked.view(np.uint64))
        ),
        "max_absolute_score_error": float(errors.max()),
        "native_beta_sites": (np.flatnonzero(native_mask) + 1).tolist(),
        "any_native_beta_candidate": bool(correct.max() > 0),
        "archived_hybrid_hard_clear": (
            ledger["heavy_atom_geometry"]["hard_sterics"]["hard_steric_valid"]
            if ledger["heavy_atom_geometry"]
            else None
        ),
        "policies": metrics,
    }


def summarize(rows):
    result = {}
    for label in sorted({row["run"] for row in rows}):
        completed = [r for r in rows if r["run"] == label and r["status"] == "completed"]
        beta = [r for r in completed if r["native_beta_sites"]]
        has_beta = [r for r in beta if r["any_native_beta_candidate"]]
        result[label] = {
            "cases": len(completed),
            "beta_cases": len(beta),
            "cases_generating_native_beta": len(has_beta),
            "policies": {},
        }
        for policy in POLICIES:
            metrics = [r["policies"][policy] for r in completed]
            beta_selected = [r["policies"][policy]["selected"]["native_beta_recall"] for r in beta]
            correlations = [m["energy_tm_spearman_unique"] for m in metrics]
            rc = [m["energy_beta_f1_spearman_unique"] for m in metrics]
            ranks = [r["policies"][policy]["oracle_native_beta_f1"]["rank"] for r in has_beta]
            repacked = [m["repacking"] for m in metrics if m["repacking"] is not None]
            result[label]["policies"][policy] = {
                "selected_tm_mean": mean(m["selected"]["tm_score"] for m in metrics),
                "oracle_tm_mean": mean(m["oracle_tm"]["tm_score"] for m in metrics),
                "selected_native_beta_recall_mean": mean(beta_selected) if beta_selected else None,
                "selected_any_native_beta_count": sum(r > 0 for r in beta_selected),
                "oracle_beta_rank_median_when_generate": median(ranks) if ranks else None,
                "energy_tm_spearman_mean": mean(r for r in correlations if r is not None)
                if any(r is not None for r in correlations)
                else None,
                "energy_beta_f1_spearman_mean": mean(r for r in rc if r is not None)
                if any(r is not None for r in rc)
                else None,
                "repacked_hard_clear": sum(r["hard_steric_valid"] for r in repacked),
                "repacked_cases": len(repacked),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        nargs=4,
        action="append",
        required=True,
        metavar=("LABEL", "DIRECTORY", "PROTOCOL", "REFERENCE_DIRECTORY"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repack-validation-hybrids", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs, sources = [], {}
    for label, directory, protocol_path, reference_folder in args.run:
        run, protocol, experimental = map(Path, (directory, protocol_path, reference_folder))
        if label in sources or not label.replace("-", "").isalnum():
            raise ValueError(f"Duplicate or invalid run label: {label}")
        manifest_path, rows_path = run / "manifest.json", run / "rows.jsonl"
        manifest = json.loads(manifest_path.read_text())
        if (
            not manifest["capture_backbones"]
            or digest(protocol) != manifest["protocol_sha256"]
            or manifest["energy_weights"] != dict.fromkeys(TERMS, 1.0)
            or manifest["hbond_model"] != "stock-dssp"
            or manifest["mj_taper_angstrom"] != 0.0
        ):
            raise ValueError(
                f"Run did not capture the stock objective with the supplied protocol: {run}"
            )
        targets = {r["id"]: r for r in json.loads(protocol.read_text())["constructs"]}
        experimental_dssp = {}
        for code, target in targets.items():
            pdb = experimental / f"{code}-experimental.pdb"
            if digest(pdb) != manifest["experimental"][code]["sha256"]:
                raise ValueError(f"Experimental payload mismatch: {pdb}")
            experimental_dssp[code] = dssp(
                pdb,
                target["sequence"],
                target["chain"],
                target["author_residue_start"],
                target["author_residue_end"],
            )
        for row in map(json.loads, rows_path.read_text().splitlines()):
            target = targets[row["construct"]]
            jobs.append(
                (
                    label,
                    run,
                    row,
                    target,
                    experimental_dssp[target["id"]],
                    args.output,
                    args.repack_validation_hybrids,
                )
            )
        sources[label] = {
            "manifest_sha256": digest(manifest_path),
            "ledger_sha256": digest(rows_path),
            "protocol_sha256": digest(protocol),
            "experimental_dssp": experimental_dssp,
        }

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(process_case, jobs))
    report = {
        "protocol": "stock-trajectory-term-ablation-v1",
        "harness_sha256": digest(Path(__file__)),
        "energy_sha256": digest(ROOT / "src/proteinlab/engine/energy.py"),
        "score_datasets": score_data().dataset_versions,
        "mdtraj_version": mdtraj.__version__,
        "original_runs": sources,
        "columns": TERMS,
        "policies_steric_torsion": POLICIES,
        "stock_absolute_parity_tolerance": PARITY_ATOL,
        "diagnostic_repack_validation_hybrids": args.repack_validation_hybrids,
        "repacking_budget": PACKING_BUDGET.model_dump(),
        "summary": summarize(rows),
        "cases": rows,
    }
    with (args.output / "report.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
