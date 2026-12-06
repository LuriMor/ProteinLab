#!/usr/bin/env python3
"""Rebuild and rerank a frozen archive with conformation-dependent bond geometry."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from math import pi
from pathlib import Path

import numpy as np
from benchmark_motif_recovery import digest
from benchmark_reference_agreement import trace
from benchmark_sampling import gdt_score, measure
from benchmark_secondary_structure import assign_dssp, dssp
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine.energy import EnergyConfig, MolecularEvaluator
from proteinlab.engine.geometry import build_backbone, extract_torsions
from proteinlab.engine.structural_metrics import _tm_score_ca


def reconstruct(sequence, coordinates, geometry):
    measured = extract_torsions(coordinates)
    omega = tuple(
        None if value is None else 0.0 if abs(value) < pi / 2 else pi for value in measured.omega
    )
    return build_backbone(sequence, replace(measured, omega=omega), geometry=geometry)


def rescore(sequence, coordinates, archived_energy, geometry, evaluator, *, proline_gate):
    unique, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    fixed_energy = np.empty(len(unique))
    scores = np.full(len(unique), np.inf)
    projections = np.empty_like(unique)
    exclusions = []
    for index, original in enumerate(unique):
        fixed = reconstruct(sequence, original, None)
        if not np.allclose(fixed.coordinates, original, atol=1e-9, rtol=0):
            raise ValueError("The archived backbone did not round-trip with fixed geometry")
        original_score = evaluator.evaluate(fixed)
        if original_score.objective is None:
            raise ValueError(
                f"Archived valid backbone now fails with {original_score.invalid_reason}"
            )
        fixed_energy[index] = original_score.objective.total
        projected = build_backbone(sequence, fixed.torsions, geometry=geometry)
        projections[index] = projected.coordinates
        score = evaluator.evaluate(projected)
        if score.objective is None:
            exclusions.append(score.invalid_reason)
        elif proline_gate and "P" in sequence and not check_proline_feasibility(projected).feasible:
            exclusions.append("fixed_backbone_proline_infeasible")
        else:
            scores[index] = score.objective.total
            exclusions.append(None)
    baseline = fixed_energy[inverse]
    if not np.allclose(baseline, archived_energy, atol=1e-8, rtol=1e-9):
        raise ValueError("Re-evaluation failed fixed-energy parity with the saved score ledger")
    return projections[inverse], scores[inverse], Counter(exclusions[i] for i in inverse), baseline


def assess_candidate(coordinates, energy, sequence, reference, native_beta, args):
    ca = coordinates[:, 1]
    tm = _tm_score_ca(ca, reference, len(sequence), args.usalign).score
    assignment = assign_dssp(coordinates[None], sequence)[0]
    return {
        **measure(sequence, ca, reference, tm, gdt_score(ca, reference, args.tmscore)),
        "score": float(energy) if np.isfinite(energy) else None,
        "dssp": "".join(assignment),
        "native_beta_sites_recovered": int(np.count_nonzero(native_beta & (assignment == "E"))),
    }


def case(args, row, target, manifest, geometry, native):
    sequence = target["sequence"]
    key = {name: row[name] for name in ("construct", "algorithm", "seed", "status")}
    if row["status"] != "completed":
        return key
    archive = (
        args.input / f"{row['construct']}-{row['algorithm']}-{row['seed']}" / "candidates-ca.npz"
    )
    if digest(archive) != row["candidate_archive_sha256"]:
        raise ValueError(f"Candidate archive hash mismatch in {archive}")
    with np.load(archive, allow_pickle=False) as data:
        coords, energy, calls, native_tm = (
            data[name] for name in ("backbone_coordinates", "energy", "score_call", "tm_score")
        )
        if not np.array_equal(coords[:, :, 1], data["coordinates"]):
            raise ValueError(f"Full-backbone and Cα archives differ in {archive}")
    if not len(coords) == len(energy) == len(calls) == len(native_tm) or not len(calls):
        raise ValueError(f"Candidate counts differ in {archive}")

    hbonds = manifest["hbond_model"]
    options = {} if hbonds == "stock-dssp" else {"hbond_model": hbonds}
    evaluator = MolecularEvaluator(
        sequence,
        EnergyConfig(**manifest["energy_weights"]),
        mj_taper_angstrom=manifest["mj_taper_angstrom"],
        **options,
    )
    projected, scores, excluded, baseline = rescore(
        sequence, coords, energy, geometry, evaluator, proline_gate=manifest["proline_gate"]
    )
    winner = int(scores.argmin()) if np.isfinite(scores).any() else None
    selected = int(np.flatnonzero(calls == row["selected_score_call"]).item())
    original_oracle = int(np.flatnonzero(calls == row["best_generated_by_tm"]["score_call"]).item())
    native_xyz, native_beta = native
    new_models = {
        label: {
            "score_call": int(calls[index]),
            "stock_tm_of_same_torsions": float(native_tm[index]),
            **assess_candidate(
                projected[index], scores[index], sequence, native_xyz, native_beta, args
            ),
        }
        if index is not None
        else None
        for label, index in (
            ("cdl_selected", winner),
            ("projected_stock_selected", selected),
            ("projected_stock_oracle", original_oracle),
        )
    }
    return {
        **key,
        "eligible": excluded.pop(None, 0),
        "exclusions": dict(excluded),
        "max_stock_round_trip_energy_error": float(np.max(np.abs(energy - baseline))),
        "stock_selected": assess_candidate(
            coords[selected], energy[selected], sequence, native_xyz, native_beta, args
        ),
        "stock_oracle_rank": int(np.count_nonzero(energy < energy[original_oracle])) + 1,
        "projected_stock_oracle_rank": int(np.count_nonzero(scores < scores[original_oracle])) + 1
        if np.isfinite(scores[original_oracle])
        else None,
        **new_models,
    }


def main():
    from proteinlab.engine.backbone_cdl import load_backbone_cdl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--experimental", required=True, type=Path)
    parser.add_argument("--geometry-library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    parser.add_argument("--tmscore", type=Path, default=Path(".local/tools/TMscore"))
    args = parser.parse_args()
    manifest_path = args.input / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if not manifest["capture_backbones"] or manifest.get("geometry_library_sha256") is not None:
        parser.error("The archive must capture backbones built using fixed geometry")
    for name, path in (
        ("protocol", args.protocol),
        ("usalign", args.usalign),
        ("tmscore", args.tmscore),
    ):
        if digest(path) != manifest[f"{name}_sha256"]:
            parser.error(f"{name} does not match the frozen benchmark")
    geometry = load_backbone_cdl(args.geometry_library)
    targets = {row["id"]: row for row in json.loads(args.protocol.read_bytes())["constructs"]}
    native = {}
    for code, target in targets.items():
        coordinates = args.experimental / f"{code}-experimental.pdb"
        if digest(coordinates) != manifest["experimental"][code]["sha256"]:
            parser.error(f"Reference hash mismatch for {code}")
        scope = (
            target["sequence"],
            target["chain"],
            target["author_residue_start"],
            target["author_residue_end"],
        )
        native[code] = (
            trace(coordinates, *scope),
            np.asarray(tuple(dssp(coordinates, *scope))) == "E",
        )
    ledger = args.input / "rows.jsonl"
    rows = []
    for line in ledger.read_text().splitlines():
        row = json.loads(line)
        code = row["construct"]
        rows.append(case(args, row, targets[code], manifest, geometry, native[code]))
        print(code, row["algorithm"], row["seed"], row["status"], flush=True)
    with args.output.open("x") as handle:
        report = {
            "script_sha256": digest(Path(__file__)),
            "source_manifest_sha256": digest(manifest_path),
            "source_ledger_sha256": digest(ledger),
            "geometry_library_sha256": digest(args.geometry_library),
            "cases": rows,
        }
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
