#!/usr/bin/env python3
"""Apply the frozen bounded-relaxation diagnostic to two archived blind WW candidates."""

import argparse
import json
from hashlib import sha256
from math import radians
from pathlib import Path
from time import perf_counter

import numpy as np
from audit_folding_score import experimental_backbones
from audit_projection_relaxation import (
    BOUNDS_DEGREES,
    MAX_FUNCTIONS,
    MAX_ITERATIONS,
    MAX_WALL_SECONDS,
    ROOT,
    TorsionRelaxation,
    evaluate_only,
    gradient_gate,
)
from benchmark_secondary_structure import assign_dssp, beta_hbond_pairs
from scipy.optimize import minimize

from proteinlab.engine.energy import (
    MolecularEvaluator,
    dssp_backbone_geometry,
    dssp_candidate_pairs,
)
from proteinlab.engine.geometry import Torsions, build_backbone
from proteinlab.engine.structure import export_mmcif


def pair_metrics(model, native, evaluator):
    coords = np.array([native, model.coordinates])
    assignments = assign_dssp(coords, model.sequence)
    native_pairs, candidate_pairs = beta_hbond_pairs(coords, model.sequence, assignments)
    donors, acceptors = dssp_candidate_pairs(model.sequence)
    directed = dssp_backbone_geometry(
        model.coordinates, donors, acceptors, data=evaluator.data, directional=True
    )
    accepted = {
        (int(a), int(d))
        for d, a, e in zip(directed.donors, directed.acceptors, directed.energies, strict=True)
        if e < evaluator.data.parameters["hbond_cutoff_kcal_per_mole"]
    }
    matched = native_pairs & candidate_pairs
    qualified = matched & accepted
    score = evaluator.evaluate(model)
    return {
        "native_pairs": sorted(native_pairs),
        "candidate_pairs": sorted(candidate_pairs),
        "matched_native_pairs": sorted(matched),
        "directional_qualified_native_pairs": sorted(qualified),
        "native_pair_count": len(native_pairs),
        "matched_count": len(matched),
        "qualified_count": len(qualified),
        "stock_score": score.objective.model_dump() if score.objective else None,
        "invalid_reason": score.invalid_reason,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = (
        ROOT
        / ".local/evidence/scientific-folding/validation-budget1024-ww-native-bond-candidates.json"
    )
    records = json.loads(source.read_text())
    protocol = json.loads((ROOT / "codex/benchmarks/sampling-validation-v1.json").read_text())
    construct = next(c for c in protocol["constructs"] if c["id"] == "1E0L")
    refs = ROOT / ".local/evidence/scientific-folding/reference-preparation"
    reference = next(
        r for r in json.loads((refs / "references.json").read_text()) if r["construct"] == "1E0L"
    )["experimental"]
    native = next(experimental_backbones(refs, construct, reference))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment": "archived-reference-blind-candidate-relaxation-v1",
        "bounds_degrees": BOUNDS_DEGREES,
        "source_candidates_sha256": sha256(source.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "relaxation_script_sha256": sha256(
            (ROOT / "scripts/audit_projection_relaxation.py").read_bytes()
        ).hexdigest(),
        "selection": "Both parent-selected archived native-pair candidates, explicitly retrospective diagnostic selection; no native objective or parameter changes",
        "native_objective": False,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    with (args.output / "rows.jsonl").open("x", buffering=1) as stream:
        for candidate in records:
            target, algorithm, seed = candidate["key"]
            row0 = candidate["rows"]["best_strand_hbond_candidate"]
            call = row0["call_analysis"]["score_call"]
            if (target, algorithm, seed, call) not in [
                ("1E0L", "hybrid", 0, 230),
                ("1E0L", "sa", 0, 642),
            ]:
                raise ValueError("Unexpected candidate outside declared set")
            angles = Torsions(
                *(tuple(row0["torsions_radians"][key]) for key in ("phi", "psi", "omega"))
            )
            start = build_backbone(construct["sequence"], angles)
            evaluator = MolecularEvaluator(start.sequence)
            before = {
                **evaluate_only(start, start, native, evaluator),
                **pair_metrics(start, native, evaluator),
            }
            np.testing.assert_allclose(
                before["steric"]["wca_sum"],
                row0["objective"]["raw_components"]["steric"],
                rtol=1e-10,
                atol=1e-8,
            )
            label = f"{target}-{algorithm}-{seed}-call{call}"
            (args.output / f"{label}-start.mmcif").write_text(export_mmcif(start))
            gate = gradient_gate(TorsionRelaxation(start, evaluator))
            for bound in BOUNDS_DEGREES:
                objective = TorsionRelaxation(start, evaluator)
                zero = np.zeros(len(objective.axes))
                started = perf_counter()
                objective.deadline = started + MAX_WALL_SECONDS
                row = {
                    "case": label,
                    "bound_degrees": bound,
                    "before": before,
                    "gradient_gate": gate,
                }
                try:
                    result = minimize(
                        objective.evaluate,
                        zero,
                        jac=True,
                        method="L-BFGS-B",
                        bounds=[(-radians(bound), radians(bound))] * len(zero),
                        options={
                            "maxiter": MAX_ITERATIONS,
                            "maxfun": MAX_FUNCTIONS,
                            "gtol": 1e-6,
                            "ftol": 1e-11,
                            "maxls": 30,
                        },
                    )
                    row.update(
                        status="completed",
                        optimizer_success=bool(result.success),
                        optimizer_message=str(result.message),
                        iterations=int(result.nit),
                    )
                except (TimeoutError, ValueError, FloatingPointError, OverflowError) as error:
                    row.update(status="stopped", error_type=type(error).__name__, error=str(error))
                row.update(
                    wall_seconds=perf_counter() - started,
                    objective_calls=objective.calls,
                    trace=objective.trace,
                    best_relaxation_objective=objective.best_value,
                )
                after = objective.build(objective.best_delta)
                row["after"] = {
                    **evaluate_only(after, start, native, evaluator),
                    **pair_metrics(after, native, evaluator),
                }
                row["torsion_delta_degrees"] = np.degrees(objective.best_delta).tolist()
                row["max_torsion_delta_degrees"] = float(
                    np.max(np.abs(row["torsion_delta_degrees"]), initial=0)
                )
                if row["max_torsion_delta_degrees"] > bound + 1e-8:
                    raise ValueError("Bound violation")
                if after.torsions.omega != start.torsions.omega:
                    raise ValueError("Held omega changed")
                if any(
                    after.torsions.phi[i] != start.torsions.phi[i]
                    for i, c in enumerate(start.sequence)
                    if c == "P"
                ):
                    raise ValueError("Held Pro phi changed")
                (args.output / f"{label}-bound{bound:g}-after.mmcif").write_text(
                    export_mmcif(after, optimized=True)
                )
                np.savez(
                    args.output / f"{label}-bound{bound:g}-exact.npz",
                    start=start.coordinates,
                    after=after.coordinates,
                    delta_radians=objective.best_delta,
                )
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    label,
                    bound,
                    "hard",
                    before["steric"]["hard_backbone_overlaps"],
                    "->",
                    row["after"]["steric"]["hard_backbone_overlaps"],
                    "WCA",
                    before["steric"]["wca_sum"],
                    "->",
                    row["after"]["steric"]["wca_sum"],
                    "nativepairs",
                    before["matched_count"],
                    "->",
                    row["after"]["matched_count"],
                    "qualified",
                    before["qualified_count"],
                    "->",
                    row["after"]["qualified_count"],
                    "RMSDstart",
                    row["after"]["ca_rmsd_to_projected_start_angstrom"],
                    flush=True,
                )
    (args.output / "summary.json").write_text(
        json.dumps(
            [
                {
                    k: r[k]
                    for k in (
                        "case",
                        "bound_degrees",
                        "status",
                        "wall_seconds",
                        "objective_calls",
                        "before",
                        "after",
                    )
                }
                for r in rows
            ],
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
