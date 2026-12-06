#!/usr/bin/env python3
"""Paired packing-order ablation after exact original SA backbone replay verification."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np

from proteinlab.engine.atomic import (
    audit_atomic_geometry,
    export_atomic_mmcif,
    validate_atomic_model,
)
from proteinlab.engine.atomic_packing import pack_atomic
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy import EnergyConfig, MolecularEvaluator
from proteinlab.engine.hybrid import HybridConfig, hybrid_backbone, run_pipeline
from proteinlab.engine.hybrid_solver import hybrid_library
from proteinlab.engine.structure import export_mmcif, export_pdb

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--segment-hybrids", action="store_true")
    args = parser.parse_args()
    protocol_path = ROOT / "codex/benchmarks/complete-pipeline-v1.json"
    baseline_path = ROOT / ".local/evidence/phase-09/complete-pipeline-v1/rows.jsonl"
    protocol = json.loads(protocol_path.read_text())
    original = {r["case"]: r for r in map(json.loads, baseline_path.read_text().splitlines())}
    variants = tuple(protocol["variants"]) if args.all_variants else ("sa-plus-pack",)
    if args.segment_hybrids:
        variants = ("hybrid",)
    args.output.mkdir(parents=True, exist_ok=False)
    # Predeclared subset: every SA+packing case, including both original hard failures.
    manifest = {
        "protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
        "baseline_rows_sha256": sha256(baseline_path.read_bytes()).hexdigest(),
        "subset": {
            "constructs": [c["id"] for c in protocol["constructs"]],
            "seeds": protocol["seeds"],
            "variants": variants,
        },
        "engine_source_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "src/proteinlab/engine").glob("*.py"))
        },
        "packing_evaluations": 51,
        "packing_wall_ms": 30000,
        "backbone_policy": "Replay exact original protocol; require original exported PDB and mmCIF SHA before any paired packing.",
        "selection_policy": "No target-native coordinates or accuracy used; default remains sequence order.",
        "segment_hybrids": args.segment_hybrids,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    config = HybridConfig.model_validate(protocol["parameters"])
    weights = EnergyConfig.model_validate(protocol["energy_weights"])
    library = hybrid_library()
    rows = []
    with (args.output / "rows.jsonl").open("x", buffering=1) as stream:
        for construct in protocol["constructs"]:
            for seed, variant in (
                (seed, variant) for seed in protocol["seeds"] for variant in variants
            ):
                label = f"{construct['id']}-{seed}-{variant}"
                row = {"case": label}
                try:
                    evaluator = MolecularEvaluator(construct["sequence"], weights)
                    call = hybrid_backbone if args.segment_hybrids else run_pipeline
                    options = (
                        {"segment_probability": 0.25}
                        if args.segment_hybrids
                        else {"allocation": tuple(protocol["variants"][variant])}
                    )
                    result = call(
                        construct["sequence"],
                        evaluate=evaluator.evaluate,
                        library=library,
                        config=config,
                        budget=ExecutionBudget.model_validate(protocol["budget"]),
                        seed=seed,
                        **options,
                    )
                    backbone = result.best_model
                    for extension, content in [
                        ("pdb", export_pdb(backbone, optimized=True)),
                        ("mmcif", export_mmcif(backbone, optimized=True)),
                    ]:
                        digest = sha256(content.encode()).hexdigest()
                        if args.segment_hybrids:
                            if extension == "pdb":
                                continue
                            source = (
                                ROOT
                                / f".local/evidence/scientific-folding/sampling-segment256/{construct['id']}-hybrid-{seed}/selected-backbone.mmcif"
                            )
                            expected = sha256(source.read_bytes()).hexdigest()
                        else:
                            expected = original[label]["models"]["backbone"][extension]["sha256"]
                        assert digest == expected, (label, extension, "baseline drift")
                        row[f"original_{extension}_parity"] = True
                    assert result.atomic is not None
                    np.savez(
                        args.output / f"{label}-exact-backbone.npz",
                        coordinates=backbone.coordinates,
                        phi=np.array(backbone.torsions.phi, dtype=float),
                        psi=np.array(backbone.torsions.psi, dtype=float),
                        omega=np.array(backbone.torsions.omega, dtype=float),
                    )
                    for order in ("sequence", "clash_priority"):
                        started = monotonic()
                        packed = pack_atomic(
                            backbone,
                            library,
                            budget=ExecutionBudget(max_evaluations=51, max_wall_ms=30000),
                            residue_order=order,
                        )
                        elapsed = monotonic() - started
                        assert packed.best_model.backbone is backbone
                        validate_atomic_model(packed.best_model, library)
                        audit = audit_atomic_geometry(packed.best_model, library)
                        assert (
                            not audit.opposite_alpha_chirality and not audit.opposite_beta_chirality
                        )
                        assert audit.max_template_bond_error_angstrom < 1e-8
                        assert audit.max_template_angle_error_degrees < 1e-6
                        if order == "sequence":
                            np.testing.assert_array_equal(
                                packed.best_model.coordinates, result.atomic.best_model.coordinates
                            )
                            assert packed.best_score == result.atomic.best_score
                        content = export_atomic_mmcif(packed.best_model, refined=True)
                        if order == "sequence":
                            if args.segment_hybrids:
                                source = (
                                    ROOT
                                    / f".local/evidence/scientific-folding/sampling-segment256/{construct['id']}-hybrid-{seed}/selected-heavy.mmcif"
                                )
                                expected = sha256(source.read_bytes()).hexdigest()
                            else:
                                expected = original[label]["models"]["refined"]["mmcif"]["sha256"]
                            assert sha256(content.encode()).hexdigest() == expected
                            row["original_refined_mmcif_parity"] = True
                        (args.output / f"{label}-{order}.mmcif").write_text(content)
                        row[order] = {
                            "objective": packed.best_score.objective.total,
                            "evaluations": packed.evaluations,
                            "elapsed_seconds": elapsed,
                            "overlap_pairs": packed.best_score.overlap_pairs,
                            "max_overlap_angstrom": packed.best_score.max_overlap_angstrom,
                            "hard_intersections": audit.hard_sterics.hard_intersection_count,
                            "hard_clear": audit.hard_sterics.hard_steric_valid,
                            "geometry": asdict(audit),
                            "mmcif_sha256": sha256(content.encode()).hexdigest(),
                            "backbone_object_identity": True,
                            "termination": packed.termination,
                        }
                    row["status"] = "completed"
                except (AssertionError, ValueError, FloatingPointError, RuntimeError) as error:
                    row.update(status="failed", error_type=type(error).__name__, error=str(error))
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    label,
                    row["status"],
                    *[
                        f"{k}:{row[k]['hard_intersections']} hard/{row[k]['objective']:.5g}"
                        for k in ("sequence", "clash_priority")
                        if k in row
                    ],
                    flush=True,
                )
    good = [r for r in rows if r["status"] == "completed"]
    summary = {"cases": len(rows), "completed": len(good), "failures": len(rows) - len(good)}
    for order in ("sequence", "clash_priority"):
        summary[order] = {
            "hard_clear": sum(r[order]["hard_clear"] for r in good),
            "total_hard_intersections": sum(r[order]["hard_intersections"] for r in good),
            "mean_objective": float(np.mean([r[order]["objective"] for r in good]))
            if good
            else None,
            "total_evaluations": sum(r[order]["evaluations"] for r in good),
            "total_elapsed_seconds": sum(r[order]["elapsed_seconds"] for r in good),
        }
    summary["objective_improved"] = sum(
        r["clash_priority"]["objective"] < r["sequence"]["objective"] for r in good
    )
    summary["objective_worse"] = sum(
        r["clash_priority"]["objective"] > r["sequence"]["objective"] for r in good
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
