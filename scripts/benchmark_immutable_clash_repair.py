#!/usr/bin/env python3
"""Seal fixed-atom clash repair and packing before measuring experimental agreement."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_backbone_quality import load_protocol
from benchmark_contact_refinement import read_archive, restore
from benchmark_sampling import digest, gdt_score, measure
from benchmark_secondary_structure import read_backbone
from check_proline_feasibility import check_proline_feasibility
from contact_relaxation import seed_contact_pairs

from proteinlab.engine.atomic import (
    audit_atomic_geometry,
    export_atomic_mmcif,
    validate_atomic_model,
)
from proteinlab.engine.atomic_packing import InitialAtomicPackingUnavailable, pack_atomic
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.engine.structure import export_mmcif
from proteinlab.research.backbone_clash_repair import repair_backbone_clashes
from proteinlab.research.packable_selection import PACKING_BUDGET, _packing_library

REPAIR_BUDGET = ExecutionBudget(max_evaluations=64, max_wall_ms=10000)


def write_json(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def score_packing(model, folder, label):
    library = _packing_library()
    try:
        result = pack_atomic(model, library, budget=PACKING_BUDGET, residue_order="clash_priority")
    except InitialAtomicPackingUnavailable as error:
        return {"packing_scores": error.evaluations, "hard_clear": False, "error": str(error)}
    geometry = audit_atomic_geometry(result.best_model, library)
    row = {
        "packing_scores": result.evaluations,
        "hard_clear": geometry.hard_sterics.hard_steric_valid,
        "hard_intersections": geometry.hard_sterics.hard_intersection_count,
        "atomic_geometry": asdict(geometry),
    }
    if row["hard_clear"]:
        validate_atomic_model(result.best_model, library)
        target = folder / f"{label}-heavy.mmcif"
        target.write_text(export_atomic_mmcif(result.best_model, refined=True))
        row["atomic_sha256"] = digest(target)
    return row


def decide_case(item):
    source, sequence, row, output = item
    identifier, positions, energy, calls, stock = read_archive(source, row, sequence)
    start = restore(sequence, positions[stock])
    folder = output / source.name / identifier
    folder.mkdir(parents=True)
    evaluator = MolecularEvaluator(sequence)
    labels = {"original": start}
    scores = {"original": score_packing(start, folder, "original")}
    original_bonds = {
        (bond.acceptor_index, bond.donor_index)
        for bond in seed_contact_pairs(start.coordinates, sequence)
    }
    trials = {}
    for label, include_cbeta in (("backbone_only", False), ("fixed_atoms", True)):
        result = repair_backbone_clashes(start, include_cbeta=include_cbeta, budget=REPAIR_BUDGET)
        labels[label] = result.model
        trial = {
            "evaluations": result.evaluations,
            "termination": result.termination,
            "initial_fixed_pairs": result.initial_intersections,
            "final_fixed_pairs": result.final_intersections,
            "initial_penetration_squared": result.initial_penetration_squared,
            "final_penetration_squared": result.final_penetration_squared,
            "anchored_ca_rmsd_angstrom": result.anchored_ca_rmsd_angstrom,
            "max_phi_psi_delta_degrees": result.max_torsion_delta_degrees,
            "emitted": "original",
            "packing_scores": 0,
            "pure_torsion_reuse": result.model is start,
        }
        bonds = {
            (bond.acceptor_index, bond.donor_index)
            for bond in seed_contact_pairs(result.model.coordinates, sequence)
        }
        trial["retained_own_seed_bonds"] = sorted(original_bonds & bonds)
        if result.model is not start:
            evaluated = evaluator.evaluate(result.model)
            trial["coarse_score"] = (
                None if evaluated.objective is None else evaluated.objective.total
            )
            trial["coarse_error"] = evaluated.invalid_reason
            trial["proline_feasible"] = check_proline_feasibility(result.model).feasible
            if evaluated.objective is not None and trial["proline_feasible"]:
                trial.update(score_packing(result.model, folder, label))
                if trial["hard_clear"]:
                    trial["emitted"] = label
        trial["emitted_hard_clear"] = (
            trial.get("hard_clear", False) or scores["original"]["hard_clear"]
        )
        trials[label] = trial

    for label, model in labels.items():
        target = folder / f"{label}-backbone.mmcif"
        target.write_text(export_mmcif(model, optimized=True))
    positions_file = folder / "coordinates.npz"
    np.savez_compressed(
        positions_file, **{label: model.coordinates for label, model in labels.items()}
    )
    return {
        "run": source.name,
        "construct": row["construct"],
        "algorithm": row["algorithm"],
        "seed": row["seed"],
        "stock_call": int(calls[stock]),
        "stock_energy": float(energy[stock]),
        "original_archive_sha256": row["candidate_archive_sha256"],
        "repaired_coordinates_sha256": digest(positions_file),
        "source_own_beta_bonds": sorted(original_bonds),
        "original": scores["original"],
        "alternatives": trials,
    }


def decide(specifications, output, workers):
    sources, items = {}, []
    output.mkdir()
    for archive, protocol, experimental in specifications:
        archive, protocol = Path(archive), Path(protocol)
        manifest, targets, rows = load_protocol(archive, protocol)
        if (
            manifest["trans_omega_limit_degrees"] is not None
            or manifest["geometry_library_sha256"] is not None
        ):
            raise ValueError("This paired benchmark requires planar fixed-valence archives")
        if archive.name in sources:
            raise ValueError("Use distinct names for the archive directories")
        sources[archive.name] = {
            "folder": str(archive),
            "protocol": str(protocol),
            "experimental": experimental,
            "manifest_sha256": digest(archive / "manifest.json"),
            "ledger_sha256": digest(archive / "rows.jsonl"),
        }
        items.extend((archive, targets[row["construct"]]["sequence"], row, output) for row in rows)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(decide_case, items))
    write_json(
        output / "sealed.json",
        {"sources": sources, "cases": cases, "repair_budget": REPAIR_BUDGET.model_dump()},
    )


@cache
def native_backbone(file, sequence, chain, first, last):
    return read_backbone(file, sequence, chain, first, last)[:, 1]


def evaluate(seal, result, usalign, tmscore):
    document = json.loads(seal.read_bytes())
    outcomes = []
    for row in document["cases"]:
        source = document["sources"][row["run"]]
        archive = Path(source["folder"])
        if (digest(archive / "manifest.json"), digest(archive / "rows.jsonl")) != (
            source["manifest_sha256"],
            source["ledger_sha256"],
        ):
            raise ValueError("Source changed after repair decisions were sealed")
        manifest, targets, _ = load_protocol(archive, Path(source["protocol"]))
        code, algorithm, seed = row["construct"], row["algorithm"], row["seed"]
        target = targets[code]
        sequence = target["sequence"]
        reference_info = manifest["experimental"][code]
        reference_path = Path(source["experimental"]) / reference_info["file"]
        if (digest(reference_path), digest(usalign), digest(tmscore)) != (
            reference_info["sha256"],
            manifest["usalign_sha256"],
            manifest["tmscore_sha256"],
        ):
            raise ValueError(
                "Expected the same reference and alignment binaries as the original benchmark"
            )
        reference = native_backbone(
            reference_path,
            sequence,
            target["chain"],
            target["author_residue_start"],
            target["author_residue_end"],
        )
        identifier = f"{code}-{algorithm}-{seed}"
        path = seal.parent / row["run"] / identifier / "coordinates.npz"
        original = archive / identifier / "candidates-ca.npz"
        if (digest(path), digest(original)) != (
            row["repaired_coordinates_sha256"],
            row["original_archive_sha256"],
        ):
            raise ValueError("Saved candidate coordinates have changed")
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name][:, 1] for name in data.files}
        with np.load(original, allow_pickle=False) as saved:
            original_tm = saved["tm_score"][
                np.flatnonzero(saved["score_call"] == row["stock_call"]).item()
            ]
        measurements = {}
        for label, coordinates in arrays.items():
            tm = _tm_score_ca(coordinates, reference, len(sequence), usalign).score
            if label == "original" and tm != original_tm:
                raise ValueError("Independent TM-score failed to reproduce the archived winner")
            measurements[label] = measure(
                sequence, coordinates, reference, tm, gdt_score(coordinates, reference, tmscore)
            )
        outcomes.append({**row, "measurements": measurements})
    write_json(result, {"sealed_sha256": digest(seal), "cases": outcomes})


def deepen_case(item):
    sequence, path, folder, expected_hash, order, caps = item
    if digest(path) != expected_hash:
        raise ValueError("Saved repaired candidate has changed")
    with np.load(path, allow_pickle=False) as data:
        model = restore(sequence, data["fixed_atoms"])
    library = _packing_library()
    folder.mkdir()
    rows = {}
    for cap in caps:
        fits, times = {}, {}
        for mode in order:
            start = process_time()
            fits[mode] = pack_atomic(
                model,
                library,
                budget=ExecutionBudget(max_evaluations=cap, max_wall_ms=90000),
                residue_order="clash_priority",
                cache_pair_terms=mode == "cached",
            )
            times[mode] = process_time() - start
        stock, cached = fits["stock"], fits["cached"]
        np.testing.assert_array_equal(stock.best_model.coordinates, cached.best_model.coordinates)
        assert stock.best_model.rotamers == cached.best_model.rotamers
        assert stock.initial_score == cached.initial_score and stock.best_score == cached.best_score
        assert (stock.evaluations, stock.invalid, stock.closure_rejections) == (
            cached.evaluations,
            cached.invalid,
            cached.closure_rejections,
        )
        assert stock.termination == cached.termination
        assert tuple(replace(point, elapsed_ms=0) for point in stock.trace) == tuple(
            replace(point, elapsed_ms=0) for point in cached.trace
        )
        geometry = audit_atomic_geometry(stock.best_model, library)
        row = {
            "evaluations": stock.evaluations,
            "invalid_evaluations": stock.invalid,
            "closure_rejections": stock.closure_rejections,
            "termination": stock.termination,
            "objective": stock.best_score.objective.total,
            "hard_intersections": geometry.hard_sterics.hard_intersection_count,
            "hard_clear": geometry.hard_sterics.hard_steric_valid,
            "atomic_geometry": asdict(geometry),
            "cpu_seconds": times,
            "elapsed_ms": {mode: fit.elapsed_ms for mode, fit in fits.items()},
        }
        if row["hard_clear"]:
            validate_atomic_model(stock.best_model, library)
            artifact = folder / f"repaired-{cap}-heavy.mmcif"
            artifact.write_text(export_atomic_mmcif(stock.best_model, refined=True))
            row["atomic_sha256"] = digest(artifact)
        rows[cap] = row
    return {"case": folder.name, "coordinates_sha256": expected_hash, "packing": rows}


def deepen(seal, output, workers, caps):
    document = json.loads(seal.read_bytes())
    targets = {}
    for key, source in document["sources"].items():
        archive = Path(source["folder"])
        if (digest(archive / "manifest.json"), digest(archive / "rows.jsonl")) != (
            source["manifest_sha256"],
            source["ledger_sha256"],
        ):
            raise ValueError("Source changed after repair decisions were sealed")
        _, targets[key], _ = load_protocol(archive, Path(source["protocol"]))
    items = []
    for row in document["cases"]:
        trial = row["alternatives"]["fixed_atoms"]
        if not (trial["initial_fixed_pairs"] and not trial["final_fixed_pairs"]):
            continue
        if trial["coarse_error"] is not None or not trial["proline_feasible"]:
            continue
        case = f"{row['construct']}-{row['algorithm']}-{row['seed']}"
        sequence = targets[row["run"]][row["construct"]]["sequence"]
        path = seal.parent / row["run"] / case / "coordinates.npz"
        order = ("cached", "stock") if len(items) % 2 else ("stock", "cached")
        items.append(
            (sequence, path, output / case, row["repaired_coordinates_sha256"], order, caps)
        )
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(deepen_case, items))
    write_json(output / "sealed.json", {"repair_seal_sha256": digest(seal), "cases": cases})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    select = subcommands.add_parser("decide")
    select.add_argument(
        "--run",
        action="append",
        nargs=3,
        required=True,
        metavar=("ARCHIVE", "PROTOCOL", "REFERENCE_CACHE"),
    )
    select.add_argument("--workers", type=int, default=4)
    select.add_argument("--output", type=Path, required=True)
    metrics = subcommands.add_parser("evaluate")
    metrics.add_argument("--seal", type=Path, required=True)
    metrics.add_argument("--output", type=Path, required=True)
    metrics.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    metrics.add_argument("--tmscore", type=Path, default=Path(".local/tools/TMscore"))
    deeper = subcommands.add_parser("deepen")
    deeper.add_argument("--seal", type=Path, required=True)
    deeper.add_argument("--output", type=Path, required=True)
    deeper.add_argument("--workers", type=int, default=4)
    deeper.add_argument("--caps", type=int, nargs="+", default=[204, 816])
    args = parser.parse_args()
    if args.command == "decide":
        decide(args.run, args.output, args.workers)
    elif args.command == "evaluate":
        evaluate(args.seal, args.output, args.usalign.resolve(), args.tmscore.resolve())
    else:
        if len(set(args.caps)) != len(args.caps) or min(args.caps) < 1:
            parser.error("Packing caps must be distinct positive integers")
        deepen(args.seal, args.output, args.workers, args.caps)


if __name__ == "__main__":
    main()
