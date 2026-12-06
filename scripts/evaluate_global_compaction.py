#!/usr/bin/env python3
"""Remeasure selection and generation separately after a global-compaction seal."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from benchmark_reference_agreement import trace
from benchmark_sampling import digest, gdt_score, measure, write_json

from proteinlab.engine.diagnostics import CONTACT_CUTOFF_ANGSTROM, alpha_carbon_radius_of_gyration
from proteinlab.engine.structural_metrics import _tm_score_ca


def evaluate(job):
    row, work, sequence, reference, usalign, tmscore = job
    label = row["label"]
    path = Path(row["archive_path"]) if "archive_path" in row else work / f"{label}.npz"
    if digest(path) != row["outputs_sha256"]:
        raise ValueError(f"Trajectory hash mismatch for {label}")
    with np.load(path, allow_pickle=False) as saved:
        ca = saved["coordinates"]
        selected = saved["selected"][:, 1]
        calls = saved["score_call"]
        scores = saved["energy"]
        stock = saved.get("stock_energy", scores)
    if not (len(ca) == len(calls) == len(scores) == len(stock)) or not np.all(np.diff(calls) > 0):
        raise ValueError(f"Misaligned valid-call ledger for {label}")
    unique, reverse = np.unique(ca, axis=0, return_inverse=True)
    tm_by_shape = np.array(
        [_tm_score_ca(x, reference, len(sequence), usalign).score for x in unique]
    )
    tm = tm_by_shape[np.asarray(reverse).reshape(-1)]
    selected_rows = np.flatnonzero(np.all(ca == selected, axis=(1, 2)))
    if not len(selected_rows):
        raise ValueError(f"Selected backbone absent from valid candidates for {label}")
    stock_index = int(np.argmin(stock))
    oracle_index = int(np.argmax(tm))
    first, second = np.triu_indices(len(sequence), 24)
    expected = (
        np.linalg.norm(reference[first] - reference[second], axis=1) < CONTACT_CUTOFF_ANGSTROM
    )
    native_long_range = int(np.count_nonzero(expected))

    def metric(coordinates, tm_score):
        compared = measure(
            sequence, coordinates, reference, tm_score, gdt_score(coordinates, reference, tmscore)
        )
        observed = (
            np.linalg.norm(coordinates[first] - coordinates[second], axis=1)
            < CONTACT_CUTOFF_ANGSTROM
        )
        matched = int(np.count_nonzero(expected & observed))
        compared["long_range_native_recall"] = (
            matched / native_long_range if native_long_range else None
        )
        return compared

    report = {
        "label": label,
        "construct": row["construct"],
        "algorithm": row["algorithm"],
        "seed": row["seed"],
        "arm": row["arm"],
        "evaluations": row["evaluations"],
        "coarse_evaluations": row["coarse_evaluations"],
        "valid": len(tm),
        "unique": len(unique),
        "cpu_seconds": row["cpu_seconds"],
        "packing": row["packing"],
        "native_rg": alpha_carbon_radius_of_gyration(reference),
        "native_long_range_contacts": native_long_range,
        "selected": metric(selected, tm[selected_rows[0]]),
        "selected_stock": metric(ca[stock_index], tm[stock_index]),
        "oracle": metric(ca[oracle_index], tm[oracle_index]),
        "stock_call": int(calls[stock_index]),
        "oracle_tm": float(tm[oracle_index]),
        "oracle_call": int(calls[oracle_index]),
    }
    return report, calls, tm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    parser.add_argument("--tmscore", type=Path, default=Path(".local/tools/TMscore"))
    args = parser.parse_args()
    seal = json.loads(args.seal.read_bytes())
    if digest(args.inputs) != seal["inputs_sha256"]:
        raise ValueError("Sequence-only input changed after sealing")
    inputs = {x["id"]: x["sequence"] for x in json.loads(args.inputs.read_bytes())}
    references = {}
    for name, ref in json.loads(args.references.read_bytes()).items():
        source = Path(ref["path"])
        if digest(source) != ref["sha256"]:
            raise ValueError(f"Experimental reference changed for {name}")
        references[name] = trace(source, inputs[name], ref["chain"], ref["first"], ref["last"])
    jobs = [
        (
            row,
            args.seal.parent,
            inputs[row["construct"]],
            references[row["construct"]],
            args.usalign,
            args.tmscore,
        )
        for row in seal["rows"]
    ]
    arrays = {}
    args.output.mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        evaluations = list(workers.map(evaluate, jobs))
    rows = [report for report, _, _ in evaluations]
    for report, calls, tm in evaluations:
        arrays[f"{report['label']}_calls"] = calls
        arrays[f"{report['label']}_tm"] = tm
    array_path = args.output / "trajectory-tm.npz"
    np.savez_compressed(array_path, **arrays)
    means = {}
    metrics = ("tm_score", "gdt_ts", "ca_rg_angstrom", "ca_contact_recall")
    for name in inputs:
        arms = {row["arm"] for row in rows if row["construct"] == name}
        means[name] = {}
        for arm in sorted(arms):
            group = [row for row in rows if (row["construct"], row["arm"]) == (name, arm)]
            selected_metrics = (
                (*metrics, "long_range_native_recall")
                if group[0]["native_long_range_contacts"]
                else metrics
            )
            means[name][arm] = {
                "runs": len(group),
                "selected": {k: mean(r["selected"][k] for r in group) for k in selected_metrics},
                "selected_stock": {
                    k: mean(r["selected_stock"][k] for r in group) for k in selected_metrics
                },
                "mean_oracle": mean(r["oracle_tm"] for r in group),
                "max_oracle": max(r["oracle_tm"] for r in group),
            }
    write_json(
        args.output / "evaluated.json",
        {
            "seal_sha256": digest(args.seal),
            "reference_manifest_sha256": digest(args.references),
            "trajectory_tm_sha256": digest(array_path),
            "aligners": {str(p): digest(p) for p in (args.usalign, args.tmscore)},
            "means": means,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
