#!/usr/bin/env python3
"""Replay equally many contact pivots from sequence-only covariation rankings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import pi
from pathlib import Path

import numpy as np
from benchmark_contact_pivot import (
    CONTACT_DISTANCE,
    INITIAL_GAP,
    N_PAIRS,
    TARGET_DISTANCE,
    TILE_WIDTH,
    array_path,
)
from benchmark_contact_refinement import restore
from benchmark_sampling import digest, write_json
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine import energy
from proteinlab.engine.geometry import build_backbone
from proteinlab.research.contact_pivot import ranked_contact_pivots
from proteinlab.research.contact_pivot_clearance import PivotClearance
from proteinlab.research.packable_selection import immutable_intersection_count

METHODS = ("direct", "mi", "mj")


def nominations(model, screen, ranked):
    ca = model.coordinates[:, 1]
    visited = set()
    for first, second, value in ranked:
        cell = first // TILE_WIDTH, second // TILE_WIDTH
        if cell in visited or np.linalg.norm(ca[first] - ca[second]) < INITIAL_GAP:
            continue
        proposed = ranked_contact_pivots(model, first, second, TARGET_DISTANCE, pi / 2)
        if not proposed:
            continue
        plan = next(
            (move for move in proposed if not screen.certified_intersections(move)), proposed[0]
        )
        yield first, second, value, plan
        visited.add(cell)
        if len(visited) == N_PAIRS:
            break


def replay(job):
    row, source, sequence, prediction, output = job
    energy.MAX_SCORE_RESIDUES = max(64, len(sequence))
    archive = array_path(source.parent, row)
    if digest(archive) != row["outputs_sha256"]:
        raise ValueError("Parent archive digest mismatch")
    with np.load(archive, allow_pickle=False) as saved:
        raw = saved["selected"]
    parent = replace(restore(sequence, raw), coordinates=raw)
    scorer = energy.MolecularEvaluator(sequence)
    stock = scorer.evaluate(parent).objective
    if stock is None:
        raise ValueError("An archived pressure parent failed validation")
    screen = PivotClearance(parent)
    plans = {
        guide: list(nominations(parent, screen, prediction["ranks"][guide])) for guide in METHODS
    }
    shared_cap = min(map(len, plans.values()))
    coordinates, pairs, selected = {"original": raw}, {}, {}
    for guide, nominations_for_guide in plans.items():
        pairs[guide] = []
        admitted, hits = [], []
        for first, second, value, pivot in nominations_for_guide[:shared_cap]:
            label = f"{guide}-{first}-{second}-{pivot.kind}{pivot.index}"
            model = build_backbone(sequence, pivot.apply(parent.torsions))
            distance = float(
                np.linalg.norm(model.coordinates[first, 1] - model.coordinates[second, 1])
            )
            error = abs(distance - pivot.expected_distance)
            if error > 1e-8:
                raise ValueError(f"Pivot prediction error for {row['label']}/{label}")
            evaluation = scorer.evaluate(model)
            objective = evaluation.objective
            pro = objective is not None and check_proline_feasibility(model).feasible
            fixed = immutable_intersection_count(model) if pro else None
            record = {
                "label": label,
                "index": pivot.index,
                "kind": pivot.kind,
                "angle": pivot.radians,
                "distance": distance,
                "prediction_error": error,
                "invalid": evaluation.invalid_reason,
                "proline_feasible": pro,
                "fixed_intersections": fixed,
                "stock": objective.total if objective is not None else None,
            }
            if pro and fixed == 0:
                coordinates[label] = model.coordinates
                admitted.append(record)
                if distance < CONTACT_DISTANCE:
                    hits.append(record)
            pairs[guide].append({"pair": [first, second], "rank_value": value, "moves": [record]})
        low = min(admitted, key=lambda r: r["stock"], default=None)
        selected[guide] = {
            "stock": low["label"] if low and low["stock"] < stock.total else "original",
            "contact": min(hits, key=lambda r: r["stock"])["label"] if hits else "original",
        }
    model_path = output / f"{row['label']}.npz"
    np.savez_compressed(model_path, **coordinates)
    return {
        "label": row["label"],
        "construct": row["construct"],
        "seed": row["seed"],
        "algorithm": row["algorithm"],
        "original_stock": stock.total,
        "original_path": str(archive),
        "original_sha256": row["outputs_sha256"],
        "output_sha256": digest(model_path),
        "paired_slots": shared_cap,
        "pairs": pairs,
        "selected": selected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--ranking", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    doc = json.loads(args.source.read_bytes())
    if digest(args.inputs) != doc["inputs_sha256"]:
        raise ValueError("Target sequences changed from the source seal")
    sequences = {r["id"]: r["sequence"] for r in json.loads(args.inputs.read_bytes())}
    score = json.loads(args.ranking.read_bytes())
    target = score["target"]
    if score["query"] != sequences[target]:
        raise ValueError("Covariation sequence differs from the archived construct")
    args.output.mkdir()
    tasks = [
        (r, args.source, sequences[target], score, args.output)
        for r in doc["rows"]
        if r["construct"] == target and r["arm"] == "pressure"
    ]
    if not tasks:
        raise ValueError("No pressure parents for this target")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, tasks))
    write_json(
        args.output / "sealed.json",
        {
            "source_sha256": digest(args.source),
            "sequence_sha256": digest(args.inputs),
            "ranking_sha256": digest(args.ranking),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
