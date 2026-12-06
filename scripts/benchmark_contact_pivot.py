#!/usr/bin/env python3
"""Seal a distance-directed pivot replay with equal-angle sign controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import pi
from pathlib import Path

import numpy as np
from benchmark_contact_refinement import restore
from benchmark_reference_agreement import trace
from benchmark_sampling import digest, gdt_score, measure, write_json
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine import energy
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.geometry import build_backbone
from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.research.contact_pivot import ranked_contact_pivots
from proteinlab.research.packable_selection import immutable_intersection_count

MINIMUM_SEPARATION = 24
CONTACT_DISTANCE = 8.0
INITIAL_GAP = 9.0
TARGET_DISTANCE = 7.5
N_PAIRS = 12
TILE_WIDTH = 6


def array_path(folder, row):
    return Path(row["archive_path"]) if "archive_path" in row else folder / f"{row['label']}.npz"


def representatives(result, first, second):
    path, expected, cap = result
    if digest(path) != expected:
        raise ValueError("Peer source archive digest mismatch")
    with np.load(path, allow_pickle=False) as saved:
        scores = saved.get("stock_energy", saved["energy"])
        calls = saved["score_call"]
        coords = saved["coordinates"]
    bins = (calls - 1) * N_PAIRS // cap
    choices = []
    for slot in np.unique(bins):
        members = np.flatnonzero(bins == slot)
        choices.append(members[np.argmin(scores[members])])
    sampled = coords[choices]
    hits = np.linalg.norm(sampled[:, first] - sampled[:, second], axis=-1) < CONTACT_DISTANCE
    return hits.mean(axis=0)


def propose_pairs(sequence, coordinates, comparable, prior):
    first, second = np.triu_indices(len(sequence), MINIMUM_SEPARATION)
    data = score_data()
    amino = np.array([data.mj_order.index(letter) for letter in sequence])
    mj = data.mj_rt[amino[first], amino[second]]
    separation = np.linalg.norm(coordinates[first] - coordinates[second], axis=1)
    supports = np.stack([representatives(row, first, second) for row in comparable])
    if prior == "peer":
        ordered = np.lexsort((second, first, mj, -supports.sum(axis=0), -supports.min(axis=0)))
    else:
        ordered = np.lexsort((second, first, mj))
    seen = set()
    for pos in ordered:
        if separation[pos] < INITIAL_GAP:
            continue
        a, b = int(first[pos]), int(second[pos])
        tile = a // TILE_WIDTH, b // TILE_WIDTH
        if tile in seen:
            continue
        seen.add(tile)
        yield a, b, float(mj[pos]), supports[:, pos].tolist()
        if len(seen) == N_PAIRS:
            break


def choose_trials(moves, first, second):
    chosen = {}
    for move in moves:
        third = (move.index - first) * 3 // (second - first)
        chosen.setdefault(third, move)
    return list(chosen.values())


def replay(job):
    row, source_folder, sequence, comparable, output = job
    if len(sequence) == 111 and row["construct"] == "T0181":
        energy.MAX_SCORE_RESIDUES = len(sequence)
    else:
        energy.MAX_SCORE_RESIDUES = 64
    path = array_path(source_folder, row)
    if digest(path) != row["outputs_sha256"]:
        raise ValueError("Replayed parent archive digest mismatch")
    with np.load(path, allow_pickle=False) as arrays:
        raw = arrays["selected"]
    raw.setflags(write=False)
    parent = replace(restore(sequence, raw), coordinates=raw)
    scorer = energy.MolecularEvaluator(sequence)
    stock = scorer.evaluate(parent).objective
    if stock is None:
        raise ValueError("Incoming backbone is invalid")
    labels = {"original": raw}
    pairs, selected = {}, {}
    for prior in ("chemistry", "peer"):
        picked = list(propose_pairs(sequence, raw[:, 1], comparable, prior))
        plans = []
        for first, second, mj, support in picked:
            moves = ranked_contact_pivots(parent, first, second, TARGET_DISTANCE, pi / 2)
            plans.append((first, second, mj, support, choose_trials(moves, first, second)))
        for opposite in (False, True):
            arm = f"{prior}-{'opposite' if opposite else 'directed'}"
            evidence = []
            for first, second, mj, support, moves in plans:
                record = {"pair": [first, second], "mj": mj, "support": support, "moves": []}
                for move in moves:
                    label = f"{arm}-{first}-{second}-{move.kind}{move.index}"
                    model = build_backbone(sequence, move.apply(parent.torsions, opposite=opposite))
                    distance = np.linalg.norm(
                        model.coordinates[first, 1] - model.coordinates[second, 1]
                    )
                    expected = move.opposite_distance if opposite else move.expected_distance
                    if abs(expected - distance) > 1e-8:
                        raise ValueError(f"Pivot geometry mismatch for {row['construct']} {label}")
                    backed = scorer.evaluate(model)
                    pro = backed.objective is not None and check_proline_feasibility(model).feasible
                    fixed = immutable_intersection_count(model) if pro else None
                    item = {
                        "label": label,
                        "angle": -move.radians if opposite else move.radians,
                        "index": move.index,
                        "kind": move.kind,
                        "distance": float(distance),
                        "prediction_error": abs(float(distance) - expected),
                        "invalid": backed.invalid_reason,
                        "proline_feasible": pro,
                        "fixed_intersections": fixed,
                        "stock": backed.objective.total if backed.objective is not None else None,
                    }
                    if pro and fixed == 0:
                        labels[label] = model.coordinates
                    record["moves"].append(item)
                evidence.append(record)
            pairs[arm] = evidence
            eligible = [m for p in evidence for m in p["moves"] if m["label"] in labels]
            hits = [m for m in eligible if m["distance"] < CONTACT_DISTANCE]
            winner = min(eligible, key=lambda m: m["stock"], default=None)
            selected[arm] = {
                "stock": winner["label"]
                if winner and winner["stock"] < stock.total
                else "original",
                "contact": min(hits, key=lambda m: m["stock"])["label"] if hits else "original",
            }
    model_path = output / f"{row['label']}.npz"
    np.savez_compressed(model_path, **labels)
    return {
        "label": row["label"],
        "construct": row["construct"],
        "seed": row["seed"],
        "algorithm": row["algorithm"],
        "original_stock": stock.total,
        "original_path": str(path),
        "original_sha256": row["outputs_sha256"],
        "peer_sha256": [peer[1] for peer in comparable],
        "output_sha256": digest(model_path),
        "pairs": pairs,
        "selected": selected,
    }


def decide(args):
    sealed = json.loads(args.source.read_bytes())
    if sealed["inputs_sha256"] != digest(args.inputs):
        raise ValueError("Input sequence manifest differs from the parent experiment")
    inputs = {r["id"]: r["sequence"] for r in json.loads(args.inputs.read_bytes())}
    source = [row for row in sealed["rows"] if row["arm"] == "pressure"]
    args.output.mkdir()
    jobs = []
    for row in source:
        peers = [
            (array_path(args.source.parent, peer), peer["outputs_sha256"], peer["evaluations"])
            for peer in source
            if (peer["construct"], peer["algorithm"]) == (row["construct"], row["algorithm"])
            and peer["seed"] != row["seed"]
        ]
        if len(peers) != 2:
            raise ValueError("Expected exactly two held-out seeds")
        jobs.append((row, args.source.parent, inputs[row["construct"]], peers, args.output))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, jobs))
    write_json(
        args.output / "sealed.json",
        {
            "source_sha256": digest(args.source),
            "sequence_sha256": digest(args.inputs),
            "rows": rows,
        },
    )


def evaluate_case(job):
    row, folder, sequence, reference, usalign, tmscore = job
    path = folder / f"{row['label']}.npz"
    if digest(path) != row["output_sha256"]:
        raise ValueError("Pivot output archive digest mismatch")
    native_contacts = (
        np.linalg.norm(reference[:, None] - reference[None, :], axis=-1) < CONTACT_DISTANCE
    )
    valid = {}
    indexes = np.triu_indices(len(sequence), MINIMUM_SEPARATION)
    with np.load(path, allow_pickle=False) as archive:
        used = {"original", *(label for a in row["selected"].values() for label in a.values())}
        for label in archive.files:
            ca = archive[label][:, 1]
            tm = _tm_score_ca(ca, reference, len(sequence), usalign).score
            data = {"tm_score": tm}
            if label in used:
                data = measure(sequence, ca, reference, tm, gdt_score(ca, reference, tmscore))
                distance = np.linalg.norm(ca[indexes[0]] - ca[indexes[1]], axis=1)
                data["native_long_contacts"] = int(
                    np.count_nonzero(native_contacts[indexes] & (distance < CONTACT_DISTANCE))
                )
            valid[label] = data
    return {
        **row,
        "measured": valid,
        "native_pairs": {
            name: [p["pair"] for p in pairs if native_contacts[tuple(p["pair"])]]
            for name, pairs in row["pairs"].items()
        },
    }


def evaluate(args):
    sealed = json.loads(args.source.read_bytes())
    if sealed["sequence_sha256"] != digest(args.inputs):
        raise ValueError("Input sequence manifest differs from the decision seal")
    inputs = {r["id"]: r["sequence"] for r in json.loads(args.inputs.read_bytes())}
    references = {}
    for name, ref in json.loads(args.references.read_bytes()).items():
        path = Path(ref["path"])
        if digest(path) != ref["sha256"]:
            raise ValueError(f"Reference digest mismatch for {name}")
        references[name] = trace(path, inputs[name], ref["chain"], ref["first"], ref["last"])
    jobs = [
        (
            row,
            args.source.parent,
            inputs[row["construct"]],
            references[row["construct"]],
            args.usalign,
            args.tmscore,
        )
        for row in sealed["rows"]
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate_case, jobs))
    write_json(
        args.output,
        {
            "seal_sha256": digest(args.source),
            "reference_sha256": digest(args.references),
            "rows": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    for name, command in (("decide", decide), ("evaluate", evaluate)):
        action = actions.add_parser(name)
        action.add_argument("--source", type=Path, required=True)
        action.add_argument("--inputs", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
        action.add_argument("--workers", type=int, default=4)
        action.set_defaults(command=command)
        if name == "evaluate":
            action.add_argument("--references", type=Path, required=True)
            action.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
            action.add_argument("--tmscore", type=Path, default=Path(".local/tools/TMscore"))
    args = parser.parse_args()
    args.command(args)


if __name__ == "__main__":
    main()
