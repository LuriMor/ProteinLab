#!/usr/bin/env python3
"""Seal three matched contact-direction replays on the full benign T0181 construct."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import radians
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_contact_refinement import restore
from benchmark_sampling import digest, write_json
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine import energy
from proteinlab.research.concerted_contacts import ContactGeometry, contact_step, project_clearance
from proteinlab.research.size_restraint import relative_size_excess

ARMS = ("single", "concerted", "guarded")
CAP = 64
TRUST = radians(5)
TARGET = 7.8
CONTACT = 8.0
GUARD_REACH = 0.40


def judge(model, scorer, geometry):
    evaluated = scorer.evaluate(model)
    coordinates, clearance = geometry.fixed_geometry(model)
    minimum = float(clearance.min())
    proline = evaluated.objective is not None and check_proline_feasibility(model).feasible
    pressure_score = None
    if evaluated.objective is not None:
        pressure_score = evaluated.objective.total + 0.5 * len(
            model.sequence
        ) * relative_size_excess(model)
    return (
        coordinates,
        clearance,
        {
            "stock_invalid": evaluated.invalid_reason,
            "proline_feasible": proline,
            "fixed_clearance_angstrom": minimum,
            "physical": proline and minimum >= 0.0,
            "pressure_score": pressure_score,
        },
    )


def start_case(archive, sequence, ranks, scorer):
    calls, scores = archive["score_call"], archive["energy"]
    frames, selected = archive["backbone_coordinates"], archive["selected"]
    winner = np.flatnonzero(np.all(frames == selected, axis=(1, 2, 3)))[0]
    alternatives = [i for i in np.lexsort((calls, scores)) if i != winner][:8]
    initial_gate = ContactGeometry(sequence, ranks)
    trials = []
    for i in (winner, *alternatives):
        raw = frames[i]
        model = replace(restore(sequence, raw), coordinates=raw)
        _, _, record = judge(model, scorer, initial_gate)
        trials.append({"source_call": int(calls[i]), **record})
        if record["physical"]:
            i, j = np.asarray(ranks).T
            distances = np.linalg.norm(raw[i, 1] - raw[j, 1], axis=1)
            unformed = [
                int(k) for k in np.argsort(distances, kind="stable") if distances[k] >= CONTACT
            ]
            if len(unformed) >= 2:
                pairs = tuple(ranks[k] for k in unformed[:2])
                return model, pairs, record["pressure_score"], trials
    return None, (), None, trials


def search(mode, seed, start, pairs, start_score, scorer, *, cap=CAP):
    rng = np.random.default_rng(seed)
    geometry = ContactGeometry(start.sequence, pairs)
    old, stock_winner, contact_winner = start, (-1, start_score), (-1, start_score, 0)
    records, frames = [], []
    misses = 0
    begin = process_time()
    while len(records) < cap:
        if misses == 0:
            distances, jacobian = geometry.contacts(old)
            if np.all(distances < CONTACT):
                break
            excess = np.maximum(distances - TARGET, 0.0)
            if mode == "guarded":
                coords, clearance = geometry.fixed_geometry(old)
                slack, fixed_jacobian = geometry.nearby(old, coords, clearance, reach=GUARD_REACH)
        if misses == 0:
            columns = np.ones(len(geometry.sites), dtype=bool)
        elif misses % 4 == 0:
            columns = rng.random(len(geometry.sites)) < 0.5
            if not np.any(columns):
                columns[misses % len(columns)] = True
        backtrack_scale = 2.0 ** -(misses % 4)
        step = np.zeros(len(geometry.sites))
        direction = contact_step(jacobian[:, columns], excess, trust=TRUST, single=mode == "single")
        if mode == "guarded":
            direction = project_clearance(direction, slack, fixed_jacobian[:, columns], trust=TRUST)
        step[columns] = backtrack_scale * direction
        candidate = geometry.build(old, step)
        _, _, record = judge(candidate, scorer, geometry)
        ca = candidate.coordinates[:, 1]
        i, j = geometry.pairs.T
        trial_dist = np.linalg.norm(ca[i] - ca[j], axis=1)
        retained = bool(np.all(trial_dist[distances < CONTACT] < CONTACT))
        formed = int(np.count_nonzero(trial_dist < CONTACT))
        improving = float(np.maximum(trial_dist - TARGET, 0).sum()) < float(excess.sum()) - 1e-5
        accepted = record["physical"] and retained and improving
        call = len(frames)
        if record["physical"]:
            score = record["pressure_score"]
            if score < stock_winner[1]:
                stock_winner = call, score
            if formed and (-formed, score) < (-contact_winner[2], contact_winner[1]):
                contact_winner = call, score, formed
        records.append(
            {
                **record,
                "distance_angstrom": trial_dist.tolist(),
                "formed": formed,
                "retained": retained,
                "accepted": accepted,
                "maximum_angle_radians": float(np.max(np.abs(step))),
                "realized_axes": int(np.count_nonzero(step)),
            }
        )
        frames.append(candidate.coordinates)
        if accepted:
            old = candidate
            misses = 0
        else:
            misses += 1
    return np.asarray(frames), {
        "stock_winner": stock_winner[0],
        "contact_winner": contact_winner[0],
        "attempts": len(records),
        "two_contact_termination": bool(
            records and records[-1]["accepted"] and records[-1]["formed"] == 2
        ),
        "cpu_seconds": process_time() - begin,
        "records": records,
    }


def replay(job):
    row, source, sequence, ranks, output = job
    energy.MAX_SCORE_RESIDUES = len(sequence)
    scorer = energy.MolecularEvaluator(sequence)
    parent_path = source.parent / f"{row['label']}.npz"
    if digest(parent_path) != row["outputs_sha256"]:
        raise ValueError("Archived trajectory differs from its seal")
    with np.load(parent_path, allow_pickle=False) as archive:
        start, pairs, stock, parent_trials = start_case(archive, sequence, ranks, scorer)
    result = {
        "label": row["label"],
        "algorithm": row["algorithm"],
        "seed": row["seed"],
        "source_sha256": row["outputs_sha256"],
        "parent_trials": parent_trials,
        "pairs": pairs,
        "parent_pressure_score": stock,
        "arms": {},
    }
    if start is None:
        return result
    arrays = {"parent": start.coordinates}
    for mode in ARMS:
        arrays[mode], result["arms"][mode] = search(mode, row["seed"], start, pairs, stock, scorer)
    path = output / f"{row['label']}.npz"
    np.savez_compressed(path, **arrays)
    result["arrays_sha256"] = digest(path)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--inputs", required=True, type=Path)
    cli.add_argument("--rankings", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    archived = json.loads(args.source.read_bytes())
    ranking = json.loads(args.rankings.read_bytes())
    (target,) = json.loads(args.inputs.read_bytes())
    sequence = target["sequence"]
    if (
        digest(args.inputs) != archived["inputs_sha256"]
        or ranking["query"] != sequence
        or ranking["target"] != "T0181"
        or target["id"] != "T0181"
        or len(sequence) != 111
    ):
        raise ValueError("Expected the sealed T0181 archive and exact sequence")
    ranks = tuple((i, j) for i, j, _ in ranking["diverse"]["mi"][:12])
    if len(ranks) != 12 or len({(i // 6, j // 6) for i, j in ranks}) != 12:
        raise ValueError("Expected twelve distinct-tile nominations")
    parents = [
        row for row in archived["rows"] if row["arm"] == "pressure" and row["construct"] == "T0181"
    ]
    if len(parents) != 12:
        raise ValueError("Missing archive parent trajectories")
    args.output.mkdir()
    jobs = [(row, args.source, sequence, ranks, args.output) for row in parents]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows = list(workers.map(replay, jobs))
    write_json(
        args.output / "sealed.json",
        {
            "source_sha256": digest(args.source),
            "inputs_sha256": digest(args.inputs),
            "rankings_sha256": digest(args.rankings),
            "arms": ARMS,
            "cap": CAP,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
