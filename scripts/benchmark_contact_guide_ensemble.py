#!/usr/bin/env python3
"""Select and replay held-seed contact bundles without experimental coordinates."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from benchmark_concerted_contacts import CAP, search
from benchmark_contact_refinement import restore
from benchmark_sampling import digest, write_json

from proteinlab.engine import energy
from proteinlab.research.contact_guide_ensemble import (
    bundle_support,
    diverse_bundle,
    nominate,
    soft_contacts,
)

PEER_TILES = 24


def read(path):
    return json.loads(path.read_bytes())


def representatives(archive, row):
    path = archive.parent / f"{row['label']}.npz"
    if digest(path) != row["outputs_sha256"]:
        raise ValueError(f"Source bytes changed for {row['label']}")
    with np.load(path, allow_pickle=False) as saved:
        calls = saved["score_call"]
        ca = saved["coordinates"]
    _, unique = np.unique(ca, axis=0, return_index=True)
    choices = np.sort(unique)
    return ca[choices], calls[choices].tolist()


def tile_roster(edges, distances, support, mi_indices):
    ranking = np.lexsort(
        (edges[:, 1], edges[:, 0], distances, -support.mean(axis=0), -support.min(axis=0))
    )
    roster, seen = [], set()
    for k in ranking:
        cell = tuple(edges[k] // 6)
        if distances[k] >= 8.0 and cell not in seen:
            roster.append(int(k))
            seen.add(cell)
            if len(roster) == PEER_TILES:
                break
    return sorted(set(roster) | {i for i in mi_indices if distances[i] >= 8.0})


def select(source, parents, inputs, rankings, output, criterion):
    original, starts = read(source), read(parents)
    if digest(inputs) != original["inputs_sha256"] or digest(source) != starts["source_sha256"]:
        raise ValueError("The pinned input or start-archive ledger changed")
    old = {r["label"]: r for r in original["rows"] if r["arm"] == "pressure"}
    targets = read(inputs)
    archive_info, choices = {}, []
    for target in targets:
        name, sequence = target["id"], target["sequence"]
        if name not in ("T0181", "7Y4N", "6SY2"):
            raise ValueError("The benchmark only uses its three pinned constructs")
        ranking = rankings / f"{name}-primary-sealed.json"
        packet = read(ranking)
        if packet["query"] != sequence or packet["target"] != name:
            raise ValueError("Sequence projection for the frozen guide changed")
        short = np.stack(np.triu_indices(len(sequence), k=24), axis=1)
        indices = {tuple(e): i for i, e in enumerate(short)}
        mi_indices = [indices[i, j] for i, j, _ in packet["diverse"]["mi"][:12]]
        donor = {}
        for label, row in old.items():
            if row["construct"] != name:
                continue
            ca, calls = representatives(source, row)
            distances = np.linalg.norm(ca[:, short[:, 0]] - ca[:, short[:, 1]], axis=-1)
            donor[label] = soft_contacts(distances).astype(np.float32)
            archive_info[label] = {
                "sha256": row["outputs_sha256"],
                "calls": calls,
                "seed": row["seed"],
                "algorithm": row["algorithm"],
            }
        for row in starts["rows"]:
            label = row["label"]
            if old[label]["construct"] != name:
                continue
            record = {
                "label": label,
                "construct": name,
                "algorithm": row["algorithm"],
                "seed": row["seed"],
            }
            if not row["arms"]:
                choices.append({**record, "ineligible": True})
                continue
            source_path = parents.parent / f"{label}.npz"
            if digest(source_path) != row["arrays_sha256"]:
                raise ValueError(f"The selected parent archive changed for {label}")
            with np.load(source_path, allow_pickle=False) as saved:
                ca = saved["parent"][:, 1]
            separation = np.linalg.norm(ca[short[:, 0]] - ca[short[:, 1]], axis=-1)
            donor_names = [
                [key for key in donor if old[key]["seed"] == seed]
                for seed in (0, 1, 2)
                if seed != row["seed"]
            ]
            if sorted(map(len, donor_names)) != [4, 4]:
                raise ValueError(f"Expected eight pressure trajectories excluding seed for {label}")
            groups = tuple(tuple(donor[key] for key in keys) for keys in donor_names)
            marginal = np.array(
                [np.mean([frames.mean(axis=0) for frames in group], axis=0) for group in groups]
            )
            available = tile_roster(short, separation, marginal, mi_indices)
            distances = separation[available]
            edges = short[available]
            observed, independent = bundle_support(
                tuple(tuple(a[:, available] for a in g) for g in groups)
            )
            picked = nominate(edges, distances, observed, independent, criterion=criterion)
            if picked is None:
                choices.append({**record, "ineligible": True, "reason": "no_two_unformed_tiles"})
                continue
            factorized, joint, matched = picked
            alternate = diverse_bundle(edges, distances, observed, factorized)
            bundles = {}
            for method, (i, j) in (("factorized", factorized), ("joint", joint)):
                bundles[method] = {
                    "pairs": edges[[i, j]].tolist(),
                    "distances": distances[[i, j]].tolist(),
                    "joint": observed[:, i, j].tolist(),
                    "factorized": independent[:, i, j].tolist(),
                }
            if alternate is not None:
                i, j = alternate
                alternate = {
                    "pairs": edges[[i, j]].tolist(),
                    "distances": distances[[i, j]].tolist(),
                    "joint": observed[:, i, j].tolist(),
                    "factorized": independent[:, i, j].tolist(),
                }
            choices.append(
                {
                    **record,
                    "donors": donor_names,
                    "parent_sha256": row["arrays_sha256"],
                    "parent_pressure_score": row["parent_pressure_score"],
                    "ranking_sha256": digest(ranking),
                    "roster": edges.tolist(),
                    "matched_bundles": matched,
                    "choices": bundles,
                    "alternate_bundle": alternate,
                }
            )
    write_json(
        output,
        {
            "source_sha256": digest(source),
            "parents_sha256": digest(parents),
            "inputs_sha256": digest(inputs),
            "representatives": archive_info,
            "criterion": criterion,
            "rows": choices,
        },
    )


def replay(job):
    row, parent_folder, sequence, output = job
    if row.get("ineligible"):
        return row
    energy.MAX_SCORE_RESIDUES = len(sequence)
    scorer = energy.MolecularEvaluator(sequence)
    path = parent_folder / f"{row['label']}.npz"
    if digest(path) != row["parent_sha256"]:
        raise ValueError(f"Guide parent changed for {row['label']}")
    with np.load(path, allow_pickle=False) as saved:
        raw = saved["parent"]
    parent = replace(restore(sequence, raw), coordinates=raw)
    arrays, arms = {"parent": raw}, {}
    for method, bundle in row["choices"].items():
        if method == "joint" and bundle == row["choices"]["factorized"]:
            arrays[method], arms[method] = (
                arrays["factorized"],
                {**arms["factorized"], "shared_replay": True},
            )
            continue
        arrays[method], arms[method] = search(
            "guarded", row["seed"], parent, bundle["pairs"], row["parent_pressure_score"], scorer
        )
    artifact = output / f"{row['label']}.npz"
    np.savez_compressed(artifact, **arrays)
    return {**row, "arrays_sha256": digest(artifact), "arms": arms}


def generate(decisions, parents, inputs, output, workers):
    frozen = read(decisions)
    if frozen["inputs_sha256"] != digest(inputs) or frozen["parents_sha256"] != digest(parents):
        raise ValueError("A frozen generation input changed")
    sequences = {r["id"]: r["sequence"] for r in read(inputs)}
    tasks = [(row, parents.parent, sequences[row["construct"]], output) for row in frozen["rows"]]
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(replay, tasks))
    write_json(
        output / "sealed.json", {"decisions_sha256": digest(decisions), "cap": CAP, "rows": result}
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    decide = modes.add_parser("select")
    decide.add_argument("--source", required=True, type=Path)
    decide.add_argument("--rankings", required=True, type=Path)
    decide.add_argument("--criterion", choices=("occurrence", "lift"), default="occurrence")
    run = modes.add_parser("generate")
    run.add_argument("--decisions", required=True, type=Path)
    run.add_argument("--workers", default=8, type=int)
    for phase in (decide, run):
        phase.add_argument("--parents", required=True, type=Path)
        phase.add_argument("--inputs", required=True, type=Path)
        phase.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.mode == "select":
        select(args.source, args.parents, args.inputs, args.rankings, args.output, args.criterion)
    else:
        generate(args.decisions, args.parents, args.inputs, args.output, args.workers)


if __name__ == "__main__":
    main()
