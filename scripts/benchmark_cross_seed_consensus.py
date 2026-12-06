#!/usr/bin/env python3
"""Compare a same-budget pooled energy minimum with seed-held-out structural voting."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from audit_folding_score import digest
from benchmark_model_selection import NEIGHBOR_QUANTILE, TIME_BINS

from proteinlab.engine.backbone_io import read_mmcif_backbone
from proteinlab.engine.structural_metrics import kabsch_ca


@dataclass(frozen=True, slots=True)
class Trajectory:
    case: dict
    path: Path
    coordinates: np.ndarray
    energy: np.ndarray
    calls: np.ndarray
    selected_index: int
    archive_sha256: str
    hash_verification: str

    @property
    def seed(self):
        return self.case["seed"]

    @property
    def solver(self):
        return self.case["algorithm"]


def prepare_trajectory(folder, row, sequence):
    index = f"{row['construct']}-{row['algorithm']}-{row['seed']}"
    path = folder / index / "candidates-ca.npz"
    archive_sha = digest(path)
    expected = row.get("candidate_archive_sha256")
    if expected is not None and archive_sha != expected:
        raise ValueError(f"Candidate archive checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as saved:
        ca, energy, calls = (saved[k] for k in ("coordinates", "energy", "score_call"))
    if (
        ca.shape != (len(calls), len(sequence), 3)
        or calls.shape != energy.shape
        or not len(calls)
        or not np.isfinite(ca).all()
        or not np.isfinite(energy).all()
        or np.any(np.diff(calls) <= 0)
        or sorted([*calls, *(r["call"] for r in row["invalid"])])
        != list(range(1, row["coarse_evaluations"] + 1))
    ):
        raise ValueError(f"Inconsistent attempted scores and coordinates in {path}")
    if np.min(energy) != row["selected_objective"]["total"]:
        raise ValueError(f"Measured energy minimum disagrees with the archived output: {path}")
    if expected is None:
        # The older runs do not pin the array bytes or selected call in the ledger.
        # Require the exact saved selected mmCIF hash and match its rounded Cα trace.
        mmcif = path.parent / "selected-backbone.mmcif"
        if digest(mmcif) != row["selected_backbone_sha256"]:
            raise ValueError(f"Saved legacy selection hash mismatch: {mmcif}")
        selected_ca = read_mmcif_backbone(mmcif.read_text(), sequence)[:, 1]
        at_min = energy == row["selected_objective"]["total"]
        selected = np.flatnonzero(at_min & np.all(np.abs(ca - selected_ca) < 5.1e-7, axis=(1, 2)))
        if not len(selected):
            raise ValueError(
                f"Legacy selected backbone is absent from the attached archive: {path}"
            )
        verification = "legacy_call_ledger_and_hashed_selected_structure"
    else:
        selected = np.flatnonzero(calls == row["selected_score_call"])
        if len(selected) != 1 or energy[selected[0]] != energy.min():
            raise ValueError(f"Selected score call differs from the archived minimum: {path}")
        verification = "ledger_archive_sha256"
    return Trajectory(row, path, ca, energy, calls, int(selected[0]), archive_sha, verification)


def representatives(trajectory):
    bins = (trajectory.calls - 1) * TIME_BINS // trajectory.case["coarse_evaluations"]
    indexes = []
    for group in np.unique(bins):
        candidates = np.flatnonzero(bins == group)
        indexes.append(int(candidates[trajectory.energy[candidates].argmin()]))
    _, first = np.unique(trajectory.coordinates[indexes], axis=0, return_index=True)
    return np.asarray(indexes)[np.sort(first)]


def pair_rmsd(coordinates):
    unique, reverse = np.unique(coordinates, axis=0, return_inverse=True)
    distances = np.zeros((len(unique), len(unique)))
    for i, first in enumerate(unique):
        for j, second in enumerate(unique[:i]):
            aligned = kabsch_ca(first, second)
            if aligned is None:
                raise ValueError("No proper Cα superposition for a consensus pair")
            distances[i, j] = distances[j, i] = aligned.rmsd_angstrom
    return distances[reverse[:, None], reverse[None, :]], len(unique) * (len(unique) - 1) // 2


def weighted_cutoff(distances, spans, seeds, voters):
    values, weights = [], []
    for i, a in enumerate(voters):
        for b in voters[:i]:
            if seeds[a] == seeds[b]:
                continue
            pair = distances[spans[a], spans[b]].ravel()
            values.append(pair)
            weights.append(np.full(len(pair), 1 / len(pair)))
    if not values:
        raise ValueError("At least two independent voting seeds are required for calibration")
    distances = np.concatenate(values)
    weights = np.concatenate(weights)
    order = np.argsort(distances, kind="stable")
    total = np.cumsum(weights[order])
    return float(distances[order[np.searchsorted(total, NEIGHBOR_QUANTILE * total[-1])]])


def consensus(trajectories):
    retained = [representatives(run) for run in trajectories]
    starts = np.cumsum([0, *(len(group) for group in retained)])
    spans = [slice(start, stop) for start, stop in pairwise(starts)]
    coords = np.concatenate(
        [run.coordinates[ix] for run, ix in zip(trajectories, retained, strict=True)]
    )
    energy = np.concatenate(
        [run.energy[ix] for run, ix in zip(trajectories, retained, strict=True)]
    )
    distances, comparisons = pair_rmsd(coords)
    seeds = [run.seed for run in trajectories]
    support = np.zeros(len(coords))
    capped_distance = np.zeros(len(coords))
    cutoffs = {}
    vote_counts = {}
    for held_seed in sorted(set(seeds)):
        voters = [index for index, seed in enumerate(seeds) if seed != held_seed]
        cutoff = weighted_cutoff(distances, spans, seeds, voters)
        cutoffs[held_seed], vote_counts[held_seed] = cutoff, len(voters)
        for owner, seed in enumerate(seeds):
            if seed != held_seed:
                continue
            rows = spans[owner]
            for voter in voters:
                separation = distances[rows, spans[voter]]
                support[rows] += np.mean(separation <= cutoff, axis=1) / len(voters)
                if cutoff > 0:
                    capped_distance[rows] += np.mean(
                        np.minimum(separation / cutoff, 1),
                        axis=1,
                    ) / len(voters)
                else:
                    capped_distance[rows] += np.mean(separation > 0, axis=1) / len(voters)
    candidates = [(i, int(j)) for i, group in enumerate(retained) for j in group]
    # Pool construction already orders solver, seed, and call for deterministic total ties.
    ordered = np.lexsort((np.arange(len(energy)), energy, capped_distance, -support))
    chosen = int(ordered[0])
    return candidates[chosen], {
        "cutoff_angstrom_by_excluded_seed": cutoffs,
        "voting_trajectories_by_excluded_seed": vote_counts,
        "candidate_count": len(candidates),
        "proper_superpositions": comparisons,
        "consensus_vote_mass": float(support[chosen]),
        "mean_capped_voter_distance": float(capped_distance[chosen]),
        "per_trajectory_representatives": [group.tolist() for group in retained],
        "ranked_representatives": [
            {
                "trajectory_index": i,
                "score_call": int(trajectories[i].calls[j]),
                "support": float(support[index]),
                "capped_voter_distance": float(capped_distance[index]),
                "energy": float(energy[index]),
            }
            for index in ordered
            for i, j in [candidates[index]]
        ],
    }


def evaluate_ensemble(trajectories):
    started = perf_counter()
    selected, result = consensus(trajectories)
    minima = [int(run.energy.argmin()) for run in trajectories]
    owner = min(range(len(trajectories)), key=lambda i: trajectories[i].energy[minima[i]])
    minimum = (owner, minima[owner])
    selection_wall = perf_counter() - started

    # Prediction decisions above do not open the archived retrospective labels.
    accuracy = []
    for run in trajectories:
        with np.load(run.path, allow_pickle=False) as saved:
            tm = saved["tm_score"]
        if (
            tm.shape != run.energy.shape
            or not np.isfinite(tm).all()
            or ((tm < 0) | (tm > 1)).any()
            or float(tm[run.selected_index]) != run.case["selected"]["tm_score"]
            or float(tm.max()) != run.case["best_generated_by_tm"]["tm_score"]
        ):
            raise ValueError(f"TM ledger disagrees with the archived evaluation: {run.path}")
        accuracy.append(tm)

    def describe(key):
        i, j = key
        entry = trajectories[i]
        return {
            "algorithm": entry.solver,
            "seed": entry.seed,
            "score_call": int(entry.calls[j]),
            "energy": float(entry.energy[j]),
            "tm_score": float(accuracy[i][j]),
            "is_recorded_trajectory_winner": j == entry.selected_index,
        }

    oracle = max(
        ((i, int(scores.argmax())) for i, scores in enumerate(accuracy)),
        key=lambda key: accuracy[key[0]][key[1]],
    )
    pool = result["per_trajectory_representatives"]
    retained_oracle = max(
        ((i, j) for i, indices in enumerate(pool) for j in indices),
        key=lambda key: accuracy[key[0]][key[1]],
    )
    return {
        "pooled_energy": describe(minimum),
        "cross_seed_consensus": describe(selected),
        "oracle_all_generated": describe(oracle),
        "oracle_retained_pool": describe(retained_oracle),
        "mean_individual_energy_selected_tm": mean(
            scores[entry.selected_index]
            for entry, scores in zip(trajectories, accuracy, strict=True)
        ),
        "mean_individual_oracle_tm": mean(scores.max() for scores in accuracy),
        "cost": {
            "trajectories": len(trajectories),
            "coarse_attempts": sum(run.case["coarse_evaluations"] for run in trajectories),
            "valid_coarse_attempts": sum(len(run.energy) for run in trajectories),
            "total_evaluations_including_packing": sum(
                run.case["evaluations"] for run in trajectories
            ),
            "sum_archived_generation_wall_seconds": sum(
                run.case["wall_seconds"] for run in trajectories
            ),
            "longest_archived_individual_generation_wall_seconds": max(
                run.case["wall_seconds"] for run in trajectories
            ),
            "sum_archived_generation_cpu_seconds": sum(
                run.case["cpu_seconds"] for run in trajectories
            ),
            "offline_selection_wall_seconds": selection_wall,
        },
        "trajectories": [
            {
                "solver": run.solver,
                "seed": run.seed,
                "archive_sha256": run.archive_sha256,
                "hash_verification": run.hash_verification,
            }
            for run in trajectories
        ],
        "decision": result,
    }


def evaluate_run(folder, protocol):
    manifest_path = folder / "manifest.json"
    ledger = folder / "rows.jsonl"
    manifest = json.loads(manifest_path.read_text())
    if digest(protocol) != manifest["protocol_sha256"]:
        raise ValueError(f"Manifest uses a different benchmark protocol: {folder}")
    targets = {r["id"]: r for r in json.loads(protocol.read_text())["constructs"]}
    grouped = defaultdict(dict)
    expected = {(name, seed) for name in manifest["algorithms"] for seed in manifest["seeds"]}
    if len(manifest["seeds"]) < 3:
        raise ValueError("Seed-held-out voting requires a complete panel of at least three seeds")
    for row in map(json.loads, ledger.read_text().splitlines()):
        code = row["construct"]
        key = (row["algorithm"], row["seed"])
        if key in grouped[code] or row["status"] != "completed":
            raise ValueError(
                f"Duplicate or incomplete trajectory in consensus panel: {folder}, {code}"
            )
        grouped[code][key] = prepare_trajectory(folder, row, targets[code]["sequence"])
    if set(grouped) != set(targets) or any(set(arms) != expected for arms in grouped.values()):
        raise ValueError("Every target needs the same complete solver×seed support")
    results = {
        code: evaluate_ensemble([arms[key] for key in sorted(arms)])
        for code, arms in grouped.items()
    }
    return {
        "run_manifest_sha256": digest(manifest_path),
        "ledger_sha256": digest(ledger),
        "protocol_sha256": digest(protocol),
        "energy_weights": manifest["energy_weights"],
        "score_options": {
            k: manifest.get(k)
            for k in ("hbond_model", "mj_taper_angstrom", "geometry_library_sha256", "sheet_weight")
        },
        "per_trajectory_budget": manifest["budget"],
        "uses_legacy_archives": any(
            run.hash_verification != "ledger_archive_sha256"
            for arms in grouped.values()
            for run in arms.values()
        ),
        "targets": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", nargs=3, required=True, metavar=("NAME", "RUN", "PROTOCOL")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    runs = {}
    for name, folder, protocol in args.run:
        if name in runs:
            raise ValueError(f"Repeated ensemble label {name}")
        runs[name] = evaluate_run(Path(folder), Path(protocol))
        print(
            name,
            {
                code: (
                    round(target["pooled_energy"]["tm_score"], 3),
                    round(target["cross_seed_consensus"]["tm_score"], 3),
                )
                for code, target in runs[name]["targets"].items()
            },
            flush=True,
        )
    report = {
        "protocol": "seed-held-out-solver-consensus-v1",
        "harness_sha256": digest(Path(__file__)),
        "time_bins_per_trajectory": TIME_BINS,
        "cross_seed_neighbor_quantile": NEIGHBOR_QUANTILE,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
