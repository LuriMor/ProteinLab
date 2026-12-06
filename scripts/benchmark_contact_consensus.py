#!/usr/bin/env python3
"""Seal ensemble selection from archived candidates before evaluating references."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from audit_folding_score import digest
from benchmark_cross_seed_consensus import consensus, prepare_trajectory, representatives
from benchmark_reference_ensemble import reference_models
from benchmark_sampling import gdt_score, measure

from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.research.contact_consensus import contact_support, joint_rank_order

METHODS = ("energy", "global_rmsd", "contact", "joint_rank")


def load_run(folder, protocol):
    manifest = json.loads((folder / "manifest.json").read_text())
    if digest(protocol) != manifest["protocol_sha256"]:
        raise ValueError(f"Wrong benchmark protocol for {folder}")
    targets = {target["id"]: target for target in json.loads(protocol.read_text())["constructs"]}
    expected = {
        (algorithm, seed) for algorithm in manifest["algorithms"] for seed in manifest["seeds"]
    }
    if len(manifest["seeds"]) < 3:
        raise ValueError("The comparison requires at least three independent seeds")
    grouped = defaultdict(dict)
    for line in (folder / "rows.jsonl").read_text().splitlines():
        row = json.loads(line)
        code = row["construct"]
        key = row["algorithm"], row["seed"]
        if (
            key in grouped[code]
            or row["status"] != "completed"
            or not row.get("candidate_archive_sha256")
        ):
            raise ValueError(
                f"Incomplete, repeated, or unpinned trajectory: {folder}, {code}, {key}"
            )
        grouped[code][key] = prepare_trajectory(folder, row, targets[code]["sequence"])
    if set(grouped) != set(targets) or any(set(pool) != expected for pool in grouped.values()):
        raise ValueError(f"Incomplete expected trajectory pool in {folder}")
    return (
        manifest,
        targets,
        {code: [pool[key] for key in sorted(pool)] for code, pool in grouped.items()},
    )


def select_pool(trajectories):
    started = perf_counter()
    by_run = [representatives(run) for run in trajectories]
    pairs = [(i, int(j)) for i, group in enumerate(by_run) for j in group]
    coordinates = np.concatenate(
        [run.coordinates[group] for run, group in zip(trajectories, by_run, strict=True)]
    )
    energies = np.concatenate(
        [run.energy[group] for run, group in zip(trajectories, by_run, strict=True)]
    )
    seeds = np.array([trajectories[i].seed for i, _ in pairs])
    support = contact_support(coordinates, seeds)
    rmsd_choice, _ = consensus(trajectories)

    def choice(index):
        i, j = pairs[index]
        run = trajectories[i]
        return {
            "trajectory": i,
            "index": j,
            "seed": run.seed,
            "algorithm": run.solver,
            "call": int(run.calls[j]),
            "energy": float(energies[index]),
            "contact_support": float(support[index]),
        }

    return {
        "choices": dict(
            zip(
                METHODS,
                (
                    choice(int(energies.argmin())),
                    choice(pairs.index(rmsd_choice)),
                    choice(int(np.lexsort((np.arange(len(energies)), energies, -support))[0])),
                    choice(int(joint_rank_order(energies, support)[0])),
                ),
                strict=True,
            )
        ),
        "representatives": [indices.tolist() for indices in by_run],
        "trajectory_hashes": [run.archive_sha256 for run in trajectories],
        "evaluations": sum(run.case["evaluations"] for run in trajectories),
        "wall_seconds": perf_counter() - started,
    }


def decide(specifications):
    choices = {}
    paths = {}
    for name, folder_name, protocol_name, reference_name in specifications:
        if name in choices:
            raise ValueError(f"Repeated run name {name}")
        folder, protocol = Path(folder_name), Path(protocol_name)
        _, _, groups = load_run(folder, protocol)
        paths[name] = {
            "folder": folder_name,
            "protocol": protocol_name,
            "reference": reference_name,
            "manifest_sha256": digest(folder / "manifest.json"),
            "ledger_sha256": digest(folder / "rows.jsonl"),
        }
        choices[name] = {code: select_pool(pool) for code, pool in groups.items()}
    return {"version": "contact-consensus-v1", "runs": paths, "choices": choices}


def evaluate_pool(trajectories, choice, target, references, usalign, tmscore):
    accuracy = []
    for run in trajectories:
        with np.load(run.path, allow_pickle=False) as saved:
            tm = saved["tm_score"]
        if (
            tm.shape != run.energy.shape
            or not np.isfinite(tm).all()
            or ((tm < 0) | (tm > 1)).any()
            or tm[run.selected_index] != run.case["selected"]["tm_score"]
            or tm.max() != run.case["best_generated_by_tm"]["tm_score"]
        ):
            raise ValueError(f"TM ledger disagrees with archive {run.path}")
        accuracy.append(tm)

    measured = {}
    outcomes = {}
    for method, row in choice["choices"].items():
        i, j = key = row["trajectory"], row["index"]
        run = trajectories[i]
        if (run.calls[j], run.energy[j], run.seed) != (row["call"], row["energy"], row["seed"]):
            raise ValueError("Sealed choice no longer matches the archive")
        if key not in measured:
            ca = run.coordinates[j]
            scores = [_tm_score_ca(ca, ref, len(ca), usalign).score for ref in references]
            if scores[0] != accuracy[i][j]:
                raise ValueError(f"Fresh scorer disagrees with archived label: {run.path}")
            measured[key] = {
                **measure(
                    target["sequence"],
                    ca,
                    references[0],
                    scores[0],
                    gdt_score(ca, references[0], tmscore),
                ),
                "conformer_tm_median": median(scores),
                "conformer_tm_scores": scores,
            }
        outcomes[method] = {**row, **measured[key]}
    return {
        "outcomes": outcomes,
        "oracle_tm": max(float(tm.max()) for tm in accuracy),
        "shortlist_oracle_tm": max(
            float(tm[indices].max())
            for tm, indices in zip(accuracy, choice["representatives"], strict=True)
        ),
        "mean_individual_energy_tm": mean(
            float(tm[run.selected_index]) for tm, run in zip(accuracy, trajectories, strict=True)
        ),
    }


def evaluate(decisions, usalign, tmscore):
    sealed = json.loads(decisions.read_text())
    output = {}
    for name, files in sealed["runs"].items():
        folder, protocol, cache = (Path(files[key]) for key in ("folder", "protocol", "reference"))
        if (digest(folder / "manifest.json"), digest(folder / "rows.jsonl")) != (
            files["manifest_sha256"],
            files["ledger_sha256"],
        ):
            raise ValueError(f"Archive changed after selection: {folder}")
        manifest, targets, groups = load_run(folder, protocol)
        if (digest(usalign), digest(tmscore)) != (
            manifest["usalign_sha256"],
            manifest["tmscore_sha256"],
        ):
            raise ValueError(f"Use the archived alignment executables for {name}")
        output[name] = {}
        for code, trajectories in groups.items():
            provenance = manifest["experimental"][code]
            path = cache / provenance["file"]
            if digest(path) != provenance["sha256"]:
                raise ValueError(f"Experimental snapshot changed: {path}")
            chosen = sealed["choices"][name][code]
            if [run.archive_sha256 for run in trajectories] != chosen["trajectory_hashes"]:
                raise ValueError(f"Candidate arrays changed after selection: {folder}, {code}")
            target = targets[code]
            output[name][code] = evaluate_pool(
                trajectories, chosen, target, reference_models(path, target), usalign, tmscore
            )
        print(
            name,
            {
                method: round(
                    mean(row["outcomes"][method]["tm_score"] for row in output[name].values()), 3
                )
                for method in METHODS
            },
            flush=True,
        )
    return {"decisions_sha256": digest(decisions), "runs": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    choose = actions.add_parser("decide")
    choose.add_argument(
        "--run",
        nargs=4,
        metavar=("NAME", "ARCHIVE", "PROTOCOL", "REFERENCE_CACHE"),
        required=True,
        action="append",
    )
    score = actions.add_parser("evaluate")
    score.add_argument("--decisions", type=Path, required=True)
    score.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    score.add_argument("--tmscore", type=Path, default=Path(".local/tools/TMscore"))
    for action in (choose, score):
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output exists")
    result = (
        decide(args.run)
        if args.action == "decide"
        else evaluate(args.decisions, args.usalign, args.tmscore)
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
