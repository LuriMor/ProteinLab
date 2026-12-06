#!/usr/bin/env python3
"""Seal CaBLAM-based selections before using experimental reference coordinates."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path
from statistics import mean, median

import numpy as np
from benchmark_contact_refinement import read_archive, repack
from benchmark_reference_ensemble import reference_models
from benchmark_sampling import digest, gdt_score, measure

from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.research.cablam import (
    CATEGORIES,
    DISFAVORED_CUTOFF,
    OUTLIER_CUTOFF,
    load_peptide_contours,
    peptide_percentiles,
)
from proteinlab.research.contact_consensus import joint_rank_order


def load_protocol(folder, protocol):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if digest(protocol) != manifest["protocol_sha256"]:
        raise ValueError(f"Unexpected protocol for {folder}")
    targets = {target["id"]: target for target in json.loads(protocol.read_bytes())["constructs"]}
    rows = list(map(json.loads, (folder / "rows.jsonl").read_text().splitlines()))
    keys = {
        (target, algorithm, seed)
        for target in targets
        for algorithm in manifest["algorithms"]
        for seed in manifest["seeds"]
    }
    if (
        len(rows) != len(keys)
        or {(row["construct"], row["algorithm"], row["seed"]) for row in rows} != keys
        or any(row["status"] != "completed" for row in rows)
    ):
        raise ValueError(f"Incomplete or repeated cases in {folder}")
    return manifest, targets, rows


def select_backbones(sequence, positions, energy, calls, stock, contours):
    identity = {}
    for index, backbone in enumerate(positions):
        key = backbone.tobytes()
        previous = identity.setdefault(key, index)
        if energy[index] < energy[previous]:
            identity[key] = index
    indices = np.array(sorted(identity.values()))
    percentiles = peptide_percentiles(sequence, positions[indices], contours)
    if not np.isfinite(percentiles).all():
        raise ValueError("Archived backbone has an unscorable central CaBLAM site")
    severity = np.maximum(0.0, 1.0 - percentiles / DISFAVORED_CUTOFF).mean(axis=1)
    outliers = np.count_nonzero(percentiles < OUTLIER_CUTOFF, axis=1)
    disfavored = np.count_nonzero(percentiles < DISFAVORED_CUTOFF, axis=1)
    objective, order = energy[indices], calls[indices]
    stock_position = np.flatnonzero(indices == stock).item()
    choices = {
        "energy": stock_position,
        "cablam": int(np.lexsort((order, objective, severity))[0]),
        "joint": int(joint_rank_order(objective, -severity)[0]),
    }
    return {
        "eligible_sites_per_model": percentiles.shape[1],
        "variant_indices": indices.tolist(),
        "severity": severity.tolist(),
        "outlier_counts": outliers.tolist(),
        "disfavored_counts": disfavored.tolist(),
        "choices": {name: int(indices[index]) for name, index in choices.items()},
    }


def decide(specifications, contours):
    cases, sources = [], {}
    for folder_name, protocol_name, references_name in specifications:
        folder, protocol = Path(folder_name), Path(protocol_name)
        name = folder.name
        if name in sources:
            raise ValueError(f"Repeated run folder name {name}")
        manifest, targets, rows = load_protocol(folder, protocol)
        sources[name] = {
            "folder": folder_name,
            "protocol": protocol_name,
            "references": references_name,
            "manifest_sha256": digest(folder / "manifest.json"),
            "rows_sha256": digest(folder / "rows.jsonl"),
        }
        for row in rows:
            target = targets[row["construct"]]
            _, positions, energy, calls, stock = read_archive(folder, row, target["sequence"])
            choices = select_backbones(
                target["sequence"], positions, energy, calls, stock, contours
            )
            cases.append(
                {
                    "run": name,
                    "code": row["construct"],
                    "algorithm": row["algorithm"],
                    "seed": row["seed"],
                    "archive_sha256": row["candidate_archive_sha256"],
                    "calls": {
                        mode: int(calls[index]) for mode, index in choices["choices"].items()
                    },
                    "trans_omega_limit_degrees": manifest["trans_omega_limit_degrees"],
                    **choices,
                }
            )
        print(name, len(rows), flush=True)
    return {"sources": sources, "contour_sha256": CATEGORIES, "cases": cases}


@cache
def evaluate_source(folder_name, protocol_name):
    return load_protocol(Path(folder_name), Path(protocol_name))


def compactness_decisions(seal):
    """Apply a length-only radius band to the already sealed candidate arrays."""
    frozen = json.loads(seal.read_bytes())
    for case in frozen["cases"]:
        source = frozen["sources"][case["run"]]
        folder = Path(source["folder"])
        if (digest(folder / "manifest.json"), digest(folder / "rows.jsonl")) != (
            source["manifest_sha256"],
            source["rows_sha256"],
        ):
            raise ValueError("Archived input changed after CaBLAM scoring")
        _, targets, rows = evaluate_source(source["folder"], source["protocol"])
        code, algorithm, seed = case["code"], case["algorithm"], case["seed"]
        row = next(
            row
            for row in rows
            if (row["construct"], row["algorithm"], row["seed"]) == (code, algorithm, seed)
        )
        sequence = targets[code]["sequence"]
        if row["candidate_archive_sha256"] != case["archive_sha256"]:
            raise ValueError("Archived coordinates changed after CaBLAM scoring")
        _, positions, energy, calls, stock = read_archive(folder, row, sequence)
        keep = np.asarray(case["variant_indices"])
        ca = positions[keep, :, 1]
        centered = ca - ca.mean(axis=1, keepdims=True)
        radius = np.sqrt(np.sum(centered * centered, axis=(1, 2)) / len(sequence))
        expected = 2.2 * len(sequence) ** 0.38
        eligible = (0.75 * expected <= radius) & (radius <= 1.25 * expected)
        active = keep[eligible]
        choices = {"band_energy": stock, "band_joint": stock}
        if active.size:
            choices = {
                "band_energy": int(active[np.lexsort((calls[active], energy[active]))[0]]),
                "band_joint": int(
                    active[
                        joint_rank_order(energy[active], -np.asarray(case["severity"])[eligible])[0]
                    ]
                ),
            }
        case.update(
            choices=choices,
            calls={mode: int(calls[index]) for mode, index in choices.items()},
            radius_band_angstrom=[0.75 * expected, 1.25 * expected],
            eligible_candidates=int(eligible.sum()),
        )
    return {"primary_decisions_sha256": digest(seal), **frozen}


@cache
def experimentally_measured_models(native, code, sequence, chain, lower, upper):
    return reference_models(
        native,
        {
            "id": code,
            "sequence": sequence,
            "chain": chain,
            "author_residue_start": lower,
            "author_residue_end": upper,
        },
    )


def evaluate_case(task, *, usalign, tmscore, pack):
    case, source = task
    folder, protocol = Path(source["folder"]), Path(source["protocol"])
    manifest, targets, rows = evaluate_source(str(folder), str(protocol))
    code, algorithm, seed = case["code"], case["algorithm"], case["seed"]
    row = next(
        row
        for row in rows
        if (row["construct"], row["algorithm"], row["seed"]) == (code, algorithm, seed)
    )
    if row["candidate_archive_sha256"] != case["archive_sha256"]:
        raise ValueError("The decision and archived candidate hashes differ")
    target = targets[code]
    sequence = target["sequence"]
    identifier, positions, energy, calls, stock = read_archive(folder, row, sequence)
    reference = manifest["experimental"][code]
    native = Path(source["references"]) / reference["file"]
    if digest(native) != reference["sha256"]:
        raise ValueError(f"Unexpected reference checksum for {native}")
    references = experimentally_measured_models(
        native,
        code,
        sequence,
        target["chain"],
        target["author_residue_start"],
        target["author_residue_end"],
    )
    with np.load(folder / identifier / "candidates-ca.npz", allow_pickle=False) as saved:
        tm = saved["tm_score"]
    if (
        tm.shape != calls.shape
        or tm[stock] != row["selected"]["tm_score"]
        or tm.max() != row["best_generated_by_tm"]["tm_score"]
    ):
        raise ValueError("The captured TM labels and the original ledger differ")
    qualities = {
        index: (value, outlier, disfavored)
        for index, value, outlier, disfavored in zip(
            case["variant_indices"],
            case["severity"],
            case["outlier_counts"],
            case["disfavored_counts"],
            strict=True,
        )
    }

    @cache
    def assess(index):
        coordinates = positions[index, :, 1]
        tm_scores = [
            _tm_score_ca(coordinates, native_ca, len(sequence), usalign).score
            for native_ca in references
        ]
        if tm_scores[0] != tm[index]:
            raise ValueError("The independently measured first-model TM differs from the archive")
        metrics = measure(
            sequence,
            coordinates,
            references[0],
            tm_scores[0],
            gdt_score(coordinates, references[0], tmscore),
        )
        result = {
            **metrics,
            "tm_score": tm_scores[0],
            "conformer_median_tm": median(tm_scores),
            "energy_rank": int(np.count_nonzero(energy < energy[index])) + 1,
            "quality_rank": 1 + sum(value[0] < qualities[index][0] for value in qualities.values()),
            "score_call": int(calls[index]),
            "severity": qualities[index][0],
            "outliers": qualities[index][1],
            "disfavored": qualities[index][2],
        }
        if case["run"] in pack:
            packed = repack(
                sequence,
                positions[index],
                trans_omega_limit_degrees=case["trans_omega_limit_degrees"],
            )
            steric = packed.get("geometry", {}).get("hard_sterics", {})
            result.update(
                packing_scores=packed["evaluations"],
                hard_clear=steric.get("hard_steric_valid"),
                hard_intersections=steric.get("hard_intersection_count"),
            )
        return result

    selected = {mode: assess(index) for mode, index in case["choices"].items()}
    oracle = min(case["variant_indices"], key=lambda index: (-tm[index], calls[index]))
    return {
        "run": case["run"],
        "code": code,
        "seed": seed,
        "selected": selected,
        "oracle": {
            "tm_score": float(tm[oracle]),
            "call": int(calls[oracle]),
            "quality_rank": 1
            + sum(value[0] < qualities[oracle][0] for value in qualities.values()),
        },
        "packing_scores_actual": sum(
            assess(index).get("packing_scores", 0) for index in set(case["choices"].values())
        ),
    }


def evaluate(seal, usalign, tmscore, workers, pack):
    frozen = json.loads(seal.read_bytes())
    for source in frozen["sources"].values():
        folder = Path(source["folder"])
        if (digest(folder / "manifest.json"), digest(folder / "rows.jsonl")) != (
            source["manifest_sha256"],
            source["rows_sha256"],
        ):
            raise ValueError("Archived input changed after selection")
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (digest(usalign), digest(tmscore)) != (
            manifest["usalign_sha256"],
            manifest["tmscore_sha256"],
        ):
            raise ValueError("Unexpected alignment binaries")
    runner = partial(evaluate_case, usalign=usalign, tmscore=tmscore, pack=pack)
    tasks = [(case, frozen["sources"][case["run"]]) for case in frozen["cases"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(runner, tasks))
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"]].append(row)
    summary = {
        name: {
            mode: mean(row["selected"][mode]["tm_score"] for row in group)
            for mode in group[0]["selected"]
        }
        for name, group in groups.items()
    }
    return {"decisions_sha256": digest(seal), "summary": summary, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    decision = commands.add_parser("decide")
    decision.add_argument(
        "--run",
        action="append",
        nargs=3,
        required=True,
        metavar=("ARCHIVE", "PROTOCOL", "REFERENCE_CACHE"),
    )
    decision.add_argument("--contours", type=Path, required=True)
    decision.add_argument("--output", type=Path, required=True)
    compact = commands.add_parser("compact")
    compact.add_argument("--decisions", type=Path, required=True)
    compact.add_argument("--output", type=Path, required=True)
    metrics = commands.add_parser("evaluate")
    metrics.add_argument("--decisions", type=Path, required=True)
    metrics.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    metrics.add_argument("--tmscore", type=Path, default=Path(".local/tools/TMscore"))
    metrics.add_argument("--workers", type=int, default=4)
    metrics.add_argument("--pack-run", action="append", default=[])
    metrics.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "decide":
        result = decide(args.run, load_peptide_contours(args.contours))
    elif args.command == "compact":
        result = compactness_decisions(args.decisions)
    else:
        result = evaluate(
            args.decisions,
            args.usalign.resolve(),
            args.tmscore.resolve(),
            args.workers,
            frozenset(args.pack_run),
        )
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
