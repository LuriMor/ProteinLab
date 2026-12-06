#!/usr/bin/env python3
"""Replace archived time-bin decoys at equal packing slots and fixed partner pool."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
from benchmark_backbone_quality import load_protocol
from benchmark_contact_refinement import read_archive, restore
from benchmark_immutable_clash_repair import score_packing, write_json
from benchmark_repulsive_connector import _verified_arrays
from benchmark_sampling import digest
from benchmark_strand_linker import evidence
from benchmark_whole_fold_selection import choose

from proteinlab.research.decoy_shortlist import diversifying_decoy_order


def replay(job):
    row, sequence, archive, metadata, mask, seal, output = job
    name = row["case"]
    old_folder = seal.parent / name
    new_folder = output / name
    new_folder.mkdir()
    old = _verified_arrays(old_folder / "backbones.npz", row["coordinate_sha256"])
    identifier, frames, energies, calls, winner = read_archive(archive, metadata, sequence)
    if (
        identifier != name
        or row["archive_sha256"] != metadata["candidate_archive_sha256"]
        or mask["candidate_archive_sha256"] != row["archive_sha256"]
        or not np.array_equal(frames[winner], old["original"])
    ):
        raise ValueError(f"Masked archive identity changed in {name}")

    former = row["proposals"][0]["arms"]
    kept = [
        label
        for label, a in former.items()
        if any(x["origin"] != "archive_bin" for x in a["aliases"])
    ]
    removed = [label for label in former if label not in kept]
    taken = {former[label]["backbone_sha256"] for label in kept}
    arrays = {label: old[label] for label in kept}
    entries = {label: former[label] for label in kept}
    budget = len(removed)
    replaced = []
    if budget:
        indexes = np.flatnonzero(np.isin(calls, mask["eligible_score_calls"]))
        available = []
        for index in indexes:
            fingerprint = sha256(frames[index].tobytes()).hexdigest()
            if fingerprint not in taken:
                taken.add(fingerprint)
                available.append(index)
        available = np.asarray(available, dtype=int)
        keep_ca = np.stack([v[:, 1] for v in arrays.values()])
        order = diversifying_decoy_order(
            frames[available, :, 1], energies[available], keep_ca, budget
        )
        replaced = available[order].tolist()

    packed = {}
    for label in kept:
        entry = dict(row["packed"][label])
        if "atomic_sha256" in entry:
            path = old_folder / f"{label}-heavy.mmcif"
            if digest(path) != entry["atomic_sha256"]:
                raise ValueError(f"Retained heavy artifact changed in {name}")
            entry["export_path"] = str(path)
        packed[label] = entry
    packing_start = perf_counter()
    for index in replaced:
        scored = frames[index]
        label = f"diverse_{calls[index]}"
        arrays[label] = scored
        model = restore(sequence, scored)
        packed[label] = score_packing(model, new_folder, label)
        entries[label] = {
            "stock_score": float(energies[index]),
            "aliases": [{"origin": "archive_diverse", "call": int(calls[index])}],
            "backbone_sha256": sha256(scored.tobytes()).hexdigest(),
            "label": label,
            **evidence(model.coordinates, sequence),
        }
    voter_file = old_folder / "voters.npz"
    if digest(voter_file) != row["voter_sha256"]:
        raise ValueError(f"Retained voter archive changed for {name}")
    copyfile(voter_file, new_folder / "voters.npz")
    coordinate_path = new_folder / "backbones.npz"
    np.savez_compressed(coordinate_path, **arrays)
    return {
        **row,
        "original": entries["original"],
        "packed": packed,
        "coordinate_sha256": digest(coordinate_path),
        "proposals": [
            {"window": 0, "seed_label": "original", "seed": entries["original"], "arms": entries}
        ],
        "removed_bin_labels": removed,
        "replacement_calls": calls[replaced].tolist(),
        "replaced_pack_wall_seconds": perf_counter() - packing_start,
    }


def decide(parent, eligible, output, workers):
    doc = json.loads(parent.read_bytes())
    mask = json.loads(eligible.read_bytes())["cases"]
    protocols = {}
    for key, source in doc["sources"].items():
        folder = Path(source["archive"])
        if (digest(folder / "manifest.json"), digest(folder / "rows.jsonl")) != (
            source["manifest_sha256"],
            source["ledger_sha256"],
        ):
            raise ValueError("A generation manifest changed before the shortlist replay")
        _, seqs, rows = load_protocol(folder, Path(source["protocol"]))
        raw = {f"{r['construct']}-{r['algorithm']}-{r['seed']}": r for r in rows}
        protocols[key] = (folder, seqs, raw)
    jobs = []
    for row in doc["cases"]:
        archive, seqs, metadata = protocols[row["source"]]
        name = row["case"]
        jobs.append(
            (
                row,
                seqs[row["construct"]]["sequence"],
                archive,
                metadata[name],
                mask[name],
                parent,
                output,
            )
        )
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        selected = list(pool.map(replay, jobs))
    choose(selected, output)
    write_json(
        output / "sealed.json",
        {
            "sources": doc["sources"],
            "selector_sha256": digest(parent),
            "eligible_calls_sha256": digest(eligible),
            "cases": selected,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--eligible", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    decide(args.parent, args.eligible, args.output, args.workers)
