#!/usr/bin/env python3
"""Replay bounded shortlist selection against independently packed candidates."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from benchmark_contact_refinement import read_archive, restore

from proteinlab.engine.atomic import audit_atomic_geometry, load_rotamer_library
from proteinlab.research.packable_selection import (
    diverse_packing_shortlist,
    immutable_intersection_count,
    select_packable_backbone,
)

ROOT = Path(".local/evidence/scientific-folding")
PROTOCOLS = {"blind": "omega-geometry-blind-v1", "development": "panel-beta-challenge-v1"}


def digest(data):
    return sha256(data).hexdigest()


@cache
def source(cohort, arm):
    folder = ROOT / f"flexible-omega-{cohort}-{arm}"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    protocol = Path(f"codex/benchmarks/{PROTOCOLS[cohort]}.json").read_bytes()
    if (
        digest(protocol) != manifest["protocol_sha256"]
        or manifest["geometry_library_sha256"] is not None
    ):
        raise ValueError(f"Unexpected geometry or target provenance in {folder}")
    targets = {row["id"]: row["sequence"] for row in json.loads(protocol)["constructs"]}
    ledger = (folder / "rows.jsonl").read_bytes()
    rows = {
        (row["construct"], row["algorithm"], row["seed"]): row
        for row in map(json.loads, ledger.splitlines())
    }
    return folder, rows, targets, digest(ledger), manifest["trans_omega_limit_degrees"]


@cache
def rotamer_library():
    return load_rotamer_library()


def replay(expected, *, extended=False):
    cohort, arm = expected["cohort"], expected["arm"]
    key = expected["target"], expected["algorithm"], expected["seed"]
    folder, rows, targets, ledger, limit = source(cohort, arm)
    original = rows[key]
    if (
        ledger != expected["ledger_sha256"]
        or original["candidate_archive_sha256"] != expected["archive_sha256"]
    ):
        raise ValueError(f"Unexpected archive hashes for {cohort}, {arm}, {key}")
    sequence = targets[key[0]]
    _, positions, energy, calls, stock = read_archive(folder, original, sequence)
    started = perf_counter()
    shortlist = diverse_packing_shortlist(
        positions[:, :, 1], energy, calls, stock, slots=12 if extended else 4
    )

    @cache
    def build(index):
        return restore(sequence, positions[index], trans_omega_limit_degrees=limit)

    picked = select_packable_backbone(shortlist, energy, calls, build)
    elapsed = perf_counter() - started
    clear = picked.packing is not None
    old_shortlist = expected["blind_shortlist_indices"]
    if list(shortlist[: len(old_shortlist)]) != old_shortlist:
        raise ValueError(
            f"Shortlist differs from the exhaustive comparison: {cohort}, {arm}, {key}"
        )
    if (not extended or expected["blind_has_hard_clear"]) and (
        picked.index != expected["blind_selected_index"]
        or clear != expected["blind_has_hard_clear"]
    ):
        raise ValueError(
            f"Early selection differs from the exhaustive comparison: {cohort}, {arm}, {key}"
        )
    if clear:
        geometry = audit_atomic_geometry(picked.packing.best_model, rotamer_library())
        if not geometry.hard_sterics.hard_steric_valid:
            raise ValueError(f"Invalid atomic selection: {cohort}, {arm}, {key}")

    exhaustive_calls = 0
    for index in old_shortlist:
        baseline = expected["candidates"][str(index)]
        exhaustive_calls += baseline["packing"]["evaluations"]
        intersections = immutable_intersection_count(build(index))
        if intersections != baseline["fixed_backbone_cb_hard_pairs"]["count"] or (
            intersections and baseline["packing"]["hard_clear"]
        ):
            raise ValueError(
                f"Fixed-site clash proof differs from the prior audit: {cohort}, {arm}, {key}, {index}"
            )
    for index, count in picked.attempts:
        if (
            index in old_shortlist
            and count != expected["candidates"][str(index)]["packing"]["evaluations"]
        ):
            raise ValueError(f"Packing charge differs at {cohort}, {arm}, {key}, {index}")
    return {
        "cohort": cohort,
        "arm": arm,
        "target": key[0],
        "seed": key[2],
        "selected_call": int(calls[picked.index]),
        "candidate_archive_sha256": expected["archive_sha256"],
        "clear": clear,
        "attempts": picked.attempts,
        "immutable_rejects": picked.immutable_rejects,
        "untested_slots": len(shortlist) - len(picked.attempts) - len(picked.immutable_rejects),
        "exhaustive_evaluations": exhaustive_calls,
        "actual_evaluations": sum(count for _, count in picked.attempts),
        "selection_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extend-shortlist", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output exists")
    evidence = args.audit.read_bytes()
    cases = list(map(json.loads, evidence.splitlines()))
    if len(cases) != 84 or len(
        {(r["cohort"], r["arm"], r["target"], r["seed"]) for r in cases}
    ) != len(cases):
        raise ValueError("Expected the complete 84-run omega selection audit")
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(replay, extended=args.extend_shortlist), cases))
    report = {
        "source_audit_sha256": digest(evidence),
        "actual_evaluations": sum(row["actual_evaluations"] for row in rows),
        "exhaustive_evaluations": sum(row["exhaustive_evaluations"] for row in rows),
        "immutable_rejects": sum(len(row["immutable_rejects"]) for row in rows),
        "untested_slots": sum(row["untested_slots"] for row in rows),
        "extend_shortlist": args.extend_shortlist,
        "hard_clear": sum(row["clear"] for row in rows),
        "wall_seconds": perf_counter() - started,
        "rows": rows,
    }
    print({key: value for key, value in report.items() if key != "rows"}, flush=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
