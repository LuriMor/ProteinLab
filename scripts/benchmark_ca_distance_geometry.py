#!/usr/bin/env python3
"""Seal Cα distance-geometry traces separately from all-atom reconstruction."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_sampling import digest, write_json

from proteinlab.engine.geometry import build_backbone
from proteinlab.research.ca_distance_geometry import (
    CATraceStress,
    graph_initializer,
    metric_embedding,
    search_trace,
)

ARMS = ("parent_free", "parent_mi", "graph_free", "graph_mi")
CAP = 192


def read(path):
    return json.loads(path.read_bytes())


def measurements(coordinates, links, pairs):
    distances = np.linalg.norm(np.diff(coordinates, axis=0), axis=1)
    centered = coordinates - coordinates.mean(axis=0)
    if len(pairs):
        left, right = np.array(pairs).T
        nominated = np.linalg.norm(coordinates[left] - coordinates[right], axis=1).tolist()
    else:
        nominated = []
    i, j = np.triu_indices(len(coordinates), 2)
    return {
        "max_link_error_angstrom": float(np.max(np.abs(distances - links))),
        "min_nonadjacent_ca_angstrom": float(
            np.min(np.linalg.norm(coordinates[i] - coordinates[j], axis=1))
        ),
        "ca_rg_angstrom": float(np.linalg.norm(centered) / np.sqrt(len(coordinates))),
        "guide_distances_angstrom": nominated,
    }


def solve(job):
    row, parent_archive, sequence, pairs, output, oracle = job
    label = row["label"]
    if not row["arms"]:
        return {"label": label, "construct": row.get("construct", "T0181"), "ineligible": True}
    path = parent_archive.parent / f"{label}.npz"
    if digest(path) != row["arrays_sha256"]:
        raise ValueError(f"Unexpected parent bytes for {label}")
    with np.load(path, allow_pickle=False) as saved:
        parent = saved["parent"]
    ca = parent[:, 1]
    links = np.linalg.norm(np.diff(build_backbone(sequence).coordinates[:, 1], axis=0), axis=1)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(ca, axis=0), axis=1), links, atol=1e-8, rtol=0
    )
    centered = ca - ca.mean(axis=0)
    pack = {"parent": parent}
    metadata = {}
    for arm in ARMS if oracle is None else oracle["guide_groups"]:
        started = process_time()
        if oracle is None:
            restrained = pairs if arm.endswith("mi") else ()
            limits = [(3.4, 8.0)] * len(restrained)
            dense_map = None
            use_graph = arm.startswith("graph")
        else:
            packet = oracle["guide_groups"][arm]
            restrained = packet["pairs"]
            limits = packet["limits"]
            dense_map = packet.get("matrix")
            use_graph = True
        if dense_map is not None:
            seed = xyz = metric_embedding(np.asarray(dense_map))
            trace = ()
            selected_call = None
            termination = "exact_metric_embedding"
        else:
            stress = CATraceStress(links, restrained, limits)
            seed = (
                graph_initializer(links, stress.edges, stress.guide_limits[:, 1], seed=row["seed"])
                if use_graph
                else centered
            )
            result = search_trace(stress, seed, cap=CAP)
            xyz, trace, selected_call, termination = (
                result.coordinates,
                result.stress,
                result.selected_call,
                result.termination,
            )
        pack[arm] = xyz
        pack[f"initial_{arm}"] = seed
        metadata[arm] = {
            "stress_trace": trace,
            "selected_call": selected_call,
            "termination": termination,
            "guide_pairs": restrained,
            "time_cpu_seconds": process_time() - started,
            **measurements(xyz, links, restrained),
        }
    output_file = output / f"{label}.npz"
    np.savez_compressed(output_file, **pack)
    return {
        "label": label,
        "construct": row.get("construct", "T0181"),
        "algorithm": row["algorithm"],
        "seed": row["seed"],
        "parent_sha256": row["arrays_sha256"],
        "output_sha256": digest(output_file),
        "arms": metadata,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--oracle-packet", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    archive = read(args.parents)
    if digest(args.inputs) != archive["inputs_sha256"]:
        raise ValueError("Archived sequence input changed")
    sequence = {t["id"]: t["sequence"] for t in read(args.inputs)}
    if not set(sequence) <= {"T0181", "7Y4N", "6SY2"}:
        raise ValueError("Expected the frozen T0181, 7Y4N and/or 6SY2 research construct")
    ranking = {name: args.rankings / f"{name}-primary-sealed.json" for name in sequence}
    packets = {name: read(file) for name, file in ranking.items()}
    if any(
        packet["query"] != sequence[name] or packet["target"] != name
        for name, packet in packets.items()
    ):
        raise ValueError("Frozen ranking sequence mismatch")
    guides = {
        name: [(i, j) for i, j, _ in packet["diverse"]["mi"][:12]]
        for name, packet in packets.items()
    }
    oracle = read(args.oracle_packet) if args.oracle_packet else None
    jobs = []
    for row in archive["rows"]:
        name = row.get("construct", "T0181")
        if oracle is not None and row["label"] not in oracle[name]["case_labels"]:
            continue
        jobs.append(
            (
                row,
                args.parents,
                sequence[name],
                guides[name],
                args.output,
                oracle[name] if oracle is not None else None,
            )
        )
    args.output.mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(solve, jobs))
    write_json(
        args.output / "sealed.json",
        {
            "parents_sha256": digest(args.parents),
            "inputs_sha256": digest(args.inputs),
            "ranking_sha256": {name: digest(file) for name, file in ranking.items()},
            "oracle_packet_sha256": digest(args.oracle_packet) if args.oracle_packet else None,
            "stress_cap": CAP,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
