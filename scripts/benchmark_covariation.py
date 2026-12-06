#!/usr/bin/env python3
"""Seal native-free contact rankings and evaluate them against an exact Cα mask."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from benchmark_reference_agreement import trace
from benchmark_sampling import digest, write_json
from Bio import SeqIO

from proteinlab.engine.energy_data import score_data
from proteinlab.research.covariation import (
    GAP,
    coupling_scores,
    encode_projected_alignment,
    identity_weights,
)

MINIMUM_SEPARATION = 24
CUTOFF = 8.0
TILE_WIDTH = 6
N_CLUSTERS = 12
NULL_REPLICATES = 19
SEED = 20261206


def rank(scores, sites):
    first, second = np.triu_indices(len(sites), 1)
    distant = sites[second] - sites[first] >= MINIMUM_SEPARATION
    first, second = first[distant], second[distant]
    ordering = np.lexsort((sites[second], sites[first], -scores[first, second]))
    return [
        [int(sites[first[i]]), int(sites[second[i]]), float(scores[first[i], second[i]])]
        for i in ordering
    ]


def diverse(pairs):
    result, visited = [], set()
    for first, second, score in pairs:
        tile = first // TILE_WIDTH, second // TILE_WIDTH
        if tile in visited:
            continue
        visited.add(tile)
        result.append([first, second, score])
        if len(result) == N_CLUSTERS:
            break
    return result


def shuffle(codes, rng):
    """Break amino-acid covariation while preserving the per-row gap mask."""
    result = codes.copy()
    for col in result.T:
        selected = col != GAP
        col[selected] = rng.permutation(col[selected])
    return result


def decide(args):
    query = args.query.read_text().strip()
    fasta = list(SeqIO.parse(args.alignment, "fasta"))
    matrix = encode_projected_alignment(query, [str(record.seq) for record in fasta])
    weights = identity_weights(matrix)
    scored = coupling_scores(matrix, weights)
    data = score_data()
    residues = np.array([data.mj_order.index(query[i]) for i in scored.sites])
    ranks = {
        "direct": rank(scored.direct, scored.sites),
        "mi": rank(scored.mutual_information, scored.sites),
        "mj": rank(-data.mj_rt[residues[:, None], residues], scored.sites),
    }
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(NULL_REPLICATES):
        shuffled = coupling_scores(shuffle(matrix, rng), weights)
        assert np.array_equal(shuffled.sites, scored.sites)
        controls = {}
        for method, values in (("direct", shuffled.direct), ("mi", shuffled.mutual_information)):
            top = rank(values, shuffled.sites)
            controls[method] = {"top": top[: len(query) // 2], "diverse": diverse(top)}
        null.append(controls)
    write_json(
        args.output,
        {
            "target": args.target,
            "query": query,
            "alignment_sha256": digest(args.alignment),
            "query_sha256": digest(args.query),
            "input_rows": len(fasta),
            "retained_rows": len(matrix),
            "effective_rows_80pct": float(weights.sum()),
            "median_row_coverage": float(np.median(np.mean(matrix != GAP, axis=1))),
            "eligible_sites": scored.sites.tolist(),
            "minimum_separation": MINIMUM_SEPARATION,
            "ranks": ranks,
            "diverse": {mode: diverse(pairs) for mode, pairs in ranks.items()},
            "shuffle_seed": SEED,
            "shuffled": null,
        },
    )


def evaluate(args):
    prediction = json.loads(args.seal.read_bytes())
    reference = json.loads(args.references.read_bytes())[prediction["target"]]
    path = Path(reference["path"])
    if digest(path) != reference["sha256"]:
        raise ValueError("Native coordinate bytes differ from the reference manifest")
    sequence = prediction["query"]
    ca = trace(path, sequence, reference["chain"], reference["first"], reference["last"])
    distance = np.linalg.norm(ca[:, None] - ca[None, :], axis=-1)
    native = distance < CUTOFF
    top_k = max(1, len(sequence) // 5)

    def match(ranked):
        return [bool(native[i, j]) for i, j, _ in ranked]

    def precision(hits):
        return sum(hits) / len(hits) if hits else None

    def counts(pairs):
        hits = match(pairs)
        return {
            "listed": len(hits),
            "native": sum(hits),
            "precision": precision(hits),
            "pairs": [
                {"i": i, "j": j, "value": value, "native_distance": float(distance[i, j])}
                for i, j, value in pairs
            ],
        }

    outcomes = {}
    for mode, pairs in prediction["ranks"].items():
        hits = match(pairs)
        outcomes[mode] = {
            "top_L5": counts(pairs[:top_k]),
            "top_L2": counts(pairs[: len(sequence) // 2]),
            "diverse": counts(prediction["diverse"][mode]),
            "average_precision": (
                sum(
                    c / i
                    for i, (h, c) in enumerate(zip(hits, np.cumsum(hits), strict=True), 1)
                    if h
                )
                / sum(hits)
                if any(hits)
                else None
            ),
        }
    null = {
        method: [
            {
                "top_L5_hits": sum(match(r[method]["top"][:top_k])),
                "diverse_hits": sum(match(r[method]["diverse"])),
            }
            for r in prediction["shuffled"]
        ]
        for method in ("direct", "mi")
    }
    i, j = np.triu_indices(len(sequence), MINIMUM_SEPARATION)
    write_json(
        args.output,
        {
            "target": prediction["target"],
            "prediction_sha256": digest(args.seal),
            "reference_sha256": reference["sha256"],
            "native_long_contacts": int(np.count_nonzero(native[i, j])),
            "native_contacts_in_ranked_pool": sum(match(prediction["ranks"]["direct"])),
            "ranked_pool": len(prediction["ranks"]["direct"]),
            "results": outcomes,
            "shuffled_null": null,
            "shuffled_median_top_L5_hits": {
                method: median(r["top_L5_hits"] for r in controls)
                for method, controls in null.items()
            },
            "shuffled_median_diverse_hits": {
                method: median(r["diverse_hits"] for r in controls)
                for method, controls in null.items()
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    generate = modes.add_parser("decide")
    generate.add_argument("--target", required=True)
    generate.add_argument("--query", type=Path, required=True)
    generate.add_argument("--alignment", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.set_defaults(command=decide)
    validate = modes.add_parser("evaluate")
    validate.add_argument("--seal", type=Path, required=True)
    validate.add_argument("--references", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.set_defaults(command=evaluate)
    args = parser.parse_args()
    args.command(args)


if __name__ == "__main__":
    main()
