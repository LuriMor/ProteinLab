#!/usr/bin/env python3
"""Separate β-strand generation from ranking by assessing saved scored backbones."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import mdtraj
import numpy as np
from benchmark_secondary_structure import assign_dssp, beta_hbond_pairs, read_backbone

from proteinlab.engine.energy import dssp_backbone_geometry, dssp_candidate_pairs
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.sheet_geometry import hydrogen_bond_ladder_links

LADDER_WEIGHTS = (1, 3)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def hbond_ladder_counts(coordinates, sequence):
    unique, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    donor_candidates, acceptor_candidates = dssp_candidate_pairs(sequence)
    parameters, _ = score_parameters()
    limit = parameters["hbond_acceptors_per_donor"]
    cutoff = parameters["hbond_cutoff_kcal_per_mole"]
    counts = []
    for model in unique:
        pairs = dssp_backbone_geometry(
            model, donor_candidates, acceptor_candidates, directional=True
        )
        energies = np.zeros((len(sequence), len(sequence)))
        energies[pairs.donors, pairs.acceptors] = pairs.energies
        donors = np.arange(len(sequence))[:, None]
        acceptors = np.argsort(energies, axis=1, stable=True)[:, :limit]
        allowed = np.zeros_like(energies, dtype=bool)
        allowed[donors, acceptors] = energies[donors, acceptors] < cutoff
        counts.append(hydrogen_bond_ladder_links(allowed))
    return np.asarray(counts)[inverse]


def directional_match_counts(backbones, matches):
    parameters, _ = score_parameters()
    cutoff = parameters["hbond_cutoff_kcal_per_mole"]
    counts = np.zeros(len(backbones), dtype=int)
    for index, pairs in enumerate(matches):
        if pairs:
            acceptors, donors = np.asarray(sorted(pairs)).T
            bonds = dssp_backbone_geometry(backbones[index], donors, acceptors, directional=True)
            counts[index] = np.count_nonzero(bonds.energies < cutoff)
    return counts


def case_dssp(folder, row, target, native, *, rerank, native_hbonds=None):
    archive = folder / f"{target['id']}-{row['algorithm']}-{row['seed']}" / "candidates-ca.npz"
    if digest(archive) != row["candidate_archive_sha256"]:
        raise ValueError(f"Candidate archive hash mismatch for {archive}")
    with np.load(archive, allow_pickle=False) as sample:
        coordinates = sample["backbone_coordinates"]
        candidate_ca = sample["coordinates"]
        calls, energies, tm_scores = (sample[key] for key in ("score_call", "energy", "tm_score"))
    if not np.array_equal(coordinates[:, :, 1], candidate_ca):
        raise ValueError(f"Backbone and Cα ledgers differ for {archive}")
    if len(coordinates) != len(calls):
        raise ValueError(f"Backbone and call ledgers differ for {archive}")
    selected = np.flatnonzero(calls == row["selected_score_call"])
    if len(selected) != 1:
        raise ValueError(f"Selected score call ambiguous for {archive}")
    assignment = assign_dssp(coordinates, target["sequence"])
    beta = assignment == "E"
    reference = np.asarray(tuple(native)) == "E"
    true_positive = np.count_nonzero(beta & reference, axis=1)
    predicted = np.count_nonzero(beta, axis=1)
    reference_count = int(reference.sum())
    recall = true_positive / reference_count if reference_count else np.zeros(len(calls))
    denominator = predicted + reference_count
    f1 = np.divide(2 * true_positive, denominator, out=np.zeros(len(calls)), where=denominator > 0)
    # This candidate is selected retrospectively using the experimental labels.
    # Keep its score rank as a diagnostic of how the regular objective treated it.
    best_beta = int(np.lexsort((calls, -tm_scores, -f1))[0])
    best_tm = int(np.flatnonzero(calls == row["best_generated_by_tm"]["score_call"])[0])
    bond_hits = None
    directional_hits = None
    if native_hbonds:
        predicted_bonds = beta_hbond_pairs(coordinates, target["sequence"], assignment)
        matches = [bonds & native_hbonds for bonds in predicted_bonds]
        bond_hits = np.array([len(bonds) for bonds in matches])
        directional_hits = directional_match_counts(coordinates, matches)

    def describe(index):
        description = {
            "score_call": int(calls[index]),
            "energy_rank": int(np.count_nonzero(energies < energies[index])) + 1,
            "tm_score": float(tm_scores[index]),
            "beta_recall": float(recall[index]) if reference_count else None,
            "beta_f1": float(f1[index]) if reference_count else None,
            "assignment": "".join(assignment[index]),
        }
        if bond_hits is not None:
            count = int(bond_hits[index])
            description["native_strand_hbonds"] = count
            description["native_strand_hbond_recall"] = count / len(native_hbonds)
            description["directional_native_strand_hbonds"] = int(directional_hits[index])
            description["directional_native_strand_hbond_recall"] = description[
                "directional_native_strand_hbonds"
            ] / len(native_hbonds)
        return description

    result = {
        "construct": target["id"],
        "algorithm": row["algorithm"],
        "seed": row["seed"],
        "status": "completed",
        "candidates": len(calls),
        "any_beta_candidates": int(np.count_nonzero(predicted)),
        "native_beta_candidates": int(np.count_nonzero(true_positive)),
        "native_beta_sites": reference_count,
        "selected": describe(int(selected[0])),
        "best_tm": describe(best_tm),
        "best_beta": describe(best_beta),
    }
    if rerank:
        links = hbond_ladder_counts(coordinates, target["sequence"])
        result["max_directional_ladder_links"] = int(links.max())
        result["hydrogen_bond_rerank"] = {
            str(weight): describe(int(np.argmin(energies - weight * links)))
            for weight in LADDER_WEIGHTS
        }
    if bond_hits is not None:
        best_register = int(np.lexsort((calls, -tm_scores, -bond_hits))[0])
        result["native_strand_hbond_candidates"] = int(np.count_nonzero(bond_hits))
        result["best_strand_hbond_candidate"] = describe(best_register)
        best_directed = int(np.lexsort((calls, -tm_scores, -directional_hits))[0])
        result["directional_native_strand_hbond_candidates"] = int(
            np.count_nonzero(directional_hits)
        )
        result["best_directional_strand_hbond_candidate"] = describe(best_directed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--experimental", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hbond-rerank", action="store_true")
    parser.add_argument("--strand-hbonds", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    if (
        not manifest.get("capture_backbones")
        or digest(args.protocol) != manifest["protocol_sha256"]
    ):
        raise ValueError("Run must capture backbones and use the supplied protocol")
    targets = {
        target["id"]: target for target in json.loads(args.protocol.read_bytes())["constructs"]
    }
    native = {}
    native_hbonds = {}
    for code, target in targets.items():
        source = args.experimental / f"{code}-experimental.pdb"
        if digest(source) != manifest["experimental"][code]["sha256"]:
            raise ValueError(f"Reference hash mismatch for {code}")
        coordinates = read_backbone(
            source,
            target["sequence"],
            target["chain"],
            target["author_residue_start"],
            target["author_residue_end"],
        )
        assignments = assign_dssp(coordinates[None], target["sequence"])
        native[code] = "".join(assignments[0])
        if args.strand_hbonds:
            (native_hbonds[code],) = beta_hbond_pairs(
                coordinates[None], target["sequence"], assignments
            )

    rows = []
    ledger = args.input / "rows.jsonl"
    for row in map(json.loads, ledger.read_text().splitlines()):
        code = row["construct"]
        if row["status"] == "completed":
            rows.append(
                case_dssp(
                    args.input,
                    row,
                    targets[code],
                    native[code],
                    rerank=args.hbond_rerank,
                    native_hbonds=native_hbonds.get(code),
                )
            )
        else:
            rows.append({key: row[key] for key in ("construct", "seed", "algorithm", "status")})
    groups = {}
    for code in targets:
        group = [row for row in rows if row["construct"] == code and row["status"] == "completed"]
        beta = [row for row in group if row["native_beta_sites"]]
        groups[code] = {
            "completed": len(group),
            "native_assignment": native[code],
            "runs_with_a_native_beta_candidate": sum(
                row["native_beta_candidates"] > 0 for row in beta
            ),
            "runs_selecting_native_beta": sum(row["selected"]["beta_recall"] > 0 for row in beta),
            "mean_selected_beta_recall": mean(row["selected"]["beta_recall"] for row in beta)
            if beta
            else None,
            "mean_best_beta_recall": mean(row["best_beta"]["beta_recall"] for row in beta)
            if beta
            else None,
        }
        if native_hbonds.get(code):
            groups[code].update(
                {
                    "native_strand_hbonds_acceptor_donor_1_based": [
                        [left + 1, right + 1] for left, right in sorted(native_hbonds[code])
                    ],
                    "runs_with_native_strand_hbond_candidate": sum(
                        row["native_strand_hbond_candidates"] > 0 for row in group
                    ),
                    "runs_selecting_native_strand_hbond": sum(
                        row["selected"]["native_strand_hbonds"] > 0 for row in group
                    ),
                    "runs_with_directional_native_strand_hbond_candidate": sum(
                        row["directional_native_strand_hbond_candidates"] > 0 for row in group
                    ),
                    "runs_selecting_directional_native_strand_hbond": sum(
                        row["selected"]["directional_native_strand_hbonds"] > 0 for row in group
                    ),
                    "mean_selected_strand_hbond_recall": mean(
                        row["selected"]["native_strand_hbond_recall"] for row in group
                    )
                    if group
                    else None,
                }
            )
    report = {
        "method": "MDTraj three-state scored-backbone DSSP",
        "mdtraj_version": mdtraj.__version__,
        "analysis_sha256": digest(Path(__file__)),
        "directional_ladder_weights": LADDER_WEIGHTS if args.hbond_rerank else (),
        "native_strand_hbonds_enabled": args.strand_hbonds,
        "native_strand_hbond_scipy_version": version("scipy") if args.strand_hbonds else None,
        "run_manifest_sha256": digest(args.input / "manifest.json"),
        "ledger_sha256": digest(ledger),
        "protocol_sha256": digest(args.protocol),
        "summary": groups,
        "cases": rows,
    }
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
