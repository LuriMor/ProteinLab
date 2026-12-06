#!/usr/bin/env python3
"""Compare measured donor hairpin windows with same-window uniform and alpha controls."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_beta_motifs import (
    ALPHA,
    BETA,
    PROTOCOLS,
    TURNS,
    assign_dssp,
    make_model,
    measure,
    reference_for,
)
from audit_folding_score import ROOT, digest
from Bio.Align import substitution_matrices
from extract_empirical_fragments import MANIFEST

from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.energy_data import SCORE_VERSION, score_data
from proteinlab.engine.geometry import build_backbone
from proteinlab.engine.moves import seed_trans_proline
from proteinlab.engine.structural_metrics import compare_ca

TOP_K = 3
PROTOTYPES = ("IIprime_mean", "alpha")


def verified_library(path):
    library = json.loads(path.read_text())
    if library["schema_version"] != "empirical-fragments-v1" or library[
        "donor_manifest_sha256"
    ] != digest(MANIFEST):
        raise ValueError("Fragment library has the wrong schema or donor-manifest hash")
    manifest = json.loads(MANIFEST.read_text())
    donors = {row["id"]: row for row in manifest["donors"]}
    for fragment in library["fragments"]:
        source = fragment["provenance"]
        donor = donors[source["pdb_id"]]
        keys = ("chain", "model", "sha256", "source_url")
        start = source["residue_start"] - donor["author_residue_start"]
        end = source["residue_end"] - donor["author_residue_start"] + 1
        if (
            any(source[key] != donor[key] for key in keys)
            or not 1 <= start < end < len(donor["sequence"])
            or donor["sequence"][start:end] != fragment["sequence"]
        ):
            raise ValueError(f"Fragment provenance mismatch for {fragment['id']}")
    return library


def source_candidates(library):
    groups = defaultdict(list)
    for fragment in library["fragments"]:
        if fragment["source_hairpin"] and fragment["source_hairpin"]["eligible"]:
            groups[len(fragment["sequence"])].append(fragment)
    return groups


def choose_fragments(matrix, sequence, choices):
    def sort_key(fragment):
        substitution_score = sum(
            matrix[target, donor]
            for target, donor in zip(sequence, fragment["sequence"], strict=True)
        )
        return -float(substitution_score), fragment["id"]

    ordered = sorted(choices, key=sort_key)[:TOP_K]
    return [(f, -sort_key(f)[0]) for f in ordered]


def has_compressed_cross_bond(row):
    return any(pair["oxygen_hydrogen_angstrom"] < 1.6 for pair in row["cross_strand_hbonds"])


def summaries(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["first_residue"], row["strand_length"])].append(row)
    output = {
        "windows": len(grouped),
        "windows_with_donor_candidates": 0,
        "windows_with_valid_donor_candidates": 0,
        "valid_donor_wins_against_alpha": 0,
        "valid_donor_wins_against_IIprime_mean": 0,
        "matched_alpha_and_valid_donor_windows": 0,
        "matched_IIprime_mean_and_valid_donor_windows": 0,
        "matched_IIprime_mean_with_compressed_bond": 0,
        "selected_empirical_repaired_compression_and_kept_cross_bond": 0,
        "selected_empirical_repaired_compression_and_kept_reciprocal_pair": 0,
    }
    for window in grouped.values():
        empirical = [r for r in window if r["motif"] == "empirical"]
        valid = [r for r in empirical if r["objective"]]
        output["windows_with_donor_candidates"] += bool(empirical)
        output["windows_with_valid_donor_candidates"] += bool(valid)
        if not valid:
            continue
        selected = min(valid, key=lambda row: row["objective"]["total"])
        for motif in PROTOTYPES:
            control = next(r for r in window if r["motif"] == motif)
            if control["objective"]:
                output[f"matched_{motif}_and_valid_donor_windows"] += 1
                output[f"valid_donor_wins_against_{motif}"] += (
                    selected["objective"]["total"] < control["objective"]["total"]
                )
            if (
                motif == "IIprime_mean"
                and control["objective"]
                and has_compressed_cross_bond(control)
            ):
                output["matched_IIprime_mean_with_compressed_bond"] += 1
                if not has_compressed_cross_bond(selected):
                    output["selected_empirical_repaired_compression_and_kept_cross_bond"] += bool(
                        selected["cross_strand_hbonds"]
                    )
                    output["selected_empirical_repaired_compression_and_kept_reciprocal_pair"] += (
                        selected["reciprocal_pairs"] > 0
                    )
    by_motif = {}
    for motif in (*PROTOTYPES, "empirical"):
        candidates = [r for r in rows if r["motif"] == motif]
        valid = [r for r in candidates if r["objective"]]
        cross = [r for r in valid if r["cross_strand_hbonds"]]
        short = [r for r in cross if has_compressed_cross_bond(r)]
        summary = {
            "candidates": len(candidates),
            "valid": len(valid),
            "valid_with_any_cross_arm_pair": len(cross),
            "valid_with_any_HO_under_1_6_angstrom": len(short),
            "valid_with_reciprocal_pairs": sum(r["reciprocal_pairs"] > 0 for r in valid),
            "dssp_E_arms": (
                sum(r["dssp_E_arms"] for r in valid)
                if candidates and "dssp_E_arms" in candidates[0]
                else None
            ),
            "median_total": median(r["objective"]["total"] for r in valid) if valid else None,
        }
        if valid:
            selected = min(valid, key=lambda row: row["objective"]["total"])
            tm_scores = [
                r["retrospective_tm_score"]
                for r in valid
                if r.get("retrospective_tm_score") is not None
            ]
            summary["selected"] = {
                name: selected.get(name)
                for name in (
                    "first_residue",
                    "strand_length",
                    "donor_id",
                    "objective",
                    "retrospective_tm_score",
                    "retrospective_rmsd_angstrom",
                )
            }
            summary["max_retrospective_tm_score"] = max(tm_scores, default=None)
        by_motif[motif] = summary
    output["by_motif"] = by_motif
    return output


def compare_target(code, groups, controls, reference_folder, usalign, mdtraj):
    protocol = json.loads((ROOT / "codex/benchmarks" / PROTOCOLS[code]).read_text())
    construct = next(row for row in protocol["constructs"] if row["id"] == code)
    seq = construct["sequence"]
    evaluator = MolecularEvaluator(seq)
    base = seed_trans_proline(seq, build_backbone(seq).torsions)
    matrix = substitution_matrices.load("BLOSUM62")
    scored = []
    for control in controls:
        if control["motif"] not in PROTOTYPES:
            continue
        start, flank = control["first_residue"] - 1, control["strand_length"]
        width = 2 * flank + 2
        motif = control["motif"]
        angles = (
            (ALPHA,) * width
            if motif == "alpha"
            else ((BETA,) * flank + TURNS[motif] + (BETA,) * flank)
        )
        current = make_model(seq, base, start, angles)
        observed = measure(current, evaluator, start, flank)
        if (
            observed["objective"] != control["objective"]
            or observed["invalid_reason"] != control["invalid_reason"]
        ):
            raise ValueError("Stock scoring changed from the archived motif control")
        coarse = {
            "first_residue": start + 1,
            "strand_length": flank,
            "window_sequence": seq[start : start + width],
        }
        scored.append(({**coarse, "motif": motif, **observed}, current))
        if motif != "alpha":
            continue
        for fragment, similarity in choose_fragments(
            matrix, coarse["window_sequence"], groups[width]
        ):
            angles = zip(fragment["phi_degrees"], fragment["psi_degrees"], strict=True)
            model = make_model(seq, base, start, angles)
            scored.append(
                (
                    {
                        **coarse,
                        "motif": "empirical",
                        "donor_id": fragment["id"],
                        "donor_provenance": fragment["provenance"],
                        "sequence_similarity_blosum62": similarity,
                        **measure(model, evaluator, start, flank),
                    },
                    model,
                )
            )
    if mdtraj is not None:
        assignments = assign_dssp(mdtraj, seq, [model.coordinates for _, model in scored])
        for (row, _), dssp in zip(scored, assignments, strict=True):
            start = row["first_residue"] - 1
            flank = row["strand_length"]
            second = start + flank + 2
            row["mdtraj_dssp"] = dssp
            row["dssp_E_arms"] = (
                "E" in dssp[start : start + flank] and "E" in dssp[second : second + flank]
            )
    if reference_folder is not None:
        reference = reference_for(code, construct, reference_folder)
        for row, model in scored:
            accuracy = compare_ca(
                seq,
                seq,
                model.coordinates[:, 1],
                reference[:, 1],
                usalign_executable=usalign,
            )
            assert accuracy.superposition is not None
            row["retrospective_rmsd_angstrom"] = accuracy.superposition.rmsd_angstrom
            row["retrospective_tm_score"] = accuracy.tm_score.score if accuracy.tm_score else None
    rows = [row for row, _ in scored]
    return {"sequence": seq, "summary": summaries(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--motif-controls", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chignolin-reference", type=Path)
    parser.add_argument("--ww-reference", type=Path)
    parser.add_argument("--usalign", type=Path)
    parser.add_argument("--dssp", action="store_true", help="Use installed MDTraj for DSSP labels")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    if args.dssp:
        import mdtraj
    else:
        mdtraj = None
    library = verified_library(args.library)
    groups = source_candidates(library)
    if not groups:
        raise ValueError("No donor hairpin windows passed the source-geometry protocol")
    controls = json.loads(args.motif_controls.read_text())
    targets = {
        code: compare_target(
            code, groups, controls["targets"][code]["rows"], path, args.usalign, mdtraj
        )
        for code, path in (("1UAO", args.chignolin_reference), ("1E0L", args.ww_reference))
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            {
                "version": "empirical-hairpin-audit-v1",
                "harness_sha256": digest(Path(__file__)),
                "library_sha256": digest(args.library),
                "motif_controls_sha256": digest(args.motif_controls),
                "score_version": SCORE_VERSION,
                "score_datasets": score_data().dataset_versions,
                "energy_sha256": digest(ROOT / "src/proteinlab/engine/energy.py"),
                "mdtraj_version": mdtraj.__version__ if mdtraj is not None else None,
                "max_fragments_per_window": TOP_K,
                "donor_hairpin_windows_by_length": {k: len(v) for k, v in groups.items()},
                "targets": targets,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
