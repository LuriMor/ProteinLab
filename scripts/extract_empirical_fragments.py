#!/usr/bin/env python3
"""Extract finite trans-backbone torsions from the frozen benign donor manifest."""

import argparse
import json
from dataclasses import asdict
from math import pi
from pathlib import Path

import numpy as np
from audit_beta_motifs import assign_dssp
from audit_folding_score import ROOT, digest
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.diagnostics import backbone_hydrogen_bonds
from proteinlab.engine.geometry import BACKBONE_ATOMS, extract_torsions

MANIFEST = ROOT / "codex/benchmarks/fragment-donors-v1.json"
WIDTHS = (3, 6, 8, 9, 10)
TARGET_PROTOCOLS = (
    "reference-agreement-v1.json",
    "sampling-validation-v1.json",
    "sampling-transfer-v1.json",
    "panel-heldout-v1.json",
    "sampling-cin85-v1.json",
)


def donor_backbone(folder, donor):
    raw_file = donor["raw_file"]
    if raw_file != f"{donor['id']}-donor.pdb":
        raise ValueError(f"Unexpected manifest filename for {donor['id']}")
    path = folder / raw_file
    if path.stat().st_size != donor["bytes"] or digest(path) != donor["sha256"]:
        raise ValueError(f"Frozen donor payload mismatch for {donor['id']}")
    models = list(PDBParser(PERMISSIVE=False, QUIET=True).get_structure(donor["id"], path))
    model_number = donor["model"]
    if not 1 <= model_number <= len(models):
        raise ValueError(f"Unknown model for {donor['id']}")
    chain = models[model_number - 1][donor["chain"]]
    start, stop = donor["author_residue_start"], donor["author_residue_end"]
    selected = [row for row in chain if row.id[0] == " " and start <= row.id[1] <= stop]
    if (
        [row.id[1] for row in selected] != list(range(start, stop + 1))
        or "".join(seq1(row.resname) for row in selected) != donor["sequence"]
        or any(row.id[2] != " " or row.is_disordered() == 2 for row in selected)
    ):
        raise ValueError(f"Donor residue map mismatch for {donor['id']}")
    backbone = []
    for row in selected:
        atoms = [row[name] for name in BACKBONE_ATOMS]
        if any(atom.is_disordered() for atom in atoms):
            raise ValueError(f"Ambiguous backbone alternate locations for {donor['id']}")
        backbone.append([atom.coord for atom in atoms])
    coordinates = np.asarray(backbone, dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError(f"Nonfinite donor coordinates for {donor['id']}")
    # Long C–N gaps are missing cross-residue links even if author numbering is contiguous.
    if np.any(np.linalg.norm(coordinates[:-1, 2] - coordinates[1:, 0], axis=1) > 2.0):
        raise ValueError(f"Donor has an interrupted peptide backbone in {donor['id']}")
    return coordinates


def hairpin_observation(coordinates, contacts, dssp, start, width):
    flank = (width - 2) // 2
    right = start + flank + 2
    end = start + width
    first_arm = set(range(start, start + flank))
    second_arm = set(range(right, end))
    ca = coordinates[:, 1]
    left_axis = ca[start + flank - 1] - ca[start]
    right_axis = ca[end - 1] - ca[right]
    cosine = np.dot(left_axis, right_axis) / np.linalg.norm(left_axis) / np.linalg.norm(right_axis)
    across = [
        pair
        for pair in contacts
        if (pair.donor_index in first_arm and pair.acceptor_index in second_arm)
        or (pair.donor_index in second_arm and pair.acceptor_index in first_arm)
    ]
    edges = {(pair.donor_index, pair.acceptor_index) for pair in across}
    reciprocal = sum((j, i) in edges for i, j in edges) // 2
    both_dssp_arms = (
        bool(set(dssp[start : start + flank]) & {"E", "B"})
        and bool(set(dssp[right:end]) & {"E", "B"})
        if dssp is not None
        else None
    )
    eligible = cosine < -0.5 and len(across) >= 2 and both_dssp_arms is not False
    return {
        "eligible": bool(eligible),
        "arm_axis_cosine": float(cosine),
        "reciprocal_cross_pairs": reciprocal,
        "cross_bonds": [
            {
                **asdict(pair),
                "donor_index": pair.donor_index - start,
                "acceptor_index": pair.acceptor_index - start,
            }
            for pair in across
        ],
        "dssp_beta_in_each_arm": both_dssp_arms,
    }


def extract(folder, donor, mdtraj):
    sequence = donor["sequence"]
    coordinates = donor_backbone(folder, donor)
    torsions = extract_torsions(coordinates)
    contacts = backbone_hydrogen_bonds(sequence, coordinates)
    dssp = assign_dssp(mdtraj, sequence, [coordinates])[0] if mdtraj is not None else None
    fragments = []
    skipped_cis = 0
    for width in WIDTHS:
        # Both neighboring residues are needed for definition of every φ and ψ.
        for start in range(1, len(sequence) - width):
            end = start + width
            omega = torsions.omega[start:end]
            if any(value is None or abs(value) <= pi / 2 for value in omega):
                skipped_cis += 1
                continue
            phi_psi_omega = (torsions.phi[start:end], torsions.psi[start:end], omega)
            arrays = [np.rad2deg(angles).tolist() for angles in phi_psi_omega]
            first = donor["author_residue_start"] + start
            last = first + width - 1
            fragments.append(
                {
                    "id": f"{donor['id']}-{donor['chain']}-{donor['model']}-{first}-{last}",
                    "sequence": sequence[start:end],
                    "phi_degrees": arrays[0],
                    "psi_degrees": arrays[1],
                    "omega_degrees": arrays[2],
                    "provenance": {
                        "pdb_id": donor["id"],
                        "chain": donor["chain"],
                        "model": donor["model"],
                        "residue_start": first,
                        "residue_end": last,
                        "sha256": donor["sha256"],
                        "source_url": donor["source_url"],
                    },
                    "source_dssp": dssp[start:end] if dssp else None,
                    "source_hairpin": (
                        hairpin_observation(coordinates, contacts, dssp, start, width)
                        if width in (6, 8, 10)
                        else None
                    ),
                }
            )
    return fragments, skipped_cis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--donors", type=Path, required=True, help="Directory with pinned PDB files"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dssp", action="store_true", help="Use installed MDTraj for DSSP labels")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    if args.dssp:
        import mdtraj
    else:
        mdtraj = None
    manifest = json.loads(MANIFEST.read_text())
    if manifest["version"] != "fragment-donors-v1":
        raise ValueError("Unexpected donor manifest version")
    targets = [
        target
        for filename in TARGET_PROTOCOLS
        for target in json.loads((ROOT / "codex/benchmarks" / filename).read_text())["constructs"]
    ]
    excluded_ids = {target["id"].upper() for target in targets}
    excluded_ids.update(code.upper() for code in manifest["excluded_evaluation_ids"])
    excluded_sequences = {target["sequence"] for target in targets}
    fragments = []
    report = []
    for donor in manifest["donors"]:
        if donor["id"].upper() in excluded_ids or donor["sequence"] in excluded_sequences:
            raise ValueError(f"Benchmark sequence or accession used as a donor: {donor['id']}")
        windows, skipped = extract(args.donors, donor, mdtraj)
        fragments.extend(windows)
        report.append(
            {
                "pdb_id": donor["id"],
                "extracted_windows": len(windows),
                "skipped_nontrans_windows": skipped,
                "hairpin_windows": sum(
                    row["source_hairpin"] is not None and row["source_hairpin"]["eligible"]
                    for row in windows
                ),
            }
        )
    if len({row["id"] for row in fragments}) != len(fragments) or not fragments:
        raise ValueError("Expected nonempty fragment library with unique IDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            {
                "schema_version": "empirical-fragments-v1",
                "donor_manifest_sha256": digest(MANIFEST),
                "harness_sha256": digest(Path(__file__)),
                "mdtraj_version": mdtraj.__version__ if mdtraj is not None else None,
                "windows": report,
                "fragments": fragments,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
