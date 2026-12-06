"""Compare fixed Rosetta secondary terms on the pinned 1UBQ chain A control."""

import re
from dataclasses import asdict

import numpy as np
from audit_classical_energy import EVIDENCE, TOOLS, read_backbone
from audit_rosetta_centroid_scores import (
    STAGE_WEIGHT_HASHES,
    control_weights,
    load_core_tables,
    read_control_weight_file,
    score_centroid_terms,
)
from benchmark_sampling import digest, gdt_score, measure, write_json

from proteinlab.engine.geometry import dihedral, extract_torsions, place_atom
from proteinlab.engine.rosetta_centroid_secondary import (
    load_rosetta_helix_strand_table,
    load_rosetta_strand_register_tables,
    rosetta_centroid_helix_strand,
    rosetta_centroid_sheet_from_pose,
    rosetta_centroid_strand_pairs,
    rosetta_centroid_strand_register,
)
from proteinlab.engine.structural_metrics import _tm_score_ca, kabsch_ca
from proteinlab.research.rosetta_centroid_geometry import (
    build_centroid_pose,
    icoor_position,
    load_centroid_geometry,
)

OUT = EVIDENCE / "rosetta-multistrand-v1"
PDB_SHA256 = "d4a6812d8951cf6594e6a0763f089e35f5a80b62acb3c117b2c5565228a7b161"
GEOMETRY_SHA256 = "e256739031b44490daba0f95de0a095b4695755dd3f0714b0f6f49da27267a45"


def deposited_labels(pdb, size):
    labels = ["L"] * size
    for row in pdb.read_text().splitlines():
        if row.startswith("HELIX "):
            left_chain, right_chain = row[19], row[31]
            start, end, label = int(row[21:25]), int(row[33:37]), "H"
        elif row.startswith("SHEET "):
            left_chain, right_chain = row[21], row[32]
            start, end, label = int(row[22:26]), int(row[33:37]), "E"
        else:
            continue
        if left_chain != "A" or right_chain != "A" or not 1 <= start <= end <= size:
            raise ValueError("Unexpected range in pinned 1UBQ annotations")
        for i in range(start - 1, end):
            if labels[i] != "L":
                raise ValueError("Overlapping HELIX/SHEET annotations")
            labels[i] = label
    return "".join(labels)


def energy_graph(centers, radii):
    first, second = np.triu_indices(len(radii), 1)
    distance_sq = np.sum((centers[first] - centers[second]) ** 2, axis=1)
    # CenPairEnergy has the maximal atomic interaction cutoff in score3.
    accepted = distance_sq < (radii[first] + 6.0 + radii[second]) ** 2
    return list(zip(first[accepted].tolist(), second[accepted].tolist(), strict=True))


def backbone_internals(backbone):
    chain = backbone[:, :3].reshape(-1, 3)
    bonds = np.diff(chain, axis=0)
    lengths = np.linalg.norm(bonds, axis=1)
    unit = bonds / lengths[:, None]
    angles = np.arccos(np.clip(-np.sum(unit[:-1] * unit[1:], axis=1), -1, 1))
    torsions = np.array([dihedral(*chain[i : i + 4]) for i in range(len(chain) - 3)])
    return lengths, angles, torsions


def geometry_controls(native, idealized):
    """Hold the measured torsions fixed while swapping lengths and angles independently."""
    native_lengths, native_angles, torsions = backbone_internals(native)
    ideal_lengths, ideal_angles, ideal_torsions = backbone_internals(idealized)
    delta = torsions - ideal_torsions
    max_torsion_delta = float(np.max(np.abs(np.arctan2(np.sin(delta), np.cos(delta)))))
    if max_torsion_delta > 1e-12:
        raise ValueError("Idealized backbone changed measured torsions")
    options = (
        ("ideal_lengths_ideal_angles", ideal_lengths, ideal_angles),
        ("native_lengths_ideal_angles", native_lengths, ideal_angles),
        ("ideal_lengths_native_angles", ideal_lengths, native_angles),
        ("native_lengths_native_angles", native_lengths, native_angles),
    )
    rows = {}
    for name, lengths, angles in options:
        coords = np.zeros((len(lengths) + 1, 3))
        coords[1, 0] = lengths[0]
        coords[2] = coords[1] + lengths[1] * np.array([-np.cos(angles[0]), np.sin(angles[0]), 0])
        for i, torsion in enumerate(torsions, 3):
            coords[i] = place_atom(*coords[i - 3 : i], lengths[i - 1], angles[i - 2], torsion)
        ca, ref = coords[1::3], native[:, 1]
        rows[name] = {
            "ca_rmsd_angstrom": kabsch_ca(ca, ref).rmsd_angstrom,
            "tm_score": _tm_score_ca(ca, ref, len(ref), TOOLS / "USalign").score,
        }
        if name in {"ideal_lengths_ideal_angles", "native_lengths_native_angles"}:
            expected = idealized if name.startswith("ideal") else native
            if kabsch_ca(ca, expected[:, 1]).rmsd_angstrom > 1e-10:
                raise ValueError(f"Fixed-backbone reconstruction drift in {name}")
    return {"max_wrapped_torsion_difference_rad": max_torsion_delta, "rows": rows}


def stage_strand_options():
    options = {}
    for stage in STAGE_WEIGHT_HASHES:
        for line in read_control_weight_file(stage):
            if line.startswith("STRAND_STRAND_WEIGHTS "):
                _, distance, separation = line.split()
                options[stage] = {
                    "distance_bonus": bool(int(distance)),
                    "minimum_separation": int(separation),
                }
    return options


def main():
    pdb = OUT / "1UBQ.pdb"
    if digest(pdb) != PDB_SHA256:
        raise ValueError("Unexpected 1UBQ release")
    sequence, native = read_backbone(pdb, range(1, 77))
    labels = deposited_labels(pdb, len(sequence))
    manifest = OUT / "centroid-geometry-manifest.json"
    geometry = load_centroid_geometry(manifest, expected_sha256=GEOMETRY_SHA256)
    idealized = build_centroid_pose(sequence, extract_torsions(native), geometry=geometry)
    extended = build_centroid_pose(sequence, geometry=geometry)
    radii = np.array([geometry.residue(code).neighbor_radius_angstrom for code in sequence])
    assert all(geometry.residue(code).icoor("CEN").stubs == ("CA", "N", "C") for code in sequence)
    native_centers = np.array(
        [
            icoor_position(ca, n, c, geometry.residue(code).icoor("CEN"))
            for code, (n, ca, c, _) in zip(sequence, native, strict=True)
        ]
    )
    hs_path = EVIDENCE / "rosetta-secondary-v1/phi.theta.36.HS.resmooth"
    ss_path = OUT / "3.7-phi.theta.36.SS.resmooth"
    register_path = OUT / "3.7-rsigma_dot.txt"
    hs = load_rosetta_helix_strand_table(hs_path)
    register = load_rosetta_strand_register_tables(ss_path, register_path)
    cases = (
        ("experimental_backbone", native, native_centers, labels),
        (
            "experimental_torsions",
            idealized.backbone_coordinates,
            idealized.centroid_coordinates,
            labels,
        ),
        ("extended", extended.backbone_coordinates, extended.centroid_coordinates, labels),
        ("experimental_no_labels", native, native_centers, "L" * len(sequence)),
    )
    rows = {}
    strand_scores = {}
    strand_options = stage_strand_options()
    reference = native[:, 1]
    for name, xyz, centers, case_labels in cases:
        edges = energy_graph(centers, radii)
        tm = _tm_score_ca(xyz[:, 1], reference, len(sequence), TOOLS / "USalign").score
        rows[name] = {
            "energy_graph_edges": len(edges),
            "strands": len(re.findall(r"EE+", case_labels)),
            "hs_pair": rosetta_centroid_helix_strand(xyz, case_labels, edges, hs),
            "sheet": rosetta_centroid_sheet_from_pose(xyz, case_labels, edges),
            "rsigma": rosetta_centroid_strand_register(xyz, case_labels, edges, register),
            "experimental_agreement": measure(
                sequence,
                xyz[:, 1],
                reference,
                tm,
                gdt_score(xyz[:, 1], reference, TOOLS / "TMscore"),
            ),
        }
        strand_scores[name] = {
            stage: asdict(
                rosetta_centroid_strand_pairs(xyz, case_labels, edges, register, **options)
            )
            for stage, options in strand_options.items()
        }
    write_json(
        OUT / "1ubq-secondary-audit.json",
        {
            "pdb": "1UBQ",
            "chain": "A",
            "structure_sha256": PDB_SHA256,
            "geometry_sha256": GEOMETRY_SHA256,
            "table_hashes": {p.name: digest(p) for p in (hs_path, ss_path, register_path)},
            "pdb_secondary_labels": labels,
            "rows": rows,
            "geometry_controls": geometry_controls(native, idealized.backbone_coordinates),
        },
    )
    weights = control_weights()
    tables = load_core_tables()
    measured = {
        (int(line[22:26]), line[12:16].strip()): np.array(
            [float(line[start : start + 8]) for start in (30, 38, 46)]
        )
        for line in pdb.read_text().splitlines()
        if line.startswith("ATOM  ") and line[16] == " " and line[21] == "A"
    }
    centroid_controls = {}
    for name, pose in (("experimental_torsions", idealized), ("extended", extended)):
        terms = score_centroid_terms(pose, geometry, *tables, include_vdw_contacts=True)
        observed = rows[name]
        if terms["energy_graph_edges"] != observed["energy_graph_edges"]:
            raise ValueError("Centroid scoring graph disagrees with secondary-structure graph")
        terms.update({term: observed[term] for term in ("hs_pair", "sheet", "rsigma")})
        for overlap in terms["largest_vdw_contributions"]:
            i, j = overlap["residue_numbers"]
            a, b = overlap["atoms"]
            if (i, a) in measured and (j, b) in measured:
                overlap["experimental_distance_angstrom"] = float(
                    np.linalg.norm(measured[i, a] - measured[j, b])
                )
        totals = {}
        for stage, stage_weights in weights.items():
            pair = strand_scores[name].get(stage)
            if pair and pair["conflicting_score_tie"]:
                raise ValueError(f"Unverified strand tie on {name}, {stage}")
            stage_terms = {**terms, "ss_pair": pair["score"] if pair else 0.0}
            totals[stage] = sum(
                stage_terms[term] * weight for term, weight in stage_weights.items()
            )
        centroid_controls[name] = {
            "terms_shared_across_stages": terms,
            "weighted_stage_scores": totals,
        }
    write_json(
        OUT / "1ubq-strand-pair-audit.json",
        {
            "fixed_pose_ledger_sha256": digest(OUT / "1ubq-secondary-audit.json"),
            "options": strand_options,
            "weight_hashes": STAGE_WEIGHT_HASHES,
            "rows": strand_scores,
            "all_term_centroid_controls": centroid_controls,
        },
    )


if __name__ == "__main__":
    main()
