"""Check pinned fixed Cartesian Rosetta centroid inputs and archived conversion output."""

from collections import Counter

import numpy as np
from audit_classical_energy import EVIDENCE
from audit_rosetta_centroid_scores import control_weights, load_core_tables, score_centroid_terms
from audit_rosetta_multistrand import (
    GEOMETRY_SHA256,
    PDB_SHA256,
    deposited_labels,
    energy_graph,
    stage_strand_options,
)
from audit_rosetta_multistrand import OUT as MULTISTRAND
from benchmark_sampling import digest, write_json
from Bio.SeqUtils import seq1

from proteinlab.engine.rosetta_centroid_secondary import (
    load_rosetta_helix_strand_table,
    load_rosetta_strand_register_tables,
    rosetta_centroid_helix_strand,
    rosetta_centroid_sheet_from_pose,
    rosetta_centroid_strand_pairs,
    rosetta_centroid_strand_register,
)
from proteinlab.research.rosetta_centroid_geometry import (
    build_centroid_pose,
    import_centroid_pose,
    load_centroid_geometry,
)

OUT = EVIDENCE / "rosetta-cartesian-import-v1"
DEMO_SOURCE_SHA256 = "b00b7acd3cac8809cbb17d207072313fe3103b5ba73ff11dfa5fab556747066b"
DEMO_OUTPUT_SHA256 = "a8faf980e1bd90cceab34f5a219687070151069eef33490c4a9b4d3eecaf7ae3"
DEMO_MANIFEST_SHA256 = "a48f570c185625050a1ae789f5df063c88ed0a8a63a82bd4ce4d510e92e55550"
BACKBONE_NAMES = ("N", "CA", "C", "O")


def coordinates(path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError(f"Unexpected version of {path}")
    residues = {}
    codes = {}
    for row in path.read_text().splitlines():
        if not row.startswith("ATOM  "):
            continue
        if row[16] != " " or row[21] != "A" or row[26] != " " or float(row[54:60]) <= 0:
            raise ValueError("Pinned fixture must have occupied, unambiguous chain A atoms")
        number, name = int(row[22:26]), row[12:16].strip()
        code = seq1(row[17:20])
        sites = residues.setdefault(number, {})
        if codes.setdefault(number, code) != code or name in sites:
            raise ValueError("Unexpected atom identity or duplicate coordinate")
        sites[name] = np.array([float(row[i : i + 8]) for i in (30, 38, 46)])
    numbering = sorted(residues)
    if numbering != list(range(numbering[0], numbering[-1] + 1)):
        raise ValueError("Fixture requires continuous residue numbering")
    return "".join(codes[i] for i in numbering), [residues[i] for i in numbering]


def bisector_basis(backbone):
    n, ca, c = backbone[:3]
    midpoint = (n + c) / 2
    x = ca - midpoint
    x /= np.linalg.norm(x)
    z = np.cross(x, n - midpoint)
    z /= np.linalg.norm(z)
    return np.stack((x, np.cross(z, x), z))


def map_centroid_records(sequence, residues, geometry, *, switch_sidechains):
    backbone = np.array([[row[name] for name in BACKBONE_NAMES] for row in residues])
    observed = {
        (i, name): row[name]
        for i, row in enumerate(residues)
        for name in ("H", "CB", "CEN")
        if name in row
    }
    if switch_sidechains:
        ideal = build_centroid_pose(sequence, geometry=geometry)
        for i, atom in zip(ideal.residue_indices, ideal.atom_names, strict=True):
            if atom in {"CB", "CEN"}:
                source = ideal.backbone_coordinates[i]
                target = backbone[i]
                offset = ideal.atom_position(i, atom) - source[1]
                observed[i, atom] = (
                    offset @ bisector_basis(source).T @ bisector_basis(target) + target[1]
                )
    return import_centroid_pose(sequence, backbone, geometry=geometry, observed=observed)


def verify_archived_switch():
    sequence, source = coordinates(OUT / "1qys.pdb", DEMO_SOURCE_SHA256)
    archive_pdb = OUT / "1qys_0001.pdb"
    other_sequence, expected = coordinates(archive_pdb, DEMO_OUTPUT_SHA256)
    if sequence != other_sequence:
        raise ValueError("Archive changes the fixture residue mask")
    geometry = load_centroid_geometry(
        OUT / "tutorial-geometry-manifest.json", expected_sha256=DEMO_MANIFEST_SHA256
    )
    direct = map_centroid_records(sequence, source, geometry, switch_sidechains=False)
    switched = map_centroid_records(sequence, source, geometry, switch_sidechains=True)
    selected = [(i, a) for i, a in zip(switched.residue_indices, switched.atom_names, strict=True)]
    if set(selected) != {(i, a) for i, row in enumerate(expected) for a in row}:
        raise ValueError("Archived atom mask differs from the canonical centroid model")
    archived = np.array([expected[i][a] for i, a in selected])
    differences = switched.coordinates - archived
    max_axis_error = float(np.max(np.abs(differences)))
    if max_axis_error > 0.0005:
        raise ValueError("Archived switch did not match to PDB coordinate precision")
    reported_vdw = float(
        next(
            line for line in archive_pdb.read_text().splitlines() if line.startswith("pose ")
        ).split()[1]
    )
    archive_pose = import_centroid_pose(
        sequence,
        switched.backbone_coordinates,
        geometry=geometry,
        observed={(i, a): expected[i][a] for i, a in selected if a not in BACKBONE_NAMES},
    )
    checked_vdw = score_centroid_terms(archive_pose, geometry, *load_core_tables())["vdw"]
    if checked_vdw != reported_vdw:
        raise ValueError("The archived zero-overlap VDW check failed")
    direct_center_error = max(
        float(np.linalg.norm(direct.atom_position(i, "CEN") - row["CEN"]))
        for i, row in enumerate(expected)
    )
    return {
        "source_sha256": DEMO_SOURCE_SHA256,
        "archive_sha256": DEMO_OUTPUT_SHA256,
        "geometry_sha256": DEMO_MANIFEST_SHA256,
        "matched_atom_names": dict(Counter(a for _, a in selected)),
        "max_switched_atom_error_angstrom": float(np.max(np.linalg.norm(differences, axis=1))),
        "max_switched_coordinate_error_angstrom": max_axis_error,
        "max_direct_center_error_against_switch_angstrom": direct_center_error,
        "vdw_reported_in_rounded_archive": reported_vdw,
        "vdw_recomputed_on_archived_coordinates": checked_vdw,
    }


def load_fixed_score_inputs():
    return {
        "angular": load_rosetta_helix_strand_table(
            EVIDENCE / "rosetta-secondary-v1/phi.theta.36.HS.resmooth"
        ),
        "register": load_rosetta_strand_register_tables(
            MULTISTRAND / "3.7-phi.theta.36.SS.resmooth", MULTISTRAND / "3.7-rsigma_dot.txt"
        ),
        "cores": load_core_tables(),
        "options": stage_strand_options(),
        "weights": control_weights(),
    }


def score_fixed_centroid(pose, geometry, labels, *, angular, register, cores, options, weights):
    xyz = pose.backbone_coordinates
    radii = np.array([geometry.residue(code).neighbor_radius_angstrom for code in pose.sequence])
    edges = energy_graph(pose.centroid_coordinates, radii)
    terms = score_centroid_terms(pose, geometry, *cores, include_vdw_contacts=True)
    if terms["energy_graph_edges"] != len(edges):
        raise ValueError("Core and secondary scoring graphs disagree")
    terms.update(
        hs_pair=rosetta_centroid_helix_strand(xyz, labels, edges, angular),
        sheet=rosetta_centroid_sheet_from_pose(xyz, labels, edges),
        rsigma=rosetta_centroid_strand_register(xyz, labels, edges, register),
    )
    totals = {}
    for stage, weight in weights.items():
        pair = 0.0
        if stage in options:
            strand = rosetta_centroid_strand_pairs(xyz, labels, edges, register, **options[stage])
            if strand.conflicting_score_tie:
                raise ValueError(f"Unverified strand tie for {stage}")
            pair = strand.score
        active = {**terms, "ss_pair": pair}
        totals[stage] = sum(active[term] * coefficient for term, coefficient in weight.items())
    return {
        "atom_count": len(pose.atom_names),
        "measured_terms": terms,
        "weighted_stage_scores": totals,
    }


def score_native_cartesian():
    pdb = MULTISTRAND / "1UBQ.pdb"
    sequence, residues = coordinates(pdb, PDB_SHA256)
    labels = deposited_labels(pdb, len(sequence))
    geometry = load_centroid_geometry(
        MULTISTRAND / "centroid-geometry-manifest.json", expected_sha256=GEOMETRY_SHA256
    )
    inputs = load_fixed_score_inputs()
    return {
        name: score_fixed_centroid(
            map_centroid_records(sequence, residues, geometry, switch_sidechains=switch),
            geometry,
            labels,
            **inputs,
        )
        for name, switch in (("direct_centroid_import", False), ("switched_sidechain_frame", True))
    }


if __name__ == "__main__":
    write_json(
        OUT / "cartesian-import-audit.json",
        {
            "tutorial_switch": verify_archived_switch(),
            "fixed_1ubq": {
                "pdb_sha256": PDB_SHA256,
                "geometry_sha256": GEOMETRY_SHA256,
                "scores": score_native_cartesian(),
            },
        },
    )
