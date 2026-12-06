"""Source-parameterized classic centroid subterm replay on frozen Trp-cage poses."""

import argparse
from collections import deque
from dataclasses import asdict

import numpy as np
from audit_classical_energy import EVIDENCE, LIBRARY, OUT, PRIOR, SOURCE, TOOLS, read_backbone
from benchmark_sampling import digest, gdt_score, measure, write_json

from proteinlab.engine.geometry import extract_torsions
from proteinlab.engine.rosetta_cenpack import load_rosetta_cenpack_table, rosetta_centroid_cenpack
from proteinlab.engine.rosetta_centroid import (
    ROSETTA_SCORE0_VDW_WEIGHT,
    load_rosetta_centroid_bump_table,
    rosetta_centroid_rg,
    rosetta_centroid_vdw,
)
from proteinlab.engine.rosetta_centroid_environment import (
    load_rosetta_centroid_environment_tables,
    rosetta_centroid_environment_scores,
    rosetta_centroid_neighbor_counts,
)
from proteinlab.engine.rosetta_centroid_pair import (
    load_rosetta_centroid_pair_table,
    rosetta_centroid_pair,
)
from proteinlab.engine.rosetta_centroid_secondary import (
    load_rosetta_helix_strand_table,
    rosetta_centroid_helix_strand,
    rosetta_centroid_sheet_from_pose,
)
from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.research.rosetta_centroid_geometry import (
    build_centroid_pose,
    load_centroid_geometry,
)

MANIFEST = (
    EVIDENCE / "scientific-folding/rosetta37-centroid-geometry-v1/centroid-geometry-manifest.json"
)
TABLES = OUT / "centroid-tables"
# Synthetic labels exercise helix–strand contacts on the fixed Trp-cage poses.
CONTROL_LABELS = "HHHHHHHHHLLLEEEELLLL"
STAGE_WEIGHT_HASHES = {
    "score0": "f5978785595de7a84bbd846e57d5c5b863f8028d22d9b7bd12efc6b0eeb02419",
    "score1": "4821ce632cbabc9daea121ee222c734cee829d81807d5a56758aeda5f0a11c56",
    "score2": "12c420d51ab52c8d646fa514ac6133190bb756f1562c33e6caf408e941ca57d5",
    "score5": "f445595c5b4a019c80b9533c21b776a73dec1b2da957d63ac0d583f29530163e",
    "score3": "6e60d9330c8c60b753f0822e8f903ebc0b744e90ac82b4ff5b31341fd971a63a",
}


def connection_depths(residue, connection):
    neighbors = {atom.name: [] for atom in residue.atoms}
    for first, second in residue.bonds:
        neighbors[first].append(second)
        neighbors[second].append(first)
    distance = {connection: 0}
    queue = deque((connection,))
    while queue:
        current = queue.popleft()
        for atom in neighbors[current]:
            if atom not in distance:
                distance[atom] = distance[current] + 1
                queue.append(atom)
    return np.array([distance[atom.name] for atom in residue.atoms])


def score_centroid_terms(
    pose,
    geometry,
    bump,
    env_table,
    pair_table,
    pack_table,
    *,
    hs_table=None,
    include_vdw_contacts=False,
):
    residues = tuple(geometry.residue(code) for code in pose.sequence)
    indices = np.array([bump.atom_types.index(atom) for atom in pose.atom_types])
    count = len(residues)
    first, second = np.triu_indices(count, 1)
    nbr = np.array([pose.atom_position(i, r.neighbor_atom) for i, r in enumerate(residues)])
    cend2 = np.sum((nbr[first] - nbr[second]) ** 2, axis=1)
    radii = np.array([r.neighbor_radius_angstrom for r in residues])
    in_graph = cend2 < (radii[first] + 6.0 + radii[second]) ** 2
    edge_i, edge_j, edge_d2 = first[in_graph], second[in_graph], cend2[in_graph]
    edges = list(zip(edge_i.tolist(), edge_j.tolist(), edge_d2.tolist(), strict=True))
    if np.any((cend2 <= 145.2) & ~in_graph):
        raise ValueError("A CEN pair within the environment support lies outside the energy graph")
    env = rosetta_centroid_environment_scores(
        pose.sequence, rosetta_centroid_neighbor_counts(count, edges), env_table
    )
    pair_terms = [(pose.sequence[i], pose.sequence[j], j - i, d2) for i, j, d2 in edges]
    rg = rosetta_centroid_rg(nbr)
    pack = rosetta_centroid_cenpack(edge_d2, edge_j - edge_i, pack_table)
    pair = rosetta_centroid_pair(pair_terms, pair_table)

    owners = np.asarray(pose.residue_indices)
    sites = tuple(np.flatnonzero(owners == i) for i in range(count))
    lower = [connection_depths(r, r.lower_connect) for r in residues]
    upper = [connection_depths(r, r.upper_connect) for r in residues]
    vdw = 0.0
    minimum = []
    clashes = []
    for in_edge, i, j in zip(in_graph, first, second, strict=True):
        a, b = sites[i], sites[j]
        distances = np.sum((pose.coordinates[a, None] - pose.coordinates[b]) ** 2, axis=2)
        thresholds = bump.squared_thresholds[np.ix_(indices[a], indices[b])]
        # VDW_Energy uses CP_CROSSOVER_4 and discards partial path-length-four
        # weights for directly connected residues. Other pairs are all counted.
        if j == i + 1:
            eligible = upper[i][:, None] + 1 + lower[j] > 4
            distances, thresholds = distances[eligible], thresholds[eligible]
            if include_vdw_contacts:
                atom_rows, atom_cols = np.nonzero(eligible)
        else:
            distances, thresholds = distances.ravel(), thresholds.ravel()
            if include_vdw_contacts:
                atom_rows, atom_cols = np.unravel_index(np.arange(len(distances)), (len(a), len(b)))
        if in_edge:
            vdw += rosetta_centroid_vdw(distances, thresholds)
            found = thresholds > 0
            if np.any(found):
                minimum.append(float(np.sqrt((distances[found] / thresholds[found]).min())))
            if include_vdw_contacts:
                for k in np.flatnonzero(distances < thresholds):
                    clashes.append(
                        {
                            "residue_numbers": [int(i + 1), int(j + 1)],
                            "atoms": [
                                pose.atom_names[a[atom_rows[k]]],
                                pose.atom_names[b[atom_cols[k]]],
                            ],
                            "distance_angstrom": float(np.sqrt(distances[k])),
                            "bump_distance_angstrom": float(np.sqrt(thresholds[k])),
                            "vdw": rosetta_centroid_vdw(
                                distances[k : k + 1], thresholds[k : k + 1]
                            ),
                        }
                    )
        elif np.any(distances < thresholds):
            raise ValueError("An atom pair with VDW overlap lies outside the source energy graph")
    terms = {
        **asdict(env),
        "pair": pair,
        "cenpack": pack,
        "rg": rg,
        "vdw": vdw,
        "score0": ROSETTA_SCORE0_VDW_WEIGHT * vdw,
        "energy_graph_edges": len(edges),
        "minimum_distance_to_bump_ratio": min(minimum, default=None),
    }
    if include_vdw_contacts:
        if abs(sum(row["vdw"] for row in clashes) - vdw) > 1e-10:
            raise ValueError("Atom-pair ledger disagrees with the residue-pair VDW sum")
        terms["vdw_overlap_count"] = len(clashes)
        terms["largest_vdw_contributions"] = sorted(clashes, key=lambda row: -row["vdw"])[:10]
    if hs_table is not None:
        strand = CONTROL_LABELS.strip("HL")
        if len(strand) < 2 or set(strand) != {"E"}:
            raise ValueError("This score control must contain exactly one strand")
        terms.update(
            hs_pair=rosetta_centroid_helix_strand(
                pose.backbone_coordinates,
                CONTROL_LABELS,
                zip(edge_i, edge_j, strict=True),
                hs_table,
            ),
            # Both strand terms require dimers in different strands.
            ss_pair=0.0,
            rsigma=0.0,
            sheet=rosetta_centroid_sheet_from_pose(
                pose.backbone_coordinates, CONTROL_LABELS, zip(edge_i, edge_j, strict=True)
            ),
        )
    return terms


def read_control_weight_file(stage):
    path = TABLES / f"{stage}.wts"
    if digest(path) != STAGE_WEIGHT_HASHES[stage]:
        raise ValueError(f"Unexpected classic weight file: {path}")
    return path.read_text().splitlines()


def control_weights():
    weights = {}
    for stage in STAGE_WEIGHT_HASHES:
        weights[stage] = {
            fields[0]: float(fields[1])
            for line in read_control_weight_file(stage)
            if (fields := line.split())
            and fields[0] != "STRAND_STRAND_WEIGHTS"
            and not line.startswith("#")
        }
    return weights


def load_core_tables():
    properties = PRIOR / "rosetta3.7-centroid-atom_properties.txt"
    if digest(properties) != "1a646c21c3c92760a5df4d202683d897fbe26826162b50a281bd568ed218799e":
        raise ValueError("Unexpected Rosetta centroid atom-type file")
    bump = load_rosetta_centroid_bump_table(
        PRIOR / "rosetta3.7-centroid-atom_vdw.txt",
        tuple(
            row.split()[0]
            for line in properties.read_text().splitlines()[1:]
            if (row := line.split("#", 1)[0].strip())
        ),
        expected_sha256="380353c741012a96adbd6a0257216a56e40c1c55a4ac5630b6cd4964aa4a9070",
    )
    env_table = load_rosetta_centroid_environment_tables(
        TABLES / "env_log.txt", TABLES / "cbeta_den.txt"
    )
    pair_table = load_rosetta_centroid_pair_table(TABLES / "pair_log.txt")
    pack_table = load_rosetta_cenpack_table(TABLES / "cenpack_log.txt")
    return bump, env_table, pair_table, pack_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-strand-control", action="store_true")
    args = parser.parse_args()
    target = "1L2Y"
    native, mask, _ = SOURCE[target]
    sequence, experimental = read_backbone(native, mask)
    ref = experimental[:, 1]
    geometry = load_centroid_geometry(
        MANIFEST,
        expected_sha256="361ba0c13f4dd7a4e81ecda7d9a08c7a73d8cc4534ecd5fc6a5a3142d95b307f",
    )
    core_tables = load_core_tables()
    hs_table = None
    stage_weights = {}
    if args.single_strand_control:
        hs_table = load_rosetta_helix_strand_table(TABLES / "phi.theta.36.HS.resmooth")
        stage_weights = control_weights()
    inputs = [
        ("extended", None, None),
        ("experimental_torsions", extract_torsions(experimental), native),
    ]
    for directory in sorted(LIBRARY.glob(target + "-*")):
        source = directory / "backbone.mmcif"
        found, coordinates = read_backbone(source, range(1, len(sequence) + 1))
        if found != sequence:
            raise ValueError(f"Archive sequence changed: {source}")
        inputs.append((directory.name, extract_torsions(coordinates), source))
    rows = {}
    for name, torsions, source in inputs:
        pose = build_centroid_pose(sequence, torsions, geometry=geometry)
        terms = score_centroid_terms(pose, geometry, *core_tables, hs_table=hs_table)
        terms.update(
            {
                stage: sum(terms[key] * weight for key, weight in weights.items())
                for stage, weights in stage_weights.items()
            }
        )
        ca = pose.backbone_coordinates[:, 1]
        tm = _tm_score_ca(ca, ref, len(sequence), TOOLS / "USalign").score
        rows[name] = {
            "input_sha256": digest(source) if source else None,
            "atoms": len(pose.atom_names),
            "measured_terms": terms,
            "experimental_agreement": measure(
                sequence, ca, ref, tm, gdt_score(ca, ref, TOOLS / "TMscore")
            ),
        }
    archive = {name: row for name, row in rows.items() if name.startswith(target)}
    best_generated = max(
        archive, key=lambda name: archive[name]["experimental_agreement"]["tm_score"]
    )
    summary = {}
    selected_terms = ("score0", "env", "cbeta", "pair", "cenpack", "rg")
    if args.single_strand_control:
        selected_terms += ("hs_pair", "score1", "score2", "score5", "score3")
    for key in selected_terms:
        selected = min(archive, key=lambda name: archive[name]["measured_terms"][key])
        term = [row["measured_terms"][key] for row in archive.values()]
        tm = [row["experimental_agreement"]["tm_score"] for row in archive.values()]
        summary[key] = {
            "archive_selected": selected,
            "archive_selected_tm": archive[selected]["experimental_agreement"]["tm_score"],
            "experimental_rebuild_outscored_by": sum(
                x < rows["experimental_torsions"]["measured_terms"][key] for x in term
            ),
            "archive_term_tm_pearson": float(np.corrcoef(term, tm)[0, 1]) if np.ptp(term) else None,
        }
    write_json(
        OUT
        / (
            "trpcage-single-strand-stage-audit.json"
            if args.single_strand_control
            else "trpcage-centroid-audit.json"
        ),
        {
            "target": target,
            "scope": "Source-derived pose and individual score terms; executable-backed pose parity pending",
            "reference_sha256": digest(native),
            "geometry_manifest_sha256": digest(MANIFEST),
            "parameter_hashes": {
                path.name: digest(path)
                for path in sorted(TABLES.glob("*"))
                if args.single_strand_control or path.name != "phi.theta.36.HS.resmooth"
            },
            "best_archived_by_tm": {
                "name": best_generated,
                "tm_score": archive[best_generated]["experimental_agreement"]["tm_score"],
            },
            "summary": summary,
            "rows": rows,
            **(
                {"synthetic_secondary_labels": CONTROL_LABELS} if args.single_strand_control else {}
            ),
        },
    )


if __name__ == "__main__":
    main()
