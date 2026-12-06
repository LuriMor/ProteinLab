"""Score frozen benign backbone archives and fixed controls without sampling."""

import json
from dataclasses import asdict, replace
from math import log, pi, radians
from pathlib import Path
from statistics import median

import numpy as np
from benchmark_sampling import digest, gdt_score, measure, write_json
from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.energy import (
    TERMS,
    MolecularEvaluator,
    rama_probability,
    screened_coulomb,
    wca_repulsion,
)
from proteinlab.engine.geometry import (
    Torsions,
    _frame,
    _place_proxy,
    _template_proxies,
    build_backbone,
    extract_torsions,
    wrap_angle,
)
from proteinlab.engine.ramachandran import category_for
from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.engine.structure import validate_geometry

ROOT = Path(".")
EVIDENCE = ROOT / ".local/evidence"
OUT = EVIDENCE / "scientific-energy-reproduction-v1"
PRIOR = EVIDENCE / "classical-reproduction-v1"
LIBRARY = EVIDENCE / "phase-09/complete-pipeline-v1"
TOOLS = EVIDENCE / "phase-10/prep"
SOURCE = {
    "1VII": (PRIOR / "1VII.pdb", range(41, 77), "development"),
    "1L2Y": (
        EVIDENCE / "phase-10/reference-agreement-v1/1L2Y-experimental.pdb",
        range(1, 21),
        "untuned_transfer",
    ),
}
ATOMS = ("N", "CA", "C", "O")


def read_backbone(path, mask):
    parser = MMCIFParser() if path.suffix == ".mmcif" else PDBParser(PERMISSIVE=False)
    chain = parser.get_structure("source", path)[0]["A"]
    residues = [chain[i] for i in mask]
    assert all(not atom.is_disordered() for r in residues for atom in [r[x] for x in ATOMS])
    sequence = "".join(seq1(r.resname) for r in residues)
    coords = np.asarray([[r[x].coord for x in ATOMS] for r in residues], dtype=np.float64)
    return sequence, coords


def fixed_model(sequence, coordinates, *, nonplanar):
    angles = extract_torsions(coordinates)
    if not nonplanar:
        omega = tuple(
            None if a is None else min((0.0, pi), key=lambda b: abs(wrap_angle(a - b)))
            for a in angles.omega
        )
        angles = Torsions(angles.phi, angles.psi, omega)
    return build_backbone(sequence, angles, trans_omega_limit_degrees=30.0 if nonplanar else None)


def direct_coordinate_model(sequence, coordinates):
    angles = extract_torsions(coordinates)
    metadata = build_backbone(sequence)
    centers, references = [], []
    for code, residue in zip(sequence, coordinates, strict=True):
        frame = _frame(*residue[:3])
        center, cb = _template_proxies(code)
        centers.append(_place_proxy(center, frame, residue[1]))
        references.append(_place_proxy(cb, frame, residue[1]))
    coordinates.setflags(write=False)
    return replace(
        metadata,
        torsions=angles,
        coordinates=coordinates,
        sidechain_centers=tuple(centers),
        cb_references=tuple(references),
        trans_omega_limit_degrees=30.0,
    )


def diagnostic_charge_pairs(scorer, model, objective):
    centers = scorer._centers(model)
    points = np.vstack(
        (model.coordinates[0, 0], model.coordinates[-1, 3], centers[scorer._charge_sidechains])
    )
    labels = (
        "N-terminal N",
        "C-terminal O",
        *(f"{model.sequence[i]}{i + 1} center" for i in scorer._charge_sidechains),
    )
    distances = np.linalg.norm(points[scorer._charge_i] - points[scorer._charge_j], axis=1)
    pair_energies = screened_coulomb(scorer._charge_products, distances, scorer.electrostatics)
    assert np.isclose(pair_energies.sum(), objective.raw_components["electrostatic"])
    return [
        {
            "first": labels[scorer._charge_i[i]],
            "second": labels[scorer._charge_j[i]],
            "distance_angstrom": float(distances[i]),
            "charge_product_e2": float(scorer._charge_products[i]),
            "energy_reduced": float(pair_energies[i] / scorer.electrostatics.rt_kcal_per_mole),
        }
        for i in np.argsort(-np.abs(pair_energies), kind="stable")[:5]
    ]


def diagnostic_torsion_sites(scorer, model, objective):
    rows = []
    for i, (phi, psi, omega) in enumerate(
        zip(model.torsions.phi, model.torsions.psi, model.torsions.omega, strict=True)
    ):
        category = category_for(model.sequence, i, omega)
        if category is not None and phi is not None and psi is not None:
            probability = rama_probability(category, phi, psi, scorer.data)
            peak = float(scorer.data.rama_probabilities[category.value].max())
            rows.append(
                {
                    "position": f"{model.sequence[i]}{i + 1}",
                    "category": category.value,
                    "penalty": -log(probability / peak),
                }
            )
    assert np.isclose(sum(row["penalty"] for row in rows), objective.raw_components["torsion"])
    return sorted(rows, key=lambda row: -row["penalty"])[:8]


def evaluate(scorer, name, kind, model, reference, *, source_sha=None, build_delta=None):
    result = scorer.evaluate(model)
    geometry = validate_geometry(model)
    ca = model.coordinates[:, 1]
    tm = _tm_score_ca(ca, reference, len(ca), TOOLS / "USalign").score
    gdt = gdt_score(ca, reference, TOOLS / "TMscore")
    row = {
        "name": name,
        "kind": kind,
        "source_sha256": source_sha,
        "maximum_coordinate_rebuild_delta_angstrom": build_delta,
        "valid_stock_geometry": geometry.valid,
        "validity": asdict(geometry),
        "score": result.objective.model_dump(mode="json") if result.objective is not None else None,
        "rejection": result.invalid_reason,
        "metrics": measure(model.sequence, ca, reference, tm, gdt),
    }
    if result.objective is not None:
        row["largest_charge_pair_magnitudes"] = diagnostic_charge_pairs(
            scorer, model, result.objective
        )
        row["highest_torsion_penalties"] = diagnostic_torsion_sites(scorer, model, result.objective)
        flat = model.coordinates.reshape(-1, 3)
        first, second = scorer._steric_i, scorer._steric_j
        distance = np.linalg.norm(flat[first] - flat[second], axis=1)
        steric = wca_repulsion(distance, scorer._steric_min)
        assert np.isclose(steric.sum(), result.objective.raw_components["steric"])
        numeric = np.argsort(-steric, kind="stable")[:8]
        row["highest_steric_pairs"] = [
            {
                "first": f"{model.sequence[first[k] // 4]}{first[k] // 4 + 1}:{ATOMS[first[k] % 4]}",
                "second": f"{model.sequence[second[k] // 4]}{second[k] // 4 + 1}:{ATOMS[second[k] % 4]}",
                "distance_angstrom": float(distance[k]),
                "sigma_angstrom": float(scorer._steric_min[k]),
                "penalty": float(steric[k]),
            }
            for k in numeric
            if steric[k] > 0
        ]
    return row


def aggregate(rows):
    archive = [
        row
        for row in rows
        if row["kind"] in ("phase09_archive", "capacity_archive") and row["score"] is not None
    ]
    best_tm = max(archive, key=lambda row: row["metrics"]["tm_score"])
    selected = min(archive, key=lambda row: row["score"]["total"])
    compact = min(archive, key=lambda row: row["metrics"]["ca_rg_angstrom"])
    scores = [row["score"]["total"] for row in archive]
    accuracy = [row["metrics"]["tm_score"] for row in archive]
    columns = {
        term: [row["score"]["weighted_components"][term] for row in archive] for term in TERMS
    }
    return {
        "number_of_valid_archive_rows": len(archive),
        "best_experimental_model": best_tm["name"],
        "best_stock_energy_model": selected["name"],
        "most_compact_valid_archive_model": compact["name"],
        "total_energy_tm_pearson": float(np.corrcoef(scores, accuracy)[0, 1]),
        "term_tm_pearson": {
            term: float(np.corrcoef(values, accuracy)[0, 1]) if np.ptp(values) > 0 else None
            for term, values in columns.items()
        },
        "median_weighted_term_in_archive": {
            term: median(values) for term, values in columns.items()
        },
        "native_derived_control_minus_archive_term_median": {
            row["name"]: {
                term: row["score"]["weighted_components"][term] - median(values)
                for term, values in columns.items()
            }
            for row in rows
            if row["kind"] == "native_torsions" and row["score"] is not None
        },
    }


def main():
    capacity = PRIOR / "villin-capacity"
    cap = json.loads((capacity / "sealed.json").read_text())
    by_target = {}
    for target, (native_path, mask, role) in SOURCE.items():
        sequence, original = read_backbone(native_path, mask)
        ref = original[:, 1]
        scorer = MolecularEvaluator(sequence)
        source = digest(native_path)
        rows = []
        direct = direct_coordinate_model(sequence, original.copy())
        rows.append(
            evaluate(
                scorer, "experimental_first_model", "experimental", direct, ref, source_sha=source
            )
        )
        for nonplanar in (False, True):
            model = fixed_model(sequence, original, nonplanar=nonplanar)
            label = "torsion_preserving" if nonplanar else "planar_omega"
            rows.append(evaluate(scorer, label, "native_torsions", model, ref, source_sha=source))
        scaffold = build_backbone(sequence)
        extended = Torsions(
            (None, *((radians(-150),) * (len(sequence) - 1))),
            (*((radians(150),) * (len(sequence) - 1)), None),
            scaffold.torsions.omega,
        )
        rows.append(
            evaluate(scorer, "extended_angles", "extended", build_backbone(sequence, extended), ref)
        )
        distorted = original.copy()
        distorted[5, 0, 0] += 0.5
        rows.append(
            evaluate(
                scorer,
                "native_N6_shift_half_angstrom",
                "distorted",
                direct_coordinate_model(sequence, distorted),
                ref,
            )
        )
        for folder in sorted(LIBRARY.glob(target + "-*")):
            path = folder / "backbone.mmcif"
            actual_sequence, xyz = read_backbone(path, range(1, len(sequence) + 1))
            assert actual_sequence == sequence
            model = fixed_model(sequence, xyz, nonplanar=False)
            delta = float(np.max(np.abs(model.coordinates - xyz)))
            assert delta < 0.01, (folder, delta)
            rows.append(
                evaluate(
                    scorer,
                    folder.name,
                    "phase09_archive",
                    model,
                    ref,
                    source_sha=digest(path),
                    build_delta=delta,
                )
            )
        if target == "1VII":
            assert cap["construct"]["sequence"] == sequence
            for entry in cap["rows"]:
                name = f"{entry['arm']}-{entry['seed']}"
                path = capacity / f"{name}.npz"
                checksum = digest(path)
                assert checksum == entry["arrays_sha256"]
                with np.load(path, allow_pickle=False) as saved:
                    xyz = saved["selected"]
                model = fixed_model(sequence, xyz, nonplanar=False)
                delta = float(np.max(np.abs(model.coordinates - xyz)))
                assert delta < 1e-9
                row = evaluate(
                    scorer,
                    name,
                    "capacity_archive",
                    model,
                    ref,
                    source_sha=checksum,
                    build_delta=delta,
                )
                assert np.isclose(row["score"]["total"], entry["selected_score"], atol=1e-8)
                rows.append(row)
        by_target[target] = {
            "role": role,
            "reference_sha256": source,
            "summary": aggregate(rows),
            "rows": rows,
        }
    write_json(
        OUT / "stock-energy-audit.json",
        {
            "scope": "Fixed experimental and archived coordinates, no search or weight adjustment",
            "tools": {name: digest(TOOLS / name) for name in ("USalign", "TMscore")},
            "targets": by_target,
        },
    )


if __name__ == "__main__":
    main()
