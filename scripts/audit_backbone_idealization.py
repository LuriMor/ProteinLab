#!/usr/bin/env python3
"""Separate fixed-length/angle, planar omega and carbonyl effects on native reconstruction."""

import argparse
import json
from itertools import product
from math import pi, radians
from pathlib import Path
from statistics import median

import numpy as np
from audit_folding_score import digest, experimental_backbones, project_native, steric_diagnostics
from benchmark_secondary_structure import assign_dssp

from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.geometry import backbone_parameters, build_backbone, dihedral, place_atom
from proteinlab.engine.structural_metrics import kabsch_ca


def bond_geometry(a, b, c):
    left, right = a - b, c - b
    length = np.linalg.norm(right)
    return length, np.arctan2(np.linalg.norm(np.cross(left, right)), np.dot(left, right))


def rebuild(sequence, native, ideal_geometry, planar_omega, planar_oxygen):
    parameters = tuple(backbone_parameters(code) for code in sequence)
    coordinates = np.empty_like(native)
    if ideal_geometry:
        first = parameters[0]
        angle = radians(first.n_ca_c_deg)
        coordinates[0, :3] = (
            (0, 0, 0),
            (first.n_ca, 0, 0),
            (first.n_ca - first.ca_c * np.cos(angle), first.ca_c * np.sin(angle), 0),
        )
    else:
        coordinates[0, :3] = native[0, :3]

    source = native[:, :3].reshape(-1, 3)
    destination = np.empty_like(source)
    destination[:3] = coordinates[0, :3]
    for index in range(3, len(source)):
        a, b, c, d = source[index - 3 : index + 1]
        atom = index % 3
        torsion = dihedral(a, b, c, d)
        if planar_omega and atom == 1:
            torsion = 0.0 if abs(torsion) < pi / 2 else pi
        if ideal_geometry:
            p = parameters[index // 3]
            length, angle = (
                (p.peptide_c_n, p.ca_c_n_deg),
                (p.n_ca, p.c_n_ca_deg),
                (p.ca_c, p.n_ca_c_deg),
            )[atom]
            length_and_angle = (length, radians(angle))
        else:
            length_and_angle = bond_geometry(b, c, d)
        destination[index] = place_atom(*destination[index - 3 : index], *length_and_angle, torsion)
    coordinates[:, :3] = destination.reshape(-1, 3, 3)
    for index, (n, ca, c, o) in enumerate(native):
        p = parameters[index]
        oxygen = dihedral(n, ca, c, o)
        if planar_oxygen:
            oxygen = (
                dihedral(n, ca, c, native[index + 1, 0]) + pi
                if index + 1 < len(sequence)
                else radians(p.terminal_oxygen_deg)
            )
        length_and_angle = (
            (p.c_o, radians(p.ca_c_o_deg)) if ideal_geometry else bond_geometry(ca, c, o)
        )
        coordinates[index, 3] = place_atom(*coordinates[index, :3], *length_and_angle, oxygen)
    return coordinates


def audit_target(construct, source, references, geometry_library=None):
    sequence = construct["sequence"]
    evaluator = MolecularEvaluator(sequence)
    native = list(experimental_backbones(references, construct, source))
    settings = tuple(product((False, True), repeat=3))
    grouped = {"".join(str(int(flag)) for flag in config): [] for config in settings}
    comparison = []
    for original in native:
        rebuilt = [rebuild(sequence, original, *config) for config in settings]
        if not np.allclose(rebuilt[0], original, atol=1e-10, rtol=0):
            raise ValueError("Measured internal coordinates did not round-trip")
        fixed = project_native(sequence, original)
        if not np.allclose(rebuilt[-1], fixed.coordinates, atol=1e-10, rtol=0):
            raise ValueError("Fully idealized result diverges from the standard projection")
        frames = [original, *rebuilt]
        if geometry_library is not None:
            adaptive = build_backbone(sequence, fixed.torsions, geometry=geometry_library)
            frames.append(adaptive.coordinates)
        original_state, *assignments = assign_dssp(np.stack(frames), sequence)
        native_strands = original_state == "E"
        if geometry_library is not None:
            adaptive_state = assignments.pop()
            scores = [evaluator.evaluate(model) for model in (fixed, adaptive)]
            comparison.append(
                {
                    "fixed_score": scores[0].objective.model_dump()
                    if scores[0].objective
                    else None,
                    "fixed_invalid_reason": scores[0].invalid_reason,
                    "cdl_score": scores[1].objective.model_dump() if scores[1].objective else None,
                    "cdl_invalid_reason": scores[1].invalid_reason,
                    "cdl_ca_rmsd_angstrom": kabsch_ca(
                        adaptive.coordinates[:, 1], original[:, 1]
                    ).rmsd_angstrom,
                    "cdl_steric": steric_diagnostics(evaluator, adaptive.coordinates),
                    "cdl_retained_strand_sites": int(
                        np.count_nonzero(native_strands & (adaptive_state == "E"))
                    ),
                    "cdl_assignment": "".join(adaptive_state),
                }
            )
        for model, assignment, rows in zip(rebuilt, assignments, grouped.values(), strict=True):
            steric = steric_diagnostics(evaluator, model)
            rows.append(
                {
                    "ca_rmsd_angstrom": kabsch_ca(model[:, 1], original[:, 1]).rmsd_angstrom,
                    "wca": steric["wca_sum"],
                    "hard_overlaps": steric["hard_backbone_overlaps"],
                    "native_strand_sites": int(native_strands.sum()),
                    "retained_strand_sites": int(
                        np.count_nonzero(native_strands & (assignment == "E"))
                    ),
                }
            )
    return {
        "reference_sha256": source["sha256"],
        "models": grouped,
        "cdl_comparison": comparison,
        "median": {
            name: {key: median(row[key] for row in rows) for key in rows[0]}
            for name, rows in grouped.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="append", nargs=2, type=Path, required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--geometry-library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    geometry = None
    if args.geometry_library is not None:
        from proteinlab.engine.backbone_cdl import load_backbone_cdl

        geometry = load_backbone_cdl(args.geometry_library)
    targets = {}
    for protocol, references in args.cohort:
        provenance = references / "references.json"
        records = json.loads(provenance.read_bytes())
        sources = {row["construct"]: row["experimental"] for row in records}
        for construct in json.loads(protocol.read_bytes())["constructs"]:
            code = construct["id"]
            if code in args.targets:
                if code in targets:
                    parser.error(f"Duplicate target {code}")
                targets[code] = {
                    "protocol_sha256": digest(protocol),
                    "reference_manifest_sha256": digest(provenance),
                    **audit_target(construct, sources[code], references, geometry),
                }
    if set(targets) != set(args.targets):
        parser.error("The supplied cohorts must contain every requested target")
    report = {
        "script_sha256": digest(Path(__file__)),
        "geometry_library_sha256": digest(args.geometry_library) if geometry is not None else None,
        "variant_digits": ("ideal_lengths_and_angles", "planar_omega", "planar_oxygen"),
        "targets": targets,
    }
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
