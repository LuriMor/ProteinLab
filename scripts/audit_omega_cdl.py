#!/usr/bin/env python3
"""Compare published omega-CDL mean angles in diagnostic native reconstructions."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from math import degrees, fsum, isfinite, pi, radians
from pathlib import Path
from statistics import mean, median

import mdtraj
import numpy as np
from audit_backbone_idealization import bond_geometry, rebuild
from audit_folding_score import digest, experimental_backbones, steric_diagnostics
from benchmark_secondary_structure import assign_dssp

from proteinlab.engine.backbone_cdl import load_backbone_cdl
from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.geometry import (
    backbone_parameters,
    build_backbone,
    dihedral,
    extract_torsions,
    place_atom,
)
from proteinlab.engine.structural_metrics import kabsch_ca

SOURCE_URL = (
    "https://dunbrack.fccc.edu/omega/omegaCDL_OmegaBetweenAsPhi1Psi0_KernRegr_v1.3.1_Aug12-2011.txt"
)
SOURCE_SHA256 = "edf5351a58cad71fc81a5b9f797ce15a148e51554d69ffc66c76d008b35d3ee7"
CLASSES = ("Gly", "Pro", "IleVal", "NonPGIV")
CONTEXTS = tuple(
    f"{group}_{suffix}" for group in (*CLASSES, "All") for suffix in ("nonxpro", "xpro")
)
GRID = tuple(range(-180, 180, 10))
OMEGA_POLICIES = ("measured", "planar", "omega_cdl")


def read_table(path):
    if digest(path) != SOURCE_SHA256:
        raise ValueError("Omega CDL payload differs from the pinned author v1.3.1 file")
    text = path.read_text()
    if "@ Version 1.3.1" not in text or "@ Format 1.0" not in text:
        raise ValueError("Unsupported Omega CDL version or format")
    groups = {name: {} for name in ("All", *CONTEXTS)}
    for line in text.splitlines():
        if not line.strip() or line.startswith(("#", "@")):
            continue
        group, phi, psi, method, count, omega, sigma = line.split()
        key = (int(phi), int(psi))
        value, sd = float(omega), float(sigma)
        if (
            group not in groups
            or key in groups[group]
            or method not in ("B", "I")
            or int(count) < 3
            or not (isfinite(value) and 90 < value < 270)
            or not (isfinite(sd) and sd > 0)
        ):
            raise ValueError("Invalid or duplicate Omega CDL record")
        groups[group][key] = (value, method)
    expected = {(phi, psi) for phi in GRID for psi in GRID}
    if any(set(rows) != expected for rows in groups.values()):
        raise ValueError("Incomplete Omega CDL context grid")
    return groups


def context(previous, current):
    group = (
        "Gly"
        if previous == "G"
        else "Pro"
        if previous == "P"
        else ("IleVal" if previous in "IV" else "NonPGIV")
    )
    return f"{group}_{'xpro' if current == 'P' else 'nonxpro'}"


def interpolation_axis(angle):
    center, fraction = divmod((degrees(angle) + 180) % 360, 10)
    lo = int(center) % len(GRID)
    weight = fraction / 10
    return ((GRID[lo], 1 - weight), (GRID[(lo + 1) % len(GRID)], weight))


def interpolate(group, phi, psi):
    corners = [
        (group[x, y], fx * fy)
        for x, fx in interpolation_axis(phi)
        for y, fy in interpolation_axis(psi)
        if fx * fy > 0
    ]
    estimate = fsum(value * weight for (value, _), weight in corners)
    methods = {method for (_, method), _ in corners}
    support = next(iter(methods)) if len(methods) == 1 else "mixed"
    return radians(estimate), support


def select_omegas(source, torsions, sequence):
    planar = [None]
    predicted = [None]
    provenance = []
    for index, measured in enumerate(torsions.omega[1:], start=1):
        phi, psi = torsions.phi[index], torsions.psi[index - 1]
        assert phi is not None and psi is not None and measured is not None
        group = context(sequence[index - 1], sequence[index])
        trans = abs(measured) >= pi / 2
        flat = pi if trans else 0.0
        omega, mode = interpolate(source[group], phi, psi) if trans else (0.0, "cis-planar")
        planar.append(flat)
        predicted.append(omega)
        provenance.append(
            {
                "residue_index": index,
                "group": group if trans else None,
                "support": mode,
                "phi_degrees": degrees(phi),
                "previous_psi_degrees": degrees(psi),
                "measured_omega_degrees": degrees(measured),
                "planar_signed_error_degrees": degrees((flat - measured + pi) % (2 * pi) - pi),
                "omega_cdl_degrees": degrees(omega),
                "omega_cdl_signed_error_degrees": degrees((omega - measured + pi) % (2 * pi) - pi),
            }
        )
    return (torsions.omega, tuple(planar), tuple(predicted)), provenance


def rebuild_with_omega(native, torsions, omega, params, first_residue):
    """Rebuild only the diagnostic coordinates, with no production model or score object."""
    source = native[:, :3].reshape(-1, 3)
    destination = np.empty_like(source)
    destination[:3] = first_residue
    for pos in range(3, len(source)):
        residue, atom = divmod(pos, 3)
        b, c, d = source[pos - 2 : pos + 1]
        angle = (torsions.psi[residue - 1], omega[residue], torsions.phi[residue])[atom]
        assert angle is not None
        if params is None:
            length, valence = bond_geometry(b, c, d)
        else:
            p = params[residue]
            length, degrees_valence = (
                (p.peptide_c_n, p.ca_c_n_deg),
                (p.n_ca, p.c_n_ca_deg),
                (p.ca_c, p.n_ca_c_deg),
            )[atom]
            valence = radians(degrees_valence)
        destination[pos] = place_atom(*destination[pos - 3 : pos], length, valence, angle)
    frames = np.empty_like(native)
    frames[:, :3] = destination.reshape(-1, 3, 3)
    for i, (n, ca, c, o) in enumerate(native):
        if params is None:
            length, valence = bond_geometry(ca, c, o)
            oxygen = dihedral(n, ca, c, o)
        else:
            p = params[i]
            length, valence = p.c_o, radians(p.ca_c_o_deg)
            psi = torsions.psi[i]
            oxygen = radians(p.terminal_oxygen_deg) if psi is None else psi + pi
        frames[i, 3] = place_atom(*frames[i, :3], length, valence, oxygen)
    return frames


def measure(model, native, evaluator, assignment, native_assignment):
    steric = steric_diagnostics(evaluator, model)
    native_beta = native_assignment == "E"
    return {
        "ca_rmsd_angstrom": kabsch_ca(model[:, 1], native[:, 1]).rmsd_angstrom,
        "backbone_rmsd_angstrom": kabsch_ca(
            model.reshape(-1, 3), native.reshape(-1, 3)
        ).rmsd_angstrom,
        "steric_wca": steric["wca_sum"],
        "hard_backbone_overlaps": steric["hard_backbone_overlaps"],
        "hard_backbone_overlap": bool(steric["hard_backbone_overlaps"]),
        "dssp": "".join(assignment),
        "dssp_q3": float(np.mean(assignment == native_assignment)),
        "native_beta_sites": int(native_beta.sum()),
        "retained_native_beta_sites": int(np.count_nonzero(native_beta & (assignment == "E"))),
    }


def omega_error_summary(sites, angles):
    errors = [site[f"{angles}_signed_error_degrees"] for site in sites]
    return {
        "peptide_bonds": len(errors),
        "bias_degrees": mean(errors) if errors else None,
        "mae_degrees": mean(map(abs, errors)) if errors else None,
        "rmse_degrees": float(np.sqrt(mean(e**2 for e in errors))) if errors else None,
    }


def aggregate(rows):
    return {
        "models": len(rows),
        "models_with_hard_overlap": sum(row["hard_backbone_overlap"] for row in rows),
        "hard_overlap_total": sum(row["hard_backbone_overlaps"] for row in rows),
        "median_ca_rmsd_angstrom": median(row["ca_rmsd_angstrom"] for row in rows),
        "median_backbone_rmsd_angstrom": median(row["backbone_rmsd_angstrom"] for row in rows),
        "median_steric_wca": median(row["steric_wca"] for row in rows),
        "mean_dssp_q3": mean(row["dssp_q3"] for row in rows),
        "retained_native_beta_sites": sum(row["retained_native_beta_sites"] for row in rows),
        "native_beta_sites": sum(row["native_beta_sites"] for row in rows),
    }


def audit_target(construct, source, references, omega_cdl, geometry_library):
    seq = construct["sequence"]
    evaluator = MolecularEvaluator(seq)
    fixed = tuple(backbone_parameters(code) for code in seq)
    results = []
    for index, native in enumerate(experimental_backbones(references, construct, source), start=1):
        torsions = extract_torsions(native)
        omega, sites = select_omegas(omega_cdl, torsions, seq)
        planar = replace(torsions, omega=omega[1])
        reference_fixed = build_backbone(seq, planar)
        settings = {
            "measured_geometry": (None, native[0, :3]),
            "fixed_geometry": (fixed, reference_fixed.coordinates[0, :3]),
        }
        if geometry_library is not None:
            reference_cdl = build_backbone(seq, planar, geometry=geometry_library)
            settings["cdl_geometry"] = (
                geometry_library.parameters(seq, planar),
                reference_cdl.coordinates[0, :3],
            )
        models = {
            f"{geometry}/{policy}": rebuild_with_omega(native, torsions, values, params, first)
            for geometry, (params, first) in settings.items()
            for policy, values in zip(OMEGA_POLICIES, omega, strict=True)
        }
        expected = {
            "measured_geometry/measured": native,
            "measured_geometry/planar": rebuild(seq, native, False, True, False),
            "fixed_geometry/planar": reference_fixed.coordinates,
        }
        if geometry_library is not None:
            expected["cdl_geometry/planar"] = reference_cdl.coordinates
        for name, control in expected.items():
            np.testing.assert_allclose(models[name], control, atol=1e-10, rtol=0)
        assignments = assign_dssp(np.stack([native, *models.values()]), seq)
        results.append(
            {
                "model_ordinal": index,
                "native_dssp": "".join(assignments[0]),
                "peptides": sites,
                "variants": {
                    name: measure(model, native, evaluator, dssp, assignments[0])
                    for (name, model), dssp in zip(models.items(), assignments[1:], strict=True)
                },
            }
        )
    sites = [site for row in results for site in row["peptides"]]
    trans = [site for site in sites if site["support"] != "cis-planar"]
    return {
        "reference_sha256": source["sha256"],
        "sequence": seq,
        "models": results,
        "summary": {
            "omega_support": dict(Counter(site["support"] for site in sites)),
            "trans_omega_agreement": {
                name: omega_error_summary(trans, name) for name in ("planar", "omega_cdl")
            },
            "variants": {
                name: aggregate([row["variants"][name] for row in results])
                for name in results[0]["variants"]
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        action="append",
        nargs=2,
        type=Path,
        required=True,
        metavar=("PROTOCOL", "REFERENCE_DIRECTORY"),
    )
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--omega-source", type=Path, required=True)
    parser.add_argument("--geometry-library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    omega_cdl = read_table(args.omega_source)
    geometry_library = load_backbone_cdl(args.geometry_library) if args.geometry_library else None
    records = {}
    for protocol, references in args.cohort:
        provenance = references / "references.json"
        sources = {
            row["construct"]: row["experimental"] for row in json.loads(provenance.read_text())
        }
        for construct in json.loads(protocol.read_text())["constructs"]:
            code = construct["id"]
            if code not in args.targets:
                continue
            if code in records:
                parser.error(f"Duplicate target {code}")
            records[code] = {
                "protocol_sha256": digest(protocol),
                "reference_manifest_sha256": digest(provenance),
                **audit_target(construct, sources[code], references, omega_cdl, geometry_library),
            }
            print(code, len(records[code]["models"]), flush=True)
    if set(records) != set(args.targets):
        parser.error("The supplied cohorts must contain every requested target")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(
            {
                "protocol": "native-start-omega-cdl-v1",
                "script_sha256": digest(Path(__file__)),
                "omega_source_url": SOURCE_URL,
                "omega_source_sha256": SOURCE_SHA256,
                "geometry_library_sha256": digest(args.geometry_library)
                if geometry_library
                else None,
                "mdtraj_version": mdtraj.__version__,
                "source_table_groups": {
                    name: dict(Counter(method for _, method in group.values()))
                    for name, group in omega_cdl.items()
                },
                "targets": records,
            },
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")


if __name__ == "__main__":
    main()
