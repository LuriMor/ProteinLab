#!/usr/bin/env python3
"""Distinguish missing local backbone shapes from sequence-only fragment ranking."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
from benchmark_secondary_structure import read_backbone

from proteinlab.engine.fragment_library import fragment_placements, load_fragment_library
from proteinlab.engine.geometry import build_backbone, extract_torsions
from proteinlab.engine.moves import seed_trans_proline
from proteinlab.engine.structural_metrics import kabsch_ca


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def angular_errors(donors, sequence, phi, psi):
    """Joint circular RMS of internal φ/ψ, with Pro φ and local termini held out."""
    active_phi = np.asarray([index > 0 and code != "P" for index, code in enumerate(sequence)])
    active_psi = np.arange(len(sequence)) < len(sequence) - 1
    delta = np.concatenate(
        (donors[:, 0, active_phi] - phi[active_phi], donors[:, 1, active_psi] - psi[active_psi]),
        axis=1,
    )
    circular = np.arctan2(np.sin(delta), np.cos(delta))
    return np.degrees(np.sqrt(np.mean(circular**2, axis=1)))


def donor_model(segment, fragment):
    initial = seed_trans_proline(segment, build_backbone(segment).torsions)
    phi = tuple(
        initial.phi[i] if not i or code == "P" else fragment.phi_radians[i]
        for i, code in enumerate(segment)
    )
    psi = (*fragment.psi_radians[:-1], None)
    return build_backbone(segment, replace(initial, phi=phi, psi=psi))


def ca_error(segment, fragment, target_ca):
    model = donor_model(segment, fragment)
    fit = kabsch_ca(model.coordinates[:, 1], target_ca)
    return fit.rmsd_angstrom if fit is not None else None


def measure_target(target, coordinates, library):
    sequence = target["sequence"]
    angles = extract_torsions(coordinates)
    phi, psi = np.asarray(angles.phi, dtype=float), np.asarray(angles.psi, dtype=float)
    windows, source_groups = defaultdict(list), defaultdict(list)
    for placement in fragment_placements(sequence, library):
        length = len(library.fragments[placement.fragment_index].sequence)
        if length >= 3:
            windows[length, placement.start].append(placement.fragment_index)
    for index, fragment in enumerate(library.fragments):
        source_groups[len(fragment.sequence)].append(index)
    tables = {
        length: np.asarray(
            [(library.fragments[i].phi_radians, library.fragments[i].psi_radians) for i in indexes]
        )
        for length, indexes in source_groups.items()
    }
    indexes_by_length = {
        length: {fragment: row for row, fragment in enumerate(group)}
        for length, group in source_groups.items()
    }
    rows = []
    for (length, start), retained in windows.items():
        stop = start + length
        segment = sequence[start:stop]
        errors = angular_errors(tables[length], segment, phi[start:stop], psi[start:stop])
        ids = source_groups[length]
        oracle_index = int(errors.argmin())
        direct, fewest = (
            ids[oracle_index],
            min(retained, key=lambda i: errors[indexes_by_length[length][i]]),
        )
        measured = coordinates[start:stop, 1]
        retained_ca = [ca_error(segment, library.fragments[i], measured) for i in retained]
        rows.append(
            {
                "length": length,
                "offset": start,
                "bins": len(ids),
                "retained_ids": [library.fragments[i].identifier for i in retained],
                "retained_angular_rmse_degrees": float(errors[indexes_by_length[length][fewest]]),
                "oracle_angular_rmse_degrees": float(errors[oracle_index]),
                "retained_min_ca_rmsd_angstrom": min(
                    (value for value in retained_ca if value is not None), default=None
                ),
                "angular_oracle_ca_rmsd_angstrom": ca_error(
                    segment, library.fragments[direct], measured
                ),
            }
        )
    by_length = {}
    for length in sorted({row["length"] for row in rows}):
        selected = [row for row in rows if row["length"] == length]
        keys = [key for key in selected[0] if key.endswith(("_degrees", "_angstrom"))]
        summary = {"windows": len(selected)}
        for key in keys:
            values = [row[key] for row in selected if row[key] is not None]
            summary[key] = median(values) if values else None
        by_length[length] = summary
    return {"summary_by_length": by_length, "windows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("PROTOCOL", "CACHE"),
    )
    parser.add_argument("--library", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    libraries = {path.name: load_fragment_library(path) for path in args.library}
    if len(libraries) != len(args.library):
        parser.error("Use different library filenames for the input arms")
    report = {"analysis_sha256": digest(Path(__file__)), "cohorts": {}}
    for protocol, cache in args.cohort:
        sources = {
            row["construct"]: row["experimental"]
            for row in json.loads((cache / "references.json").read_bytes())
        }
        targets = {}
        for target in json.loads(protocol.read_bytes())["constructs"]:
            code = target["id"]
            path = cache / f"{code}-experimental.pdb"
            if digest(path) != sources[code]["sha256"]:
                raise ValueError(f"Reference file hash differs for {code}")
            coords = read_backbone(
                path,
                target["sequence"],
                target["chain"],
                target["author_residue_start"],
                target["author_residue_end"],
            )
            targets[code] = {}
            for name, library in libraries.items():
                targets[code][name] = measure_target(target, coords, library)
                print(protocol.name, code, name, flush=True)
        report["cohorts"][protocol.name] = {"protocol_sha256": digest(protocol), "targets": targets}
    report["libraries"] = {name: library.source_sha256 for name, library in libraries.items()}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
