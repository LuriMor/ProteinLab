#!/usr/bin/env python3
"""Diagnose literature torsion prototypes without experimental structure input to scoring."""

import argparse
import json
from dataclasses import asdict, replace
from math import radians
from pathlib import Path

import numpy as np
from audit_folding_score import ROOT, digest, experimental_backbones, radius

from proteinlab.engine.chemistry import residue
from proteinlab.engine.diagnostics import backbone_hydrogen_bonds
from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.energy_data import SCORE_VERSION, score_data
from proteinlab.engine.geometry import BACKBONE_ATOMS, BACKBONE_ELEMENTS, build_backbone
from proteinlab.engine.moves import seed_trans_proline
from proteinlab.engine.ramachandran import ContourRegion, observe
from proteinlab.engine.structural_metrics import compare_ca

PROTOCOLS = {
    "1UAO": "reference-agreement-v1.json",
    "1E0L": "sampling-validation-v1.json",
}
TURNS = {
    "Iprime_ideal": ((60, 30), (90, 0)),
    "IIprime_ideal": ((60, -120), (-80, 0)),
    "Iprime_mean": ((55, 38), (78, 6)),
    "IIprime_mean": ((60, -126), (-91, 1)),
}
BETA = (-139, 135)
ALPHA = (-63, -42)


def make_model(sequence, base, offset, motif):
    length = len(sequence)
    phi, psi = list(base.phi), list(base.psi)
    for index, (p, q) in enumerate(motif, start=offset):
        if index and sequence[index] != "P":
            phi[index] = radians(p)
        if index < length - 1:
            psi[index] = radians(q)
    return build_backbone(sequence, replace(base, phi=tuple(phi), psi=tuple(psi)))


def measure(model, evaluator, start, flank):
    ca = model.coordinates[:, 1]
    right = start + flank + 2
    left_vector = ca[start + flank - 1] - ca[start]
    right_vector = ca[right + flank - 1] - ca[right]
    cosine = (
        np.dot(left_vector, right_vector)
        / np.linalg.norm(left_vector)
        / np.linalg.norm(right_vector)
    )
    left_sites = set(range(start, start + flank))
    right_sites = set(range(right, right + flank))
    hbonds = backbone_hydrogen_bonds(model.sequence, model.coordinates)
    cross = [
        bond
        for bond in hbonds
        if (bond.donor_index in left_sites and bond.acceptor_index in right_sites)
        or (bond.donor_index in right_sites and bond.acceptor_index in left_sites)
    ]
    edges = {(bond.donor_index, bond.acceptor_index) for bond in cross}
    reciprocals = sum((j, i) in edges for i, j in edges) // 2
    outliers = [
        index + 1
        for index, point in enumerate(observe(model))
        if start <= index < right + flank and point and point.region == ContourRegion.OUTLIER
    ]
    result = evaluator.evaluate(model)
    return {
        "objective": result.objective.model_dump() if result.objective else None,
        "invalid_reason": result.invalid_reason,
        "motif_rama_outlier_residues": outliers,
        "segment_axis_cosine": float(cosine),
        "cross_strand_hbonds": [asdict(bond) for bond in cross],
        "reciprocal_pairs": reciprocals,
        "alpha_i_plus_4_hbonds": sum(
            bond.donor_index - bond.acceptor_index == 4 for bond in hbonds
        ),
        "radius_angstrom": radius(ca),
    }


def reference_for(code, construct, folder):
    records = json.loads((folder / "references.json").read_text())
    entry = next(row for row in records if row["construct"] == code)
    return next(experimental_backbones(folder, construct, entry["experimental"]))


def assign_dssp(mdtraj, sequence, conformations):
    topology = mdtraj.Topology()
    chain = topology.add_chain()
    previous_c = None
    for index, code in enumerate(sequence, start=1):
        site = topology.add_residue(residue(code).component_id, chain, resSeq=index)
        n, ca, c, o = (
            topology.add_atom(name, mdtraj.element.get_by_symbol(element), site)
            for name, element in zip(BACKBONE_ATOMS, BACKBONE_ELEMENTS, strict=True)
        )
        for first, second in ((n, ca), (ca, c), (c, o)):
            topology.add_bond(first, second)
        if previous_c is not None:
            topology.add_bond(previous_c, n)
        previous_c = c
    xyz_nm = np.asarray(conformations).reshape(-1, len(sequence) * 4, 3) / 10
    trajectory = mdtraj.Trajectory(xyz_nm, topology)
    labels = mdtraj.compute_dssp(trajectory, simplified=False)
    assignments = ["".join(frame) for frame in labels]
    if any(len(states) != len(sequence) or set(states) - set("HBEGITS ") for states in assignments):
        raise ValueError("Incomplete or unrecognized MDTraj DSSP labels")
    return assignments


def run_construct(code, folder, usalign, mdtraj):
    protocol = json.loads((ROOT / "codex/benchmarks" / PROTOCOLS[code]).read_text())
    construct = next(row for row in protocol["constructs"] if row["id"] == code)
    seq = construct["sequence"]
    evaluator = MolecularEvaluator(seq)
    base = seed_trans_proline(seq, build_backbone(seq).torsions)
    candidates = []
    skipped_proline_turn_windows = 0
    for flank in (2, 3, 4):
        width = 2 * flank + 2
        motifs = {label: (BETA,) * flank + turn + (BETA,) * flank for label, turn in TURNS.items()}
        motifs["alpha"] = (ALPHA,) * width
        for start in range(len(seq) - width + 1):
            window_seq = seq[start : start + width]
            if "P" in window_seq[flank : flank + 2]:
                skipped_proline_turn_windows += 1
                continue
            for label, motif in motifs.items():
                model = make_model(seq, base, start, motif)
                row = {
                    "motif": label,
                    "strand_length": flank,
                    "first_residue": start + 1,
                    "window_sequence": window_seq,
                    **measure(model, evaluator, start, flank),
                }
                candidates.append((row, model))
    if mdtraj is not None:
        conformations = [model.coordinates for _, model in candidates]
        assignments = assign_dssp(mdtraj, seq, conformations)
        for (row, _), states in zip(candidates, assignments, strict=True):
            row["mdtraj_dssp"] = states
    # The experimental file is first read after every candidate has been built and scored.
    if folder is not None:
        ref = reference_for(code, construct, folder)
        for row, model in candidates:
            agreement = compare_ca(
                seq, seq, model.coordinates[:, 1], ref[:, 1], usalign_executable=usalign
            )
            assert agreement.superposition
            row["retrospective_rmsd_angstrom"] = agreement.superposition.rmsd_angstrom
            row["retrospective_tm_score"] = (
                agreement.tm_score.score if agreement.tm_score is not None else None
            )
    return {
        "sequence": seq,
        "skipped_proline_turn_windows": skipped_proline_turn_windows,
        "rows": [row for row, _ in candidates],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chignolin-reference", type=Path)
    parser.add_argument("--ww-reference", type=Path)
    parser.add_argument("--usalign", type=Path)
    parser.add_argument("--dssp", action="store_true", help="Use installed MDTraj for 8-state DSSP")
    args = parser.parse_args()
    if args.dssp:
        import mdtraj
    else:
        mdtraj = None
    results = {
        "harness_sha256": digest(Path(__file__)),
        "score_version": SCORE_VERSION,
        "score_datasets": score_data().dataset_versions,
        "alpha_prototype_deg": ALPHA,
        "beta_prototype_deg": BETA,
        "turn_prototypes_deg": TURNS,
        "mdtraj_dssp_version": mdtraj.__version__ if mdtraj is not None else None,
        "targets": {
            "1UAO": run_construct("1UAO", args.chignolin_reference, args.usalign, mdtraj),
            "1E0L": run_construct("1E0L", args.ww_reference, args.usalign, mdtraj),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
