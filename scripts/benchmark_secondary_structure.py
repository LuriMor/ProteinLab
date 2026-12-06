#!/usr/bin/env python3
"""Measure three-state DSSP agreement on saved predictions with exact residue coverage."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

import mdtraj
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.chemistry import residue
from proteinlab.engine.geometry import BACKBONE_ATOMS


def backbone_trajectory(backbones, sequence):
    """Map exact N/Cα/C/O backbones in Å to an MDTraj trajectory in nm."""
    backbones = np.asarray(backbones)
    if backbones.ndim != 4 or backbones.shape[1:] != (len(sequence), 4, 3):
        raise ValueError("DSSP expects backbone frames shaped (frames, residues, 4, 3)")
    if not len(backbones) or not np.isfinite(backbones).all():
        raise ValueError("DSSP requires at least one finite backbone frame")
    topology = mdtraj.Topology()
    destination = topology.add_chain()
    previous_c = None
    for number, code in enumerate(sequence, start=1):
        site = topology.add_residue(residue(code).component_id, destination, resSeq=number)
        atoms = {
            label: topology.add_atom(label, mdtraj.element.get_by_symbol(label[0]), site)
            for label in BACKBONE_ATOMS
        }
        for left, right in (("N", "CA"), ("CA", "C"), ("C", "O")):
            topology.add_bond(atoms[left], atoms[right])
        if previous_c is not None:
            topology.add_bond(previous_c, atoms["N"])
        previous_c = atoms["C"]
    return mdtraj.Trajectory(backbones.reshape(len(backbones), -1, 3) / 10, topology)


def assign_dssp(backbones, sequence):
    """Assign three-state DSSP to one or more exact N/Cα/C/O backbones in Å."""
    trajectory = backbone_trajectory(backbones, sequence)
    assignments = mdtraj.compute_dssp(trajectory, simplified=True)
    if (
        assignments.shape != (trajectory.n_frames, len(sequence))
        or not np.isin(assignments, ("H", "E", "C")).all()
    ):
        raise ValueError("Incomplete DSSP assignment")
    return assignments


def read_backbone(path, sequence, chain, start, stop):
    parser = MMCIFParser(QUIET=True) if path.suffix == ".mmcif" else PDBParser(PERMISSIVE=False)
    model = parser.get_structure(path.stem, path)[0]
    residues = [
        residue
        for residue in model[chain]
        if residue.id[0] == " " and start <= residue.id[1] <= stop
    ]
    if (
        "".join(seq1(residue.resname) for residue in residues) != sequence
        or [residue.id[1] for residue in residues] != list(range(start, stop + 1))
        or any(residue.id[2] != " " or residue.is_disordered() for residue in residues)
    ):
        raise ValueError(f"Invalid DSSP residue correspondence for {path}")
    return np.asarray([[site[label].coord for label in BACKBONE_ATOMS] for site in residues])


def dssp(path, sequence, chain, start, stop):
    coordinates = read_backbone(path, sequence, chain, start, stop)
    return "".join(assign_dssp(coordinates[None], sequence)[0])


def beta_hbond_pairs(backbones, sequence, assignments):
    """Map MDTraj backbone CO→NH bonds between distinct DSSP strand sites."""
    trajectory = backbone_trajectory(backbones, sequence)
    if assignments.shape != (trajectory.n_frames, len(sequence)):
        raise ValueError("DSSP assignment must cover every frame and residue")
    result = []
    for matrix, assignment in zip(mdtraj.kabsch_sander(trajectory), assignments, strict=True):
        # MDTraj indices are (carbonyl acceptor, amide donor). Keep that order.
        acceptor, donor = matrix.nonzero()
        strand = assignment == "E"
        mask = strand[acceptor] & strand[donor] & (np.abs(acceptor - donor) >= 3)
        result.append(frozenset(zip(acceptor[mask].tolist(), donor[mask].tolist(), strict=True)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--experimental", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_bytes())
    protocol_bytes = args.protocol.read_bytes()
    if sha256(protocol_bytes).hexdigest() != manifest["protocol_sha256"]:
        raise ValueError("Supplied protocol does not match the sampling run")
    targets = {target["id"]: target for target in json.loads(protocol_bytes)["constructs"]}
    states = {}
    for code, target in targets.items():
        source = args.experimental / f"{code}-experimental.pdb"
        if sha256(source.read_bytes()).hexdigest() != manifest["experimental"][code]["sha256"]:
            raise ValueError(f"Reference hash mismatch for {code}")
        states[code] = dssp(
            source,
            target["sequence"],
            target["chain"],
            target["author_residue_start"],
            target["author_residue_end"],
        )
    rows = []
    for line in (args.input / "rows.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["status"] != "completed":
            continue
        code, algorithm, seed = (row[key] for key in ("construct", "algorithm", "seed"))
        sequence = targets[code]["sequence"]
        source = args.input / f"{code}-{algorithm}-{seed}" / "selected-backbone.mmcif"
        predicted, experimental = dssp(source, sequence, "A", 1, len(sequence)), states[code]
        pairs = tuple(zip(predicted, experimental, strict=True))
        rows.append(
            {
                "construct": code,
                "algorithm": algorithm,
                "seed": seed,
                "predicted": predicted,
                "experimental": experimental,
                "q3": sum(first == second for first, second in pairs) / len(sequence),
                "recall": {
                    state: sum(first == second == state for first, second in pairs)
                    / experimental.count(state)
                    if state in experimental
                    else None
                    for state in ("H", "E", "C")
                },
            }
        )
    with args.output.open("x") as output:
        json.dump(
            {"method": "MDTraj-DSSP-Q3", "mdtraj": mdtraj.__version__, "rows": rows},
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")
    print(len(rows), mean(row["q3"] for row in rows))


if __name__ == "__main__":
    main()
