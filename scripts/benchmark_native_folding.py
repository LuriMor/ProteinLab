#!/usr/bin/env python3
"""Score a retained native prediction against pinned experimental and predicted coordinates."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
from benchmark_sampling import gdt_score
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.atomic import atomic_sites, audit_atomic_sterics
from proteinlab.engine.geometry import extract_torsions
from proteinlab.engine.native_output import read_native_backbone
from proteinlab.engine.ramachandran import observe_torsions
from proteinlab.engine.structural_metrics import compare_ca

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "codex/benchmarks/native-classical-v1.json"


def reference_positions(raw: bytes, sequence: str, chain: str, first_residue: int) -> np.ndarray:
    structure = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(
        "reference", StringIO(raw.decode("ascii"))
    )
    model = next(structure.get_models())
    sites = [model[chain][first_residue + index] for index in range(len(sequence))]
    if "".join(seq1(site.resname) for site in sites) != sequence:
        raise ValueError("The reference residue map differs from the frozen construct")
    return np.asarray([site["CA"].coord for site in sites], dtype=np.float64).round(3)


def agreement_metrics(
    sequence: str, model: np.ndarray, reference: np.ndarray, usalign: Path, tmscore: Path
) -> dict:
    agreement = compare_ca(sequence, sequence, model, reference, usalign_executable=usalign)
    if agreement.superposition is None or agreement.tm_score is None:
        raise ValueError(agreement.tm_score_unavailable or "Cα superposition is unavailable")
    return {
        "compared_ca": len(model),
        "tm_score": agreement.tm_score.score,
        "gdt_ts": gdt_score(model, reference, tmscore),
        "ca_rmsd_angstrom": agreement.superposition.rmsd_angstrom,
        "ca_lddt": agreement.lddt_ca.score,
    }


def native_heavy_geometry(prediction: bytes, sequence: str) -> dict:
    model = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(
        "prediction", StringIO(prediction.decode("ascii"))
    )
    residues = list(model.get_residues())
    sites = atomic_sites(sequence)
    coordinates = np.full((len(sites), 3), np.nan)
    omitted = []
    for index, site in enumerate(sites):
        atom = residues[site.residue_index].child_dict.get(site.name)
        if (
            atom is None
            or atom.is_disordered()
            or atom.element != site.element
            or not np.isfinite(atom.coord).all()
        ):
            omitted.append({"position": site.residue_index + 1, "atom": site.name})
        else:
            coordinates[index] = atom.coord
    positions = coordinates.round(3)
    if not omitted:
        return asdict(audit_atomic_sterics(sequence, positions))
    observed = np.isfinite(positions).all(axis=1)
    return {
        "unavailable_reason": "The native PDB does not contain all unambiguous heavy atoms.",
        "expected_atom_count": len(sites),
        "observed_atom_count": int(observed.sum()),
        "omitted_sites": omitted,
        "observed_site_pairs": asdict(audit_atomic_sterics(sequence, positions, observed=observed)),
    }


def alphafold_comparison(
    raw: bytes, target: dict, model: np.ndarray, usalign: Path, tmscore: Path
) -> dict:
    if sha256(raw).hexdigest() != target.get("alphafold2_extracted_sha256"):
        raise ValueError("The AlphaFold2 coordinate extract differs from the frozen reference")
    reference = json.loads(raw)
    offset = target["alphafold2_first_model_residue"] - 1
    start = target["alphafold2_first_parent_residue"]
    records = reference["records"]
    sequence = reference["sequence"]
    stop = offset + len(records)
    if (
        [record["position"] for record in records] != list(range(start, start + len(records)))
        or "".join(seq1(record["residue"]) for record in records) != sequence
        or sequence != target["sequence"][offset:stop]
    ):
        raise ValueError("The AlphaFold2 reference does not map to the stated query segment")
    ca = np.asarray([record["ca"] for record in records], dtype=np.float64)
    return {
        "source": target["alphafold2_source"],
        "model_range": [offset + 1, stop],
        "alphafold2_range": [start, start + len(records) - 1],
        "mean_reference_plddt": float(np.mean([record["plddt"] for record in records])),
        **agreement_metrics(sequence, model[offset:stop], ca, usalign, tmscore),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("prediction", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--alphafold-reference", type=Path)
    parser.add_argument("--usalign", type=Path, default=ROOT / ".local/tools/USalign")
    parser.add_argument("--tmscore", type=Path, default=ROOT / ".local/tools/TMscore")
    args = parser.parse_args()
    protocol = args.protocol.read_bytes()
    target = json.loads(protocol)["constructs"][args.target]
    sequence = target["sequence"]
    prediction = args.prediction.read_bytes()
    experimental = args.reference.read_bytes()
    reference_hash = sha256(experimental).hexdigest()
    if reference_hash != target["experimental_sha256"]:
        raise ValueError("The experimental file differs from the frozen reference")
    coordinates = read_native_backbone(prediction, sequence)
    ca = coordinates[:, 1]
    reference = reference_positions(
        experimental, sequence, target["chain"], target["first_author_residue"]
    )
    contours = observe_torsions(sequence, extract_torsions(coordinates))
    peptide_cn = np.linalg.norm(coordinates[:-1, 2] - coordinates[1:, 0], axis=1)
    result = {
        "target": args.target,
        "protocol_sha256": sha256(protocol).hexdigest(),
        "native_prediction_pdb_sha256": sha256(prediction).hexdigest(),
        "experimental_sha256": reference_hash,
        "reference_model": 1,
        **agreement_metrics(sequence, ca, reference, args.usalign, args.tmscore),
        "peptide_cn_angstrom_min_max": [float(peptide_cn.min()), float(peptide_cn.max())],
        "ramachandran": dict(Counter(item.region.value for item in contours if item is not None)),
        "heavy_sterics": native_heavy_geometry(prediction, sequence),
    }
    if args.alphafold_reference:
        result["alphafold2"] = alphafold_comparison(
            args.alphafold_reference.read_bytes(), target, ca, args.usalign, args.tmscore
        )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
