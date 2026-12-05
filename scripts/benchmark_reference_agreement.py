#!/usr/bin/env python3
"""Measure every saved frozen pipeline case against untouched external references."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.structural_metrics import compare_ca

ROOT = Path(__file__).resolve().parents[1]
ESM_FILES = {
    "1UAO": "esmfold-response.pdb",
    "1L2Y": "esmfold-trpcage.pdb",
    "1VII": "esmfold-villin.pdb",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def trace(path, sequence, chain_id, start=None, end=None):
    decoder = MMCIFParser(QUIET=False) if path.suffix == ".mmcif" else PDBParser(PERMISSIVE=False)
    structure = decoder.get_structure("reference", str(path))
    chain = structure[0][chain_id]
    residues = [
        residue
        for residue in chain
        if residue.id[0] == " " and (start is None or start <= residue.id[1] <= end)
    ]
    if "".join(seq1(residue.resname) for residue in residues) != sequence:
        raise ValueError(f"Exact full construct mismatch: {path}")
    if any(residue.is_disordered() or residue.id[2] != " " for residue in residues):
        raise ValueError(f"Unresolved alternate locations or insertion codes: {path}")
    ca = np.asarray([residue["CA"].coord for residue in residues], dtype=np.float64)
    if ca.shape != (len(sequence), 3) or not np.isfinite(ca).all():
        raise ValueError(f"Invalid Cα trace: {path}")
    return ca


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--esm-dir", type=Path, required=True)
    parser.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    args = parser.parse_args()
    protocol_path = ROOT / "codex/benchmarks/reference-agreement-v1.json"
    protocol = json.loads(protocol_path.read_text())
    if digest(args.input / "rows.jsonl") != protocol["input_rows_sha256"]:
        raise ValueError("Input rows differ from the frozen agreement protocol")
    if digest(args.input / "protocol.json") != protocol["input_protocol_sha256"]:
        raise ValueError("Input pipeline protocol differs from the frozen agreement protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_bytes(protocol_path.read_bytes())
    references, provenance = {}, []
    for construct in protocol["constructs"]:
        code, sequence = construct["id"], construct["sequence"]
        url = f"https://files.rcsb.org/download/{code}.pdb"
        native = args.output / f"{code}-experimental.pdb"
        with urlopen(url, timeout=30) as response:
            payload = response.read(20 * 1024 * 1024 + 1)
        if len(payload) > 20 * 1024 * 1024:
            raise ValueError("Experimental reference exceeds the download bound")
        native.write_bytes(payload)
        native_ca = trace(
            native,
            sequence,
            construct["chain"],
            construct["author_residue_start"],
            construct["author_residue_end"],
        )
        esm_source = args.esm_dir / ESM_FILES[code]
        esm = args.output / f"{code}-esmfold-v1.pdb"
        esm.write_bytes(esm_source.read_bytes())
        if b"ESMFOLD V1 PREDICTION FOR INPUT" not in esm.read_bytes():
            raise ValueError("ESMFold reference lacks the verified producer title")
        esm_ca = trace(esm, sequence, "A")
        references[code] = {"experimental-model1": native_ca, "esmfold-v1": esm_ca}
        provenance.append(
            {
                "construct": code,
                "sequence": sequence,
                "experimental": {
                    "url": url,
                    "model": 1,
                    "chain": construct["chain"],
                    "sha256": digest(native),
                    "bytes": native.stat().st_size,
                },
                "predicted": {
                    "provider": "Meta ESM Atlas",
                    "producer": "ESMFold v1",
                    "url": "https://api.esmatlas.com/foldSequence/v1/pdb/",
                    "sha256": digest(esm),
                    "bytes": esm.stat().st_size,
                },
            }
        )
    (args.output / "references.json").write_text(json.dumps(provenance, indent=2) + "\n")
    constructs = {row["id"]: row for row in protocol["constructs"]}
    groups = defaultdict(list)
    output = []
    for row in map(json.loads, (args.input / "rows.jsonl").read_text().splitlines()):
        code = row["construct"]
        sequence = constructs[code]["sequence"]
        for stage in protocol["model_stages"]:
            artifact = row["models"][stage]["mmcif"]
            model_path = args.input / row["case"] / artifact["file"]
            if digest(model_path) != artifact["sha256"]:
                raise ValueError("Saved model checksum mismatch")
            model = trace(model_path, sequence, "A")
            for reference, ca in references[code].items():
                agreement = compare_ca(
                    sequence, sequence, model, ca, usalign_executable=args.usalign
                )
                metrics = {
                    "rmsd_angstrom": agreement.superposition.rmsd_angstrom
                    if agreement.superposition
                    else None,
                    "tm_score": agreement.tm_score.score if agreement.tm_score else None,
                    "lddt_ca": agreement.lddt_ca.score,
                    "contact_f1": agreement.contacts_ca.f1,
                }
                record = {
                    "case": row["case"],
                    "construct": code,
                    "seed": row["seed"],
                    "variant": row["variant"],
                    "stage": stage,
                    "reference": reference,
                    "model_sha256": artifact["sha256"],
                    "metrics": metrics,
                    "agreement": asdict(agreement),
                }
                output.append(record)
                groups[(code, row["variant"], stage, reference)].append(metrics)
    if len(output) != 252:
        raise ValueError("Expected all63 cases ×2stages ×2reference types")
    summary = []
    for keys, rows in sorted(groups.items()):
        aggregated = {}
        for metric in rows[0]:
            observed = [row[metric] for row in rows if row[metric] is not None]
            aggregated[metric] = {
                "available": len(observed),
                "total": len(rows),
                "mean": mean(observed) if observed else None,
                "min": min(observed) if observed else None,
                "max": max(observed) if observed else None,
            }
        summary.append(
            dict(
                zip(("construct", "variant", "stage", "reference"), keys, strict=True),
                metrics=aggregated,
            )
        )
    (args.output / "rows.jsonl").write_text(
        "".join(json.dumps(row, default=json_value, allow_nan=False) + "\n" for row in output)
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                "comparisons": len(output),
                "groups": len(summary),
                "rows_sha256": digest(args.output / "rows.jsonl"),
                "missing_tm_scores": sum(row["metrics"]["tm_score"] is None for row in output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
