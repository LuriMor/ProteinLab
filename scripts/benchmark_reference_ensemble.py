#!/usr/bin/env python3
"""Measure sensitivity to the deposited NMR conformer used for benchmark alignment."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import numpy as np
from benchmark_reference_agreement import trace
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.structural_metrics import _tm_score_ca


def reference_models(pdb_path, target):
    parser = PDBParser(PERMISSIVE=False, QUIET=True)
    structure = parser.get_structure(target["id"], pdb_path)
    start, end = target["author_residue_start"], target["author_residue_end"]
    models = []
    for model in structure:
        residues = [
            site
            for site in model[target["chain"]]
            if site.id[0] == " " and start <= site.id[1] <= end
        ]
        labels = [(site.id[1], site.id[2]) for site in residues]
        if labels != [(index, " ") for index in range(start, end + 1)]:
            raise ValueError(f"Invalid reference range in model {model.id} of {pdb_path}")
        if "".join(seq1(site.resname) for site in residues) != target["sequence"] or any(
            site.is_disordered() for site in residues
        ):
            raise ValueError(f"Invalid reference residue identities in {pdb_path}")
        ca = np.asarray([site["CA"].coord for site in residues], dtype=np.float64)
        if not np.isfinite(ca).all():
            raise ValueError(f"Nonfinite Cα coordinates in {pdb_path}")
        models.append(ca)
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--experimental", type=Path, required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = args.protocol.read_bytes()
    protocol_hash = sha256(protocol_bytes).hexdigest()
    targets = {row["id"]: row for row in json.loads(protocol_bytes)["constructs"]}
    provenance = {
        row["construct"]: row["experimental"]
        for row in json.loads((args.experimental / "references.json").read_bytes())
    }
    aligner_hash = sha256(args.usalign.read_bytes()).hexdigest()
    reference = {}
    for code, target in targets.items():
        path = args.experimental / f"{code}-experimental.pdb"
        if sha256(path.read_bytes()).hexdigest() != provenance[code]["sha256"]:
            raise ValueError(f"Reference hash mismatch for {code}")
        reference[code] = reference_models(path, target)

    def tm_scores(ca, code):
        return [_tm_score_ca(ca, model, len(ca), args.usalign).score for model in reference[code]]

    output = {
        "protocol_sha256": protocol_hash,
        "usalign_sha256": aligner_hash,
        "reference_to_first_model_tm": {
            code: tm_scores(models[0], code) for code, models in reference.items()
        },
        "runs": {},
    }
    for run in args.input:
        manifest = json.loads((run / "manifest.json").read_bytes())
        if (
            manifest["protocol_sha256"] != protocol_hash
            or manifest["usalign_sha256"] != aligner_hash
        ):
            raise ValueError(f"Run and sensitivity protocol differ for {run}")
        ledger = (run / "rows.jsonl").read_bytes()
        rows = []
        for row in map(json.loads, ledger.splitlines()):
            code, algorithm, seed = (row[key] for key in ("construct", "algorithm", "seed"))
            record = {
                "construct": code,
                "algorithm": algorithm,
                "seed": seed,
                "status": row["status"],
            }
            if row["status"] == "completed":
                path = run / f"{code}-{algorithm}-{seed}" / "selected-backbone.mmcif"
                if sha256(path.read_bytes()).hexdigest() != row["selected_backbone_sha256"]:
                    raise ValueError(f"Selected structure hash mismatch for {path}")
                sequence = targets[code]["sequence"]
                model = trace(path, sequence, "A", 1, len(sequence))
                scores = tm_scores(model, code)
                record.update(
                    first_model_tm=scores[0], median_tm=median(scores), model_tm_scores=scores
                )
            rows.append(record)
        medians = [row["median_tm"] for row in rows if "median_tm" in row]
        output["runs"][run.name] = {
            "rows_sha256": sha256(ledger).hexdigest(),
            "cases": rows,
            "mean_per_case_median_tm": mean(medians) if medians else None,
        }
        print(run.name, len(rows), output["runs"][run.name]["mean_per_case_median_tm"], flush=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
