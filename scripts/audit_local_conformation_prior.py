#!/usr/bin/env python3
"""Evaluate frozen sequence-local priors after writing all blind inference outputs."""

import argparse
import json
from dataclasses import asdict, replace
from math import log
from pathlib import Path
from statistics import mean

from audit_folding_score import ROOT, digest, experimental_backbones
from extract_empirical_fragments import MANIFEST

from proteinlab.engine.energy_data import score_data
from proteinlab.engine.fragment_library import load_fragment_library
from proteinlab.engine.geometry import extract_torsions
from proteinlab.research.local_conformation import (
    DONOR_MIXTURE,
    STATE_INDEX,
    STATES,
    infer_local_prior,
    torsion_basin,
)

FROZEN_LIBRARY_SHA256 = "cceb85f633274bde8979112e53166377ab5e3efab0113f2fbb5acfae03c3f846"
TARGET_PROTOCOLS = ("sampling-validation-v1.json", "sampling-transfer-v1.json")


def labeled_donor_sites(library, donors):
    labels = {code: {} for code in donors}
    for fragment in library.fragments:
        source = json.loads(fragment.provenance_json)
        code = source["pdb_id"]
        donor = donors[code]
        start = source["residue_start"] - donor["author_residue_start"]
        stop = source["residue_end"] - donor["author_residue_start"] + 1
        if (
            not 1 <= start < stop < len(donor["sequence"])
            or donor["sequence"][start:stop] != fragment.sequence
            or any(source[key] != donor[key] for key in ("chain", "model", "sha256", "source_url"))
        ):
            raise ValueError(f"Frozen donor residue mapping mismatch for {fragment.identifier}")
        for offset, angles in enumerate(
            zip(fragment.phi_radians, fragment.psi_radians, fragment.omega_radians, strict=True)
        ):
            basin = torsion_basin(*angles)
            index = start + offset
            if basin is None or labels[code].setdefault(index, basin) != basin:
                raise ValueError(f"Donor labels disagree at {code} residue index {index}")
    return labels


def evaluate(prior, labels):
    rows = []
    for idx, state in sorted(labels.items()):
        entry = prior.sites[idx]
        if entry is None:
            raise ValueError("A terminal mask entered the validation labels")
        rows.append(
            {
                "index": idx,
                "observed_basin": state,
                "contributing_donors": entry.contributing_donors,
                "background": entry.background,
                "mixed": entry.probabilities,
            }
        )
    aggregate = {}
    for key in ("background", "mixed"):
        nll = []
        brier = []
        correct = []
        reliability = [[] for _ in range(5)]
        for row in rows:
            expected = STATE_INDEX[row["observed_basin"]]
            p = row[key]
            confidence = max(p)
            is_correct = p.index(confidence) == expected
            nll.append(-log(p[expected]))
            brier.append(sum((mass - (i == expected)) ** 2 for i, mass in enumerate(p)))
            correct.append(is_correct)
            reliability[min(4, int(5 * confidence))].append((confidence, is_correct))
        by_bin = [
            {
                "confidence_lower": i / 5,
                "confidence_upper": (i + 1) / 5,
                "sites": len(values),
                "mean_confidence": mean(conf for conf, _ in values) if values else None,
                "accuracy": mean(ok for _, ok in values) if values else None,
            }
            for i, values in enumerate(reliability)
        ]
        aggregate[key] = {
            "mean_negative_log_probability": mean(nll),
            "multiclass_brier": mean(brier),
            "argmax_accuracy": mean(correct),
            "reliability_bins": by_bin,
        }
    return {"evaluated_sites": len(rows), "rows": rows, "metrics": aggregate}


def model1_labels(references, target, source):
    coordinates = next(experimental_backbones(references, target, source))
    angles = extract_torsions(coordinates)
    states = {}
    for index, (phi, psi, omega) in enumerate(
        zip(angles.phi, angles.psi, angles.omega, strict=True)
    ):
        if phi is not None and psi is not None and omega is not None:
            state = torsion_basin(phi, psi, omega)
            if state is not None:
                states[index] = state
    return states


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--experimental", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    library = load_fragment_library(args.library, expected_sha256=FROZEN_LIBRARY_SHA256)
    raw = json.loads(args.library.read_text())
    if raw["donor_manifest_sha256"] != digest(MANIFEST):
        raise ValueError("The donor manifest differs from the frozen library provenance")
    donors = {d["id"]: d for d in json.loads(MANIFEST.read_text())["donors"]}
    donor_ids = [json.loads(fragment.provenance_json)["pdb_id"] for fragment in library.fragments]
    if set(donor_ids) != set(donors):
        raise ValueError("Fragment source allowlist differs from the frozen donor manifest")
    protocols = {
        filename: json.loads((ROOT / "codex/benchmarks" / filename).read_text())
        for filename in TARGET_PROTOCOLS
    }
    targets = {t["id"]: (p["version"], t) for p in protocols.values() for t in p["constructs"]}
    target_inference = {
        code: infer_local_prior(construct["sequence"], library)
        for code, (_, construct) in targets.items()
    }
    leave_out = {}
    for code, donor in donors.items():
        training = replace(
            library,
            fragments=tuple(
                f for f, source in zip(library.fragments, donor_ids, strict=True) if source != code
            ),
        )
        leave_out[code] = {
            "training_donors": sorted(set(donor_ids) - {code}),
            "training_fragments": len(training.fragments),
            "prior": infer_local_prior(donor["sequence"], training),
        }
    args.output.mkdir(parents=True, exist_ok=False)
    inference_path = args.output / "inference.json"
    write(
        inference_path,
        {
            "states": STATES,
            "library_sha256": library.source_sha256,
            "script_sha256": digest(Path(__file__)),
            "score_datasets": score_data().dataset_versions,
            "donor_mixture": DONOR_MIXTURE,
            "targets": {code: asdict(profile) for code, profile in target_inference.items()},
            "leave_one_donor_out": {
                code: {
                    **{key: holdout[key] for key in ("training_donors", "training_fragments")},
                    "prior": asdict(holdout["prior"]),
                }
                for code, holdout in leave_out.items()
            },
        },
    )

    # Outcome data are consulted after all profiles have been written.
    donor_outcomes = labeled_donor_sites(library, donors)
    donor_results = {
        code: evaluate(holdout["prior"], donor_outcomes[code])
        for code, holdout in leave_out.items()
    }
    provenance = args.experimental / "references.json"
    references = {r["construct"]: r["experimental"] for r in json.loads(provenance.read_text())}
    target_results = {
        code: {
            "panel": panel,
            "reference_sha256": references[code]["sha256"],
            **evaluate(
                target_inference[code],
                model1_labels(args.experimental, construct, references[code]),
            ),
        }
        for code, (panel, construct) in targets.items()
    }
    write(
        args.output / "report.json",
        {
            "inference_sha256": digest(inference_path),
            "experimental_provenance_sha256": digest(provenance),
            "leave_one_donor_out": donor_results,
            "validation_and_transfer_model1": target_results,
        },
    )


if __name__ == "__main__":
    main()
