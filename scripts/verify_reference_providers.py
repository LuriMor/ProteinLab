#!/usr/bin/env python3
"""Run a live, explicit short-protein comparison provider smoke check."""

import argparse
import json
from pathlib import Path
from time import monotonic

from proteinlab.backend.reference_provider import REFERENCE_POLICY_VERSION, ReferenceProvider

CASES = (
    ("chignolin", "GYDPETGTWG"),
    ("trp-cage", "NLYIQWLKDGGPSSGRPPPS"),
    ("villin", "MLSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF"),
    ("thymosin-beta-4", "MSDKPDMAEIEKFDKSKLKKTETQEKNPLPSKETIEQEKQAGES"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new result directory")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    provider = ReferenceProvider()
    cases = {}
    for name, sequence in CASES:
        started = monotonic()
        result = provider.fetch(sequence)
        elapsed_seconds = monotonic() - started
        reference = result.structure
        if reference.sequence != sequence or len(reference.ca_coordinates) != len(sequence):
            raise RuntimeError(f"Provider returned an incomplete residue map for {name}")
        case_directory = args.output / name
        case_directory.mkdir()
        for artifact in result.artifacts:
            (case_directory / artifact.filename).write_bytes(artifact.content)
        cases[name] = {
            "sequence": sequence,
            "provider": result.provider,
            "model": result.model,
            "model_id": result.model_id,
            "model_version": result.model_version,
            "record_version": result.record_version,
            "retrieved_at": result.retrieved_at.isoformat(),
            "source_url": result.source_url,
            "request_id": result.request_id,
            "elapsed_seconds": elapsed_seconds,
            "chain": reference.chain_id,
            "atoms": len(reference.atoms),
            "ca_residues": len(reference.ca_coordinates),
            "confidence_source": reference.confidence_source,
            "ca_plddt_mean": (
                sum(reference.ca_plddt) / len(reference.ca_plddt)
                if reference.ca_plddt is not None
                else None
            ),
            "pae_shape": (
                [len(reference.pae_angstrom), len(reference.pae_angstrom[0])]
                if reference.pae_angstrom is not None
                else None
            ),
            "artifacts": [
                {
                    "kind": artifact.kind,
                    "filename": artifact.filename,
                    "content_type": artifact.media_type,
                    "source_url": artifact.source_url,
                    "bytes": len(artifact.content),
                    "sha256": artifact.sha256,
                }
                for artifact in result.artifacts
            ],
        }
        print(
            f"{name}: {result.provider} / {result.model}, {len(sequence)} residues, {elapsed_seconds:.3f}s"
        )
    providers = {case["provider"] for case in cases.values()}
    if providers != {"afdb", "esmfold"}:
        raise RuntimeError("Available live records did not exercise both provider routes")
    report = json.dumps({"policy_version": REFERENCE_POLICY_VERSION, "cases": cases}, indent=2)
    (args.output / "results.json").write_text(report + "\n")


if __name__ == "__main__":
    main()
