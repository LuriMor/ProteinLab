#!/usr/bin/env python3
"""Verify live app/worker/reference storage and independent metric calculations.

Creates retained scientific projects/runs. Never resets or deletes existing data.
"""

import argparse
import json
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser, Superimposer
from Bio.SeqUtils import seq1

CUSTOM_SEQUENCE = "GYDPETGTWA"
AFDB_SEQUENCE = "MSDKPDMAEIEKFDKSKLKKTETQEKNPLPSKETIEQEKQAGES"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse recorded runs and retry a failed reference"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume)

    def request(path, method="GET", payload=None):
        content = json.dumps(payload).encode() if payload is not None else None
        with urlopen(
            Request(
                args.api + path,
                data=content,
                method=method,
                headers={"Content-Type": "application/json"},
            ),
            timeout=20,
        ) as response:
            result = json.load(response)
        assert result["success"], result
        return result["data"]

    def create_run(sequence, label, algorithm="sa"):
        recorded = args.output / f"{label}-ids.json"
        if args.resume and recorded.exists():
            identifiers = json.loads(recorded.read_text())
            assert identifiers["sequence"] == sequence
            run = request(f"/runs/{identifiers['run_id']}")
            assert run["status"] == "completed"
            assert run["snapshot"]["algorithm_id"] == algorithm
            return run
        entry_id = str(uuid4())
        request(f"/entries/{entry_id}", "PUT", {"title": label, "sequence": sequence})
        submitted = request(
            "/runs",
            "POST",
            {
                "entry_id": entry_id,
                "algorithm_id": algorithm,
                "seed": 887,
                "parameters": {},
                "budget": {"max_evaluations": 40, "max_wall_ms": 30000},
            },
        )
        run_id = submitted["run"]["id"]
        (args.output / f"{label}-ids.json").write_text(
            json.dumps(
                {
                    "entry_id": entry_id,
                    "run_id": run_id,
                    "sequence": sequence,
                },
                indent=2,
            )
            + "\n"
        )
        deadline = monotonic() + 90
        while monotonic() < deadline:
            run = request(f"/runs/{run_id}")
            if run["status"] in ("completed", "failed", "cancelled"):
                assert run["status"] == "completed", run
                return run
            sleep(0.2)
        raise TimeoutError("Classical run did not complete")

    def reference_for(run):
        run_id = run["id"]
        request(f"/runs/{run_id}/reference" + ("?retry=true" if args.resume else ""), "POST")
        deadline = monotonic() + 60
        while monotonic() < deadline:
            value = request(f"/runs/{run_id}/reference")
            if value["status"] == "ready":
                return value
            assert value["status"] == "pending", value
            sleep(0.2)
        raise TimeoutError("Reference queue did not complete")

    results = []
    for sequence, label, provider in (
        (CUSTOM_SEQUENCE, "custom-sequence", "esmfold"),
        (AFDB_SEQUENCE, "exact-afdb", "afdb"),
    ):
        run = create_run(sequence, label)
        reference = reference_for(run)
        model, comparison = reference["reference"], reference["comparison"]
        assert model["sequence"] == sequence and model["provider"] == provider
        assert comparison is not None and comparison["tm_score"] is not None
        assert comparison["correspondence"]["sequence_identity"] == 1
        assert comparison["correspondence"]["reference_coverage"] == 1
        if provider == "esmfold":
            assert model["model"] == "ESMFold v1" and model["model_version"] == "1"
            assert model["pae_angstrom"] is None
        else:
            assert "AlphaFold" in model["model"] and len(model["pae_angstrom"]) == len(sequence)
        for artifact in model["artifacts"]:
            with urlopen(
                args.api + f"/runs/{run['id']}/reference/artifacts/{artifact['id']}", timeout=15
            ) as response:
                content = response.read()
            assert len(content) == artifact["size_bytes"]
            assert sha256(content).hexdigest() == artifact["sha256"]
            (args.output / f"{label}-{artifact['filename']}").write_bytes(content)
        decoder = (
            MMCIFParser(QUIET=False) if model["format"] == "mmcif" else PDBParser(PERMISSIVE=False)
        )
        external = decoder.get_structure("ai", StringIO(model["structure_text"]))[0]
        residues = list(external.get_residues())
        assert "".join(seq1(site.resname) for site in residues) == sequence
        target_ca = [site["CA"] for site in residues]
        source_artifact = next(
            item for item in run["result"]["artifacts"] if item["format"] == "mmcif"
        )
        with urlopen(
            args.api + f"/runs/{run['id']}/artifacts/{source_artifact['id']}", timeout=15
        ) as response:
            source_text = response.read().decode()
        source = MMCIFParser(QUIET=False).get_structure("classical", StringIO(source_text))[0]
        source_ca = [site["CA"] for site in source.get_residues()]
        fit = Superimposer()
        fit.set_atoms(target_ca, source_ca)
        assert abs(fit.rms - comparison["superposition"]["rmsd_angstrom"]) < 1e-5
        passed = eligible = 0
        for i in range(len(sequence)):
            for j in range(i + 1, len(sequence)):
                reference_distance = float(np.linalg.norm(target_ca[i].coord - target_ca[j].coord))
                if reference_distance >= 15:
                    continue
                error = abs(
                    float(np.linalg.norm(source_ca[i].coord - source_ca[j].coord))
                    - reference_distance
                )
                eligible += 1
                passed += sum(error < threshold for threshold in (0.5, 1, 2, 4))
        assert comparison["lddt_ca"]["eligible_pairs"] == eligible
        assert comparison["lddt_ca"]["score"] == passed / (4 * eligible)
        (args.output / f"{label}-run.json").write_text(json.dumps(run, indent=2) + "\n")
        (args.output / f"{label}-reference.json").write_text(json.dumps(reference, indent=2) + "\n")
        replay = request(f"/runs/{run['id']}/reference")
        assert replay["reference"]["identity"] == model["identity"]
        assert replay["reference"]["retrieved_at"] == model["retrieved_at"]
        if provider == "esmfold":
            duplicate = create_run(sequence, "custom-cache-other-project", "ga")
            cached = reference_for(duplicate)["reference"]
            assert cached["id"] == model["id"] and cached["identity"] == model["identity"]
            assert cached["retrieved_at"] == model["retrieved_at"]
        results.append(
            {
                "run_id": run["id"],
                "sequence": sequence,
                "provider": provider,
                "model": model["model"],
                "model_version": model["model_version"],
                "reference_identity": model["identity"],
                "metric_oracles": True,
                "artifact_hashes": True,
                "reload_and_cache": True,
            }
        )
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
