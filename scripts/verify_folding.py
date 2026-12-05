#!/usr/bin/env python3
"""Exercise an installed molecular solver through the live worker and direct Python.

Creates two retained scientific runs under one new entry. Never resets the database.
"""

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

from Bio.PDB import MMCIFParser, PDBParser

from proteinlab.engine.chemistry import residue as residue_chemistry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--algorithm", default="sa", help="Installed molecular algorithm ID")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--evaluations", type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    observations = []

    def request(path: str, method: str = "GET", payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        with urlopen(
            Request(
                args.api + path,
                data=data,
                method=method,
                headers={"Content-Type": "application/json"},
            ),
            timeout=15,
        ) as response:
            return json.load(response)["data"]

    def wait(run_id: str, *, running: bool = False):
        deadline = monotonic() + 150
        previous = None
        while monotonic() < deadline:
            run = request(f"/runs/{run_id}")
            state = (run["status"], json.dumps(run["progress"], sort_keys=True))
            if state != previous:
                observations.append(
                    {"run_id": run_id, "status": run["status"], "progress": run["progress"]}
                )
                previous = state
            if run["status"] in ("completed", "failed", "cancelled"):
                return run
            if running and run["status"] == "running":
                return run
            sleep(0.1)
        raise TimeoutError(f"Run {run_id} did not reach the expected state")

    entry_id = str(uuid4())
    sequence = "GYDPETGTWG"
    request(
        f"/entries/{entry_id}",
        "PUT",
        {"title": f"{args.algorithm.upper()} integration verification", "sequence": sequence},
    )
    payload = {
        "entry_id": entry_id,
        "algorithm_id": args.algorithm,
        "seed": 20261205,
        "parameters": {},
        "budget": {"max_evaluations": args.evaluations, "max_wall_ms": 120000},
    }
    submission = request("/runs", "POST", payload)
    run_id = submission["run"]["id"]
    # Retain identifiers immediately, including if a subsequent check fails.
    (args.output / "identifiers.json").write_text(
        json.dumps({"entry_id": entry_id, "run_id": run_id}, indent=2)
    )
    completed = wait(run_id)
    (args.output / "run.json").write_text(json.dumps(completed, indent=2))
    assert completed["status"] == "completed", completed
    assert completed["requested"]["parameters"] == {}
    assert completed["snapshot"]["parameters"], "Defaults must be saved explicitly"
    objective = completed["result"]["objective"]
    assert len(objective["raw_components"]) == 6, objective
    assert abs(sum(objective["weighted_components"].values()) - objective["total"]) < 1e-8
    assert 0 < completed["evaluations"] <= args.evaluations
    snapshot_path = args.output / "snapshot.json"
    snapshot_path.write_text(json.dumps(completed["snapshot"], indent=2))
    with (
        (args.output / "direct.stdout").open("x") as stdout,
        (args.output / "direct.stderr").open("x") as stderr,
    ):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("fold.py")),
                str(snapshot_path),
                "--output",
                str(args.output / "direct"),
            ],
            check=True,
            stdout=stdout,
            stderr=stderr,
        )
    direct = json.loads((args.output / "direct" / "result.json").read_text())
    assert direct["objective"] == objective
    structures = 0
    heavy_structures = 0
    for artifact in completed["result"]["artifacts"]:
        with urlopen(
            args.api + f"/runs/{run_id}/artifacts/{artifact['id']}", timeout=15
        ) as response:
            content = response.read()
        assert len(content) == artifact["size_bytes"]
        assert sha256(content).hexdigest() == artifact["sha256"]
        (args.output / f"{artifact['id']}.{artifact['format']}").write_bytes(content)
        if artifact["kind"] != "structure":
            continue
        structures += 1
        corresponding = [
            item
            for item in direct["artifacts"]
            if item["kind"] == "structure" and item["format"] == artifact["format"]
        ]
        assert any(item["sha256"] == artifact["sha256"] for item in corresponding)
        if artifact["format"] in ("pdb", "cif", "mmcif"):
            decoder = (
                PDBParser(PERMISSIVE=False, QUIET=False)
                if artifact["format"] == "pdb"
                else MMCIFParser(QUIET=False)
            )
            model = decoder.get_structure("result", StringIO(content.decode()))[0]
            residues = list(model.get_residues())
            assert len(residues) == len(sequence)
            names = [{atom.name for atom in residue} for residue in residues]
            heavy = any(atoms != {"N", "CA", "C", "O"} for atoms in names)
            heavy_structures += heavy
            for index, (code, residue, atoms) in enumerate(
                zip(sequence, residues, names, strict=True)
            ):
                chemistry = residue_chemistry(code)
                assert residue.resname == chemistry.component_id
                expected = {"N", "CA", "C", "O"}
                if heavy:
                    expected = {
                        atom.name
                        for atom in chemistry.atoms
                        if atom.element != "H" and atom.name != "OXT"
                    }
                    if index == len(sequence) - 1:
                        expected.add("OXT")
                    assert all(atom.element in {"C", "N", "O", "S"} for atom in residue)
                assert atoms == expected
    assert structures
    if args.algorithm == "hybrid":
        assert heavy_structures >= 4, "Both reconstructed and refined PDB/mmCIF stages are required"
        analysis = request(f"/runs/{run_id}/analysis")
        hybrid = analysis["hybrid"]
        assert hybrid["atomic"] is not None and hybrid["atomic_unavailable_reason"] is None
        assert {model["stage"] for model in hybrid["models"]} == {
            "initial",
            "ga",
            "remc",
            "backbone",
            "reconstructed",
            "refined",
        }
        assert sum(stage["evaluations"] for stage in hybrid["stages"]) == completed["evaluations"]
        (args.output / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    reused = request("/runs", "POST", payload)
    assert reused["disposition"] == "reused" and reused["run"]["id"] == run_id
    cancel_payload = {
        **payload,
        "seed": 20261206,
        "budget": {"max_evaluations": 100000, "max_wall_ms": 120000},
    }
    cancellation = request("/runs", "POST", cancel_payload)["run"]
    active = wait(cancellation["id"], running=True)
    assert active["status"] == "running", active
    request(f"/runs/{active['id']}/cancellation", "POST")
    cancelled = wait(active["id"])
    assert cancelled["status"] == "cancelled" and cancelled["result"] is None
    (args.output / "cancelled.json").write_text(json.dumps(cancelled, indent=2))
    (args.output / "observations.json").write_text(json.dumps(observations, indent=2))
    print(
        json.dumps(
            {
                "entry_id": entry_id,
                "run_id": run_id,
                "cancelled_run_id": active["id"],
                "evaluations": completed["evaluations"],
                "objective": objective,
                "observed_updates": len(observations),
                "structure_artifacts": structures,
                "heavy_structure_artifacts": heavy_structures,
                "direct_parity": True,
                "reused": True,
                "cancelled": True,
            }
        )
    )


if __name__ == "__main__":
    main()
