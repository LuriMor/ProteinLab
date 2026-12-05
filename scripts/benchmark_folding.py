#!/usr/bin/env python3
"""Run a frozen optimization smoke protocol with real installed solver snapshots."""

import argparse
import json
import os
import platform
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from proteinlab.engine.contracts import ExecutionBudget, RunSnapshot
from proteinlab.engine.registry import INSTALLED_SOLVERS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "codex/benchmarks/classical-smoke-v1.json",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    solver = INSTALLED_SOLVERS.lookup(args.algorithm, args.version)
    if solver is None:
        parser.error("The exact solver version is unavailable")
    raw_protocol = args.protocol.read_bytes()
    protocol = json.loads(raw_protocol)
    budget = ExecutionBudget.model_validate(protocol["budget"])
    snapshots = []
    for construct in protocol["constructs"]:
        solver.check_limits(construct["sequence"], budget)
        for seed in protocol["seeds"]:
            snapshots.append(
                (
                    construct["id"],
                    RunSnapshot(
                        sequence=construct["sequence"],
                        seed=seed,
                        budget=budget,
                        algorithm_id=solver.algorithm_id,
                        implementation_version=solver.implementation_version,
                        parameter_schema_version=solver.parameter_schema_version,
                        default_policy_version=solver.default_policy_version,
                        parameters=solver.parameter_model().model_dump(mode="json"),
                        representation=solver.default_representation,
                        science=solver.science,
                    ),
                )
            )
    args.output.mkdir(parents=True, exist_ok=False)
    # Freeze every effective input before running any case.
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    modules = {
        name: sha256(Path(module.__file__).read_bytes()).hexdigest()
        for name, module in tuple(sys.modules.items())
        if name.startswith("proteinlab.engine") and getattr(module, "__file__", "").endswith(".py")
    }
    child_environment = os.environ.copy()
    threads = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    child_environment.update(threads)
    manifest = {
        "code_revision": revision,
        "loaded_engine_source_sha256": modules,
        "python": sys.version,
        "platform": platform.platform(),
        "thread_limits": threads,
        "protocol": protocol,
        "protocol_sha256": sha256(raw_protocol).hexdigest(),
        "snapshots": [
            {"construct": name, **snap.model_dump(mode="json")} for name, snap in snapshots
        ],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    for index, (name, snapshot) in enumerate(snapshots):
        case = args.output / f"{index:02d}-{name}-{snapshot.seed}"
        case.mkdir()
        snapshot_file = case / "snapshot.json"
        snapshot_file.write_text(snapshot.model_dump_json(indent=2) + "\n")
        started = perf_counter()
        with (
            (case / "stdout.json").open("x") as stdout,
            (case / "stderr.jsonl").open("x") as stderr,
        ):
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("fold.py")),
                    str(snapshot_file),
                    "--output",
                    str(case / "result"),
                ],
                check=False,
                env=child_environment,
                stdout=stdout,
                stderr=stderr,
            )
        row = {
            "construct": name,
            "seed": snapshot.seed,
            "snapshot_sha256": snapshot.identity(),
            "process_wall_seconds": perf_counter() - started,
            "exit_code": completed.returncode,
        }
        if completed.returncode == 0:
            result = json.loads((case / "result/result.json").read_text())
            row.update(
                {key: result[key] for key in ("objective", "evaluations", "termination", "metrics")}
            )
        else:
            row["failure_log"] = str(case / "stderr.jsonl")
        rows.append(row)
        (args.output / "rows.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
