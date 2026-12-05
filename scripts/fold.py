#!/usr/bin/env python3
"""Run an exact resolved scientific snapshot without HTTP or a database."""

import argparse
import json
import signal
import sys
from hashlib import sha256
from pathlib import Path

from proteinlab.engine.contracts import (
    ExecutionCancelled,
    ExecutionContext,
    RunProgress,
    RunSnapshot,
)
from proteinlab.engine.registry import INSTALLED_SOLVERS, run_solver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Fully resolved RunSnapshot JSON")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    snapshot = RunSnapshot.model_validate_json(args.snapshot.read_bytes())
    if INSTALLED_SOLVERS.lookup(snapshot.algorithm_id, snapshot.implementation_version) is None:
        parser.error("The snapshot's exact solver version is not installed")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "snapshot.json").write_text(snapshot.model_dump_json(indent=2) + "\n")
    cancelled = False

    def interrupt(_signal: int, _frame: object) -> None:
        nonlocal cancelled
        cancelled = True

    def checkpoint() -> None:
        if cancelled:
            raise ExecutionCancelled("Interrupted from terminal")

    signal.signal(signal.SIGINT, interrupt)
    with (args.output / "progress.jsonl").open("x") as progress_file:

        def progress(value: RunProgress) -> None:
            line = value.model_dump_json()
            progress_file.write(line + "\n")
            progress_file.flush()
            print(line, file=sys.stderr, flush=True)

        try:
            result = run_solver(
                INSTALLED_SOLVERS,
                snapshot,
                ExecutionContext(checkpoint=checkpoint, progress=progress),
            )
        except Exception as error:
            (args.output / "failure.json").write_text(
                json.dumps({"exception": type(error).__name__, "message": str(error)}, indent=2)
                + "\n"
            )
            raise

    artifacts = []
    for index, artifact in enumerate(result.artifacts):
        name = f"{index:02d}-{artifact.kind.value}.{artifact.format}"
        (args.output / name).write_bytes(artifact.content)
        artifacts.append(
            {
                "path": name,
                "kind": artifact.kind.value,
                "format": artifact.format,
                "schema_version": artifact.schema_version,
                "size": len(artifact.content),
                "sha256": sha256(artifact.content).hexdigest(),
            }
        )
    record = result.model_dump(mode="json", exclude={"artifacts"})
    record["artifacts"] = artifacts
    (args.output / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "termination": result.termination,
                "evaluations": result.evaluations,
                "objective": record["objective"],
            }
        )
    )


if __name__ == "__main__":
    main()
