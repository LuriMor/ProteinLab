#!/usr/bin/env python3
"""Run frozen equal-cap coarse-plus-packing variants, preserving every actual output."""

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time

from pydantic import BaseModel

from proteinlab.engine.annealing import SEARCH_VERSION as SA_VERSION
from proteinlab.engine.atomic import audit_atomic_geometry, export_atomic_mmcif, export_atomic_pdb
from proteinlab.engine.atomic_packing import PACKING_VERSION
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext, ExecutionDeadlineExceeded
from proteinlab.engine.energy import EnergyConfig, MolecularEvaluator
from proteinlab.engine.genetic import SEARCH_VERSION as GA_VERSION
from proteinlab.engine.hybrid import (
    SEARCH_VERSION,
    STAGES,
    HybridConfig,
    evaluation_allocation,
    run_pipeline,
)
from proteinlab.engine.hybrid_solver import HYBRID_VERSION, hybrid_library, installed_hybrid
from proteinlab.engine.replica_exchange import SEARCH_VERSION as REMC_VERSION
from proteinlab.engine.structure import export_mmcif, export_pdb, validate_geometry

ROOT = Path(__file__).resolve().parents[1]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def as_json(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"Unsupported JSON value {type(value).__name__}")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=as_json, allow_nan=False) + "\n")


def write_structure(folder: Path, name: str, pdb: str, mmcif: str) -> dict:
    output = {}
    for extension, content in (("pdb", pdb), ("mmcif", mmcif)):
        path = folder / f"{name}.{extension}"
        payload = content.encode()
        path.write_bytes(payload)
        output[extension] = {
            "file": path.name,
            "sha256": sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
    return output


def check_protocol(protocol: dict) -> None:
    version = {
        "ga": GA_VERSION,
        "remc": REMC_VERSION,
        "sa": SA_VERSION,
        "atomic_packing": PACKING_VERSION,
        "hybrid": SEARCH_VERSION,
        "installed_hybrid": HYBRID_VERSION,
    }
    solver = installed_hybrid()
    if (
        protocol["implementation_versions"] != version
        or protocol["science"] != solver.science.model_dump(mode="json")
        or protocol["default_policy_version"] != solver.default_policy_version
        or protocol["stage_order"] != list(STAGES)
        or tuple(protocol["variants"]["hybrid"])
        != evaluation_allocation(protocol["budget"]["max_evaluations"])
    ):
        raise ValueError("The current implementation or science does not match the frozen protocol")
    source = (ROOT / protocol["construct_source"]).read_bytes()
    if (
        sha256(source).hexdigest() != protocol["construct_source_sha256"]
        or json.loads(source)["constructs"] != protocol["constructs"]
    ):
        raise ValueError("The frozen source constructs differ from their recorded source")
    for allocation in protocol["variants"].values():
        if (
            sum(allocation[:-1]) != protocol["coarse_cap"]
            or allocation[-1] != protocol["packing_cap"]
        ):
            raise ValueError("Every frozen variant must preserve the domain caps")


def measure(sequence, seed, allocation, budget, config, weights, library, folder):
    coarse_calls = last_reported = 0
    started, cpu_started = monotonic(), process_time()
    deadline = started + budget.max_wall_ms / 1000
    evaluator = MolecularEvaluator(sequence, weights)

    def score(model):
        nonlocal coarse_calls
        coarse_calls += 1
        return evaluator.evaluate(model)

    def checkpoint():
        if monotonic() >= deadline:
            raise ExecutionDeadlineExceeded("The benchmark case exhausted its shared wall cap")

    def progress(point):
        nonlocal last_reported
        last_reported = point.evaluations

    try:
        result = run_pipeline(
            sequence,
            evaluate=score,
            library=library,
            config=config,
            budget=budget,
            seed=seed,
            allocation=allocation,
            context=ExecutionContext(
                checkpoint=checkpoint,
                progress=progress,
                remaining_seconds=lambda: deadline - monotonic(),
            ),
        )
    except (ExecutionDeadlineExceeded, ValueError) as error:
        return {
            "status": "failed",
            "error_type": type(error).__name__,
            "message": str(error),
            "wall_seconds": monotonic() - started,
            "cpu_seconds": process_time() - cpu_started,
            "coarse_evaluations": coarse_calls,
            "atomic_evaluations": None,
            "last_reported_evaluations": last_reported,
        }
    row = {
        "status": "completed"
        if result.atomic is not None and not result.pending_stages
        else "partial",
        "termination": result.termination,
        "wall_seconds": monotonic() - started,
        "cpu_seconds": process_time() - cpu_started,
        "coarse_evaluations": coarse_calls,
        "atomic_evaluations": result.evaluations - coarse_calls,
        "evaluations": result.evaluations,
        "initial_coarse_objective": result.initial_objective,
        "best_coarse_objective": result.best_objective,
        "stages": [asdict(stage) for stage in result.stages],
        "pending_stages": result.pending_stages,
        "atomic_unavailable_reason": result.atomic_unavailable_reason,
    }
    audit_started = monotonic()
    geometry = validate_geometry(result.best_model)
    row["backbone_geometry"] = {**asdict(geometry), "valid": geometry.valid}
    models = {
        "backbone": write_structure(
            folder,
            "backbone",
            export_pdb(result.best_model, optimized=True),
            export_mmcif(result.best_model, optimized=True),
        )
    }
    if result.atomic is not None:
        atom_result = result.atomic
        for name, model, score, refined in (
            ("reconstructed", atom_result.initial_model, atom_result.initial_score, False),
            ("refined", atom_result.best_model, atom_result.best_score, True),
        ):
            models[name] = {
                **write_structure(
                    folder,
                    name,
                    export_atomic_pdb(model, refined=refined),
                    export_atomic_mmcif(model, refined=refined),
                ),
                "packing": asdict(score),
                "geometry": asdict(audit_atomic_geometry(model, library)),
            }
    row["models"] = models
    row["audit_and_export_wall_seconds"] = monotonic() - audit_started
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", type=Path, default=ROOT / "codex/benchmarks/complete-pipeline-v1.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    threads = {name: os.environ.get(name) for name in THREADS}
    if any(value != "1" for value in threads.values()):
        parser.error("Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")

    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    check_protocol(protocol)
    budget = ExecutionBudget.model_validate(protocol["budget"])
    config = HybridConfig.model_validate(protocol["parameters"])
    weights = EnergyConfig.model_validate(protocol["energy_weights"])
    library = hybrid_library()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_bytes(raw)
    write_json(
        args.output / "manifest.json",
        {
            "protocol_sha256": sha256(raw).hexdigest(),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "engine_source_sha256": {
                path.name: sha256(path.read_bytes()).hexdigest()
                for path in sorted((ROOT / "src/proteinlab/engine").glob("*.py"))
            },
            "python": sys.version,
            "platform": platform.platform(),
            "numeric_threads": threads,
            "simultaneous_cases": 1,
        },
    )
    with (args.output / "rows.jsonl").open("x", buffering=1) as output:
        for construct in protocol["constructs"]:
            for seed in protocol["seeds"]:
                for variant, allocation in protocol["variants"].items():
                    label = f"{construct['id']}-{seed}-{variant}"
                    folder = args.output / label
                    folder.mkdir()
                    row = measure(
                        construct["sequence"],
                        seed,
                        tuple(allocation),
                        budget,
                        config,
                        weights,
                        library,
                        folder,
                    )
                    row.update(
                        {
                            "case": label,
                            "variant": variant,
                            "construct": construct["id"],
                            "seed": seed,
                            "allocation": allocation,
                        }
                    )
                    output.write(json.dumps(row, default=as_json, allow_nan=False) + "\n")
                    print(
                        f"{label} {row['status']} {row.get('evaluations', 'unavailable')}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
