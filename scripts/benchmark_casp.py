#!/usr/bin/env python3
"""SSD-only native CASP experiments. Folding and reference scoring are separate commands.

Fold consumes a frozen protocol's sequence/settings/exclusions, never a reference file.
Resource peaks are sampled sums over the worker process tree, including native children;
RSS double-counts shared pages, PSS apportions them. Sampling can miss short-lived peaks.
Native work is retained once (no copying large databases, fragments or trajectories).
"""

import argparse
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from hashlib import sha256
from pathlib import Path

from proteinlab.engine.scientific_storage import require_scientific_storage

ROOT = Path(__file__).resolve().parents[1]
THREADS = {key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


def write_json(path: Path, data: dict) -> None:
    require_scientific_storage(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def target_from(protocol: dict, identifier: str) -> dict:
    targets = protocol["constructs"]
    if isinstance(targets, list):
        return next(item for item in targets if item["id"] == identifier)
    return targets[identifier]


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        from hashlib import file_digest

        return file_digest(stream, "sha256").hexdigest()


def sources() -> dict:
    paths = [Path(__file__).resolve(), *sorted((ROOT / "src/proteinlab/engine").glob("*.py"))]
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def native_solver(engine: str):
    from proteinlab.engine import quark_native, rosetta_cm, rosetta_native

    return {
        "rosetta": (rosetta_native, rosetta_native.rosetta_solver),
        "rosetta-cm": (rosetta_cm, rosetta_cm.rosetta_cm_solver),
        "quark": (quark_native, quark_native.quark_solver),
    }[engine]


def seal_library(spec: dict, target: dict, denied: list[str]) -> dict:
    library = Path(spec["path"]).resolve(strict=True)
    require_scientific_storage(library)
    manifest_path = library / "manifest.json"
    if file_hash(manifest_path) != spec["manifest_sha256"]:
        raise ValueError("Template library seal mismatch")
    manifest = json.loads(manifest_path.read_bytes())
    cutoff = target["prediction_cutoff_date"]
    for identifier, record in manifest["templates"].items():
        if identifier[:4].lower() in denied or record["release_date"] >= cutoff:
            raise ValueError(f"Prohibited or post-cutoff template: {identifier}")
        coordinates = library / "coordinates" / f"{identifier}.pdb"
        if file_hash(coordinates) != record["coordinate_sha256"]:
            raise ValueError(f"Template coordinate checksum mismatch: {identifier}")
    for name, digest in manifest["files"].items():
        path = library / name
        if not path.resolve().is_relative_to(library) or file_hash(path) != digest:
            raise ValueError(f"Template database checksum mismatch: {name}")
    return {
        "path": str(library),
        "manifest_sha256": spec["manifest_sha256"],
        "version": manifest["version"],
    }


def prepare_request(args) -> dict:
    from proteinlab.engine.backbone_io import MAX_ANALYSIS_RESIDUES
    from proteinlab.engine.contracts import ExecutionBudget, RunSnapshot

    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    target = target_from(protocol, args.target)
    _module, factory = native_solver(args.engine)
    if args.rosetta_parallel and args.engine != "rosetta":
        raise ValueError("--rosetta-parallel requires --engine rosetta")
    solver = factory(parallel=True) if args.rosetta_parallel else factory()
    sequence = target["sequence"]
    if not solver.min_sequence_length <= len(sequence) <= MAX_ANALYSIS_RESIDUES:
        raise ValueError("Research sequence is outside native minimum/shared analysis cap")
    denied = sorted({item.lower() for item in target["denied_pdb_ids"]})
    if not denied or any(not re.fullmatch(r"[0-9a-z]{4}", item) for item in denied):
        raise ValueError("Frozen target must declare exact four-character denied PDB IDs")
    parameters = solver.parameter_model.model_validate(json.loads(args.parameters)).model_dump()
    if args.engine == "quark" and "excluded_quark_donors" not in target:
        raise ValueError("QUARK benchmark protocol must declare expected exact donor exclusions")
    experiment = protocol.get("experiment")
    if experiment is not None:
        expected_parameters = solver.parameter_model.model_validate(
            experiment["parameters"][args.engine]
        ).model_dump()
        if (
            args.seed != experiment["seed"]
            or args.wall_seconds != experiment["wall_seconds"]
            or args.sample_seconds != experiment["sample_seconds"]
            or parameters != expected_parameters
        ):
            raise ValueError(
                "Requested seed, wall budget, sampling or native parameters differ from frozen experiment"
            )
    defaults = solver.parameter_model().model_dump()
    if parameters != defaults and not args.deviation:
        raise ValueError("Changed native sampling settings require --deviation documentation")
    snapshot = RunSnapshot(
        sequence=sequence,
        algorithm_id=solver.algorithm_id,
        implementation_version=solver.implementation_version,
        parameter_schema_version=solver.parameter_schema_version,
        default_policy_version=solver.default_policy_version,
        parameters=parameters,
        seed=args.seed,
        budget=ExecutionBudget(max_evaluations=1, max_wall_ms=round(args.wall_seconds * 1000)),
        representation=solver.default_representation,
        science=solver.science,
    )
    request = {
        "target": args.target,
        "protocol_sha256": sha256(raw).hexdigest(),
        "snapshot": snapshot.model_dump(mode="json"),
        "denied_pdb_ids": denied,
        "excluded_quark_donors": target.get("excluded_quark_donors", []),
        "deviation": args.deviation,
        "research_length_override": len(sequence) > 50,
        "thread_environment": THREADS,
        "native_worker_ceiling": os.environ.get("PROTEINLAB_NATIVE_WORKERS"),
        "source_sha256": sources(),
        "python": sys.version,
        "sample_interval_seconds": args.sample_seconds,
        "reference_policy": "No reference coordinates or AlphaFold predictions supplied to fold",
        "donor_policy": "original QUARK benchmark mode, identity cutoff 0.30"
        if args.engine == "quark"
        else "exact PDB donor exclusions; contemporary vall, not historical CASP recreation",
    }
    if args.engine == "rosetta-cm":
        request["template_library"] = seal_library(protocol["template_library"], target, denied)
        datasets = request["snapshot"]["science"]["datasets"]
        datasets["template_library"] = "sha256:" + request["template_library"]["manifest_sha256"]
        datasets["template_library_scope"] = request["template_library"]["version"]
    return request


def usage() -> dict:
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "user_cpu_seconds": own.ru_utime + children.ru_utime,
        "system_cpu_seconds": own.ru_stime + children.ru_stime,
    }


def worker(run: Path) -> int:
    from proteinlab.engine.contracts import ExecutionContext, RunSnapshot
    from proteinlab.engine.native_output import native_result

    require_scientific_storage(run)
    request = json.loads((run / "request.json").read_bytes())
    snapshot = RunSnapshot.model_validate(request["snapshot"])
    module, _ = native_solver(snapshot.algorithm_id)
    started = time.monotonic()
    deadline = started + snapshot.budget.max_wall_ms / 1000
    work = run / "work"
    require_scientific_storage(work)
    work.mkdir()
    os.environ["TMPDIR"] = str(work)
    tempfile.tempdir = str(work)
    events = run / "stages.jsonl"

    def checkpoint():
        require_scientific_storage(work)
        if time.monotonic() >= deadline:
            raise TimeoutError("Native benchmark wall budget exhausted")

    def progress(event):
        require_scientific_storage(events)
        with events.open("a", encoding="utf-8") as stream:
            stream.write(event.model_dump_json() + "\n")

    context = ExecutionContext(
        checkpoint=checkpoint,
        progress=progress,
        remaining_seconds=lambda: max(0, deadline - time.monotonic()),
    )
    result = {"status": "failed"}
    try:
        if snapshot.algorithm_id == "quark":
            root, library, nr = module._paths()
            require_scientific_storage(root, library, nr)
            module._require_installation(root, library, nr)
            prediction = module._predict(
                snapshot,
                context,
                root,
                library,
                nr,
                work,
                benchmark=True,
                excluded_donors=frozenset(request["excluded_quark_donors"]),
            )
        else:
            denied = run / "denied-pdb.txt"
            require_scientific_storage(denied)
            denied.write_text("\n".join(request["denied_pdb_ids"]) + "\n", encoding="ascii")
            if snapshot.algorithm_id == "rosetta":
                root = module._root()
                require_scientific_storage(root)
                module._require_installation(root)
                prediction = module._predict(snapshot, context, root, work, denied_pdb=denied)
            else:
                seal = request["template_library"]
                os.environ["PROTEINLAB_ROSETTA_CM_LIBRARY"] = seal["path"]
                # Scoped research library seal, retaining all original executable/data checks.
                module.LIBRARY_DIGEST = seal["manifest_sha256"]
                module.LIBRARY_VERSION = seal["version"]
                installation = module._installation()
                require_scientific_storage(*installation[:3])
                prediction = module._predict(
                    snapshot, context, work, installation, denied_pdb=denied
                )
        checkpoint()
        packaged = native_result(snapshot, prediction)
        output = run / "prediction.pdb"
        require_scientific_storage(output)
        output.write_bytes(prediction.pdb)
        result.update(
            status="completed",
            prediction_sha256=sha256(prediction.pdb).hexdigest(),
            metrics={key: value.model_dump(mode="json") for key, value in packaged.metrics.items()},
            objective=prediction.objective.model_dump(mode="json")
            if prediction.objective
            else None,
        )
    except Exception as error:  # noqa: BLE001 - retain failed runs with traceback
        name = type(error).__name__
        result.update(
            status="timed_out"
            if isinstance(error, TimeoutError)
            else "no_template_match"
            if name == "NoTemplateMatch"
            else "failed",
            error_type=name,
            error=str(error),
            traceback=traceback.format_exc(),
        )
    result.update(wall_seconds=time.monotonic() - started, **usage())
    write_json(run / "worker-result.json", result)
    return 0 if result["status"] == "completed" else 1


def process_sample(root: int) -> tuple[dict, dict[int, str]]:
    """Read Linux /proc; PSS is unavailable for a sample if any member denies smaps."""
    records = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            records[int(entry.name)] = (int(fields[1]), fields[19], entry)
        except (OSError, ValueError, IndexError):
            continue
    members = {root}
    while True:
        expanded = members | {pid for pid, (ppid, _, _) in records.items() if ppid in members}
        if expanded == members:
            break
        members = expanded
    rss = pss = count = 0
    complete = True
    identities = {}
    for pid in members:
        if pid not in records:
            continue
        _, identity, path = records[pid]
        identities[pid] = identity
        try:
            status = (path / "status").read_text()
            match = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
            rss += int(match[1]) if match else 0
            smaps = (path / "smaps_rollup").read_text()
            pss += int(re.search(r"^Pss:\s+(\d+)", smaps, re.MULTILINE)[1])
            count += 1
        except (OSError, TypeError):
            complete = False
    return {
        "rss_kib": rss,
        "pss_kib": pss if complete else None,
        "process_count": count,
    }, identities


def kill_tracked(identities: dict[int, str]) -> None:
    for pid, identity in identities.items():
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            if fields[19] == identity:
                os.kill(pid, signal.SIGKILL)
        except (OSError, IndexError):
            pass


def native_evidence(work: Path) -> dict:
    """Extract only observed native log values; no proposal/evaluation estimates."""
    runs = {}
    for path in sorted(work.glob("out*E.d")):
        text = path.read_text(errors="replace")
        settings = re.search(r"Lch=(\d+), N_cycle=(\d+), N_rep=(\d+), n_sweep=(\d+)", text)
        cycles = [int(value) for value in re.findall(r"doing i_cycle=\s*(\d+)", text)]
        runs[path.name] = {
            "settings_length_cycles_replicas_sweeps": list(map(int, settings.groups()))
            if settings
            else None,
            "last_reported_cycle_index": max(cycles) if cycles else None,
            "minimum_energy_observations": [
                float(value) for value in re.findall(r"E_min=\s*([-+0-9.eE]+)", text)
            ],
        }
    clustering = {}
    summary = work / "rst.dat"
    if summary.is_file():
        text = summary.read_text(errors="replace")
        for name, pattern in {
            "retained_structures": r"Total number of structures=\s*(\d+)",
            "structures_in_use": r"Number of structure in use=\s*(\d+)",
            "clusters": r"Number of clusters:\s*(\d+)",
        }.items():
            match = re.search(pattern, text)
            clustering[name] = int(match[1]) if match else None
    small = []
    for path in sorted(work.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.suffix in (".log", ".fsc", ".d"):
            small.append(
                {
                    "path": str(path.relative_to(work)),
                    "bytes": path.stat().st_size,
                    "sha256": file_hash(path),
                }
            )
    return {
        "quark_runs": runs,
        "spicker": clustering,
        "logs_and_scores": small,
        "evaluation_count": None,
        "evaluation_count_reason": "Original engines do not expose a shared candidate-score counter",
    }


def fold(args) -> int:
    if args.wall_seconds <= 0 or not 0.1 <= args.sample_seconds <= 30:
        raise ValueError("Positive wall budget and 0.1–30 second sample interval required")
    require_scientific_storage(args.output)
    request = prepare_request(args)
    require_scientific_storage(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    run = args.output.resolve()
    write_json(run / "request.json", request)
    require_scientific_storage(run / "worker.log", run / "resources.jsonl")
    started = time.monotonic()
    peaks = {"rss_kib": 0, "pss_kib": None}
    samples = 0
    tracked = {}
    forced = False
    with (run / "worker.log").open("x") as log, (run / "resources.jsonl").open("x") as stream:
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_worker", str(run)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, **THREADS},
            start_new_session=True,
        )
        try:
            while child.poll() is None:
                sample, identities = process_sample(child.pid)
                tracked.update(identities)
                sample["elapsed_seconds"] = time.monotonic() - started
                require_scientific_storage(run)
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
                samples += 1
                for key, previous in peaks.items():
                    if sample[key] is not None:
                        peaks[key] = max(previous or 0, sample[key])
                # Cooperating native wrappers own child process groups and clean up on timeout.
                if time.monotonic() - started > args.wall_seconds + 15:
                    forced = True
                    kill_tracked(tracked)
                    break
                time.sleep(args.sample_seconds)
        except BaseException:
            kill_tracked(tracked)
            child.wait()
            raise
        child.wait()
    path = run / "worker-result.json"
    result = (
        json.loads(path.read_bytes())
        if path.exists()
        else {
            "status": "timed_out" if forced else "failed",
            "error": "Worker exited without result",
            "cpu_unavailable_reason": "Worker killed before getrusage self+children could be retained",
        }
    )
    result.update(
        worker_exit_code=child.returncode,
        forced_kill=forced,
        full_wall_seconds=time.monotonic() - started,
        sampled_peak=peaks,
        memory_method="process-tree sum, KiB; RSS includes shared pages repeatedly; PSS apportions shared pages",
        sampling_interval_seconds=args.sample_seconds,
        sample_count=samples,
        memory_limitations="Sampled peaks can miss short-lived processes; incomplete PSS samples are null",
        native_evidence=native_evidence(run / "work"),
    )
    write_json(run / "result.json", result)
    print(json.dumps({"status": result["status"], "run": str(run)}))
    return 0 if result["status"] == "completed" else 1


def score(args) -> int:
    from collections import Counter

    import numpy as np
    from benchmark_native_folding import (
        agreement_metrics,
        native_heavy_geometry,
        reference_positions,
    )

    from proteinlab.engine.geometry import extract_torsions
    from proteinlab.engine.native_output import read_native_backbone
    from proteinlab.engine.ramachandran import observe_torsions

    require_scientific_storage(args.run)
    scratch = args.run / "scoring-scratch"
    require_scientific_storage(scratch)
    scratch.mkdir(exist_ok=True)
    tempfile.tempdir = str(scratch)
    request = json.loads((args.run / "request.json").read_bytes())
    raw = args.protocol.read_bytes()
    if sha256(raw).hexdigest() != request["protocol_sha256"] or args.target != request["target"]:
        raise ValueError("Scoring protocol/target differs from frozen fold request")
    result = json.loads((args.run / "result.json").read_bytes())
    if result["status"] != "completed":
        raise ValueError("Cannot score unsuccessful fold")
    target = target_from(json.loads(raw), args.target)
    reference = args.reference.read_bytes()
    if sha256(reference).hexdigest() != target["experimental_sha256"]:
        raise ValueError("Experimental reference checksum mismatch")
    sequence = request["snapshot"]["sequence"]
    prediction = (args.run / "prediction.pdb").read_bytes()
    if sha256(prediction).hexdigest() != result["prediction_sha256"]:
        raise ValueError("Retained prediction checksum mismatch")
    coordinates = read_native_backbone(prediction, sequence)
    ref = reference_positions(reference, sequence, target["chain"], target["first_author_residue"])
    cn = np.linalg.norm(coordinates[:-1, 2] - coordinates[1:, 0], axis=1)
    data = {
        "protocol_sha256": request["protocol_sha256"],
        "experimental_sha256": target["experimental_sha256"],
        "prediction_sha256": result["prediction_sha256"],
        "reference_model": 1,
        "validation_tools_sha256": {
            "USalign": file_hash(args.usalign),
            "TMscore": file_hash(args.tmscore),
        },
        "validation_code_sha256": {
            name: file_hash(ROOT / name)
            for name in (
                "scripts/benchmark_casp.py",
                "scripts/benchmark_native_folding.py",
                "scripts/benchmark_sampling.py",
                "src/proteinlab/engine/atomic.py",
                "src/proteinlab/engine/structural_metrics.py",
            )
        },
        **agreement_metrics(sequence, coordinates[:, 1], ref, args.usalign, args.tmscore),
        "heavy_sterics": native_heavy_geometry(prediction, sequence),
        "peptide_cn_angstrom_min_max": [float(cn.min()), float(cn.max())],
        "ramachandran": dict(
            Counter(
                item.region.value
                for item in observe_torsions(sequence, extract_torsions(coordinates))
                if item is not None
            )
        ),
    }
    write_json(args.run / "experimental-metrics.json", data)
    print(json.dumps(data, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    f = commands.add_parser("fold")
    f.add_argument("--protocol", required=True, type=Path)
    f.add_argument("--target", required=True)
    f.add_argument("--engine", required=True, choices=("rosetta", "rosetta-cm", "quark"))
    f.add_argument("--seed", required=True, type=int)
    f.add_argument("--wall-seconds", required=True, type=float)
    f.add_argument("--output", required=True, type=Path)
    f.add_argument(
        "--parameters",
        default="{}",
        help="Native parameter JSON; omitted fields use original defaults",
    )
    f.add_argument("--deviation", help="Required documentation for nondefault native budgets")
    f.add_argument("--sample-seconds", type=float, default=1.0)
    f.add_argument("--rosetta-parallel", action="store_true")
    s = commands.add_parser("score")
    s.add_argument("--protocol", required=True, type=Path)
    s.add_argument("--target", required=True)
    s.add_argument("--run", required=True, type=Path)
    s.add_argument("--reference", required=True, type=Path)
    s.add_argument("--usalign", type=Path, default=ROOT / ".local/tools/USalign")
    s.add_argument("--tmscore", type=Path, default=ROOT / ".local/tools/TMscore")
    w = commands.add_parser("_worker", help=argparse.SUPPRESS)
    w.add_argument("run", type=Path)
    args = parser.parse_args()
    return (
        worker(args.run)
        if args.command == "_worker"
        else fold(args)
        if args.command == "fold"
        else score(args)
    )


if __name__ == "__main__":
    raise SystemExit(main())
