#!/usr/bin/env python3
"""Run sealed ProteinLab-CASP cells and score their saved models independently."""

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from benchmark_casp import ROOT, THREADS, file_hash, process_sample, usage, write_json

from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.scientific_storage import SCIENTIFIC_MOUNT, require_scientific_storage

PANEL = Path(__file__).with_name("proteinlab_casp_panel_v1.json")


def load(path: Path) -> dict:
    return json.loads(path.read_bytes())


def check_file(path: Path, expected: str) -> Path:
    if file_hash(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def save_model(path: Path, content: str) -> dict:
    require_scientific_storage(path)
    with path.open("xb") as stream:
        stream.write(content.encode("ascii"))
    return {"path": path.name, "sha256": file_hash(path)}


def worker(run: Path) -> int:
    from proteinlab.engine.atomic import export_atomic_pdb
    from proteinlab.engine.casp.guidance import GUIDE_POLICY, target_distances
    from proteinlab.engine.casp.inputs import PreparedInput, prepare
    from proteinlab.engine.casp.search import CaspConfig
    from proteinlab.engine.casp.search import fold as casp_fold
    from proteinlab.engine.reference_structure import parse_esmfold_structure
    from proteinlab.engine.structure import export_pdb, validate_geometry

    require_scientific_storage(run)
    request = load(run / "request.json")
    budget = ExecutionBudget.model_validate(request["budget"])
    started = time.monotonic()
    deadline = started + budget.max_wall_ms / 1000

    def checkpoint() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("ProteinLab-CASP benchmark exceeded its wall budget")

    context = ExecutionContext(
        checkpoint=checkpoint,
        progress=lambda event: None,
        remaining_seconds=lambda: max(0.0, deadline - time.monotonic()),
    )
    result = {"status": "failed"}
    try:
        parameters = dict(request["parameters"])
        mode = parameters.pop("mode")
        sequence = request["sequence"]
        evidence = request["evidence"]
        if "fragments" in evidence:
            fragments = evidence["fragments"]
            prepared = prepare(
                sequence,
                context=context,
                use_local_cache=False,
                fragment_path=Path(fragments["path"]),
                fragment_sha256=fragments["sha256"],
            )
        else:
            prepared = PreparedInput(
                sequence,
                (),
                {
                    "policy": "statistical torsion priors only",
                    "fragments": "disabled",
                    "target_specific_inputs": "disabled",
                    "network_requests": 0,
                },
            )
        restraints = ()
        guidance = None
        if mode == "hybrid":
            guide = evidence["esmfold"]
            path = check_file(Path(guide["path"]), guide["sha256"])
            restraints = target_distances(
                sequence, parse_esmfold_structure(path.read_bytes(), sequence)
            )
            if not restraints:
                raise ValueError("The pinned ESMFold guide has no eligible nonlocal restraints")
            guidance = {
                "mode": "ai_target_guided_reconstruction",
                "provider": "ESMFold v1",
                "sha256": guide["sha256"],
                "policy": GUIDE_POLICY,
            }
        result["preparation_seconds"] = time.monotonic() - started
        checkpoint()
        fold_started = time.monotonic()
        outcome = casp_fold(
            request["sequence"],
            prepared=prepared,
            config=CaspConfig(**parameters),
            budget=budget,
            seed=request["seed"],
            restraints=restraints,
            guide_provenance=guidance,
            context=context,
        )
        result["engine_seconds"] = time.monotonic() - fold_started
        statistics = asdict(outcome.statistics)
        statistics["energy_evaluations"] = outcome.evaluations
        statistics["coarse_evaluations_per_sampling_second"] = (
            outcome.statistics.coarse_evaluations * 1000 / outcome.statistics.sampling_ms
            if outcome.statistics.sampling_ms > 0
            else None
        )
        selected = save_model(run / "selected.pdb", export_pdb(outcome.selected, optimized=True))
        candidates = []
        for index, record in enumerate(outcome.archive):
            candidate = save_model(
                run / f"retained-{index:03}.pdb",
                export_pdb(record.model, optimized=True),
            )
            candidate["objective"] = float(record.total)
            candidate["trajectory"] = record.trajectory
            candidates.append(candidate)
        refined = None
        if outcome.refined is not None:
            refined = save_model(
                run / "refined.pdb",
                export_atomic_pdb(outcome.refined, refined=True),
            )
        geometry = validate_geometry(outcome.selected)
        result.update(
            status="completed",
            selected=selected,
            selected_geometry={"valid": geometry.valid, **asdict(geometry)},
            archive=candidates,
            refined=refined,
            statistics=statistics,
            termination=outcome.termination,
            refinement_status=outcome.refinement_status,
            input_provenance=outcome.provenance,
            selected_objective=outcome.selected_objective.model_dump(mode="json"),
            trace=[asdict(point) for point in outcome.trace],
        )
    except Exception as error:  # noqa: BLE001 - retain failed cells for the benchmark.
        traceback.print_exc()
        result.update(
            status="timed_out" if isinstance(error, TimeoutError) else "failed",
            reason=f"{type(error).__name__}: {error}",
        )
    result.update(worker_seconds=time.monotonic() - started, **usage())
    write_json(run / "worker-result.json", result)
    return 0 if result["status"] == "completed" else 1


def fold(args) -> int:
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    target = protocol["constructs"][args.target]
    if args.seed not in protocol["seeds"]:
        raise ValueError("Seed is outside the frozen protocol")
    budget = ExecutionBudget.model_validate(protocol["budget"])
    interval = protocol["sample_interval_seconds"]
    if not 0.05 <= interval <= 30:
        raise ValueError("Benchmark sample interval must be between 0.05 and 30 seconds")
    output = args.output.resolve()
    require_scientific_storage(output)
    evidence = {}
    fragment_library = protocol.get("fragment_library")
    if fragment_library and args.fragments is None and args.fragments_sha256 is None:
        path = SCIENTIFIC_MOUNT / fragment_library["path"]
        require_scientific_storage(path)
        expected = fragment_library["sha256"]
        evidence["fragments"] = {
            "path": str(check_file(path.resolve(strict=True), expected)),
            "sha256": expected,
        }
    for name in ("fragments", "esmfold"):
        path = getattr(args, name)
        expected = getattr(args, f"{name}_sha256")
        if path is None and expected is None:
            continue
        if path is None or expected is None:
            raise ValueError(f"Both a path and checksum are required for {name}")
        if target["split"] == "holdout":
            raise ValueError(
                "This held-out protocol excludes target-specific evidence and modern fragments"
            )
        require_scientific_storage(path)
        evidence[name] = {
            "path": str(check_file(path.resolve(strict=True), expected)),
            "sha256": expected,
        }
    if protocol["cases"][args.case]["mode"] == "hybrid" and "esmfold" not in evidence:
        raise ValueError("A hybrid development run requires a pinned ESMFold PDB")
    request = {
        "target": args.target,
        "split": target["split"],
        "sequence": target["sequence"],
        "case": args.case,
        "seed": args.seed,
        "budget": budget.model_dump(),
        "parameters": protocol["cases"][args.case],
        "protocol_sha256": sha256(raw).hexdigest(),
        "evidence": evidence,
        "prediction_cutoff_date": target["prediction_cutoff_date"],
        "denied_pdb_ids": target["denied_pdb_ids"],
        "threads": THREADS,
        "platform": platform.platform(),
        "python": sys.version,
        "source_sha256": {
            str(path.relative_to(ROOT)): file_hash(path)
            for path in (
                Path(__file__).resolve(),
                *sorted((ROOT / "src/proteinlab/engine").rglob("*.py")),
            )
        },
    }
    output.mkdir(parents=True)
    write_json(output / "request.json", request)
    started = time.monotonic()
    peaks = {"rss_kib": None, "pss_kib": None}
    samples = 0
    forced = False
    with (output / "worker.log").open("x") as log, (output / "resources.jsonl").open("x") as stream:
        child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_worker", str(output)],
            env={**os.environ, **THREADS, "TMPDIR": str(output)},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while child.poll() is None:
                sample, _ = process_sample(child.pid)
                elapsed = time.monotonic() - started
                if sample["process_count"]:
                    stream.write(json.dumps({"seconds": elapsed, **sample}) + "\n")
                    samples += 1
                    for key, previous in peaks.items():
                        if sample[key] is not None:
                            peaks[key] = max(previous or 0, sample[key])
                if elapsed > budget.max_wall_ms / 1000 + 10:
                    forced = True
                    break
                time.sleep(interval)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            child.wait()
    terminal = output / "worker-result.json"
    result = (
        load(terminal)
        if terminal.is_file()
        else {
            "status": "timed_out" if forced else "failed",
            "reason": "Worker exited before recording a result. See worker.log.",
        }
    )
    result.update(
        total_seconds=time.monotonic() - started,
        worker_exit_code=child.returncode,
        memory={
            "sampled_process_tree_peak_kib": peaks,
            "samples": samples,
            "interval_seconds": interval,
        },
    )
    write_json(output / "result.json", result)
    print(
        json.dumps({"run": str(output), "status": result["status"], "reason": result.get("reason")})
    )
    return 0 if result["status"] == "completed" else 1


def score(args) -> int:
    import numpy as np
    from benchmark_native_folding import (
        agreement_metrics,
        native_heavy_geometry,
        reference_positions,
    )

    from proteinlab.engine.geometry import extract_torsions
    from proteinlab.engine.native_output import read_native_backbone
    from proteinlab.engine.ramachandran import observe_torsions

    run = args.run.resolve(strict=True)
    require_scientific_storage(run)
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    request = load(run / "request.json")
    protocol_hash = sha256(raw).hexdigest()
    if request["protocol_sha256"] != protocol_hash:
        raise ValueError("The scoring and folding protocol hashes differ")
    target = protocol["constructs"][request["target"]]
    result = load(run / "result.json")
    reference = target.get("reference")
    report = {
        "protocol_sha256": protocol_hash,
        "target": request["target"],
        "split": target["split"],
        "case": request["case"],
        "seed": request["seed"],
        "reference": reference,
        "run_status": result["status"],
        "scope": "Best retained candidate is a retrospective archive maximum by GDT-TS, then TM-score.",
    }
    reference_path = args.reference or (SCIENTIFIC_MOUNT / reference["path"] if reference else None)
    if result["status"] != "completed" or reference_path is None or not reference_path.is_file():
        report.update(
            status="unscored",
            reason=result.get("reason") or "A pinned experimental reference is unavailable.",
        )
        write_json(run / "accuracy.json", report)
        print(json.dumps(report, indent=2))
        return 1
    if reference["kind"] != "experimental" or reference["model"] != 1:
        raise ValueError("This protocol requires a pinned experimental PDB model 1")
    require_scientific_storage(reference_path)
    if request["sequence"] != target["sequence"] or request["split"] != target["split"]:
        raise ValueError("The retained request differs from the target in the scoring protocol")
    expected_tools = protocol["validation_tool_sha256"]
    usalign = check_file(args.usalign.resolve(strict=True), expected_tools["USalign"])
    tmscore = check_file(args.tmscore.resolve(strict=True), expected_tools["TMscore"])
    sequence = target["sequence"]
    native = reference_positions(
        check_file(reference_path, reference["sha256"]).read_bytes(),
        sequence,
        reference["chain"],
        reference["first_author_residue"],
    )
    if not np.isfinite(native).all():
        raise ValueError("Experimental reference coordinates must be finite")
    scratch = run / "score-scratch"
    require_scientific_storage(scratch)
    scratch.mkdir(exist_ok=True)
    previous_temp = tempfile.tempdir
    tempfile.tempdir = str(scratch)
    cache = {}

    def assess(model: dict) -> dict:
        path = (run / model["path"]).resolve(strict=True)
        if path.parent != run:
            raise ValueError("Retained model path escaped the run directory")
        raw_model = check_file(path, model["sha256"]).read_bytes()
        digest = model["sha256"]
        if digest not in cache:
            backbone = read_native_backbone(raw_model, sequence)
            cn = np.linalg.norm(backbone[:-1, 2] - backbone[1:, 0], axis=1)
            cache[digest] = {
                **agreement_metrics(sequence, backbone[:, 1], native, usalign, tmscore),
                "ca_coverage": f"{len(backbone)}/{len(sequence)}",
                "peptide_cn_angstrom_min_max": [float(cn.min()), float(cn.max())]
                if len(cn)
                else None,
                "ramachandran": dict(
                    Counter(
                        item.region.value
                        for item in observe_torsions(sequence, extract_torsions(backbone))
                        if item is not None
                    )
                ),
                "heavy_sterics": native_heavy_geometry(raw_model, sequence),
            }
        return {**model, **cache[digest]}

    try:
        selected = assess(result["selected"])
        archive = [assess(record) for record in result["archive"]]
        refined = assess(result["refined"]) if result["refined"] else None
    finally:
        tempfile.tempdir = previous_temp
    report.update(
        status="scored",
        selected=selected,
        retained_candidates=archive,
        refined=refined,
        best_retained=max(archive, key=lambda row: (row["gdt_ts"], row["tm_score"]), default=None),
        validation_tool_sha256=expected_tools,
        validation_code_sha256={
            name: file_hash(ROOT / name)
            for name in (
                "scripts/benchmark_proteinlab_casp.py",
                "scripts/benchmark_native_folding.py",
                "scripts/benchmark_sampling.py",
                "src/proteinlab/engine/structural_metrics.py",
            )
        },
    )
    write_json(run / "accuracy.json", report)
    print(
        json.dumps(
            {"run": str(run), "gdt_ts": selected["gdt_ts"], "tm_score": selected["tm_score"]}
        )
    )
    return 0


def compare(args) -> int:
    pairs = []
    excluded = []
    cells = {}
    protocol_hash = sha256(args.protocol.read_bytes()).hexdigest()
    for path in args.runs:
        request = load(path / "request.json")
        if request["protocol_sha256"] != protocol_hash:
            raise ValueError(f"Run does not match the requested protocol: {path}")
        if request["case"] not in (args.baseline, args.variant):
            raise ValueError(f"Unexpected comparison case: {request['case']}")
        key = (request["split"], request["target"], request["seed"])
        case = request["case"]
        if case in cells.setdefault(key, {}):
            raise ValueError(f"Duplicate run for {key} and {case}")
        cells[key][case] = (path, request, load(path / "result.json"))
    for key, entries in sorted(cells.items()):
        split, target, seed = key
        row = {"split": split, "target": target, "seed": seed}
        if set(entries) != {args.baseline, args.variant}:
            excluded.append({**row, "reason": "A comparison cell is missing"})
            continue
        left, right = (entries[case] for case in (args.baseline, args.variant))
        _, left_request, left_result = left
        _, right_request, right_result = right
        controls = (
            "budget",
            "sequence",
            "evidence",
            "source_sha256",
            "threads",
            "platform",
            "python",
        )
        if any(left_request[field] != right_request[field] for field in controls):
            excluded.append({**row, "reason": "Frozen budget, inputs, code, or environment differ"})
            continue
        changed = sorted(
            key
            for key, value in left_request["parameters"].items()
            if value != right_request["parameters"].get(key)
        )
        if len(changed) != 1:
            excluded.append(
                {**row, "reason": "A controlled comparison requires one changed factor"}
            )
            continue
        if {left_result["status"], right_result["status"]} != {"completed"}:
            excluded.append(
                {
                    **row,
                    "reason": "A comparison run did not complete",
                    "statuses": [
                        left_result["status"],
                        right_result["status"],
                    ],
                }
            )
            continue
        left_calls = left_result["statistics"].get("energy_evaluations")
        right_calls = right_result["statistics"].get("energy_evaluations")
        if left_calls is None or left_calls != right_calls:
            excluded.append(
                {
                    **row,
                    "reason": "Observed energy-evaluation counts differ or are unavailable",
                    "evaluations": [left_calls, right_calls],
                }
            )
            continue
        row.update(
            changed_factor=changed[0],
            energy_evaluations=left_calls,
            baseline_total_seconds=left_result["total_seconds"],
            variant_total_seconds=right_result["total_seconds"],
            end_to_end_speedup=left_result["total_seconds"] / right_result["total_seconds"],
        )
        for label, (path, _, _) in zip(("baseline", "variant"), (left, right), strict=True):
            accuracy = load(path / "accuracy.json") if (path / "accuracy.json").is_file() else {}
            row[f"{label}_selected_gdt_ts"] = accuracy.get("selected", {}).get("gdt_ts")
        pairs.append(row)
    summaries = {}
    for split in sorted({row["split"] for row in pairs}):
        group = [row for row in pairs if row["split"] == split]
        matched = [
            row
            for row in group
            if row["baseline_selected_gdt_ts"] is not None
            and row["variant_selected_gdt_ts"] is not None
        ]
        targets = sorted({row["target"] for row in matched})
        summaries[split] = {
            "valid_pairs": len(group),
            "scored_pairs": len(matched),
            "scored_targets": targets,
        }
        for label in ("baseline", "variant"):
            field = f"{label}_selected_gdt_ts"
            summaries[split][f"{label}_mean_target_gdt_ts"] = (
                mean(
                    mean(row[field] for row in matched if row["target"] == target)
                    for target in targets
                )
                if targets
                else None
            )
    report = {
        "protocol_sha256": protocol_hash,
        "cases": [args.baseline, args.variant],
        "split_summaries": summaries,
        "pairs": pairs,
        "excluded": excluded,
    }
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if pairs else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fold_command = commands.add_parser("fold", help="Run one seeded cell on E:")
    fold_command.add_argument("--target", required=True)
    fold_command.add_argument("--case", required=True)
    fold_command.add_argument("--seed", required=True, type=int)
    fold_command.add_argument("--fragments", type=Path)
    fold_command.add_argument("--fragments-sha256")
    fold_command.add_argument("--esmfold", type=Path)
    fold_command.add_argument("--esmfold-sha256")
    fold_command.add_argument("--output", type=Path, required=True)
    fold_command.set_defaults(run_command=fold)
    score_command = commands.add_parser("score", help="Score retained models after selection")
    score_command.add_argument("--run", type=Path, required=True)
    score_command.add_argument("--reference", type=Path)
    score_command.add_argument("--usalign", type=Path, default=ROOT / ".local/tools/USalign")
    score_command.add_argument("--tmscore", type=Path, default=ROOT / ".local/tools/TMscore")
    score_command.set_defaults(run_command=score)
    comparison = commands.add_parser(
        "compare", help="Compare paired cells under one changed factor"
    )
    comparison.add_argument("--baseline", required=True)
    comparison.add_argument("--variant", required=True)
    comparison.add_argument("--output", type=Path)
    comparison.add_argument("runs", nargs="+", type=Path)
    comparison.set_defaults(run_command=compare)
    for command in (fold_command, score_command, comparison):
        command.add_argument("--protocol", type=Path, default=PANEL)
    commands.add_parser("_worker", help=argparse.SUPPRESS).add_argument("run", type=Path)
    args = parser.parse_args()
    return worker(args.run) if args.command == "_worker" else args.run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
