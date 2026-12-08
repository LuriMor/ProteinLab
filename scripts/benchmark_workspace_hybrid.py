#!/usr/bin/env python3
"""Submit frozen sequence-only benchmark requests through the workspace API."""

import argparse
import json
import time
import urllib.request
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

DEFAULT_PROTOCOL = Path(__file__).with_name("proteinlab_casp_panel_v1.json")


def request(api: str, route: str, body: dict | None = None) -> bytes:
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        api + route, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        return response.read()


def data(api: str, route: str, body: dict | None = None):
    return json.loads(request(api, route, body))["data"]


def process_rss_kib(pid: int) -> int:
    """Sample worker RSS and direct/indirect subprocess RSS on Linux."""
    proc = Path("/proc") / str(pid)
    try:
        status = (proc / "status").read_text()
        children = (proc / "task" / str(pid) / "children").read_text().split()
    except FileNotFoundError:
        return 0
    rss = next(
        (int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:")), 0
    )
    return rss + sum(process_rss_kib(int(child)) for child in children)


def run_cell(args, target: str, sequence: str, seed: int, budget: dict | None, folder: Path):
    folder.mkdir()
    body = {
        "entry_id": str(uuid4()),
        "algorithm_id": "casp-hybrid",
        "new_entry": {"title": f"Hybrid validation {target}", "sequence": sequence},
        "seed": seed,
    }
    if budget is not None:
        body["budget"] = budget
    rerun = getattr(args, "rerun_existing", False)
    if rerun:
        body["rerun"] = True
    submitted = data(args.api, "/v1/runs", body)
    run = submitted["run"]
    disposition = submitted["disposition"]
    if disposition != "created" and not (rerun and disposition == "requeued"):
        raise ValueError(f"Benchmark expected a new execution: {disposition}")
    if run["status"] != "queued" or run["result"] is not None:
        raise ValueError("Benchmark submission did not return a clean queued execution")
    if run["snapshot"]["seed"] != seed or run["snapshot"]["sequence"] != sequence:
        raise ValueError("The workspace queued different scientific inputs")
    if run["snapshot"]["implementation_version"] != args.version:
        raise ValueError("The workspace selected a different Hybrid release")
    route = f"/v1/runs/{run['id']}"
    print("submitted", target, seed, run["id"], flush=True)
    start = time.monotonic()
    stages = []
    peak = None
    while run["status"] in {"queued", "running"}:
        if args.worker_pid is not None and run["status"] == "running":
            peak = max(peak or 0, process_rss_kib(args.worker_pid))
        if progress := run["progress"]:
            stage = progress["stage"]
            if not stages or stages[-1] != stage:
                stages.append(stage)
        if time.monotonic() - start > args.timeout:
            raise TimeoutError(f"{target} exceeded the benchmark polling deadline: {run['id']}")
        time.sleep(0.15)
        run = data(args.api, route)
    if (progress := run["progress"]) and (not stages or stages[-1] != progress["stage"]):
        stages.append(progress["stage"])
    benchmark = {
        "target": target,
        "seed": seed,
        "run": run,
        "disposition": disposition,
        "observed_stages": stages,
        "sampled_peak_worker_tree_rss_kib": peak,
    }
    if run["status"] == "completed":
        analysis = data(args.api, route + "/analysis")
        model = next(
            item
            for item in run["result"]["artifacts"]
            if item["format"] == "pdb" and "refined" not in item["schema_version"]
        )
        pdb = request(args.api, route + "/artifacts/" + model["id"])
        digest = sha256(pdb).hexdigest()
        if digest != model["sha256"]:
            raise ValueError(f"Workspace artifact digest mismatch: {run['id']}")
        (folder / "selected.pdb").write_bytes(pdb)
        benchmark.update(validation=analysis["validation"], pdb_sha256=digest)
    (folder / "result.json").write_text(json.dumps(benchmark, indent=2) + "\n")
    print("finished", target, seed, run["status"], run["elapsed_ms"], flush=True)
    return benchmark


def score_models(args, protocol: dict) -> int:
    """Read experimental coordinates only after predictions have been sealed."""
    from benchmark_native_folding import agreement_metrics, reference_positions

    from proteinlab.engine.native_output import read_native_backbone

    rows = []
    for receipt in sorted(args.output.glob("*/result.json")):
        item = json.loads(receipt.read_text())
        target = protocol["constructs"][item["target"]]
        reference = target.get("reference")
        if reference is None or not item.get("validation", {}).get("valid"):
            continue
        sequence = target["sequence"]
        pdb_file = args.references / reference.get("filename", reference["pdb_id"] + ".pdb")
        scoring = {"target": item["target"], "seed": item["seed"], "run_id": item["run"]["id"]}
        try:
            raw = pdb_file.read_bytes()
            native_sha = sha256(raw).hexdigest()
            if reference.get("sha256", native_sha) != native_sha:
                raise ValueError("Experimental reference differs from the protocol digest")
            model = receipt.with_name("selected.pdb").read_bytes()
            if sha256(model).hexdigest() != item["pdb_sha256"]:
                raise ValueError("Sealed workspace artifact checksum differs")
            native = reference_positions(
                raw, sequence, reference["chain"], reference["first_author_residue"]
            )
            predicted = read_native_backbone(model, sequence)
            scoring.update(
                reference_sha256=native_sha,
                **agreement_metrics(sequence, predicted[:, 1], native, args.usalign, args.tmscore),
            )
        except (OSError, ValueError, KeyError) as error:
            scoring["unavailable"] = str(error)
        rows.append(scoring)
    (args.output / "accuracy.json").write_text(
        json.dumps(
            {
                "usalign_sha256": sha256(args.usalign.read_bytes()).hexdigest(),
                "tmscore_sha256": sha256(args.tmscore.read_bytes()).hexdigest(),
                "measurements": rows,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--target", action="append", help="Filter to the named protocol target")
    parser.add_argument("--seed", action="append", type=int, help="Override protocol seeds")
    parser.add_argument(
        "--workspace-defaults", action="store_true", help="Omit the budget override"
    )
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Request a fresh execution on APIs that requeue the current sequence/algorithm result",
    )
    parser.add_argument("--worker-pid", type=int, help="Sample optional Linux worker tree RSS")
    parser.add_argument("--version", default="casp-backbone-v11")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--references", type=Path, help="Score existing results with these experimental files"
    )
    parser.add_argument("--usalign", type=Path)
    parser.add_argument("--tmscore", type=Path)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    protocol = json.loads(raw)
    if args.references is not None:
        if args.usalign is None or args.tmscore is None:
            parser.error("scoring requires --usalign and --tmscore")
        return score_models(args, protocol)
    schema = json.loads(request(args.api, "/openapi.json"))
    supports_rerun = "rerun" in schema.get("components", {}).get("schemas", {}).get(
        "SubmitRun", {}
    ).get("properties", {})
    if supports_rerun and not args.rerun_existing:
        parser.error(
            "this API can replace the current result; use --rerun-existing for an isolated or authorized run"
        )
    if args.rerun_existing and not supports_rerun:
        parser.error("this API does not support --rerun-existing")
    args.output.mkdir(parents=True)
    (args.output / "run-protocol.json").write_text(
        json.dumps(
            {
                "protocol_sha256": sha256(raw).hexdigest(),
                "version": args.version,
                "workspace_defaults": args.workspace_defaults,
                "rerun_existing": args.rerun_existing,
                "targets": args.target,
                "seeds": args.seed or protocol["seeds"],
            },
            indent=2,
        )
        + "\n"
    )
    budget = None if args.workspace_defaults else protocol["budget"]
    valid = True
    for target in args.target or protocol["constructs"]:
        for seed in args.seed or protocol["seeds"]:
            result = run_cell(
                args,
                target,
                protocol["constructs"][target]["sequence"],
                seed,
                budget,
                args.output / f"{target}-{seed}",
            )
            valid &= bool(result.get("validation", {}).get("valid"))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
