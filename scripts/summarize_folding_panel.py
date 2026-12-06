#!/usr/bin/env python3
"""Summarize a frozen folding panel, pairing candidates against the first input run."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

STRUCTURE_METRICS = ("tm_score", "gdt_ts", "ca_rg_angstrom")
METRICS = tuple(
    f"{selector}_{name}" for selector in ("selected", "oracle") for name in STRUCTURE_METRICS
) + ("oracle_tm_score_gap", "evaluations", "coarse_evaluations", "atomic_evaluations")
SHARED_FIELDS = (
    "budget",
    "experimental",
    "usalign_sha256",
    "tmscore_sha256",
    "runner_sha256",
    "numeric_threads",
)
GROUPS = {
    "algorithm": ("algorithm",),
    "stratum": ("stratum",),
    "stratum_algorithm": ("stratum", "algorithm"),
    "target": ("construct",),
    "target_algorithm": ("construct", "algorithm"),
}


def file_payload(path):
    payload = path.read_bytes()
    return payload, {
        "path": str(path),
        "bytes": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }


def read_run(folder, protocol_hash, targets):
    manifest_payload, manifest_source = file_payload(folder / "manifest.json")
    manifest = json.loads(manifest_payload)
    if manifest["protocol_sha256"] != protocol_hash:
        raise ValueError(f"Frozen protocol hash mismatch in {folder}")
    keys = list(product(targets, manifest["algorithms"], manifest["seeds"]))
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"Empty or duplicate planned cases in {folder}")
    rows_payload, rows_source = file_payload(folder / "rows.jsonl")
    observed = {}
    for line in rows_payload.splitlines():
        row = json.loads(line)
        key = (row["construct"], row["algorithm"], row["seed"])
        if key in observed:
            raise ValueError(f"Duplicate case {key} in {folder}")
        observed[key] = row
    unexpected = observed.keys() - set(keys)
    if unexpected:
        raise ValueError(f"Unplanned cases in {folder}: {sorted(unexpected)}")
    return manifest, keys, observed, {"manifest": manifest_source, "rows": rows_source}


def case_summary(key, row, stratum):
    construct, algorithm, seed = key
    case = {
        "construct": construct,
        "stratum": stratum,
        "algorithm": algorithm,
        "seed": seed,
        "status": row["status"] if row is not None else "missing",
    }
    if case["status"] != "completed":
        if row is not None:
            case["error"] = row.get("error")
        return case
    values = {
        f"{label}_{name}": row[source][name]
        for label, source in (("selected", "selected"), ("oracle", "best_generated_by_tm"))
        for name in STRUCTURE_METRICS
    }
    values["oracle_tm_score_gap"] = values["oracle_tm_score"] - values["selected_tm_score"]
    values["evaluations"] = row["evaluations"]
    values["coarse_evaluations"] = row["coarse_evaluations"]
    values["atomic_evaluations"] = row["evaluations"] - row["coarse_evaluations"]
    case["metrics"] = values
    case["reference_ca_rg_angstrom"] = row["reference_ca_rg_angstrom"]
    if algorithm == "hybrid":
        audit = (row.get("heavy_atom_geometry") or {}).get("hard_sterics")
        case["hard_clear"] = audit["hard_steric_valid"] if audit else None
        case["atomic_unavailable_reason"] = row.get("atomic_unavailable_reason")
    return case


def describe(values):
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "median": median(values) if values else None,
        "stdev": stdev(values) if len(values) > 1 else None,
    }


def aggregate(cases):
    counts = Counter(case["status"] for case in cases)
    completed = [case for case in cases if case["status"] == "completed"]
    result = {
        "planned": len(cases),
        "statuses": dict(sorted(counts.items())),
        "metrics": {
            metric: describe([case["metrics"][metric] for case in completed]) for metric in METRICS
        },
    }
    hybrid = [case for case in cases if case["algorithm"] == "hybrid"]
    if hybrid:
        audited = [case["hard_clear"] for case in hybrid if case.get("hard_clear") is not None]
        result["hybrid_hard_clear"] = {
            "planned": len(hybrid),
            "audited": len(audited),
            "clear": sum(audited),
        }
    return result


def aggregate_pairs(pairs):
    counts = Counter((left["status"], right["status"]) for left, right in pairs)
    measured = [
        (left, right) for left, right in pairs if left["status"] == right["status"] == "completed"
    ]
    result = {
        "planned": len(pairs),
        "statuses": [
            {"baseline": left, "candidate": right, "n": count}
            for (left, right), count in sorted(counts.items())
        ],
        "both_completed": len(measured),
        "candidate_minus_baseline": {
            metric: describe(
                [
                    candidate["metrics"][metric] - baseline["metrics"][metric]
                    for baseline, candidate in measured
                ]
            )
            for metric in METRICS
        },
    }
    if any(candidate["algorithm"] == "hybrid" for _, candidate in pairs):
        audited = [
            (left["hard_clear"], right["hard_clear"])
            for left, right in measured
            if left.get("hard_clear") is not None and right.get("hard_clear") is not None
        ]
        result["hybrid_hard_clear"] = {
            "both_audited": len(audited),
            "baseline_clear": sum(left for left, _ in audited),
            "candidate_clear": sum(right for _, right in audited),
            "improved": sum(not left and right for left, right in audited),
            "regressed": sum(left and not right for left, right in audited),
        }
    return result


def grouped(items, identify, summarize):
    results = {"overall": summarize(items)}
    for name, fields in GROUPS.items():
        groups = defaultdict(list)
        for item in items:
            key = tuple(identify(item)[field] for field in fields)
            groups[key].append(item)
        results[f"by_{name}"] = [
            {**dict(zip(fields, key, strict=True)), **summarize(group)}
            for key, group in sorted(groups.items())
        ]
    return results


def summarize(protocol_path, folders, *, allow_engine_mismatch=False):
    protocol_payload, protocol_source = file_payload(protocol_path)
    constructs = json.loads(protocol_payload)["constructs"]
    targets = {record["id"]: record.get("stratum", "unstratified") for record in constructs}
    names = [folder.name for folder in folders]
    if not targets or len(targets) != len(constructs) or len(set(names)) != len(names):
        raise ValueError("Targets and input directory names must be nonempty and unique")

    cases_by_run, evidence, manifests = {}, {}, {}
    baseline, *candidates = names
    for name, folder in zip(names, folders, strict=True):
        manifest, keys, observed, source = read_run(folder, protocol_source["sha256"], targets)
        evidence[name], manifests[name] = source, manifest
        cases_by_run[name] = {
            key: case_summary(key, observed.get(key), targets[key[0]]) for key in sorted(keys)
        }

    engine_mismatches = {}
    baseline_engine = manifests[baseline]["engine_files"]
    for name in candidates:
        different = [
            field for field in SHARED_FIELDS if manifests[baseline][field] != manifests[name][field]
        ]
        candidate_engine = manifests[name]["engine_files"]
        mismatched_files = {
            file: {"baseline": baseline_engine.get(file), "candidate": candidate_engine.get(file)}
            for file in sorted(baseline_engine.keys() | candidate_engine.keys())
            if baseline_engine.get(file) != candidate_engine.get(file)
        }
        if mismatched_files:
            if (
                not allow_engine_mismatch
                or mismatched_files.keys() != {"geometry.py"}
                or "geometry.py" not in (baseline_engine.keys() & candidate_engine.keys())
            ):
                different.append(f"engine_files ({', '.join(mismatched_files)})")
            engine_mismatches[name] = mismatched_files
        if different or cases_by_run[baseline].keys() != cases_by_run[name].keys():
            raise ValueError(
                f"Incomparable planned cases or shared settings for {name}: {different}"
            )

    return {
        "protocol": protocol_source,
        "evidence": evidence,
        "summarizer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline": baseline,
        "engine_mismatches": engine_mismatches,
        "runs": {
            name: {
                "cases": list(cases.values()),
                **grouped(list(cases.values()), lambda case: case, aggregate),
            }
            for name, cases in cases_by_run.items()
        },
        "paired": {
            name: grouped(
                [(cases_by_run[baseline][key], case) for key, case in cases_by_run[name].items()],
                lambda pair: pair[0],
                aggregate_pairs,
            )
            for name in candidates
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Write a new JSON file. Defaults to stdout.")
    parser.add_argument(
        "--allow-engine-mismatch",
        action="store_true",
        help="Permit a geometry.py hash difference after checking numerical parity independently.",
    )
    parser.add_argument(
        "input_dirs", nargs="+", type=Path, help="Baseline directory followed by candidates"
    )
    args = parser.parse_args()
    try:
        summary = summarize(
            args.protocol, args.input_dirs, allow_engine_mismatch=args.allow_engine_mismatch
        )
        text = json.dumps(summary, indent=2, allow_nan=False)
        if args.output is None:
            print(text)
        else:
            with args.output.open("x") as handle:
                handle.write(text + "\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
