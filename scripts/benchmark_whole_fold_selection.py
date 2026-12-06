#!/usr/bin/env python3
"""Seal matched physical and whole-fold selection on fixed archived candidates."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark_backbone_quality import load_protocol
from benchmark_contact_refinement import read_archive, restore
from benchmark_cross_seed_consensus import Trajectory, representatives
from benchmark_immutable_clash_repair import score_packing, write_json
from benchmark_repulsive_connector import _verified_arrays
from benchmark_sampling import digest
from benchmark_strand_linker import evidence
from check_proline_feasibility import check_proline_feasibility

from proteinlab.research.contact_consensus import _midranks, joint_rank_order
from proteinlab.research.core_consensus import seed_held_out_core_support
from proteinlab.research.packable_selection import immutable_intersection_count


def _valid_partner(arm):
    return (
        arm["stock_score"] is not None
        and arm["proline_feasible"]
        and not arm["fixed_intersections"]
    )


def collect(job):
    name, sequence, case, metadata, archive, variants, out = job
    folder = out / name
    folder.mkdir()
    identifier, frames, energies, calls, original = read_archive(archive, metadata, sequence)
    if identifier != name or case["archive_sha256"] != metadata["candidate_archive_sha256"]:
        raise ValueError("Original trajectory identity changed")
    time_representatives = representatives(
        Trajectory(
            metadata,
            archive / name / "candidates-ca.npz",
            frames[:, :, 1],
            energies,
            calls,
            original,
            case["archive_sha256"],
            "ledger_archive_sha256",
        )
    )
    entries = {}
    seen = {}
    touched = []

    def add(coordinates, energy, source, *, label=None):
        fingerprint = sha256(coordinates.tobytes()).hexdigest()
        if fingerprint in seen:
            entries[seen[fingerprint]]["aliases"].append(source)
            np.testing.assert_allclose(
                entries[seen[fingerprint]]["stock_score"], energy, rtol=1e-8, atol=1e-8
            )
            return
        if label is None:
            label = f"candidate_{len(entries):03d}"
        seen[fingerprint] = label
        entries[label] = {
            "xyz": coordinates,
            "stock_score": float(energy),
            "aliases": [source],
            "backbone_sha256": fingerprint,
        }

    add(
        frames[original],
        energies[original],
        {"origin": "original", "call": int(calls[original])},
        label="original",
    )
    for index in time_representatives:
        if index == original:
            continue
        raw = frames[index]
        model = restore(sequence, raw)
        fixed = immutable_intersection_count(model)
        pro = check_proline_feasibility(model).feasible
        touched.append(
            {"call": int(calls[index]), "fixed_intersections": fixed, "proline_feasible": pro}
        )
        if not fixed and pro:
            add(raw, energies[index], {"origin": "archive_bin", "call": int(calls[index])})
    for variant, parent, record in variants:
        arrays = _verified_arrays(
            parent.parent / name / "backbones.npz", record["coordinate_sha256"]
        )
        if not np.array_equal(arrays["original"], frames[original]):
            raise ValueError(f"Partner replay displaced archived stock coordinates in {name}")
        for proposal in record["proposals"]:
            for method, arm in proposal["arms"].items():
                if not _valid_partner(arm):
                    continue
                label = arm["label"]
                add(
                    arrays[label],
                    arm["stock_score"],
                    {
                        "origin": variant,
                        "call": proposal["call"],
                        "slot": proposal["window"],
                        "policy": method,
                        "label": label,
                    },
                )

    start = perf_counter()
    packed = {}
    coords = {}
    for label, entry in entries.items():
        model = restore(sequence, entry["xyz"])
        coords[label] = entry.pop("xyz")
        packed[label] = score_packing(model, folder, label)
        entry.update(evidence(model.coordinates, sequence))
        entry["label"] = label
    elapsed = perf_counter() - start
    path = folder / "backbones.npz"
    archive_bank = folder / "voters.npz"
    np.savez_compressed(path, **coords)
    np.savez_compressed(
        archive_bank, ca=frames[time_representatives, :, 1], calls=calls[time_representatives]
    )
    return {
        "case": name,
        "construct": case["construct"],
        "seed": case["seed"],
        "algorithm": case["algorithm"],
        "source": case["source"],
        "archive_sha256": case["archive_sha256"],
        "stock_call": case["stock_call"],
        "coordinate_sha256": digest(path),
        "voter_sha256": digest(archive_bank),
        "original": entries["original"],
        "proposals": [
            {"window": 0, "seed_label": "original", "seed": entries["original"], "arms": entries}
        ],
        "packed": packed,
        "pack_wall_seconds": elapsed,
        "archived_candidate_gate": touched,
    }


def choose(rows, out):
    by_construct = defaultdict(list)
    for row in rows:
        by_construct[row["construct"]].append(row)
    for pool in by_construct.values():
        voters = {
            r["seed"]: _verified_arrays(out / r["case"] / "voters.npz", r["voter_sha256"])["ca"]
            for r in pool
        }
        if len(voters) != len(pool):
            raise ValueError("Each benchmark construct must use distinct held-out seeds")
        for row in pool:
            arrays = _verified_arrays(out / row["case"] / "backbones.npz", row["coordinate_sha256"])
            entries = row["proposals"][0]["arms"]
            names = np.array(list(entries))
            xyz = np.stack([arrays[name][:, 1] for name in names])
            support = seed_held_out_core_support(xyz, np.full(len(names), row["seed"]), voters)
            stock = np.array([entries[name]["stock_score"] for name in names])
            clear = np.array([bool(row["packed"][name].get("hard_clear")) for name in names])
            centered = xyz - xyz.mean(axis=1, keepdims=True)
            radius = np.sqrt(np.mean(np.einsum("nli,nli->nl", centered, centered), axis=1))
            displacement = np.abs(np.log(radius / radius[0]))
            for name, value, rg in zip(names, support, radius, strict=True):
                entries[name]["core_support"] = float(value)
                entries[name]["ca_rg_angstrom"] = float(rg)
            i_stock = int(np.argmin(stock))
            i_peer_stock = int(joint_rank_order(stock, support)[0])
            hard = np.flatnonzero(clear)
            hard_stock = hard_peer = hard_joint = hard_compact = hard_balanced = i_stock
            if len(hard):
                hard_stock = int(hard[np.argmin(stock[hard])])
                hard_peer = int(hard[np.lexsort((hard, stock[hard], -support[hard]))[0]])
                hard_joint = int(hard[joint_rank_order(stock[hard], support[hard])[0]])
                hard_compact = int(hard[joint_rank_order(stock[hard], -displacement[hard])[0]])
                ranks = np.stack(
                    [_midranks(feature[hard]) for feature in (stock, -support, displacement)]
                )
                order = np.lexsort((hard, stock[hard], ranks.sum(axis=0), ranks.max(axis=0)))
                hard_balanced = int(hard[order[0]])
            row["selected"] = {
                "archive_stock": "original",
                "pool_stock": str(names[i_stock]),
                "pool_joint": str(names[i_peer_stock]),
                "hard_stock": str(names[hard_stock]),
                "hard_support": str(names[hard_peer]),
                "hard_joint": str(names[hard_joint]),
                "hard_compact": str(names[hard_compact]),
                "hard_balanced": str(names[hard_balanced]),
            }
            row["voting_seeds"] = sorted(set(voters) - {row["seed"]})


def decide(primary, angular, output, workers):
    groups = [json.loads(path.read_bytes()) for path in (primary, angular)]
    baseline, alternate = groups
    if (baseline["sources"], baseline["control_sha256"]) != (
        alternate["sources"],
        alternate["control_sha256"],
    ):
        raise ValueError("Both candidate pools must refer to identical archived trajectories")
    catalog = {}
    rows = {}
    archives = {}
    for source, meta in baseline["sources"].items():
        archive = Path(meta["archive"])
        if (digest(archive / "manifest.json"), digest(archive / "rows.jsonl")) != (
            meta["manifest_sha256"],
            meta["ledger_sha256"],
        ):
            raise ValueError("Archived generation ledger changed before selection")
        _, catalog[source], raw = load_protocol(archive, Path(meta["protocol"]))
        rows[source] = {f"{r['construct']}-{r['algorithm']}-{r['seed']}": r for r in raw}
        archives[source] = archive
    jobs = []
    for case, rerank in zip(baseline["cases"], alternate["cases"], strict=True):
        name, source = case["case"], case["source"]
        if (name, source, case["archive_sha256"]) != (
            rerank["case"],
            rerank["source"],
            rerank["archive_sha256"],
        ):
            raise ValueError("Paired partner archives disagree on trajectory identity")
        seq = catalog[source][case["construct"]]["sequence"]
        jobs.append(
            (
                name,
                seq,
                case,
                rows[source][name],
                archives[source],
                (("familiar", primary, case), ("angular", angular, rerank)),
                output,
            )
        )
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        all_cases = list(pool.map(collect, jobs))
    choose(all_cases, output)
    write_json(
        output / "sealed.json",
        {
            "sources": baseline["sources"],
            "primary_sha256": digest(primary),
            "angular_sha256": digest(angular),
            "cases": all_cases,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--angular", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    decide(args.primary, args.angular, args.output, args.workers)
