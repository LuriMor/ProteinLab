#!/usr/bin/env python3
"""Dock paired strand precursors under a frozen matched development protocol."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import cache
from pathlib import Path
from time import process_time

import numpy as np
from benchmark_backbone_quality import load_protocol
from benchmark_contact_refinement import read_archive, restore
from benchmark_immutable_clash_repair import score_packing, write_json
from benchmark_sampling import digest, gdt_score, measure
from benchmark_secondary_structure import assign_dssp, beta_hbond_pairs, read_backbone
from check_proline_feasibility import check_proline_feasibility
from contact_relaxation import seed_contact_pairs

from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy import MolecularEvaluator
from proteinlab.engine.sheet_geometry import hydrogen_bond_ladder_links
from proteinlab.engine.structural_metrics import _tm_score_ca
from proteinlab.engine.structure import export_mmcif
from proteinlab.research.packable_selection import immutable_intersection_count
from proteinlab.research.strand_budget import PROBE_LIMIT, coverage_shortlist, probe_and_promote
from proteinlab.research.strand_linker import closest_precursor, dock_linker, phase_precursors

BUDGET = ExecutionBudget(max_evaluations=64, max_wall_ms=10000)
ARMS = ("ca", "directional")
RANKING_ARMS = ("ca_distinct", "phase_distinct")
BUDGET_ARMS = ("depth", "wide", "coverage")


def evidence(coordinates, sequence):
    contacts = sorted(
        (p.acceptor_index, p.donor_index) for p in seed_contact_pairs(coordinates, sequence)
    )
    matrix = np.zeros((len(sequence), len(sequence)), dtype=bool)
    for a, d in contacts:
        matrix[d, a] = True
    return {
        "directed_strand_bonds": contacts,
        "neighboring_ladder_links": hydrogen_bond_ladder_links(matrix),
    }


def precursor_trials(backbones, calls, level, sequence, rank_precursors, *, depth_only=False):
    policies = ("phase_distinct",) if depth_only else RANKING_ARMS if rank_precursors else (None,)
    for policy in policies:
        seen = set()
        excluded = set() if rank_precursors else None
        for window in range(3):
            indices = np.flatnonzero((calls - 1) * 3 // level == window)
            chosen = closest_precursor(
                backbones[indices],
                sequence,
                excluded=excluded,
                rank_by_phase=policy == "phase_distinct",
            )
            if chosen is None:
                continue
            local, pair, proximity = chosen
            candidate = indices[local]
            key = (backbones[candidate].tobytes(), pair)
            if key in seen:
                continue
            seen.add(key)
            if excluded is not None:
                excluded.add((pair.left, pair.right, pair.polarity))
            yield window, candidate, pair, proximity, policy


def decide_case(item):
    source, row, sequence, out, rank_precursors, budget_schedule = item
    name, backbones, energies, calls, stock = read_archive(source, row, sequence)
    folder = out / name
    folder.mkdir()
    winner = restore(sequence, backbones[stock])
    coordinates = {"original": backbones[stock]}
    models = {"original": winner}
    original = {
        "stock_score": float(energies[stock]),
        "fixed_intersections": immutable_intersection_count(winner),
        **evidence(winner.coordinates, sequence),
    }
    evaluator = MolecularEvaluator(sequence)
    proposals = []
    modes = BUDGET_ARMS if budget_schedule else RANKING_ARMS if rank_precursors else ARMS
    selected = dict.fromkeys(modes, "original")
    selected_energies = dict.fromkeys(modes, float(energies[stock]))

    def begin_trial(window, candidate, pair, proximity, start, seed_label):
        ordinary_label = f"seed_{window}"
        seed_label = seed_label or ordinary_label
        coordinates[seed_label] = start.coordinates
        record = {
            "window": window,
            "call": int(calls[candidate]),
            "pair": asdict(pair),
            "seed_stock_score": float(energies[candidate]),
            "starting_ca_gap_loss": proximity,
            "seed": evidence(start.coordinates, sequence),
            "arms": {},
        }
        if seed_label != ordinary_label:
            record["seed_label"] = seed_label
        proposals.append(record)
        return record

    def score_trial(record, mode, result):
        label = f"{mode}_{record['window']}"
        endpoint = result.model
        coordinates[label] = endpoint.coordinates
        models[label] = endpoint
        scored = evaluator.evaluate(endpoint)
        coarse = scored.objective.total if scored.objective is not None else None
        feasible = coarse is not None and check_proline_feasibility(endpoint).feasible
        record["arms"][mode] = {
            "label": label,
            "calls": result.evaluations,
            "starting_loss": result.initial_loss,
            "endpoint_loss": result.loss,
            "anchored_ca_drift_angstrom": result.drift_angstrom,
            "termination": result.termination,
            "coarse_error": scored.invalid_reason,
            "stock_score": coarse,
            "proline_feasible": feasible,
            "fixed_intersections": immutable_intersection_count(endpoint),
            **evidence(endpoint.coordinates, sequence),
        }
        if feasible and coarse < selected_energies[mode]:
            selected[mode] = label
            selected_energies[mode] = coarse

    start_cpu = process_time()
    for window, candidate, pair, proximity, policy in precursor_trials(
        backbones,
        calls,
        row["coarse_evaluations"],
        sequence,
        rank_precursors or budget_schedule,
        depth_only=budget_schedule,
    ):
        start = restore(sequence, backbones[candidate])
        mode_list = ("depth",) if budget_schedule else (policy,) if rank_precursors else ARMS
        label = f"seed_{mode_list[0]}_{window}" if policy else None
        record = begin_trial(window, candidate, pair, proximity, start, label)
        for mode in mode_list:
            result = dock_linker(start, pair, directional=mode != "ca", budget=BUDGET)
            score_trial(record, mode, result)

    schedules = {}
    if budget_schedule:
        schedules["depth"] = {"cpu_seconds": process_time() - start_cpu, "probes": []}
        start_cpu = process_time()
        ranked = phase_precursors(backbones, sequence)
        schedules["shared_ranking_cpu_seconds"] = process_time() - start_cpu
        for mode, shortlist in (
            ("wide", ranked[:PROBE_LIMIT]),
            ("coverage", coverage_shortlist(ranked)),
        ):
            start_cpu = process_time()
            trials = [(entry, restore(sequence, backbones[entry.frame])) for entry in shortlist]
            probes, finalists = probe_and_promote(trials)
            promoted = {finalist.probe.precursor: finalist.result for finalist in finalists}
            probe_rows = []
            for index, probe in enumerate(probes):
                entry, result = probe.precursor, probe.result
                probe_rows.append(
                    {
                        "call": int(calls[entry.frame]),
                        "pair": asdict(entry.pair),
                        "initial_rank_loss": entry.ranking_loss,
                        "initial_dock_loss": result.initial_loss,
                        "shallow_loss": result.loss,
                        "anchored_ca_drift_angstrom": result.drift_angstrom,
                        "fixed_intersections": probe.fixed_clashes,
                        "shallow_calls": result.evaluations,
                        "termination": result.termination,
                        "promoted": entry in promoted,
                    }
                )
                if entry in promoted:
                    record = begin_trial(
                        index,
                        entry.frame,
                        entry.pair,
                        entry.gap_loss,
                        probe.initial,
                        f"seed_{mode}_{index}",
                    )
                    score_trial(record, mode, promoted[entry])
            schedules[mode] = {"cpu_seconds": process_time() - start_cpu, "probes": probe_rows}

    packed = {}
    for label in sorted({"original", *selected.values()}):
        (folder / f"{label}-backbone.mmcif").write_text(export_mmcif(models[label], optimized=True))
        packed[label] = score_packing(models[label], folder, label)
    coordinate_path = folder / "backbones.npz"
    np.savez_compressed(coordinate_path, **coordinates)
    return {
        "case": name,
        "construct": row["construct"],
        "seed": row["seed"],
        "algorithm": row["algorithm"],
        "stock_call": int(calls[stock]),
        "coordinate_sha256": digest(coordinate_path),
        "archive_sha256": row["candidate_archive_sha256"],
        "original": original,
        "proposals": proposals,
        "selected": selected,
        "packed": packed,
        **({"schedules": schedules} if budget_schedule else {}),
    }


def decide(specifications, output, workers, rank_precursors, budget_schedule):
    output.mkdir()
    sources = {}
    cases = []
    for folder, protocol, algorithm in specifications:
        source, protocol = Path(folder), Path(protocol)
        manifest, targets, rows = load_protocol(source, protocol)
        if manifest.get("trans_omega_limit_degrees") or manifest["geometry_library_sha256"]:
            raise ValueError("The comparison requires the planar fixed-valence builder")
        selected = [row for row in rows if row["algorithm"] == algorithm]
        if not selected:
            raise ValueError(f"No completed {algorithm} trajectory in {source}")
        if source.name in sources:
            raise ValueError(f"Duplicate archive name {source.name}")
        sources[source.name] = {
            "archive": str(source),
            "protocol": str(protocol),
            "manifest_sha256": digest(source / "manifest.json"),
            "ledger_sha256": digest(source / "rows.jsonl"),
        }
        for row in selected:
            cases.append(
                (
                    source,
                    row,
                    targets[row["construct"]]["sequence"],
                    output,
                    rank_precursors,
                    budget_schedule,
                )
            )
    case_names = [(case[1]["construct"], case[1]["algorithm"], case[1]["seed"]) for case in cases]
    if len(set(case_names)) != len(case_names):
        raise ValueError("The selected archives contain duplicate trajectories")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ledgers = [
            {**result, "source": item[0].name}
            for item, result in zip(cases, pool.map(decide_case, cases), strict=True)
        ]
    write_json(
        output / "sealed.json",
        {"sources": sources, "cases": ledgers, "budget": BUDGET.model_dump()},
    )


@cache
def native_info(path, sequence, chain, first, last):
    coords = read_backbone(path, sequence, chain, first, last)
    (bonds,) = beta_hbond_pairs(coords[None], sequence, assign_dssp(coords[None], sequence))
    return coords[:, 1], bonds


def evaluate(seal, usalign, tmscore, reference_roots, output):
    document = json.loads(seal.read_bytes())
    sources = {}
    for name, source in document["sources"].items():
        folder = Path(source["archive"])
        if (digest(folder / "manifest.json"), digest(folder / "rows.jsonl")) != (
            source["manifest_sha256"],
            source["ledger_sha256"],
        ):
            raise ValueError("Starting archive changed after docking")
        manifest, targets, _ = load_protocol(folder, Path(source["protocol"]))
        if (digest(usalign), digest(tmscore)) != (
            manifest["usalign_sha256"],
            manifest["tmscore_sha256"],
        ):
            raise ValueError("Use the aligners pinned to the original protocol")
        sources[name] = (folder, manifest, targets)
    outcomes = []
    for row in document["cases"]:
        code = row["construct"]
        archive, manifest, targets = sources[row["source"]]
        ref = manifest["experimental"][code]
        reference = Path(reference_roots[row["source"]]) / ref["file"]
        target = targets[code]
        if digest(reference) != ref["sha256"]:
            raise ValueError("Reference differs from the archived benchmark")
        seq = target["sequence"]
        native, native_bonds = native_info(
            reference,
            seq,
            target["chain"],
            target["author_residue_start"],
            target["author_residue_end"],
        )
        coordinate_path = seal.parent / row["case"] / "backbones.npz"
        stock_path = archive / row["case"] / "candidates-ca.npz"
        if (digest(coordinate_path), digest(stock_path)) != (
            row["coordinate_sha256"],
            row["archive_sha256"],
        ):
            raise ValueError("Endpoint or input bytes changed after docking")
        with np.load(stock_path, allow_pickle=False) as raw:
            archived_tm = raw["tm_score"][
                np.flatnonzero(raw["score_call"] == row["stock_call"]).item()
            ]
            archived_oracle_tm = float(raw["tm_score"].max())
        arms = {"original": row["original"]}
        for proposal in row["proposals"]:
            seed_label = proposal.get("seed_label", f"seed_{proposal['window']}")
            arms[seed_label] = proposal["seed"]
            arms.update({r["label"]: r for r in proposal["arms"].values()})
        with np.load(coordinate_path, allow_pickle=False) as sets:
            measurements = {}
            for label in sets.files:
                xyz = sets[label][:, 1]
                tm = _tm_score_ca(xyz, native, len(seq), usalign).score
                if label == "original" and tm != archived_tm:
                    raise ValueError("Original archived winner TM did not replay")
                measurement = measure(seq, xyz, native, tm, gdt_score(xyz, native, tmscore))
                matches = native_bonds.intersection(
                    map(tuple, arms[label]["directed_strand_bonds"])
                )
                measurement["native_directional_strand_edges"] = sorted(matches)
                measurements[label] = measurement
        outcomes.append(
            {
                **row,
                "native_strand_edges": sorted(native_bonds),
                "archived_oracle_tm": archived_oracle_tm,
                "measurements": measurements,
            }
        )
    write_json(output, {"seal_sha256": digest(seal), "cases": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    frozen = stage.add_parser("decide")
    frozen.add_argument(
        "--run",
        action="append",
        nargs=3,
        required=True,
        metavar=("ARCHIVE", "PROTOCOL", "ALGORITHM"),
    )
    frozen.add_argument("--workers", type=int, default=4)
    modes = frozen.add_mutually_exclusive_group()
    modes.add_argument("--rank-precursors", action="store_true")
    modes.add_argument("--budget-schedule", action="store_true")
    frozen.add_argument("--output", type=Path, required=True)
    experiment = stage.add_parser("evaluate")
    experiment.add_argument("--seal", type=Path, required=True)
    experiment.add_argument(
        "--reference", action="append", nargs=2, required=True, metavar=("SOURCE", "FOLDER")
    )
    experiment.add_argument("--usalign", type=Path, default=Path(".local/tools/USalign"))
    experiment.add_argument("--tmscore", type=Path, default=Path(".local/tools/TMscore"))
    experiment.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "decide":
        decide(args.run, args.output, args.workers, args.rank_precursors, args.budget_schedule)
    else:
        evaluate(
            args.seal,
            args.usalign.resolve(),
            args.tmscore.resolve(),
            dict(args.reference),
            args.output,
        )


if __name__ == "__main__":
    main()
