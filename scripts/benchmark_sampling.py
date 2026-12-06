#!/usr/bin/env python3
"""Run a reference-blind search and score its entire valid Cα trajectory afterward."""

import argparse
import json
import os
import platform
import re
import subprocess
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from math import degrees, fsum, isfinite, pi, radians
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
from benchmark_reference_agreement import trace
from check_proline_feasibility import check_proline_feasibility

from proteinlab.engine.annealing import AnnealingConfig, anneal_backbone
from proteinlab.engine.atomic import audit_atomic_geometry, export_atomic_mmcif
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext, ExecutionDeadlineExceeded
from proteinlab.engine.diagnostics import alpha_carbon_radius_of_gyration
from proteinlab.engine.energy import EnergyConfig, MolecularEvaluator, ScoreEvaluation
from proteinlab.engine.fragment_library import PLACEMENTS_PER_WINDOW
from proteinlab.engine.genetic import GeneticConfig, genetic_backbone
from proteinlab.engine.geometry import build_backbone, wrap_angle
from proteinlab.engine.hybrid import HybridConfig, hybrid_backbone
from proteinlab.engine.hybrid_solver import hybrid_library
from proteinlab.engine.ramachandran import ContourRegion, observe
from proteinlab.engine.replica_exchange import ReplicaExchangeConfig, replica_exchange_backbone
from proteinlab.engine.structural_metrics import _tm_score_ca, _write_tm_trace, compare_ca
from proteinlab.engine.structure import export_mmcif, validate_geometry
from proteinlab.research.size_restraint import relative_size_excess

ROOT = Path(__file__).resolve().parents[1]
SOLVERS = {
    "sa": (anneal_backbone, AnnealingConfig),
    "ga": (genetic_backbone, GeneticConfig),
    "remc": (replica_exchange_backbone, ReplicaExchangeConfig),
    "hybrid": (hybrid_backbone, HybridConfig),
}
RESEARCH_ALGORITHMS = (*SOLVERS, "beam")
BEAM_OMEGA_MODES = ("off", "donor", "prior", "resample")
TRANS_OMEGA_LIMIT_DEGREES = 30.0
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def search(
    sequence,
    algorithm,
    seed,
    budget,
    segment_probability,
    weights,
    include_turns,
    proline_gate,
    packing_residue_order,
    *,
    include_hairpins=False,
    hbond_model=None,
    mj_taper_angstrom=0.0,
    fragment_library=None,
    fragment_probability=0.0,
    capture_backbones=False,
    geometry_library=None,
    local_prior_weight=0.0,
    beam_insertion_repair="off",
    beam_omega="off",
    omega_prior=None,
    beam_refine_admissions=False,
    beam_minimum_contact_distance=None,
    beam_fragment_donors=PLACEMENTS_PER_WINDOW,
    beam_adaptive_fragments=False,
    broad_pivot_probability=0.0,
    size_pressure=0.0,
    contact_restraints=None,
):
    if not isfinite(size_pressure) or size_pressure < 0:
        raise ValueError("Size pressure must be finite and nonnegative")
    if broad_pivot_probability and algorithm == "beam":
        raise ValueError("Broad pivots require a classical torsion kernel")
    evaluator_options = {"hbond_model": hbond_model} if hbond_model is not None else {}
    evaluator = MolecularEvaluator(
        sequence, weights, mj_taper_angstrom=mj_taper_angstrom, **evaluator_options
    )
    if algorithm == "beam":
        from proteinlab.engine.fragment_beam import FragmentBeamConfig, fragment_beam_backbone

        run, config = fragment_beam_backbone, FragmentBeamConfig
    else:
        run, config = SOLVERS[algorithm]
    use_donor_omega = algorithm == "beam" and beam_omega != "off"
    active_omega_prior = (
        omega_prior if use_donor_omega and beam_omega in ("prior", "resample") else None
    )
    if use_donor_omega and beam_omega in ("prior", "resample") and active_omega_prior is None:
        raise ValueError("Omega strain and resampling require the pinned conditional source")
    local_prior, local_prior_setup_seconds = None, None
    if local_prior_weight:
        from proteinlab.research.local_conformation import infer_local_prior

        began = perf_counter()
        local_prior = infer_local_prior(sequence, fragment_library)
        local_prior_setup_seconds = perf_counter() - began
    candidates, scores, call_numbers, invalid_reasons = [], [], [], []
    backbones = [] if capture_backbones else None
    stock_scores = [] if size_pressure or contact_restraints is not None else None
    calls = 0
    progress = []

    def score(model):
        nonlocal calls
        evaluated = evaluator.evaluate(model)
        if (
            proline_gate
            and "P" in sequence
            and evaluated.objective is not None
            and not check_proline_feasibility(model).feasible
        ):
            evaluated = ScoreEvaluation(None, "fixed_backbone_proline_infeasible")
        stock_objective = evaluated.objective if stock_scores is not None else None
        if (objective := evaluated.objective) is not None and (
            local_prior is not None
            or active_omega_prior is not None
            or size_pressure
            or contact_restraints is not None
        ):
            adjustments = {}
            if local_prior is not None:
                raw = local_prior.score(model.torsions)
                adjustments["local_torsion_prior"] = (raw, raw * local_prior_weight)
            if active_omega_prior is not None:
                raw = active_omega_prior.score(sequence, model.torsions)
                adjustments["omega_strain"] = (raw, raw)
            if size_pressure:
                raw = relative_size_excess(model)
                adjustments["size_excess"] = (raw, raw * len(sequence) * size_pressure)
            if contact_restraints is not None:
                raw = contact_restraints.penalty(model.coordinates[:, 1])
                adjustments["contact_restraints"] = (raw, raw * contact_restraints.weight)
            invalid_adjustment = next(
                (name for name, (_, weighted) in adjustments.items() if not isfinite(weighted)),
                None,
            )
            if invalid_adjustment is not None:
                evaluated = ScoreEvaluation(None, f"nonfinite_{invalid_adjustment}")
            elif adjustments:
                components = {
                    **objective.weighted_components,
                    **{name: weighted for name, (_, weighted) in adjustments.items()},
                }
                evaluated = ScoreEvaluation(
                    objective.model_copy(
                        update={
                            "total": fsum(components.values()),
                            "raw_components": {
                                **objective.raw_components,
                                **{name: raw for name, (raw, _) in adjustments.items()},
                            },
                            "weighted_components": components,
                            "raw_units": {
                                **objective.raw_units,
                                **dict.fromkeys(adjustments, "dimensionless"),
                            },
                        }
                    )
                )
        calls += 1
        if evaluated.objective is not None:
            if stock_scores is not None:
                stock_scores.append(stock_objective.total)
            ca = model.coordinates[:, 1]
            candidates.append(ca.copy())
            if backbones is not None:
                backbones.append(model.coordinates.copy())
            scores.append(evaluated.objective.total)
            call_numbers.append(calls)
        else:
            invalid_reasons.append({"call": calls, "reason": evaluated.invalid_reason})
        return evaluated

    if algorithm == "beam":
        kwargs = {"fragment_library": fragment_library}
        if beam_omega == "resample":

            def resample_omega(model, rng):
                angles = model.torsions
                index = int(rng.integers(1, len(sequence)))
                distribution = active_omega_prior.distribution(
                    sequence[index - 1], sequence[index], angles.phi[index], angles.psi[index - 1]
                )
                sampled = wrap_angle(
                    float(rng.normal(distribution.mean_radians, distribution.sigma_radians))
                )
                if abs(wrap_angle(sampled - pi)) > radians(TRANS_OMEGA_LIMIT_DEGREES):
                    return None
                omega = (*angles.omega[:index], sampled, *angles.omega[index + 1 :])
                return replace(angles, omega=omega)

            kwargs["omega_proposal"] = resample_omega
        if beam_insertion_repair != "off":
            from proteinlab.engine.fragment_beam import normalized_torsion_step

            def repair(model, moves, rng):
                phi, psi = np.zeros(moves.size), np.zeros(moves.size)
                phi[list(moves.phi_sites)] = rng.standard_normal(len(moves.phi_sites))
                psi[:-1] = rng.standard_normal(moves.size - 1)
                if beam_insertion_repair == "steric":
                    gradient = evaluator.steric_torsion_gradient(model)
                    trial = normalized_torsion_step(model, gradient, moves.step_radians)
                    if trial is not None:
                        return trial
                return normalized_torsion_step(model, (phi, psi), moves.step_radians)

            kwargs["insertion_repair"] = repair
    else:
        kwargs = {
            "segment_probability": segment_probability,
            "include_turns": include_turns,
            "include_hairpins": include_hairpins,
        }
        if algorithm == "hybrid":
            kwargs.update(library=hybrid_library(), packing_residue_order=packing_residue_order)
        if fragment_probability:
            kwargs.update(
                fragment_library=fragment_library, fragment_probability=fragment_probability
            )
        if broad_pivot_probability:
            kwargs["broad_pivot_probability"] = broad_pivot_probability
    if geometry_library is not None or use_donor_omega:
        kwargs["build"] = partial(
            build_backbone,
            geometry=geometry_library,
            trans_omega_limit_degrees=TRANS_OMEGA_LIMIT_DEGREES if use_donor_omega else None,
        )
    started, cpu_started = perf_counter(), process_time()
    result = run(
        sequence,
        config=config(
            inherit_fragment_omega=use_donor_omega,
            refine_admitted_insertions=beam_refine_admissions,
            minimum_contact_distance=beam_minimum_contact_distance,
            fragment_donors_per_window=beam_fragment_donors,
            adaptive_fragments=beam_adaptive_fragments,
        )
        if algorithm == "beam"
        else config(),
        budget=budget,
        seed=seed,
        evaluate=score,
        context=ExecutionContext(progress=lambda point: progress.append(point.model_dump())),
        **kwargs,
    )
    record = {
        "wall_seconds": perf_counter() - started,
        "cpu_seconds": process_time() - cpu_started,
        "process_high_water_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "termination": result.termination,
        "evaluations": result.evaluations,
        "coarse_evaluations": calls,
        "initial_objective": result.initial_objective.model_dump(),
        "selected_objective": result.best_objective.model_dump(),
        "invalid": invalid_reasons,
        "progress": progress,
        "search_trace": [asdict(point) for point in result.trace],
    }
    if local_prior_setup_seconds is not None:
        record["local_prior_setup_seconds"] = local_prior_setup_seconds
    if algorithm == "sa":
        record["acceptance"] = {"attempted": result.proposals, "accepted": result.accepted}
    elif algorithm == "ga":
        record["population"] = {
            "scored_genotypes": result.unique_evaluations,
            "repeated_genotypes": result.duplicate_genotypes,
            "diversity_degrees": result.trace[-1].diversity_deg,
        }
    elif algorithm == "remc":
        last = result.trace[-1]
        record["local_acceptance"] = {
            "attempted_by_slot": last.local_attempts,
            "accepted_by_slot": last.local_accepted,
        }
        record["exchanges"] = {
            "attempted_by_edge": last.exchange_attempts,
            "accepted_by_edge": last.exchange_accepted,
        }
    elif algorithm == "hybrid":
        record["stages"] = [asdict(stage) for stage in result.stages]
        for stage in record["stages"]:
            for name in ("initial_objective", "best_objective"):
                if stage[name] is not None:
                    stage[name] = stage[name].model_dump()
    elif algorithm == "beam":
        record["beam"] = {
            "initialization_evaluations": result.initialization_evaluations,
            "insertion_evaluations": result.insertion_evaluations,
            "local_evaluations": result.local_evaluations,
            "unique_genotypes": result.unique_evaluations,
            "duplicate_genotypes": result.duplicate_genotypes,
            "final_size": len(result.beam_models),
        }
        if beam_insertion_repair != "off":
            record["beam"]["insertion_repair_evaluations"] = result.insertion_repair_evaluations
        if beam_refine_admissions:
            record["beam"]["admission_refinement_evaluations"] = (
                result.admission_refinement_evaluations
            )
        if beam_adaptive_fragments:
            record["beam"]["adaptive_fragment_draws"] = result.adaptive_fragment_draws
            record["beam"]["adaptive_fragment_changes"] = result.adaptive_fragment_changes
        if use_donor_omega:
            departures = [
                degrees(abs(wrap_angle(omega - pi)))
                for omega in result.best_model.torsions.omega[1:]
            ]
            record["beam"]["omega_resampling_evaluations"] = result.omega_resampling_evaluations
            record["beam"]["selected_omega"] = {
                "median_departure_degrees": median(departures),
                "max_departure_degrees": max(departures),
                "nonplanar_bonds": sum(angle > 1e-6 for angle in departures),
            }
    columns = {
        "coordinates": np.asarray(candidates),
        "energy": np.asarray(scores),
        "score_call": np.asarray(call_numbers),
    }
    if backbones is not None:
        columns["backbone_coordinates"] = np.asarray(backbones)
    if stock_scores is not None:
        columns["stock_energy"] = np.asarray(stock_scores)
    return result, columns, record


def gdt_score(model, reference, executable):
    with TemporaryDirectory(prefix="proteinlab-gdt-") as directory:
        work = Path(directory)
        _write_tm_trace(work / "model.pdb", model)
        _write_tm_trace(work / "reference.pdb", reference)
        output = subprocess.check_output(
            [str(executable.resolve()), "model.pdb", "reference.pdb"],
            cwd=work,
            text=True,
            timeout=10,
        )
    shared = re.search(r"Number of residues in common=\s*(\d+)", output)
    match = re.search(r"GDT-TS-score=\s*(\d+\.\d+)", output)
    if shared is None or int(shared[1]) != len(reference) or match is None:
        raise ValueError("TM-score tool did not report full-correspondence GDT-TS")
    return round(100 * float(match[1]), 2)


def measure(sequence, model, reference, tm, gdt):
    agreement = compare_ca(sequence, sequence, model, reference)
    contacts = agreement.contacts_ca
    return {
        "tm_score": tm,
        "gdt_ts": gdt,
        "ca_rmsd_angstrom": agreement.superposition.rmsd_angstrom,
        "ca_lddt": agreement.lddt_ca.score,
        "ca_rg_angstrom": alpha_carbon_radius_of_gyration(model),
        "ca_contact_precision": contacts.precision,
        "ca_contact_recall": contacts.recall,
    }


def evaluate_case(result, columns, sequence, reference, args, folder):
    candidates, scores, calls = (columns[name] for name in ("coordinates", "energy", "score_call"))
    selected = result.best_model
    model = selected.coordinates[:, 1]
    # Coordinate-identical proposals have the same agreement. All valid calls remain in the log.
    unique, reverse = np.unique(candidates, axis=0, return_inverse=True)
    unique_tm = np.array(
        [_tm_score_ca(ca, reference, len(sequence), args.usalign).score for ca in unique]
    )
    trajectory_tm = unique_tm[reverse]
    best = int(trajectory_tm.argmax())
    selected_tm = _tm_score_ca(model, reference, len(sequence), args.usalign).score
    correlation = None
    if len(unique) > 1 and scores.std() > 0 and trajectory_tm.std() > 0:
        correlation = float(np.corrcoef(scores, trajectory_tm)[0, 1])
    heavy = getattr(result, "atomic", None)
    observations = [row.region for row in observe(selected) if row is not None]
    selected_mask = (scores == result.best_objective.total) & np.all(
        candidates == model, axis=(1, 2)
    )
    if "backbone_coordinates" in columns:
        selected_mask &= np.all(
            columns["backbone_coordinates"] == selected.coordinates, axis=(1, 2, 3)
        )
    selected_calls = calls[selected_mask]
    if not len(selected_calls):
        raise ValueError("Selected backbone was absent from the scoring trajectory")
    row = {
        "selected_score_call": int(selected_calls[0]),
        "selected": measure(
            sequence, model, reference, selected_tm, gdt_score(model, reference, args.tmscore)
        ),
        "best_generated_by_tm": {
            **measure(
                sequence,
                candidates[best],
                reference,
                float(trajectory_tm[best]),
                gdt_score(candidates[best], reference, args.tmscore),
            ),
            "score_call": int(calls[best]),
            "objective": float(scores[best]),
        },
        "reference_ca_rg_angstrom": alpha_carbon_radius_of_gyration(reference),
        "unique_valid_ca_traces": len(unique),
        "energy_tm_pearson": correlation,
        "backbone_geometry": asdict(validate_geometry(selected)),
        "rama_favored_percent": 100 * observations.count(ContourRegion.FAVORED) / len(observations)
        if observations
        else None,
        "rama_outlier_percent": 100 * observations.count(ContourRegion.OUTLIER) / len(observations)
        if observations
        else None,
        "heavy_atom_geometry": asdict(audit_atomic_geometry(heavy.best_model, hybrid_library()))
        if heavy is not None
        else None,
        "atomic_unavailable_reason": getattr(result, "atomic_unavailable_reason", None),
    }
    archive = folder / "candidates-ca.npz"
    np.savez_compressed(archive, **columns, tm_score=trajectory_tm)
    row["candidate_archive_sha256"] = digest(archive)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experimental",
        type=Path,
        required=True,
        help="Retained benchmark reference files and references.json",
    )
    parser.add_argument(
        "--protocol", type=Path, default=ROOT / "codex/benchmarks/reference-agreement-v1.json"
    )
    parser.add_argument("--usalign", type=Path, default=ROOT / ".local/tools/USalign")
    parser.add_argument("--tmscore", type=Path, default=ROOT / ".local/tools/TMscore")
    parser.add_argument(
        "--algorithms", choices=RESEARCH_ALGORITHMS, nargs="+", default=list(SOLVERS)
    )
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--evaluations", type=int, default=256)
    parser.add_argument("--wall-ms", type=int, default=30_000)
    parser.add_argument("--segment-probability", type=float, default=0.0)
    parser.add_argument("--include-turns", action="store_true")
    parser.add_argument("--include-hairpins", action="store_true")
    parser.add_argument("--fragment-library", type=Path)
    parser.add_argument("--fragment-probability", type=float, default=0.0)
    parser.add_argument("--local-prior-weight", type=float, default=0.0)
    parser.add_argument(
        "--beam-insertion-repair", choices=("off", "random-direction", "steric"), default="off"
    )
    parser.add_argument("--beam-omega", choices=BEAM_OMEGA_MODES, default="off")
    parser.add_argument("--beam-refine-admissions", action="store_true")
    parser.add_argument("--beam-fragment-donors", type=int, default=PLACEMENTS_PER_WINDOW)
    parser.add_argument("--beam-adaptive-fragments", action="store_true")
    parser.add_argument(
        "--beam-minimum-contact-distance",
        type=float,
        help="Require additional separation in soft nonlocal contact maps",
    )
    parser.add_argument("--omega-source", type=Path)
    parser.add_argument("--geometry-library", type=Path)
    parser.add_argument("--capture-backbones", action="store_true")
    parser.add_argument("--hbond-model", choices=("directional-dssp-v1",))
    parser.add_argument("--mj-taper-angstrom", type=float, default=0.0)
    parser.add_argument("--proline-gate", action="store_true")
    parser.add_argument(
        "--packing-residue-order", choices=("sequence", "clash_priority"), default="sequence"
    )
    parser.add_argument("--steric-weight", type=float, default=1.0)
    parser.add_argument("--torsion-weight", type=float, default=1.0)
    args = parser.parse_args()
    if any(os.getenv(name) != "1" for name in THREADS):
        parser.error("Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    if not 0 <= args.segment_probability <= 1:
        parser.error("Segment probability must be between 0 and 1")
    if not 0 <= args.fragment_probability <= 1:
        parser.error("Fragment probability must be between 0 and 1")
    if args.fragment_probability and args.fragment_library is None:
        parser.error("A nonzero fragment probability requires --fragment-library")
    if "beam" in args.algorithms and args.fragment_library is None:
        parser.error("Beam search requires --fragment-library for direct insertions")
    if args.beam_insertion_repair != "off" and "beam" not in args.algorithms:
        parser.error("Insertion repair requires beam search")
    if args.beam_insertion_repair == "steric" and args.geometry_library is not None:
        parser.error("Steric insertion repair requires fixed covalent geometry")
    if args.beam_omega != "off" and "beam" not in args.algorithms:
        parser.error("Donor omega requires beam search")
    if args.beam_refine_admissions and "beam" not in args.algorithms:
        parser.error("Admission-triggered refinement requires beam search")
    if not 1 <= args.beam_fragment_donors <= 64:
        parser.error("Beam fragment donor count must be between 1 and 64")
    if (args.beam_adaptive_fragments or args.beam_fragment_donors != PLACEMENTS_PER_WINDOW) and (
        "beam" not in args.algorithms
    ):
        parser.error("Adaptive fragments and beam donor count require beam search")
    if args.beam_minimum_contact_distance is not None:
        if "beam" not in args.algorithms:
            parser.error("Contact distance requires beam search")
        if not 0 < args.beam_minimum_contact_distance <= 1:
            parser.error("Contact distance must be positive and at most 1")
    if (args.beam_omega in ("prior", "resample")) != (args.omega_source is not None):
        parser.error("Pass --omega-source for the prior and resample modes")
    if not isfinite(args.local_prior_weight) or args.local_prior_weight < 0:
        parser.error("Local torsion prior weight must be finite and nonnegative")
    if args.local_prior_weight and args.fragment_library is None:
        parser.error("A local torsion prior requires --fragment-library")
    fragments = None
    if args.fragment_library is not None:
        from proteinlab.engine.fragment_library import load_fragment_library

        fragments = load_fragment_library(args.fragment_library)
    geometry = None
    if args.geometry_library is not None:
        from proteinlab.engine.backbone_cdl import load_backbone_cdl

        geometry = load_backbone_cdl(args.geometry_library)
    omega_prior = None
    if args.omega_source is not None:
        from proteinlab.research.omega_prior import load_omega_prior

        omega_prior = load_omega_prior(args.omega_source)
    budget = ExecutionBudget(max_evaluations=args.evaluations, max_wall_ms=args.wall_ms)
    weights = EnergyConfig(steric=args.steric_weight, torsion=args.torsion_weight)
    beam_config = None
    if "beam" in args.algorithms:
        from proteinlab.engine.fragment_beam import FragmentBeamConfig

        beam_config = FragmentBeamConfig(
            inherit_fragment_omega=args.beam_omega != "off",
            refine_admitted_insertions=args.beam_refine_admissions,
            minimum_contact_distance=args.beam_minimum_contact_distance,
            fragment_donors_per_window=args.beam_fragment_donors,
            adaptive_fragments=args.beam_adaptive_fragments,
        ).model_dump()
    protocol = json.loads(args.protocol.read_bytes())
    provenance = {
        row["construct"]: row["experimental"]
        for row in json.loads((args.experimental / "references.json").read_bytes())
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(
        args.output / "manifest.json",
        {
            "protocol_sha256": digest(args.protocol),
            "experimental": provenance,
            "budget": budget.model_dump(),
            "algorithms": args.algorithms,
            "beam_config": beam_config,
            "beam_insertion_repair": args.beam_insertion_repair,
            "beam_omega": args.beam_omega,
            "trans_omega_limit_degrees": TRANS_OMEGA_LIMIT_DEGREES
            if args.beam_omega != "off"
            else None,
            "omega_prior_sha256": digest(args.omega_source) if args.omega_source else None,
            "omega_prior_implementation_sha256": digest(
                ROOT / "src/proteinlab/research/omega_prior.py"
            )
            if args.omega_source
            else None,
            "seeds": args.seed,
            "segment_probability": args.segment_probability,
            "energy_weights": weights.model_dump(),
            "include_turns": args.include_turns,
            "include_hairpins": args.include_hairpins,
            "fragment_probability": args.fragment_probability,
            "fragment_library_sha256": digest(args.fragment_library)
            if args.fragment_library is not None
            else None,
            "local_prior_weight": args.local_prior_weight,
            "local_prior_source_sha256": digest(
                ROOT / "src/proteinlab/research/local_conformation.py"
            )
            if args.local_prior_weight
            else None,
            "geometry_library_sha256": digest(args.geometry_library)
            if args.geometry_library is not None
            else None,
            "capture_backbones": args.capture_backbones,
            "hbond_model": args.hbond_model or "stock-dssp",
            "mj_taper_angstrom": args.mj_taper_angstrom,
            "proline_gate": args.proline_gate,
            "packing_residue_order": args.packing_residue_order,
            "usalign_sha256": digest(args.usalign),
            "tmscore_sha256": digest(args.tmscore),
            "runner_sha256": digest(Path(__file__)),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "numeric_threads": {name: os.getenv(name) for name in THREADS},
            "engine_files": {
                path.name: digest(path)
                for path in sorted((ROOT / "src/proteinlab/engine").glob("*.py"))
            },
        },
    )
    rows = []
    with (args.output / "rows.jsonl").open("x", buffering=1) as output:
        for target in protocol["constructs"]:
            code, sequence = target["id"], target["sequence"]
            native = args.experimental / f"{code}-experimental.pdb"
            if digest(native) != provenance[code]["sha256"]:
                raise ValueError(f"Reference hash mismatch for {code}")
            for algorithm in args.algorithms:
                for seed in args.seed:
                    folder = args.output / f"{code}-{algorithm}-{seed}"
                    folder.mkdir()
                    row = {"construct": code, "algorithm": algorithm, "seed": seed}
                    try:
                        result, columns, details = search(
                            sequence,
                            algorithm,
                            seed,
                            budget,
                            args.segment_probability,
                            weights,
                            args.include_turns,
                            args.proline_gate,
                            args.packing_residue_order,
                            include_hairpins=args.include_hairpins,
                            hbond_model=args.hbond_model,
                            mj_taper_angstrom=args.mj_taper_angstrom,
                            fragment_library=fragments,
                            fragment_probability=args.fragment_probability,
                            capture_backbones=args.capture_backbones,
                            geometry_library=geometry,
                            local_prior_weight=args.local_prior_weight,
                            beam_insertion_repair=args.beam_insertion_repair,
                            beam_omega=args.beam_omega,
                            omega_prior=omega_prior,
                            beam_refine_admissions=args.beam_refine_admissions,
                            beam_minimum_contact_distance=args.beam_minimum_contact_distance,
                            beam_fragment_donors=args.beam_fragment_donors,
                            beam_adaptive_fragments=args.beam_adaptive_fragments,
                        )
                    except (ValueError, ExecutionDeadlineExceeded) as error:
                        row.update(status="search_failed", error=str(error))
                    else:
                        row.update(details)
                        backbone_path = folder / "selected-backbone.mmcif"
                        backbone_path.write_text(export_mmcif(result.best_model, optimized=True))
                        row["selected_backbone_sha256"] = digest(backbone_path)
                        np.savez_compressed(folder / "candidates-unmeasured.npz", **columns)
                        if (heavy := getattr(result, "atomic", None)) is not None:
                            heavy_path = folder / "selected-heavy.mmcif"
                            heavy_path.write_text(
                                export_atomic_mmcif(heavy.best_model, refined=True)
                            )
                            row["selected_heavy_sha256"] = digest(heavy_path)
                        try:
                            # Read reference coordinates only after this search completes.
                            reference = trace(
                                native,
                                sequence,
                                target["chain"],
                                target["author_residue_start"],
                                target["author_residue_end"],
                            )
                            row.update(
                                evaluate_case(
                                    result,
                                    columns,
                                    sequence,
                                    reference,
                                    args,
                                    folder,
                                )
                            )
                        except (
                            ValueError,
                            OSError,
                            RuntimeError,
                            subprocess.SubprocessError,
                        ) as error:
                            row.update(status="measurement_failed", error=str(error))
                        else:
                            (folder / "candidates-unmeasured.npz").unlink()
                            row["status"] = "completed"
                    rows.append(row)
                    output.write(json.dumps(row, allow_nan=False) + "\n")
                    print(folder.name, row["status"], row.get("selected", {}), flush=True)
    summary = {}
    for algorithm in args.algorithms:
        completed = [
            row for row in rows if row["algorithm"] == algorithm and row["status"] == "completed"
        ]
        metrics = {}
        for name in ("tm_score", "gdt_ts", "ca_rmsd_angstrom", "ca_rg_angstrom"):
            values = [row["selected"][name] for row in completed]
            if values:
                metrics[name] = {
                    "mean": mean(values),
                    "median": median(values),
                    "stdev": stdev(values) if len(values) > 1 else None,
                }
        summary[algorithm] = {"completed": len(completed), "selected": metrics}
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
