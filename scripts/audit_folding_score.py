#!/usr/bin/env python3
"""Diagnose the six-term folding score on frozen experimental constructs and decoys."""

import argparse
import cProfile
import json
import platform
import pstats
import subprocess
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from math import pi, radians
from pathlib import Path
from time import perf_counter

import numpy as np
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

from proteinlab.engine.annealing import AnnealingConfig, anneal_backbone
from proteinlab.engine.contracts import ExecutionBudget
from proteinlab.engine.energy import TERMS, MolecularEvaluator, wca_repulsion
from proteinlab.engine.energy_data import SCORE_VERSION, score_data
from proteinlab.engine.geometry import BACKBONE_ATOMS, Torsions, build_backbone, extract_torsions
from proteinlab.engine.moves import seed_trans_proline
from proteinlab.engine.ramachandran import category_for, observe, sample_favored
from proteinlab.engine.structural_metrics import compare_ca, kabsch_ca
from proteinlab.engine.structure import validate_geometry

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PROTOCOL = ROOT / "codex/benchmarks/reference-agreement-v1.json"
SEEDS = (0, 1, 2)
COMPACT_DRAWS = 64
COMPACT_RETAIN = 3
ANNEALING = AnnealingConfig(torsion_step_deg=8.0)
BUDGET = ExecutionBudget(max_evaluations=128, max_wall_ms=30_000)
PROFILE_CALLS = 25


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def experimental_backbones(folder, construct, source):
    accession = construct["id"]
    path = folder / f"{accession}-experimental.pdb"
    if digest(path) != source["sha256"] or source["model"] != 1:
        raise ValueError(f"Frozen experimental input mismatch for {accession}")
    tree = PDBParser(PERMISSIVE=False, QUIET=True).get_structure(accession, path)
    for model in tree:
        residues = [
            residue
            for residue in model[construct["chain"]]
            if residue.id[0] == " "
            and construct["author_residue_start"]
            <= residue.id[1]
            <= construct["author_residue_end"]
        ]
        expected = list(
            range(construct["author_residue_start"], construct["author_residue_end"] + 1)
        )
        if (
            "".join(seq1(residue.resname) for residue in residues) != construct["sequence"]
            or [residue.id[1] for residue in residues] != expected
            or any(residue.id[2] != " " or residue.is_disordered() for residue in residues)
        ):
            raise ValueError(f"Exact ordered experimental backbone mismatch for {accession}")
        backbone = np.array(
            [[residue[atom].coord for atom in BACKBONE_ATOMS] for residue in residues],
            dtype=np.float64,
        )
        if not np.isfinite(backbone).all():
            raise ValueError(f"Nonfinite experimental coordinates for {accession}")
        yield backbone


def project_native(sequence, coordinates):
    measured = extract_torsions(coordinates)
    planar = tuple(
        None if value is None else 0.0 if abs(value) < pi / 2 else pi for value in measured.omega
    )
    return build_backbone(sequence, replace(measured, omega=planar))


def radius(coordinates):
    return float(np.sqrt(np.mean(np.sum((coordinates - coordinates.mean(axis=0)) ** 2, axis=1))))


def perturb(angles, sigma, rng):
    def noisy(values):
        return tuple(None if value is None else value + rng.normal(scale=sigma) for value in values)

    return replace(angles, phi=noisy(angles.phi), psi=noisy(angles.psi))


def compact_draw(sequence, angles, rng):
    phi, psi = list(angles.phi), list(angles.psi)
    for index in range(1, len(sequence) - 1):
        category = category_for(sequence, index, angles.omega[index])
        assert category is not None
        phi[index], psi[index] = sample_favored(category, rng)
    return replace(angles, phi=tuple(phi), psi=tuple(psi))


def circular_permutation(angles, shift):
    pairs = list(zip(angles.phi[1:-1], angles.psi[1:-1], strict=True))
    phi, psi = zip(*(pairs[shift:] + pairs[:shift]), strict=True)
    return replace(
        angles,
        phi=(None, *phi, angles.phi[-1]),
        psi=(angles.psi[0], *psi, None),
    )


def conformation_rows(sequence, native_models, extended, evaluator):
    native = native_models[0]
    for index, model in enumerate(native_models, start=1):
        family = "native-model1" if index == 1 else "native-ensemble"
        yield f"deposited-{index}", family, model
    yield "extended", "extended", extended
    count = len(sequence) - 1
    clash = Torsions((None, *(0.0,) * count), (*(0.0,) * count, None), (None, *(pi,) * count))
    yield "atomic-overlap", "clash-control", build_backbone(sequence, clash)
    for seed in SEEDS:
        for sigma_deg in (3, 8):
            angles = perturb(
                native.torsions, radians(sigma_deg), np.random.default_rng([seed, sigma_deg])
            )
            yield (
                f"distort-{sigma_deg}-{seed}",
                "distorted-native",
                build_backbone(sequence, angles),
            )
        shift = (len(sequence) - 2) // 3 + seed
        angles = circular_permutation(native.torsions, shift)
        yield f"permuted-{seed}", "permuted-topology", build_backbone(sequence, angles)
        rng = np.random.default_rng([seed, 127])
        draws = [
            build_backbone(sequence, compact_draw(sequence, extended.torsions, rng))
            for _ in range(COMPACT_DRAWS)
        ]
        # Rank the pocket of compact draws by Cα radius alone, retaining invalid outcomes.
        draws.sort(key=lambda model: radius(model.coordinates[:, 1]))
        for rank, model in enumerate(draws[:COMPACT_RETAIN], start=1):
            yield f"compact-{seed}-{rank}", "random-compact", model
        # Ensure valid wrong-fold compact controls even when the densest draws intersect.
        # Screening uses only the scorer's hard backbone gate, with no soft score or native fit.
        first, second = evaluator._steric_i, evaluator._steric_j
        accepted = 0
        for rank, model in enumerate(draws[COMPACT_RETAIN:], start=COMPACT_RETAIN + 1):
            flat = model.coordinates.reshape(-1, 3)
            if np.any(np.linalg.norm(flat[first] - flat[second], axis=1) < evaluator._hard_min):
                continue
            yield f"compact-{seed}-{rank}", "random-compact-hard-screened", model
            accepted += 1
            if accepted == COMPACT_RETAIN:
                break


def metrics(model, reference, usalign):
    result = compare_ca(
        model.sequence,
        model.sequence,
        model.coordinates[:, 1],
        reference[:, 1],
        usalign_executable=usalign,
    )
    assert result.superposition is not None
    regions = Counter(row.region.value for row in observe(model) if row is not None)
    return {
        "rmsd_angstrom": result.superposition.rmsd_angstrom,
        "tm_score": result.tm_score.score if result.tm_score else None,
        "tm_score_unavailable": result.tm_score_unavailable,
        "lddt_ca": result.lddt_ca.score,
        "contact_precision": result.contacts_ca.precision,
        "contact_recall": result.contacts_ca.recall,
        "contact_f1": result.contacts_ca.f1,
        "radius_angstrom": radius(model.coordinates[:, 1]),
        "rama_regions": dict(regions),
    }


def steric_diagnostics(evaluator, coordinates):
    flat = coordinates.reshape(-1, 3)
    first, second = evaluator._steric_i, evaluator._steric_j
    distances = np.linalg.norm(flat[first] - flat[second], axis=1)
    values = wca_repulsion(distances, evaluator._steric_min)
    worst = np.argsort(values)[-5:][::-1]
    return {
        "hard_backbone_overlaps": int(np.count_nonzero(distances < evaluator._hard_min)),
        "wca_sum": float(values.sum()),
        "wca_adjacent_residue_pairs": float(values[second // 4 - first // 4 == 1].sum()),
        "worst_wca_pairs": [
            {
                "residue_indices": [int(first[i] // 4), int(second[i] // 4)],
                "atoms": [BACKBONE_ATOMS[first[i] % 4], BACKBONE_ATOMS[second[i] % 4]],
                "angstrom": float(distances[i]),
                "wca": float(values[i]),
            }
            for i in worst
            if values[i] > 0
        ],
    }


def score_row(label, family, model, ref, evaluator, usalign):
    started = perf_counter()
    evaluation = evaluator.evaluate(model)
    elapsed_ms = (perf_counter() - started) * 1_000
    contacts = evaluator.contacts(model)
    return {
        "id": label,
        "family": family,
        "torsions_radians": asdict(model.torsions),
        "metrics": metrics(model, ref, usalign),
        "objective": evaluation.objective.model_dump() if evaluation.objective else None,
        "invalid_reason": evaluation.invalid_reason,
        "score_ms": elapsed_ms,
        "mj_contacts": len(contacts),
        "mj_contacts_separation_6_plus": sum(
            contact.second_index - contact.first_index >= 6 for contact in contacts
        ),
        "geometry": asdict(validate_geometry(model)),
        "steric": steric_diagnostics(evaluator, model.coordinates),
    }


def native_rank(rows, omit=None):
    valid = [row for row in rows if row["objective"]]
    values = np.array(
        [
            sum(
                value
                for name, value in row["objective"]["weighted_components"].items()
                if name != omit
            )
            for row in valid
        ]
    )
    rmsds = np.asarray([row["metrics"]["rmsd_angstrom"] for row in valid])
    native = next((i for i, row in enumerate(valid) if row["family"] == "native-model1"), None)
    non_native = [i for i, row in enumerate(valid) if not row["family"].startswith("native-")]
    rho = None
    if np.std(values) > 0 and np.std(rmsds) > 0:
        # Midrank ties for both axes. Rho is descriptive because these draws are related.
        def ranks(numbers):
            return (numbers[:, None] > numbers).sum(axis=1) + 0.5 * (
                numbers[:, None] == numbers
            ).sum(axis=1)

        rho = float(np.corrcoef(ranks(values), ranks(rmsds))[0, 1])
    return {
        "model1_rank": (
            1 + int(np.count_nonzero(values[non_native] < values[native]))
            if native is not None
            else None
        ),
        "model1_scored": native is not None,
        "valid_decoys": len(non_native),
        "best_candidate": valid[int(np.argmin(values))]["id"] if len(valid) else None,
        "spearman_score_vs_rmsd_all_valid_rows": rho,
    }


def diagnostic_annealing(start, reference, evaluator, usalign, seed):
    visited = []
    invalid = Counter()

    def evaluate(model):
        result = evaluator.evaluate(model)
        if result.objective is None:
            invalid[result.invalid_reason] += 1
        else:
            fit = kabsch_ca(model.coordinates[:, 1], reference[:, 1])
            assert fit is not None
            visited.append((model, result.objective, fit.rmsd_angstrom))
        return result

    if evaluator.evaluate(start).objective is None:
        return {"seed": seed, "status": "initial_model_invalid"}

    result = anneal_backbone(
        start.sequence,
        evaluate=evaluate,
        config=ANNEALING,
        budget=BUDGET,
        seed=seed,
        initial_model=start,
    )
    oracle_model, oracle_objective, _ = min(visited, key=lambda row: row[2])
    return {
        "seed": seed,
        "status": result.termination,
        "evaluations": result.evaluations,
        "elapsed_ms": result.elapsed_ms,
        "accepted": result.accepted,
        "proposals": result.proposals,
        "invalid": dict(invalid),
        "initial": {
            "objective": result.initial_objective.model_dump(),
            "metrics": metrics(start, reference, usalign),
            "torsions_radians": asdict(start.torsions),
        },
        "selected": {
            "objective": result.best_objective.model_dump(),
            "metrics": metrics(result.best_model, reference, usalign),
            "torsions_radians": asdict(result.best_model.torsions),
        },
        "oracle_best_valid_proposal": {
            "objective": oracle_objective.model_dump(),
            "metrics": metrics(oracle_model, reference, usalign),
            "torsions_radians": asdict(oracle_model.torsions),
        },
        "final_current_objective": result.final_objective.model_dump(),
        "trace": [asdict(point) for point in result.trace],
    }


def profile(sequence, model, evaluator):
    started = perf_counter()
    for _ in range(PROFILE_CALLS):
        evaluator.evaluate(model)
    score_ms = (perf_counter() - started) * 1_000 / PROFILE_CALLS
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(PROFILE_CALLS):
        evaluator.evaluate(build_backbone(sequence, model.torsions))
    profiler.disable()
    timing = pstats.Stats(profiler)
    names = {
        "build_backbone",
        "validate_model_integrity",
        "validate_geometry",
        "solvent_accessible_areas",
        "_torsion",
        "_hbond",
        "_electrostatic",
    }
    functions = {
        name: {"calls": calls, "cumulative_ms_per_evaluation": cumulative * 1_000 / PROFILE_CALLS}
        for (_, _, name), (_, calls, _, cumulative, _) in timing.stats.items()
        if name in names
    }
    return {
        "wall_ms_per_reused_model_score": score_ms,
        "profiled_build_and_score_ms": timing.total_tt * 1_000 / PROFILE_CALLS,
        "functions": functions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--usalign", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    protocol = json.loads(REFERENCE_PROTOCOL.read_text())
    provenance_path = args.references / "references.json"
    sources = {
        row["construct"]: row["experimental"] for row in json.loads(provenance_path.read_text())
    }
    output = {
        "version": "reduced-scoring-audit-v1",
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "harness_sha256": digest(Path(__file__)),
        "score_version": SCORE_VERSION,
        "score_datasets": score_data().dataset_versions,
        "engine_hashes": {
            path.name: digest(path) for path in (ROOT / "src/proteinlab/engine").glob("*.py")
        },
        "reference_protocol_sha256": digest(REFERENCE_PROTOCOL),
        "experimental_provenance_sha256": digest(provenance_path),
        "usalign_sha256": digest(args.usalign) if args.usalign else None,
        "seeds": SEEDS,
        "compact_draws_per_seed": COMPACT_DRAWS,
        "compact_retained_per_seed": COMPACT_RETAIN,
        "compact_extra_hard_screened_per_seed": COMPACT_RETAIN,
        "diagnostic_search_budget": BUDGET.model_dump(),
        "diagnostic_search_config": ANNEALING.model_dump(),
        "profile_calls": PROFILE_CALLS,
        "targets": {},
    }
    for construct in protocol["constructs"]:
        accession, sequence = construct["id"], construct["sequence"]
        sources_for_construct = sources[accession]
        deposited = list(experimental_backbones(args.references, construct, sources_for_construct))
        native = [project_native(sequence, coordinates) for coordinates in deposited]
        evaluator = MolecularEvaluator(sequence)
        extended = build_backbone(sequence)
        extended = build_backbone(sequence, seed_trans_proline(sequence, extended.torsions))
        candidates = [
            score_row(label, family, model, deposited[0], evaluator, args.usalign)
            for label, family, model in conformation_rows(sequence, native, extended, evaluator)
        ]
        searches = {
            label: [
                diagnostic_annealing(model, deposited[0], evaluator, args.usalign, seed)
                for seed in SEEDS
            ]
            for label, model in (("native-start", native[0]), ("extended-start", extended))
        }
        output["targets"][accession] = {
            "sequence": sequence,
            "source": sources_for_construct,
            "deposited_radius_angstrom": radius(deposited[0][:, 1]),
            "deposited_steric_only": steric_diagnostics(evaluator, deposited[0]),
            "candidates": candidates,
            "rank": native_rank(candidates),
            "term_ablations": {term: native_rank(candidates, term) for term in TERMS},
            "diagnostic_searches": searches,
            "profiling": profile(sequence, native[0], evaluator),
        }
        print(accession, output["targets"][accession]["rank"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
