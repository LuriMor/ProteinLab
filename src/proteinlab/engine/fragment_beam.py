"""Research-only multistart direct fragment insertion with an energy/diversity beam.

This is a bounded heuristic optimizer, not a thermodynamic sampling algorithm.
No registry, external reference or application interface is involved.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from math import ceil, isfinite, pi, radians
from time import monotonic

import numpy as np
from numpy.random import PCG64, Generator
from pydantic import Field, TypeAdapter

from proteinlab.engine.annealing import BackboneBuilder, InitialStateUnavailable, ScoreEvaluation
from proteinlab.engine.contact_topology import (
    MIN_SEQUENCE_SEPARATION,
    contact_distance,
    soft_contacts,
)
from proteinlab.engine.contracts import (
    Contract,
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    Objective,
    RunProgress,
    Seed,
    normalize_sequence,
)
from proteinlab.engine.fragment_adaptation import EliteFragmentSampler
from proteinlab.engine.fragment_library import (
    PLACEMENTS_PER_WINDOW,
    FragmentLibrary,
    FragmentPlacement,
    fragment_placements,
)
from proteinlab.engine.geometry import BackboneModel, Torsions, build_backbone, wrap_angle
from proteinlab.engine.moves import TorsionMoves, seed_trans_proline
from proteinlab.engine.structural_metrics import kabsch_ca
from proteinlab.engine.structure import validate_geometry, validate_model_integrity

SEARCH_VERSION = "research-direct-fragment-beam-v1"
SEED_ADAPTER = TypeAdapter(Seed)
InsertionRepair = Callable[[BackboneModel, TorsionMoves, Generator], Torsions | None]
OmegaProposal = Callable[[BackboneModel, Generator], Torsions | None]


class FragmentBeamConfig(Contract):
    beam_width: int = Field(default=8, strict=True, ge=1, le=32)
    minimum_ca_rmsd_angstrom: float = Field(default=1.0, strict=True, ge=0)
    minimum_contact_distance: float | None = Field(default=None, strict=True, gt=0, le=1)
    local_step_degrees: float = Field(default=8.0, strict=True, gt=0, le=180)
    inherit_fragment_omega: bool = False
    refine_admitted_insertions: bool = False
    fragment_donors_per_window: int = Field(default=PLACEMENTS_PER_WINDOW, strict=True, ge=1, le=64)
    adaptive_fragments: bool = False


DEFAULT_CONFIG = FragmentBeamConfig()


@dataclass(frozen=True, slots=True)
class FragmentBeamPoint:
    stage: str
    step: int
    evaluations: int
    elapsed_ms: int
    best_objective: float | None
    beam_size: int
    invalid: int
    duplicate_genotypes: int
    minimum_beam_ca_rmsd_angstrom: float | None


@dataclass(frozen=True, slots=True)
class FragmentBeamResult:
    initial_model: BackboneModel
    best_model: BackboneModel
    initial_objective: Objective
    best_objective: Objective
    evaluations: int
    initialization_evaluations: int
    insertion_evaluations: int
    insertion_repair_evaluations: int
    local_evaluations: int
    admission_refinement_evaluations: int
    omega_resampling_evaluations: int
    adaptive_fragment_draws: int
    adaptive_fragment_changes: int
    invalid: int
    duplicate_genotypes: int
    unique_evaluations: int
    seed: int
    elapsed_ms: int
    termination: str
    trace: tuple[FragmentBeamPoint, ...]
    beam_models: tuple[BackboneModel, ...]
    beam_objectives: tuple[Objective, ...]
    fragment_source_sha256: str


@dataclass(frozen=True, slots=True)
class BeamCandidate:
    model: BackboneModel
    objective: Objective
    arrival: int


def insert_fragment(
    sequence: str,
    angles: Torsions,
    placement: FragmentPlacement,
    library: FragmentLibrary,
    *,
    trans_omega_limit_degrees: float | None = None,
) -> Torsions:
    """Copy donor phi/psi and optionally the compatible interior trans omega values."""
    fragment = library.fragments[placement.fragment_index]
    start = placement.start
    stop = start + len(fragment.sequence)
    if not 0 <= start < stop <= len(sequence):
        raise ValueError("Fragment placement is outside target sequence")
    if any(len(values) != len(sequence) for values in (angles.phi, angles.psi, angles.omega)):
        raise ValueError("Fragment insertion needs torsions matching the target sequence")
    phi, psi = list(angles.phi), list(angles.psi)
    for index, (p, q) in enumerate(
        zip(fragment.phi_radians, fragment.psi_radians, strict=True), start=start
    ):
        if index and sequence[index] != "P":
            phi[index] = wrap_angle(p)
        if index < len(sequence) - 1:
            psi[index] = wrap_angle(q)
    if trans_omega_limit_degrees is None:
        return replace(angles, phi=tuple(phi), psi=tuple(psi))

    omega = list(angles.omega)
    limit = radians(trans_omega_limit_degrees)
    for index in range(start + 1, stop):
        offset = index - start
        same_proline_context = all(
            (sequence[index - delta] == "P") == (fragment.sequence[offset - delta] == "P")
            for delta in (0, 1)
        )
        measured = fragment.omega_radians[offset]
        omega[index] = (
            wrap_angle(measured)
            if same_proline_context and abs(wrap_angle(measured - pi)) <= limit
            else pi
        )
    if start:
        omega[start] = pi
    if stop < len(sequence):
        omega[stop] = pi
    return replace(angles, phi=tuple(phi), psi=tuple(psi), omega=tuple(omega))


def normalized_torsion_step(model, gradients, step_radians: float) -> Torsions | None:
    """Take one Euclidean-normalized descent step for the supplied gradient."""
    phi_gradient, psi_gradient = gradients
    norm = float(np.linalg.norm(gradients))
    if norm == 0 or not isfinite(norm):
        return None
    scale = step_radians / norm

    def shifted(angles, gradient):
        return tuple(
            wrap_angle(angle - scale * float(slope)) if angle is not None and slope != 0 else angle
            for angle, slope in zip(angles, gradient, strict=True)
        )

    return replace(
        model.torsions,
        phi=shifted(model.torsions.phi, phi_gradient),
        psi=shifted(model.torsions.psi, psi_gradient),
    )


def _ca_rmsd(first: BackboneModel, second: BackboneModel) -> float:
    fit = kabsch_ca(first.coordinates[:, 1], second.coordinates[:, 1])
    # Do not claim shape diversity when fewer than three noncollinear C-alpha
    # observations make proper rigid superposition undefined.
    return 0.0 if fit is None else fit.rmsd_angstrom


def select_diverse_beam(candidates, width: int, minimum_rmsd: float) -> tuple[BeamCandidate, ...]:
    """Keep objective best first, then score-ordered separated candidates, stably.

    There is no reference fit or score/RMSD weighted sum. A beam can remain
    narrower than its cap when no additional candidate clears the threshold.
    """
    ordered = sorted(candidates, key=lambda c: (c.objective.total, c.arrival))
    selected = []
    seen = set()
    for candidate in ordered:
        if candidate.model.torsions in seen:
            continue
        seen.add(candidate.model.torsions)
        if all(_ca_rmsd(candidate.model, kept.model) >= minimum_rmsd for kept in selected):
            selected.append(candidate)
            if len(selected) == width:
                break
    return tuple(selected)


class _DiversitySelector:
    """Reuse only certified ordered comparisons of unchanged prior incumbents."""

    def __init__(self, size: int = 0, minimum_contact_distance: float | None = None) -> None:
        self.previous: tuple[BeamCandidate, ...] = ()
        self.snapshots: dict[int, bytes] = {}
        self.threshold: float | None = None
        self.minimum_contact_distance = minimum_contact_distance
        self.pairs = (
            np.triu_indices(size, MIN_SEQUENCE_SEPARATION)
            if minimum_contact_distance is not None
            else None
        )
        self.contacts: dict[int, np.ndarray] = {}

    def __call__(self, candidates, width: int, minimum_rmsd: float) -> tuple[BeamCandidate, ...]:
        unchanged = {
            id(candidate.model)
            for candidate in self.previous
            if candidate.model.coordinates[:, 1].tobytes() == self.snapshots[id(candidate.model)]
        }
        profiles = {key: profile for key, profile in self.contacts.items() if key in unchanged}

        def profile(model: BackboneModel) -> np.ndarray:
            key = id(model)
            if key not in profiles:
                assert self.pairs is not None
                profiles[key] = soft_contacts(model.coordinates[:, 1], self.pairs)
            return profiles[key]

        passed = {
            (id(later.model), id(earlier.model))
            for index, later in enumerate(self.previous)
            for earlier in self.previous[:index]
        }
        reuse = self.threshold is not None and minimum_rmsd <= self.threshold
        selected = []
        seen = set()
        for candidate in sorted(candidates, key=lambda item: (item.objective.total, item.arrival)):
            if candidate.model.torsions in seen:
                continue
            seen.add(candidate.model.torsions)
            accept = True
            for kept in selected:
                key = id(candidate.model), id(kept.model)
                if reuse and key in passed and key[0] in unchanged and key[1] in unchanged:
                    continue
                if not _ca_rmsd(candidate.model, kept.model) >= minimum_rmsd:
                    accept = False
                    break
                if self.minimum_contact_distance is not None and (
                    contact_distance(profile(candidate.model), profile(kept.model))
                    < self.minimum_contact_distance
                ):
                    accept = False
                    break
            if accept:
                selected.append(candidate)
                if len(selected) == width:
                    break
        self.previous = tuple(selected)
        self.contacts = {
            id(candidate.model): profiles[id(candidate.model)]
            for candidate in self.previous
            if id(candidate.model) in profiles
        }
        self.snapshots = {
            id(candidate.model): candidate.model.coordinates[:, 1].tobytes()
            for candidate in self.previous
        }
        self.threshold = minimum_rmsd
        return self.previous


def fragment_beam_backbone(
    sequence: str,
    *,
    evaluate: Callable[[BackboneModel], ScoreEvaluation],
    config: FragmentBeamConfig = DEFAULT_CONFIG,
    budget: ExecutionBudget,
    seed: int,
    fragment_library: FragmentLibrary,
    context: ExecutionContext | None = None,
    build: BackboneBuilder = build_backbone,
    insertion_repair: InsertionRepair | None = None,
    omega_proposal: OmegaProposal | None = None,
) -> FragmentBeamResult:
    """Score25% donor-tiling starts,50% direct insertions,25% local8deg refinement.

    Integer remainders fund insertion, with at least one initialization call.
    Invalid and duplicate attempted scores count against the same hard cap.
    The callback should be the common MolecularEvaluator or a blind wrapper.
    Optional paired repair spends every second insertion slot on the raw model.
    """
    started = monotonic()
    deadline = started + budget.max_wall_ms / 1000
    reserve = min(0.25, budget.max_wall_ms / 1000 * 0.1)
    context = context or ExecutionContext()
    sequence = normalize_sequence(sequence)
    seed = SEED_ADAPTER.validate_python(seed)
    rng = Generator(PCG64(seed))
    repair_rng = Generator(PCG64(seed).jumped()) if insertion_repair is not None else rng
    omega_rng = Generator(PCG64(seed).jumped(2)) if omega_proposal is not None else rng
    fragment_rng = Generator(PCG64(seed).jumped(3)) if config.adaptive_fragments else rng
    evaluations = invalid = duplicates = repair_evaluations = omega_evaluations = 0
    admission_evaluations = 0
    adaptive_draws = adaptive_changes = 0
    longest = 0.0
    seen = set()
    trace = []
    beam = ()
    beam_selector = _DiversitySelector(len(sequence), config.minimum_contact_distance)
    initial = None
    units = None
    stage_counts = {"initialization": 0, "fragment_insertion": 0, "local_refinement": 0}
    stride = max(1, ceil(budget.max_evaluations / 64))

    def checkpoint():
        context.checkpoint()
        remaining = context.remaining_seconds()
        if monotonic() >= deadline or (remaining is not None and remaining <= 0):
            raise ExecutionDeadlineExceeded("Fragment beam search exhausted its deadline")

    def have_time():
        remaining = deadline - monotonic()
        caller = context.remaining_seconds()
        if caller is not None:
            remaining = min(remaining, caller)
        return remaining > reserve + longest

    def record(stage):
        diversity = min(
            (_ca_rmsd(a.model, b.model) for i, a in enumerate(beam) for b in beam[i + 1 :]),
            default=None,
        )
        best = beam[0].objective.total if beam else None
        point = FragmentBeamPoint(
            stage,
            evaluations,
            evaluations,
            int((monotonic() - started) * 1000),
            best,
            len(beam),
            invalid,
            duplicates,
            diversity,
        )
        trace.append(point)
        context.publish(
            RunProgress(
                stage=stage,
                stage_version=SEARCH_VERSION,
                step=evaluations,
                evaluations=evaluations,
                elapsed_ms=point.elapsed_ms,
                current_objective=best,
                best_objective=best,
                objective_units=units,
            )
        )

    def score(angles, stage, model=None):
        nonlocal evaluations, invalid, duplicates, longest, beam, initial, units
        checkpoint()
        if evaluations >= budget.max_evaluations:
            raise RuntimeError("Fragment beam attempted to exceed its scoring cap")
        before = monotonic()
        model = build(sequence, angles) if model is None else model
        validate_model_integrity(model)
        if not validate_geometry(model).valid:
            raise ValueError("Builder returned inconsistent covalent geometry")
        if model.torsions in seen:
            duplicates += 1
        seen.add(model.torsions)
        evaluations += 1
        stage_counts[stage] += 1
        scored = evaluate(model)
        longest = max(longest, monotonic() - before)
        checkpoint()
        objective = scored.objective
        if objective is None or not isfinite(objective.total):
            invalid += 1
        else:
            if units is None:
                units = objective.units
            elif units != objective.units:
                raise ValueError("Fragment beam evaluator changed objective units")
            candidate = BeamCandidate(model, objective, evaluations)
            if initial is None:
                initial = candidate
            beam = beam_selector(
                (*beam, candidate), config.beam_width, config.minimum_ca_rmsd_angstrom
            )
            if config.minimum_contact_distance is not None:
                longest = max(longest, monotonic() - before)
        if evaluations % stride == 0:
            record(stage)
        return model

    checkpoint()
    placements = fragment_placements(
        sequence, fragment_library, donors_per_window=config.fragment_donors_per_window
    )
    if not placements:
        raise ValueError("Fragment beam requires at least one fitting empirical donor")
    adaptive_sampler = (
        EliteFragmentSampler(sequence, fragment_library, placements)
        if config.adaptive_fragments
        else None
    )
    by_start = {}
    for placement in placements:
        by_start.setdefault(placement.start, []).append(placement)
    base = build(sequence, None)
    splice = insert_fragment
    if config.inherit_fragment_omega:
        if base.trans_omega_limit_degrees is None:
            raise ValueError("Donor omega transfer requires a bounded trans geometry builder")
        splice = partial(insert_fragment, trans_omega_limit_degrees=base.trans_omega_limit_degrees)
    elif omega_proposal is not None:
        raise ValueError("Omega resampling requires bounded donor omega search")
    angles = seed_trans_proline(sequence, base.torsions)
    if angles != base.torsions:
        base = build(sequence, angles)
    moves = TorsionMoves.for_sequence(sequence, config.local_step_degrees)
    initialization = max(1, budget.max_evaluations // 4)
    local = budget.max_evaluations // 4
    insertion = budget.max_evaluations - initialization - local
    termination = "evaluation_budget"

    def refine(parent):
        nonlocal termination, omega_evaluations
        step = stage_counts["local_refinement"]
        omega_trial = (
            omega_proposal(parent, omega_rng)
            if omega_proposal is not None and step % 4 == 3
            else None
        )
        trial = omega_trial if omega_trial is not None else moves.propose(parent.torsions, rng)
        if trial is None:
            termination = "no_movable_torsions"
            return False
        omega_evaluations += int(omega_trial is not None)
        score(trial, "local_refinement")
        return True

    def refine_admission(model):
        nonlocal admission_evaluations, termination
        if (
            not config.refine_admitted_insertions
            or stage_counts["local_refinement"] >= local
            or not any(candidate.model is model for candidate in beam)
        ):
            return
        if not have_time():
            termination = "wall_time_reserve"
        elif refine(model):
            admission_evaluations += 1

    score(base.torsions, "initialization", base)
    for _ in range(initialization - 1):
        if not have_time():
            termination = "wall_time_reserve"
            break
        trial = base.torsions
        cursor = 0
        while cursor < len(sequence):
            checkpoint()
            options = by_start.get(cursor)
            if not options:
                break
            placement = options[int(rng.integers(len(options)))]
            trial = splice(sequence, trial, placement, fragment_library)
            cursor += len(fragment_library.fragments[placement.fragment_index].sequence)
        score(trial, "initialization")
    record("initialization")
    if initial is None:
        raise InitialStateUnavailable("No valid fragment-beam initialization within its cap")
    if termination != "wall_time_reserve":
        pending_repair = None
        for stage, limit in (("fragment_insertion", insertion), ("local_refinement", local)):
            for step in range(stage_counts[stage], limit):
                if not have_time():
                    termination = "wall_time_reserve"
                    break
                repairing_stage = stage == "fragment_insertion" and insertion_repair is not None
                parent_step = step // 2 if repairing_stage else step
                parent = beam[parent_step % len(beam)].model
                if repairing_stage and pending_repair is not None:
                    before = monotonic()
                    trial = insertion_repair(pending_repair, moves, repair_rng)
                    pending_repair = None
                    if trial is None:
                        termination = "no_movable_torsions"
                        break
                    scored_model = score(trial, stage)
                    repair_evaluations += 1
                    longest = max(longest, monotonic() - before)
                    refine_admission(scored_model)
                    if termination != "evaluation_budget":
                        break
                    continue
                if stage == "fragment_insertion":
                    placement = placements[int(rng.integers(len(placements)))]
                    if adaptive_sampler is not None:
                        choice = adaptive_sampler.propose(
                            placement, parent, (candidate.model for candidate in beam), fragment_rng
                        )
                        if choice is not None:
                            adaptive_draws += 1
                            adaptive_changes += int(choice != placement)
                            placement = choice
                    trial = splice(sequence, parent.torsions, placement, fragment_library)
                    scored_model = score(trial, stage)
                    if repairing_stage:
                        pending_repair = scored_model
                    refine_admission(scored_model)
                    if termination != "evaluation_budget":
                        break
                elif not refine(parent):
                    break
            if limit:
                record(stage)
            if termination != "evaluation_budget":
                break
    checkpoint()
    best = beam[0]
    return FragmentBeamResult(
        initial.model,
        best.model,
        initial.objective,
        best.objective,
        evaluations,
        stage_counts["initialization"],
        stage_counts["fragment_insertion"],
        repair_evaluations,
        stage_counts["local_refinement"],
        admission_evaluations,
        omega_evaluations,
        adaptive_draws,
        adaptive_changes,
        invalid,
        duplicates,
        len(seen),
        seed,
        int((monotonic() - started) * 1000),
        termination,
        tuple(trace),
        tuple(c.model for c in beam),
        tuple(c.objective for c in beam),
        fragment_library.source_sha256,
    )
