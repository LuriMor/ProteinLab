"""Bounded hard-pair-directed side-chain refinement on a fixed backbone."""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, product, zip_longest
from time import monotonic
from typing import Literal

import numpy as np

from proteinlab.engine.atomic import (
    AtomicModel,
    ProlineClosureError,
    Rotamer,
    RotamerLibrary,
    _layout,
    _place_site,
    validate_atomic_model,
)
from proteinlab.engine.atomic_packing import AtomicPackingScore, PairTerms, _PackingEnergy
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext

HardRank = tuple[int, float, float]
RepairTermination = Literal[
    "hard_clear", "immutable_only", "bounded_queue_exhausted", "matched_cap", "wall_limit"
]
TrialStatus = Literal["improved", "rejected", "proline_closure_rejection", "stock_energy_failure"]
Option = tuple[Rotamer, tuple[float, ...] | None]
Assignment = tuple[int, Option | None]


@dataclass(frozen=True, slots=True)
class HardPairMove:
    residue_index: int
    rotamer: str
    requested_chi_rad: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class HardPairTrial:
    attempt: int
    status: TrialStatus
    moves: tuple[HardPairMove, ...]
    rank: HardRank | None = None
    coordinate_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class HardPairRepairResult:
    best_model: AtomicModel
    best_score: AtomicPackingScore
    initial_rank: HardRank
    final_rank: HardRank
    evaluations: int
    duplicate_trials_skipped: int
    termination: RepairTermination
    trace: tuple[HardPairTrial, ...]

    @property
    def initial_hard_intersections(self) -> int:
        return self.initial_rank[0]

    @property
    def final_hard_intersections(self) -> int:
        return self.final_rank[0]

    @property
    def hard_clear(self) -> bool:
        return self.final_hard_intersections == 0

    @property
    def incumbent_score_evaluations(self) -> int:
        return 1


def _apply(
    model: AtomicModel, assignments: list[Assignment], library: RotamerLibrary
) -> tuple[AtomicModel, tuple[int, ...]]:
    coords = model.coordinates.copy()
    poses = list(model.rotamers)
    spans = _layout(model.backbone.sequence).spans
    touched = []
    for index, option in assignments:
        if option is None:
            continue
        rotamer, angles = option
        local, pose = _place_site(model.backbone, index, library, rotamer, angles)
        coords[spans[index]] = local
        poses[index] = pose
        touched.append(index)
    coords.setflags(write=False)
    return replace(model, coordinates=coords, rotamers=tuple(poses)), tuple(touched)


def _options(model: AtomicModel, index: int, library: RotamerLibrary) -> list[Option | None]:
    code = model.backbone.sequence[index]
    pose = model.rotamers[index]
    if pose is None:
        return [None]
    group = library.candidates(code, model.backbone.torsions.omega[index])
    selected = next(rotamer for rotamer in group if rotamer.name == pose.name)
    options: list[Option | None] = [None, *((rotamer, None) for rotamer in group)]
    if code == "P":
        return options
    axes = range(len(pose.chis))
    for size in (1, 2):
        for slots in combinations(axes, size):
            for directions in product((-1, 1), repeat=size):
                angles = list(pose.chis)
                for axis, direction in zip(slots, directions, strict=True):
                    angles[axis] = selected.means[axis] + direction * selected.deviations[axis]
                options.append((selected, tuple(angles)))
    return options


def _target_groups(evaluator: _PackingEnergy, terms: PairTerms):
    first, second = evaluator._first, evaluator._second
    cutoff, movable = evaluator._hard_limits, evaluator._movable_residues
    distance = terms[0]
    hits = np.flatnonzero((distance < cutoff) & ((movable[first] >= 0) | (movable[second] >= 0)))
    seen = set()
    for index in sorted(hits, key=lambda i: (distance[i] - cutoff[i], first[i], second[i])):
        group = tuple(
            sorted({movable[a] for a in (first[index], second[index]) if movable[a] >= 0})
        )
        if group not in seen:
            seen.add(group)
            yield group


def _work_queue(model: AtomicModel, groups: list[tuple[int, ...]], library: RotamerLibrary):
    def proposals(indices, lists):
        if len(indices) == 1:
            for option in lists[0][1:]:
                yield [(indices[0], option)]
        else:
            first, second = lists
            for grade in range(1, len(first) + len(second) - 1):
                first_index = max(0, grade - len(second) + 1)
                last_index = min(len(first) - 1, grade)
                for i in range(first_index, last_index + 1):
                    yield [(indices[0], first[i]), (indices[1], second[grade - i])]

    streams = [proposals(group, [_options(model, i, library) for i in group]) for group in groups]
    for block in zip_longest(*streams):
        yield from (item for item in block if item is not None)


def _rank(evaluator: _PackingEnergy, terms: PairTerms, score: AtomicPackingScore) -> HardRank:
    penetration = np.maximum(0.0, evaluator._hard_limits - terms[0])
    return (
        int(np.count_nonzero(penetration)),
        float(penetration @ penetration),
        score.objective.total,
    )


def repair_sidechain_clashes(
    initial: AtomicModel,
    library: RotamerLibrary,
    *,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> HardPairRepairResult:
    """Refine existing rotamers with a fixed backbone and a strict hard-overlap objective.

    The cap is for additional trial scores or failed proline constructions. One
    initial incumbent score sets the baseline. The hard count, summed squared
    penetration, and unmodified packing score are compared lexicographically.
    Backbone and fixed heavy coordinates are required to remain exact.
    """
    context = context or ExecutionContext()
    deadline = monotonic() + budget.max_wall_ms / 1000

    def wall_reached():
        context.checkpoint()
        remaining = context.remaining_seconds()
        return monotonic() >= deadline or (remaining is not None and remaining <= 0)

    context.checkpoint()
    validate_atomic_model(initial, library)
    evaluator = _PackingEnergy(initial.backbone, library, cache_pair_terms=True)
    terms = evaluator.pair_terms(initial)
    score = evaluator.evaluate_pair_terms(initial, terms)
    incumbent = initial
    initial_rank = incumbent_key = _rank(evaluator, terms, score)
    records = []
    attempts = duplicates = 0
    seen = {(sha256(initial.coordinates.tobytes()).hexdigest(), initial.rotamers)}
    termination: RepairTermination = "hard_clear"
    while incumbent_key[0] and attempts < budget.max_evaluations:
        if wall_reached():
            termination = "wall_limit"
            break
        groups = list(_target_groups(evaluator, terms))
        if not groups:
            termination = "immutable_only"
            break
        improved = False
        for options in _work_queue(incumbent, groups, library):
            if wall_reached():
                termination = "wall_limit"
                break
            moves = tuple(
                HardPairMove(int(index), option[0].name, option[1])
                for index, option in options
                if option is not None
            )
            try:
                candidate, touched = _apply(incumbent, options, library)
            except ProlineClosureError:
                attempts += 1
                records.append(HardPairTrial(attempts, "proline_closure_rejection", moves))
                if attempts >= budget.max_evaluations:
                    break
                continue
            fingerprint = sha256(candidate.coordinates.tobytes()).hexdigest()
            # Equal heavy coordinates can carry a distinct rotamer prior or χ strain.
            candidate_identity = (fingerprint, candidate.rotamers)
            if candidate_identity in seen:
                duplicates += 1
                continue
            seen.add(candidate_identity)
            attempts += 1
            newer = terms
            try:
                for index in touched:
                    newer = evaluator.replace_residue_terms(candidate, newer, index)
                trial_score = evaluator.evaluate_pair_terms(candidate, newer)
            except (FloatingPointError, ValueError, OverflowError):
                records.append(HardPairTrial(attempts, "stock_energy_failure", moves))
                if attempts >= budget.max_evaluations:
                    break
                continue
            trial = _rank(evaluator, newer, trial_score)
            improved = trial < incumbent_key
            records.append(
                HardPairTrial(
                    attempts, "improved" if improved else "rejected", moves, trial, fingerprint
                )
            )
            if improved:
                incumbent, score, terms, incumbent_key = candidate, trial_score, newer, trial
                break
            if attempts >= budget.max_evaluations:
                break
        if attempts >= budget.max_evaluations:
            termination = "matched_cap"
        elif termination == "wall_limit":
            break
        elif not improved:
            termination = "bounded_queue_exhausted"
            break
    validate_atomic_model(incumbent, library)
    fixed = evaluator._movable_residues < 0
    if (
        incumbent.backbone.coordinates.tobytes() != initial.backbone.coordinates.tobytes()
        or incumbent.coordinates[fixed].tobytes() != initial.coordinates[fixed].tobytes()
    ):
        raise ValueError("The side-chain refinement changed a fixed coordinate")
    return HardPairRepairResult(
        incumbent,
        score,
        initial_rank,
        incumbent_key,
        attempts,
        duplicates,
        termination,
        tuple(records),
    )
