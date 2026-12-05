"""Budgeted heavy-atom packing over constrained empirical side-chain torsions."""

from dataclasses import dataclass, replace
from math import ceil, fsum, log
from time import monotonic

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.atomic import (
    AtomicModel,
    ProlineClosureError,
    Rotamer,
    RotamerLibrary,
    _layout,
    _place_site,
    _rotamer_strain,
    reconstruct_atomic,
    validate_atomic_model,
)
from proteinlab.engine.contracts import (
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    Objective,
    RunProgress,
)
from proteinlab.engine.energy import MAX_SCORE_RESIDUES, wca_repulsion
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.geometry import BackboneModel

PACKING_VERSION = "heavy-wca-rotamer-counts-v1"
BOND_EXCLUSION = 3
TRACE_INTERVALS = 64
# Bondi (1964), DOI 10.1021/j100785a001. The shared score already sources C/N/O.
SULFUR_RADIUS_ANGSTROM = 1.80
RAW_UNITS = {"steric": "WCA/epsilon", "rotamer_prior": "-ln(p/p_max)", "rotamer_strain": "reduced"}


@dataclass(frozen=True, slots=True)
class AtomicPackingScore:
    objective: Objective
    overlap_pairs: int
    max_overlap_angstrom: float


@dataclass(frozen=True, slots=True)
class AtomicPackingPoint:
    evaluations: int
    elapsed_ms: int
    objective: float
    overlap_pairs: int
    invalid: int


@dataclass(frozen=True, slots=True)
class AtomicPackingResult:
    initial_model: AtomicModel
    best_model: AtomicModel
    initial_score: AtomicPackingScore
    best_score: AtomicPackingScore
    evaluations: int
    invalid: int
    closure_rejections: int
    elapsed_ms: int
    termination: str
    trace: tuple[AtomicPackingPoint, ...]


class InitialAtomicPackingUnavailable(ValueError):
    """A scientific starting-state failure with its exact attempted-score count."""

    def __init__(self, reason: str, evaluations: int) -> None:
        self.reason = reason
        self.evaluations = evaluations
        super().__init__(reason)


def _nonbonded_pairs(sequence: str) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    layout = _layout(sequence)
    count = len(layout.atoms)
    graph = [set() for _ in range(count)]
    for bond in layout.bonds:
        graph[bond.first].add(bond.second)
        graph[bond.second].add(bond.first)
    excluded = np.zeros((count, count), dtype=np.bool_)
    for start in range(count):
        visited = {start}
        frontier = {start}
        for _ in range(BOND_EXCLUSION):
            frontier = set().union(*(graph[index] for index in frontier)) - visited
            visited.update(frontier)
        excluded[start, list(visited)] = True
    first, second = np.triu_indices(count, 1)
    included = ~excluded[first, second]
    return first[included], second[included]


class _PackingEnergy:
    def __init__(self, backbone: BackboneModel, library: RotamerLibrary) -> None:
        if len(backbone.sequence) > MAX_SCORE_RESIDUES:
            raise ValueError(f"Atomic packing supports at most {MAX_SCORE_RESIDUES} residues")
        layout = _layout(backbone.sequence)
        self._first, self._second = _nonbonded_pairs(backbone.sequence)
        parameters, _ = score_parameters()
        radii = {**parameters["bondi_radii_angstrom"], "S": SULFUR_RADIUS_ANGSTROM}
        atom_radii = np.array([radii[site.element] for site in layout.atoms])
        self._diameters = atom_radii[self._first] + atom_radii[self._second]
        self._rotamers = []
        self._peak = []
        for index, code in enumerate(backbone.sequence):
            candidates = library.candidates(code, backbone.torsions.omega[index])
            self._rotamers.append({candidate.name: candidate for candidate in candidates})
            self._peak.append(max((candidate.probability for candidate in candidates), default=1.0))

    def evaluate(self, model: AtomicModel) -> AtomicPackingScore:
        distance = np.linalg.norm(
            model.coordinates[self._first] - model.coordinates[self._second], axis=1
        )
        if np.any(distance <= 0):
            raise ValueError("Packing energy is singular for coincident nonbonded atoms")
        with np.errstate(over="raise", invalid="raise"):
            steric = float(wca_repulsion(distance, self._diameters).sum())
        priors, strains = [], []
        for index, pose in enumerate(model.rotamers):
            if pose is None:
                continue
            rotamer = self._rotamers[index][pose.name]
            priors.append(log(self._peak[index] / rotamer.probability))
            strains.append(_rotamer_strain(model.backbone.sequence[index], pose.chis, rotamer))
        raw = {"steric": steric, "rotamer_prior": fsum(priors), "rotamer_strain": fsum(strains)}
        objective = Objective(
            total=fsum(raw.values()),
            units="reduced_atomic_packing_score",
            raw_components=raw,
            weighted_components=raw,
            raw_units=RAW_UNITS,
        )
        overlap = self._diameters - distance
        return AtomicPackingScore(
            objective, int(np.count_nonzero(overlap > 0)), float(max(0.0, overlap.max(initial=0.0)))
        )


def score_atomic(model: AtomicModel, library: RotamerLibrary) -> AtomicPackingScore:
    """Evaluate a supplied heavy-atom conformation and its Bondi overlap diagnostics."""
    validate_atomic_model(model, library)
    return _PackingEnergy(model.backbone, library).evaluate(model)


def pack_atomic(
    backbone: BackboneModel,
    library: RotamerLibrary,
    *,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> AtomicPackingResult:
    """Repack residue-wise and refine at empirical χ means ± one source deviation."""
    started = monotonic()
    seconds = budget.max_wall_ms / 1000
    deadline = started + seconds
    reserve = min(seconds * 0.1, 0.25)
    context = context or ExecutionContext()
    evaluations = invalid = closure_rejections = 0
    longest_evaluation = 0.0
    trace: list[AtomicPackingPoint] = []
    stride = max(1, ceil(budget.max_evaluations / TRACE_INTERVALS))
    termination = "packing_converged"

    def checkpoint() -> None:
        context.checkpoint()
        if monotonic() >= deadline:
            raise ExecutionDeadlineExceeded("Atomic packing exceeded its wall budget")

    def have_time() -> bool:
        remaining = deadline - monotonic()
        caller_remaining = context.remaining_seconds()
        if caller_remaining is not None:
            remaining = min(remaining, caller_remaining)
        return remaining > reserve + longest_evaluation

    def record() -> None:
        point = AtomicPackingPoint(
            evaluations,
            int((monotonic() - started) * 1000),
            best_score.objective.total,
            best_score.overlap_pairs,
            invalid,
        )
        trace.append(point)
        context.publish(
            RunProgress(
                stage="atomic_packing",
                stage_version=PACKING_VERSION,
                step=evaluations,
                elapsed_ms=point.elapsed_ms,
                evaluations=evaluations,
                current_objective=point.objective,
                best_objective=point.objective,
            )
        )

    checkpoint()
    evaluator = _PackingEnergy(backbone, library)
    layout = _layout(backbone.sequence)
    try:
        initial = reconstruct_atomic(backbone, library)
    except ProlineClosureError as error:
        checkpoint()
        raise InitialAtomicPackingUnavailable("proline_closure_unavailable", 0) from error
    checkpoint()
    first_started = monotonic()
    try:
        initial_score = evaluator.evaluate(initial)
    except (ValueError, FloatingPointError, OverflowError) as error:
        checkpoint()
        raise InitialAtomicPackingUnavailable("nonfinite_initial_packing_score", 1) from error
    evaluations = 1
    longest_evaluation = monotonic() - first_started
    best, best_score = initial, initial_score
    checkpoint()
    record()

    def trial(index: int, rotamer: Rotamer, angles: tuple[float, ...] | None = None) -> bool:
        nonlocal evaluations, invalid, closure_rejections, termination, longest_evaluation
        nonlocal best, best_score
        checkpoint()
        if evaluations >= budget.max_evaluations:
            termination = "evaluation_budget"
            return False
        if not have_time():
            termination = "wall_time_reserve"
            return False
        before = monotonic()
        try:
            positions, pose = _place_site(backbone, index, library, rotamer, angles)
        except ProlineClosureError:
            closure_rejections += 1
            return True
        coords = best.coordinates.copy()
        coords[layout.spans[index]] = positions
        coords.setflags(write=False)
        candidate = replace(
            best,
            coordinates=coords,
            rotamers=(*best.rotamers[:index], pose, *best.rotamers[index + 1 :]),
        )
        evaluations += 1
        try:
            score = evaluator.evaluate(candidate)
        except (ValueError, FloatingPointError, OverflowError):
            invalid += 1
        else:
            if score.objective.total < best_score.objective.total:
                best, best_score = candidate, score
        longest_evaluation = max(longest_evaluation, monotonic() - before)
        checkpoint()
        if evaluations % stride == 0:
            record()
        return True

    groups = tuple(
        library.candidates(code, backbone.torsions.omega[i])
        for i, code in enumerate(backbone.sequence)
    )
    # The greedy state changes only on a strictly lower energy and all candidate attempts
    # share one limit. A completed sweep without improvement ends the search.
    while True:
        baseline = best_score.objective.total
        for index, candidates in enumerate(groups):
            if not candidates:
                continue
            pose = best.rotamers[index]
            assert pose is not None
            other_rotamers = (item for item in candidates if item.name != pose.name)
            if not all(trial(index, item) for item in other_rotamers):
                break
            if backbone.sequence[index] == "P":
                continue
            pose = best.rotamers[index]
            assert pose is not None
            center = next(item for item in candidates if item.name == pose.name)
            moves = (
                (axis, center.means[axis] + sign * deviation)
                for axis, deviation in enumerate(center.deviations)
                for sign in (-1, 1)
            )
            for axis, angle in moves:
                pose = best.rotamers[index]
                assert pose is not None
                proposal = (*pose.chis[:axis], angle, *pose.chis[axis + 1 :])
                if not trial(index, center, proposal):
                    break
            if termination != "packing_converged":
                break
        if termination != "packing_converged" or best_score.objective.total >= baseline:
            break

    if trace[-1].evaluations != evaluations:
        record()
    checkpoint()
    return AtomicPackingResult(
        initial,
        best,
        initial_score,
        best_score,
        evaluations,
        invalid,
        closure_rejections,
        int((monotonic() - started) * 1000),
        termination,
        tuple(trace),
    )
