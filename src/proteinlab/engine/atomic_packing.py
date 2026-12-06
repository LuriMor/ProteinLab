"""Budgeted heavy-atom packing over constrained empirical side-chain torsions."""

from dataclasses import dataclass, replace
from math import ceil, fsum, log
from time import monotonic
from typing import Literal

import numpy as np

from proteinlab.engine.atomic import (
    COVALENT_SULFUR_ANGSTROM,
    AtomicModel,
    ProlineClosureError,
    Rotamer,
    RotamerLibrary,
    _layout,
    _place_site,
    _rotamer_strain,
    atomic_nonbonded_pairs,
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
TRACE_INTERVALS = 64
PairTerms = tuple[np.ndarray, np.ndarray]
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


class _PackingEnergy:
    def __init__(
        self, backbone: BackboneModel, library: RotamerLibrary, *, cache_pair_terms: bool = False
    ) -> None:
        if len(backbone.sequence) > MAX_SCORE_RESIDUES:
            raise ValueError(f"Atomic packing supports at most {MAX_SCORE_RESIDUES} residues")
        layout = _layout(backbone.sequence)
        self._first, self._second = atomic_nonbonded_pairs(backbone.sequence)
        parameters, _ = score_parameters()
        radii = {**parameters["bondi_radii_angstrom"], "S": SULFUR_RADIUS_ANGSTROM}
        atom_radii = np.array([radii[site.element] for site in layout.atoms])
        self._diameters = atom_radii[self._first] + atom_radii[self._second]
        covalent = {**parameters["covalent_radii_angstrom"], "S": COVALENT_SULFUR_ANGSTROM}
        covalent_radii = np.array([covalent[site.element] for site in layout.atoms])
        self._hard_limits = covalent_radii[self._first] + covalent_radii[self._second]
        self._incident_pairs: tuple[np.ndarray, ...] = ()
        if cache_pair_terms:
            residues = np.array([site.residue_index for site in layout.atoms])
            left, right = residues[self._first], residues[self._second]
            self._incident_pairs = tuple(
                np.flatnonzero((left == i) | (right == i)) for i in range(len(backbone.sequence))
            )
        self._movable_residues = np.array(
            [
                site.residue_index if site.name not in ("N", "CA", "C", "O", "OXT", "CB") else -1
                for site in layout.atoms
            ]
        )
        self._rotamers = []
        self._peak = []
        for index, code in enumerate(backbone.sequence):
            candidates = library.candidates(code, backbone.torsions.omega[index])
            self._rotamers.append({candidate.name: candidate for candidate in candidates})
            self._peak.append(max((candidate.probability for candidate in candidates), default=1.0))

    def clash_priority(self, model: AtomicModel) -> tuple[int, ...]:
        """Visit movable clash contributors by hard penetration, then soft repulsion."""
        distances = np.linalg.norm(
            model.coordinates[self._first] - model.coordinates[self._second], axis=1
        )
        hard = np.maximum(self._hard_limits - distances, 0.0)
        soft = wca_repulsion(distances, self._diameters)
        count = len(model.backbone.sequence)
        worst = np.zeros(count)
        totals = np.zeros(count)
        for atoms in (self._first, self._second):
            indices = self._movable_residues[atoms]
            active = indices >= 0
            np.maximum.at(worst, indices[active], hard[active])
            np.add.at(totals, indices[active], soft[active])
        return tuple(sorted(range(count), key=lambda i: (-worst[i], -totals[i], i)))

    @staticmethod
    def _repulsion(distance: np.ndarray, diameters: np.ndarray) -> np.ndarray:
        if np.any(distance <= 0):
            raise ValueError("Packing energy is singular for coincident nonbonded atoms")
        with np.errstate(over="raise", invalid="raise"):
            return wca_repulsion(distance, diameters)

    def pair_terms(self, model: AtomicModel) -> PairTerms:
        distance = np.linalg.norm(
            model.coordinates[self._first] - model.coordinates[self._second], axis=1
        )
        return distance, self._repulsion(distance, self._diameters)

    def replace_residue_terms(
        self, model: AtomicModel, incumbent: PairTerms, index: int
    ) -> PairTerms:
        pairs = self._incident_pairs[index]
        distance = np.linalg.norm(
            model.coordinates[self._first[pairs]] - model.coordinates[self._second[pairs]], axis=1
        )
        repulsion = self._repulsion(distance, self._diameters[pairs])
        distances, repulsions = (terms.copy() for terms in incumbent)
        distances[pairs], repulsions[pairs] = distance, repulsion
        return distances, repulsions

    def evaluate(self, model: AtomicModel) -> AtomicPackingScore:
        return self.evaluate_pair_terms(model, self.pair_terms(model))

    def evaluate_pair_terms(self, model: AtomicModel, pair_terms: PairTerms) -> AtomicPackingScore:
        distance, repulsion = pair_terms
        # Keep the original pair order so floating-point ties have the same acceptance behavior.
        with np.errstate(over="raise", invalid="raise"):
            steric = float(repulsion.sum())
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
    residue_order: Literal["sequence", "clash_priority"] = "sequence",
    cache_pair_terms: bool = False,
) -> AtomicPackingResult:
    """Repack residue-wise and refine at empirical χ means ± one source deviation."""
    if residue_order not in ("sequence", "clash_priority"):
        raise ValueError("Unknown atomic packing residue order")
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
    evaluator = _PackingEnergy(backbone, library, cache_pair_terms=cache_pair_terms)
    layout = _layout(backbone.sequence)
    try:
        initial = reconstruct_atomic(backbone, library)
    except ProlineClosureError as error:
        checkpoint()
        raise InitialAtomicPackingUnavailable("proline_closure_unavailable", 0) from error
    checkpoint()
    first_started = monotonic()
    try:
        best_pair_terms = evaluator.pair_terms(initial) if cache_pair_terms else None
        initial_score = (
            evaluator.evaluate_pair_terms(initial, best_pair_terms)
            if best_pair_terms is not None
            else evaluator.evaluate(initial)
        )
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
        nonlocal best, best_score, best_pair_terms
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
            pair_terms = (
                evaluator.replace_residue_terms(candidate, best_pair_terms, index)
                if best_pair_terms is not None
                else None
            )
            score = (
                evaluator.evaluate_pair_terms(candidate, pair_terms)
                if pair_terms is not None
                else evaluator.evaluate(candidate)
            )
        except (ValueError, FloatingPointError, OverflowError):
            invalid += 1
        else:
            if score.objective.total < best_score.objective.total:
                best, best_score = candidate, score
                best_pair_terms = pair_terms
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
        order = (
            evaluator.clash_priority(best)
            if residue_order == "clash_priority"
            else range(len(groups))
        )
        for index in order:
            candidates = groups[index]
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
