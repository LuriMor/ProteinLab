"""Bounded reference-free torsion repair of atoms held by the rotamer packer."""

from dataclasses import dataclass, replace
from math import radians
from time import monotonic

import numpy as np

from proteinlab.engine.atomic import atomic_sites
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.geometry import BackboneModel, build_backbone
from proteinlab.engine.structure import validate_geometry, validate_model_integrity
from proteinlab.research.packable_selection import _fixed_pairs, _template_coordinates

MARGIN_ANGSTROM = 0.08
CA_RESTRAINT = 0.05
BOUND_DEGREES = 12.0
MAX_CA_RMSD_ANGSTROM = 0.75


@dataclass(frozen=True, slots=True)
class ClashRepairResult:
    model: BackboneModel
    evaluations: int
    termination: str
    initial_intersections: int
    final_intersections: int
    initial_penetration_squared: float
    final_penetration_squared: float
    anchored_ca_rmsd_angstrom: float
    max_torsion_delta_degrees: float


class _BudgetReached(RuntimeError):
    pass


def _positive_square(distances, limits):
    penetration = np.maximum(limits - distances, 0.0)
    return int(np.count_nonzero(penetration)), float(penetration @ penetration)


class ClashObjective:
    """Squared overlap plus a Cα tether, projected through fixed-valence torsions."""

    def __init__(self, start: BackboneModel, *, include_cbeta: bool):
        self.start = start
        self.sequence = start.sequence
        self.canonical = build_backbone(
            self.sequence, start.torsions, trans_omega_limit_degrees=start.trans_omega_limit_degrees
        )
        self.ca = self.canonical.coordinates[:, 1]
        self.phi = tuple(i for i, code in enumerate(self.sequence) if i and code != "P")
        self.first, self.second, self.limits = _fixed_pairs(
            self.sequence, include_terminal_oxygen=True
        )
        sites = atomic_sites(self.sequence)
        names = np.array([site.name for site in sites])
        self.residue = np.array([site.residue_index for site in sites])
        self.ca_sites = np.flatnonzero(names == "CA")
        # The fixed Cβ moves with C/O under phi, but stays held under psi.
        self.phi_sites = np.isin(names, ("C", "O", "CB", "OXT"))
        self.psi_sites = np.isin(names, ("O", "OXT"))
        if include_cbeta:
            self.active_pairs = np.ones(len(self.first), dtype=bool)
        else:
            self.active_pairs = (names[self.first] != "CB") & (names[self.second] != "CB")

    @property
    def size(self) -> int:
        return len(self.phi) + len(self.sequence) - 1

    def build(self, delta: np.ndarray) -> BackboneModel:
        angles = self.start.torsions
        phi = list(angles.phi)
        for index, shift in zip(self.phi, delta[: len(self.phi)], strict=True):
            phi[index] += float(shift)
        psi = tuple(
            angle + float(shift)
            for angle, shift in zip(angles.psi[:-1], delta[len(self.phi) :], strict=True)
        ) + (None,)
        return build_backbone(
            self.sequence,
            replace(angles, phi=tuple(phi), psi=psi),
            trans_omega_limit_degrees=self.start.trans_omega_limit_degrees,
        )

    def _torsion_gradient(self, model, coordinates, cartesian):
        torque = np.cross(coordinates, cartesian)
        by_residue_force = np.zeros_like(self.ca)
        by_residue_torque = np.zeros_like(self.ca)
        np.add.at(by_residue_force, self.residue, cartesian)
        np.add.at(by_residue_torque, self.residue, torque)
        force = np.cumsum(by_residue_force[::-1], axis=0)[::-1]
        moment = np.cumsum(by_residue_torque[::-1], axis=0)[::-1]
        n, ca, c = np.moveaxis(model.coordinates[:, :3], 1, 0)

        def roll(moving, origin, axis):
            moving_force = np.vstack((force[1:], np.zeros((1, 3))))
            moving_moment = np.vstack((moment[1:], np.zeros((1, 3))))
            np.add.at(moving_force, self.residue[moving], cartesian[moving])
            np.add.at(moving_moment, self.residue[moving], torque[moving])
            projected = np.einsum("ij,ij->i", axis, moving_moment - np.cross(origin, moving_force))
            return projected / np.linalg.norm(axis, axis=1)

        return np.concatenate(
            (roll(self.phi_sites, ca, ca - n)[list(self.phi)], roll(self.psi_sites, c, c - ca)[:-1])
        )

    def evaluate(self, model: BackboneModel):
        coordinates = _template_coordinates(model)
        overlap_squared, cartesian, distances = self.fixed_penalty(coordinates)
        shift = model.coordinates[:, 1] - self.ca
        restraint = float(np.sum(shift * shift))
        value = overlap_squared + CA_RESTRAINT * restraint
        cartesian[self.ca_sites] += 2 * CA_RESTRAINT * shift
        return (
            value,
            self._torsion_gradient(model, coordinates, cartesian),
            distances,
            float(np.sqrt(restraint / len(self.sequence))),
        )

    def fixed_penalty(self, coordinates: np.ndarray):
        """Return squared fixed-atom overlap, its Cartesian gradient and pair distances."""
        separation = coordinates[self.first] - coordinates[self.second]
        distances = np.linalg.norm(separation, axis=1)
        overlap = np.maximum(self.limits + MARGIN_ANGSTROM - distances, 0.0)
        overlap[~self.active_pairs] = 0.0
        cartesian = np.zeros_like(coordinates)
        slope = np.divide(
            -2 * overlap, distances, out=np.zeros_like(distances), where=distances > 0
        )
        pair_force = slope[:, None] * separation
        np.add.at(cartesian, self.first, pair_force)
        np.add.at(cartesian, self.second, -pair_force)
        return float(overlap @ overlap), cartesian, distances


def repair_backbone_clashes(
    start: BackboneModel,
    *,
    include_cbeta: bool = True,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
) -> ClashRepairResult:
    """Choose the best bounded trial by full fixed-site intersections and penetration."""
    validate_model_integrity(start)
    if start.geometry_library is not None or not validate_geometry(start).valid:
        raise ValueError("Clash repair requires a valid fixed-valence backbone")
    context = context or ExecutionContext()
    deadline = monotonic() + budget.max_wall_ms / 1000
    objective = ClashObjective(start, include_cbeta=include_cbeta)
    starting = _template_coordinates(start)
    before = _positive_square(
        np.linalg.norm(starting[objective.first] - starting[objective.second], axis=1),
        objective.limits,
    )
    best = start
    best_rank = (*before, 0.0)
    best_shift = 0.0
    calls = 0

    def scored(delta):
        nonlocal best, best_rank, best_shift, calls
        context.checkpoint()
        if calls >= budget.max_evaluations or monotonic() >= deadline:
            raise _BudgetReached
        calls += 1
        trial = objective.build(delta)
        value, gradient, distances, drift = objective.evaluate(trial)
        rank = (*_positive_square(distances, objective.limits), drift)
        if drift <= MAX_CA_RMSD_ANGSTROM and rank < best_rank:
            best = trial
            best_rank = rank
            best_shift = float(np.degrees(np.max(np.abs(delta), initial=0)))
        return value, gradient

    reason = "no_immutable_overlap"
    if objective.size and before[0]:
        from scipy.optimize import minimize

        bound = radians(BOUND_DEGREES)
        try:
            result = minimize(
                scored,
                np.zeros(objective.size),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-bound, bound)] * objective.size,
                options={"maxfun": budget.max_evaluations, "gtol": 1e-6, "ftol": 1e-11},
            )
            reason = "optimizer_converged" if result.success else "optimizer_stopped"
        except _BudgetReached:
            reason = "evaluation_budget" if calls >= budget.max_evaluations else "wall_budget"
    elif before[0]:
        reason = "no_movable_torsions"
    validate_model_integrity(best)
    if not validate_geometry(best).valid:
        raise ValueError("Clash repair produced an invalid covalent backbone")
    return ClashRepairResult(
        best,
        calls,
        reason,
        before[0],
        best_rank[0],
        before[1],
        best_rank[1],
        best_rank[2],
        best_shift,
    )
