"""Repair a fixed-valence backbone within a trust region on its Cα shape."""

from dataclasses import dataclass
from math import radians

import numpy as np

from proteinlab.engine.casp.anchor_fit import (
    CoordinateAnchors,
    _AnchorFit,
    _AnchorGeometry,
    _velocities,
)
from proteinlab.engine.casp.energy import BatchEnergy
from proteinlab.engine.casp.pair_geometry import PairGeometryGuide
from proteinlab.engine.casp.soft_clearance import (
    MAX_EVALUATIONS,
    MAX_SOURCE_RMSD,
    SoftClearanceResult,
)
from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.structure import validate_geometry

INITIAL_TRUST = 0.25
MAX_TRUST = 0.45
MIN_TRUST = 1e-4
MAX_TORSION_STEP = radians(20)
HARD_MARGIN = 0.004


class _Deadline(Exception):
    pass


@dataclass(slots=True)
class _Trial:
    angles: np.ndarray
    geometry: _AnchorGeometry
    wca: float
    total: float | None
    learned: float | None


def _wca(distance: np.ndarray, contact_distance: np.ndarray) -> tuple[float, np.ndarray]:
    safe_distance = np.maximum(distance, 1e-8)
    ratio = (contact_distance / safe_distance) ** 6
    overlap = np.maximum(ratio - 1, 0)
    return float(overlap @ overlap), -12 * overlap * ratio / safe_distance


def _linear_step(fitter: _AnchorFit, geometry: _AnchorGeometry, trust: float, checkpoint):
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize

    nearby = geometry.distance < fitter.vdw + 0.60
    distances = geometry.distance[nearby]
    contact = fitter.vdw[nearby]
    lower_bound = np.minimum(distances, fitter.hard[nearby] + HARD_MARGIN)
    flat = geometry.coordinates[0].reshape(-1, 3)
    velocities = _velocities(
        flat, geometry.axis_points, geometry.axes, fitter.cuts, np.arange(len(flat))
    )
    relative = velocities[fitter.second[nearby]] - velocities[fitter.first[nearby]]
    directions = geometry.separation[nearby] / distances[:, None]
    pair_jacobian = np.einsum("ij,ikj->ik", directions, relative)

    # Whiten Cα motion while retaining a metric on poorly observed torsion modes.
    normalization = np.sqrt(len(fitter.sites))
    shape = geometry.source_jacobian / normalization
    offset = geometry.source_residual / normalization
    identity = np.eye(shape.shape[1])
    factor = np.linalg.cholesky(shape.T @ shape + 0.25 * identity)
    inverse = solve_triangular(factor.T, identity, lower=False)
    pair = pair_jacobian @ inverse
    shape = shape @ inverse
    radius = max(MAX_SOURCE_RMSD - HARD_MARGIN, geometry.rmsd)
    scale = max(_wca(distances, contact)[0], 1.0)

    def objective(z):
        checkpoint()
        energy, derivative = _wca(distances + pair @ z, contact)
        return energy / scale + 1e-3 * float(z @ z), pair.T @ derivative / scale + 2e-3 * z

    def feasible(z):
        predicted_shape = offset + shape @ z
        move = inverse @ z
        return np.concatenate(
            (
                [trust**2 - z @ z, radius**2 - predicted_shape @ predicted_shape],
                distances + pair @ z - lower_bound,
                MAX_TORSION_STEP - move,
                MAX_TORSION_STEP + move,
            )
        )

    def constraint_jacobian(z):
        return np.vstack((-2 * z, -2 * (offset + shape @ z) @ shape, pair, -inverse, inverse))

    result = minimize(
        objective,
        np.zeros(shape.shape[1]),
        jac=True,
        method="SLSQP",
        constraints={"type": "ineq", "fun": feasible, "jac": constraint_jacobian},
        options={"maxiter": 70, "ftol": 1e-8},
    )
    if not np.isfinite(result.x).all() or feasible(result.x).min() < -2e-6:
        return None
    move = inverse @ result.x
    predicted_wca, _ = _wca(distances + pair_jacobian @ move, contact)
    return move, predicted_wca, float(np.linalg.norm(result.x))


def repair_cartesian_clearance(
    guide: PairGeometryGuide,
    seed_angles: np.ndarray,
    inferred_ca: np.ndarray,
    maximum_wca: float,
    *,
    context: ExecutionContext | None = None,
) -> SoftClearanceResult:
    """Accept exact hard-clear steps proposed by an affine WCA subproblem.

    The input, every generated trial, and final covalent validation each
    consume one evaluation. SLSQP solves only the local model, without a
    backbone build. A successful repair improves the combined molecular score
    and meets the WCA ceiling within the inferred-frame radius.
    """
    if not np.isfinite(maximum_wca) or maximum_wca < 0:
        raise ValueError("The WCA ceiling must be finite and nonnegative")
    context = context or ExecutionContext()
    anchor = CoordinateAnchors(tuple(range(len(guide.sequence))), inferred_ca)
    fitter = _AnchorFit(guide.sequence, seed_angles, anchor)
    scorer = BatchEnergy(guide.sequence, device="cpu", steric="dense")
    learned_score = guide.compile()
    evaluations = accepted = 0
    initial = current = None

    def checkpoint():
        context.checkpoint()
        remaining = context.remaining_seconds()
        if remaining is not None and remaining <= 0:
            raise _Deadline

    def evaluate(shift):
        nonlocal evaluations
        checkpoint()
        evaluations += 1
        angles, geometry = fitter.geometry(shift)
        if geometry is None:
            return None
        wca, _ = _wca(geometry.distance, fitter.vdw)
        total = learned = None
        if geometry.hard_clear and geometry.rmsd <= MAX_SOURCE_RMSD:
            components = scorer.evaluate(geometry.coordinates, geometry.centers, angles[None])[0]
            learned = float(learned_score(geometry.coordinates)[0])
            value = float(components.sum() + learned)
            if np.isfinite(value):
                total = value
        return _Trial(angles, geometry, wca, total, learned)

    def finish(status, angles=None):
        return SoftClearanceResult(
            angles,
            evaluations,
            {
                "status": status,
                "initial_total": initial.total if initial is not None else None,
                "initial_wca": initial.wca if initial is not None else None,
                "initial_source_rmsd_angstrom": initial.geometry.rmsd
                if initial is not None
                else None,
                "best_total": current.total if current is not None else None,
                "best_wca": current.wca if current is not None else None,
                "best_source_rmsd_angstrom": current.geometry.rmsd if current is not None else None,
                "best_learned": current.learned if current is not None else None,
                "accepted_steps": accepted,
            },
        )

    try:
        shift = np.zeros(len(fitter.residues))
        initial = current = evaluate(shift)
        if initial is None or initial.total is None:
            return finish("ineligible_seed")
        if initial.wca <= maximum_wca:
            return finish("already_within_ceiling")

        trust = INITIAL_TRUST
        while evaluations < MAX_EVALUATIONS - 1 and trust >= MIN_TRUST:
            checkpoint()
            step = _linear_step(fitter, current.geometry, trust, checkpoint)
            if step is None:
                trust *= 0.5
                continue
            move, predicted, norm = step
            if predicted >= current.wca or np.linalg.norm(move) < 1e-7:
                trust *= 0.5
                continue
            trial = evaluate(shift + move)
            if trial is None or trial.total is None:
                trust *= 0.5
                continue
            improvement = (current.wca - trial.wca) / (current.wca - predicted)
            if improvement >= 0.05:
                shift += move
                current = trial
                accepted += 1
                if current.wca <= maximum_wca and current.total < initial.total:
                    checkpoint()
                    evaluations += 1
                    if validate_geometry(fitter.builder.model(current.angles)).valid:
                        return finish("repaired", current.angles.copy())
                    return finish("invalid_geometry")
            if improvement < 0.25:
                trust *= 0.5
            elif improvement > 0.70 and norm > 0.8 * trust:
                trust = min(MAX_TRUST, trust * 1.4)
        return finish("model_trust_floor" if trust < MIN_TRUST else "evaluation_budget")
    except _Deadline:
        return finish("wall_budget")
