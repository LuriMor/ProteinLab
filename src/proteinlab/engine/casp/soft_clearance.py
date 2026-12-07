"""Bounded source-shape-constrained WCA repair, with no artifact I/O."""

from collections.abc import Callable
from dataclasses import dataclass
from math import radians

import numpy as np

from proteinlab.engine.casp.anchor_fit import CoordinateAnchors, _AnchorFit, _velocities
from proteinlab.engine.casp.energy import BatchEnergy
from proteinlab.engine.casp.pair_geometry import PairGeometryGuide
from proteinlab.engine.structure import validate_geometry

MAX_EVALUATIONS = 60
MAX_SOURCE_RMSD = 1.0
WCA_RESIDUAL_SCALE = 0.1
MAX_SHIFT = radians(15)
MAX_STEP = radians(5)


@dataclass(frozen=True, slots=True)
class SoftClearanceResult:
    angles: np.ndarray | None
    evaluations: int
    provenance: dict[str, int | float | str | None]


@dataclass(slots=True)
class _Point:
    shift: np.ndarray
    angles: np.ndarray
    rmsd: float
    total: float
    wca: float
    learned: float
    jacobian: np.ndarray
    residual: np.ndarray
    loss: float


def _linearize(fitter, shift, scorer, compiled):
    angles, geometry = fitter.geometry(shift)
    if geometry is None or not geometry.hard_clear or geometry.rmsd > MAX_SOURCE_RMSD:
        return None
    cols = scorer.evaluate(geometry.coordinates, geometry.centers, angles[None])[0]
    learned = float(compiled(geometry.coordinates)[0]) if compiled is not None else 0.0
    total = float(cols.sum() + learned)
    if not np.isfinite(total):
        return None

    flat = geometry.coordinates[0].reshape(-1, 3)
    delta, dist, vdw = geometry.separation, geometry.distance, fitter.vdw
    overlap = dist < vdw
    first, second = fitter.first[overlap], fitter.second[overlap]
    motion_i = _velocities(flat, geometry.axis_points, geometry.axes, fitter.cuts, first)
    motion_j = _velocities(flat, geometry.axis_points, geometry.axes, fitter.cuts, second)
    direction = delta[overlap] / dist[overlap, None]
    dist_gradient = np.einsum("pc,pkc->pk", direction, motion_j - motion_i)
    ratio = (vdw[overlap] / dist[overlap]) ** 6
    wca_residual = WCA_RESIDUAL_SCALE * (ratio - 1)
    wca_jacobian = (-6 * WCA_RESIDUAL_SCALE * ratio / dist[overlap])[:, None] * dist_gradient
    jacobian = np.vstack((geometry.source_jacobian, wca_jacobian))
    residual = np.concatenate((geometry.source_residual, wca_residual))
    return _Point(
        shift,
        angles,
        geometry.rmsd,
        total,
        float(cols[0]),
        learned,
        jacobian,
        residual,
        float(residual @ residual),
    )


def repair_soft_clearance(
    guide: PairGeometryGuide | str,
    seed_angles: np.ndarray,
    inferred_ca: np.ndarray,
    *,
    checkpoint: Callable[[], None] | None = None,
    remaining_seconds: Callable[[], float | None] | None = None,
) -> SoftClearanceResult:
    """Return the lowest-total hard-clear state within 1 Å of the inferred Cαs.

    A sequence alone selects the stock coarse objective. A pair guide adds its
    compiled learned term to that objective.

    The input seed is charged as one evaluation. An ineligible seed ends the
    stage. A deadline returns the best eligible completed state, if available.
    Exceptions from the caller's checkpoint propagate.
    """

    def expired() -> bool:
        remaining = remaining_seconds() if remaining_seconds is not None else None
        return remaining is not None and remaining <= 0

    def result(status, count, first=None, best=None):
        return SoftClearanceResult(
            best.angles.copy() if best is not None else None,
            count,
            {
                "status": status,
                "initial_total": first.total if first is not None else None,
                "initial_wca": first.wca if first is not None else None,
                "initial_source_rmsd_angstrom": first.rmsd if first is not None else None,
                "best_total": best.total if best is not None else None,
                "best_wca": best.wca if best is not None else None,
                "best_learned": best.learned if best is not None else None,
                "best_source_rmsd_angstrom": best.rmsd if best is not None else None,
            },
        )

    if expired():
        return result("wall_budget", 0)
    sequence = guide if isinstance(guide, str) else guide.sequence
    scorer = BatchEnergy(sequence, "cpu", steric="dense")
    compiled = None if isinstance(guide, str) else guide.compile()
    anchors = CoordinateAnchors(tuple(range(len(sequence))), inferred_ca)
    fitter = _AnchorFit(sequence, seed_angles, anchors)
    shift = np.zeros(len(fitter.residues))
    diagonal = np.eye(len(shift))

    if expired():
        return result("wall_budget", 0)
    if checkpoint is not None:
        checkpoint()
    start = _linearize(fitter, shift, scorer, compiled)
    if start is None:
        return result("ineligible_seed", 1)
    best = incumbent = start
    damping = 1.0
    evaluations = 1

    while evaluations < MAX_EVALUATIONS:
        if expired():
            break
        if checkpoint is not None:
            checkpoint()
        jacobian, residual = incumbent.jacobian, incumbent.residual
        move = np.linalg.solve(jacobian.T @ jacobian + damping * diagonal, -jacobian.T @ residual)
        limit = min(1.0, MAX_STEP / max(float(np.abs(move).max()), 1e-12))
        proposed = np.clip(incumbent.shift + move * limit, -MAX_SHIFT, MAX_SHIFT)
        candidate = _linearize(fitter, proposed, scorer, compiled)
        evaluations += 1
        if candidate is not None and candidate.total < best.total:
            best = candidate
        if candidate is not None and candidate.loss < incumbent.loss:
            incumbent = candidate
            damping = max(damping * 0.5, 1e-6)
        else:
            damping = min(damping * 4.0, 1e12)

    if not validate_geometry(fitter.builder.model(best.angles)).valid:
        return result("invalid_geometry", evaluations, start)
    status = "evaluation_budget" if evaluations == MAX_EVALUATIONS else "wall_budget"
    return result(status, evaluations, start, best)
