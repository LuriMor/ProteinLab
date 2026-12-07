"""Fit selected Cα anchors while reconstructing ProteinLab's own covalent backbone."""

from dataclasses import dataclass
from math import pi
from time import monotonic

import numpy as np

from proteinlab.engine.casp.coordinates import BatchBackbone
from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.casp.steric import StericTopology
from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext, normalize_sequence
from proteinlab.engine.energy_data import score_data
from proteinlab.engine.geometry import extract_torsions
from proteinlab.engine.moves import TRANS_PROLINE_PHI
from proteinlab.engine.structural_metrics import kabsch_ca

ANCHOR_FIT_VERSION = "masked-ca-damped-least-squares-v1"
# Fixed-heavy clearance margin from the existing backbone repair protocol.
CLEARANCE_MARGIN_ANGSTROM = 0.08
TORSION_BOUND = pi / 2
MAX_STEP = pi / 9
CLEARANCE_CONTINUATION_CALLS = 24
CLEARANCE_RESIDUAL_MULTIPLIER = 10.0


@dataclass(frozen=True, slots=True)
class CoordinateAnchors:
    """Strictly increasing zero-based query positions with matched Cα rows in Å."""

    indices: tuple[int, ...]
    coordinates: np.ndarray


@dataclass(frozen=True, slots=True)
class SeededAnchors:
    """Torsion initialization and matched observations from a declared source model."""

    angles: np.ndarray
    anchors: CoordinateAnchors


def project_backbone_anchors(
    sequence: str,
    source: np.ndarray,
    correspondence: tuple[tuple[int, int], ...],
) -> SeededAnchors:
    """Copy local angle hints across consecutive aligned positions only."""
    sequence = normalize_sequence(sequence)
    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 3 or source.shape[1:] != (4, 3) or not np.isfinite(source).all():
        raise ValueError("Expected finite source backbone rows in N/Cα/C/O order")
    indices = np.array(correspondence)
    if (
        indices.ndim != 2
        or indices.shape[1] != 2
        or len(indices) < 3
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices[0] < 0)
        or np.any(indices[-1] >= [len(sequence), len(source)])
        or np.any(indices[1:] <= indices[:-1])
    ):
        raise ValueError("Source correspondence must be ordered and in range for both chains")
    template = extract_torsions(source)
    seed = BatchBackbone(sequence).extended.copy()
    mapping = dict(correspondence)
    for i, j in correspondence:
        if mapping.get(i - 1) == j - 1 and template.phi[j] is not None:
            seed[i, 0] = template.phi[j]
        if mapping.get(i + 1) == j + 1 and template.psi[j] is not None:
            seed[i, 1] = template.psi[j]
    return SeededAnchors(
        seed, CoordinateAnchors(tuple(map(int, indices[:, 0])), source[indices[:, 1], 1])
    )


@dataclass(frozen=True, slots=True)
class AnchorFitResult:
    angles: np.ndarray | None
    initial_rmsd_angstrom: float
    best_clear_rmsd_angstrom: float | None
    evaluations: int
    elapsed_ms: int
    termination: str


def _velocities(
    flat: np.ndarray,
    points: np.ndarray,
    axes: np.ndarray,
    cuts: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Atom velocity per radian about every defined upstream torsion."""
    lever = flat[indices, None, :] - points[None, :, :]
    velocity = np.cross(axes[None, :, :], lever)
    return velocity * (indices[:, None, None] >= cuts[None, :, None])


@dataclass(slots=True)
class _AnchorGeometry:
    coordinates: np.ndarray
    centers: np.ndarray
    separation: np.ndarray
    distance: np.ndarray
    axis_points: np.ndarray
    axes: np.ndarray
    source_jacobian: np.ndarray
    source_residual: np.ndarray
    rmsd: float
    hard_clear: bool


class _AnchorFit:
    def __init__(self, sequence: str, seed: np.ndarray, anchors: CoordinateAnchors) -> None:
        self.builder = ParallelBackbone(sequence)
        self.seed = np.array(seed, dtype=np.float64, copy=True)
        n = len(sequence)
        if self.seed.shape != (n, 2) or not np.isfinite(self.seed).all():
            raise ValueError("Expected one finite phi/psi pair per residue")
        positions = np.asarray(anchors.indices)
        coordinates = np.array(anchors.coordinates, dtype=np.float64, copy=True)
        if (
            positions.ndim != 1
            or len(positions) < 3
            or not np.issubdtype(positions.dtype, np.integer)
            or positions[0] < 0
            or positions[-1] >= n
            or np.any(positions[1:] <= positions[:-1])
            or coordinates.shape != (len(positions), 3)
            or kabsch_ca(coordinates, coordinates) is None
        ):
            raise ValueError("Expected ordered, in-range, noncollinear Cα anchors")
        self.sites = positions
        self.targets = coordinates
        self.alpha_atoms = 4 * positions + 1
        self.seed[0, 0] = self.seed[-1, 1] = 0.0
        self.seed[[i for i, code in enumerate(sequence) if i and code == "P"], 0] = (
            TRANS_PROLINE_PHI
        )
        self.residues, self.axes = np.asarray(
            [
                (i, k)
                for i, code in enumerate(sequence)
                for k in (0, 1)
                if (k == 0 and i > 0 and code != "P") or (k == 1 and i + 1 < n)
            ]
        ).T
        self.cuts = 4 * self.residues + 2 + self.axes
        topology = StericTopology.from_parameters(score_data().parameters, n)
        self.first, self.second, self.vdw, self.hard = topology.dense_arrays()

    def geometry(self, shift: np.ndarray) -> tuple[np.ndarray, _AnchorGeometry | None]:
        angles = self.seed.copy()
        angles[self.residues, self.axes] += shift
        coordinates, centers = self.builder.coordinates(angles[None])
        xyz = coordinates[0].reshape(-1, 3)
        sites = xyz[self.alpha_atoms]
        aligned = kabsch_ca(sites, self.targets)
        if aligned is None:
            return angles, None

        residual = (aligned.apply(sites) - self.targets) @ aligned.rotation.T
        origin = xyz[self.cuts - 1]
        axis = origin - xyz[self.cuts - 2]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        velocity = _velocities(xyz, origin, axis, self.cuts, self.alpha_atoms)
        velocity -= velocity.mean(axis=0)
        jacobian = velocity.transpose(0, 2, 1).reshape(3 * len(sites), -1)
        # Remove rigid rotational modes eliminated by the proper superposition.
        centered = sites - sites.mean(axis=0)
        rigid = np.cross(np.eye(3)[None, :, :], centered[:, None, :])
        rigid_u, _, _ = np.linalg.svd(rigid.transpose(0, 2, 1).reshape(-1, 3), full_matrices=False)
        jacobian -= rigid_u @ (rigid_u.T @ jacobian)

        separation = xyz[self.second] - xyz[self.first]
        distance = np.linalg.norm(separation, axis=1)
        return angles, _AnchorGeometry(
            coordinates,
            centers,
            separation,
            distance,
            origin,
            axis,
            jacobian,
            residual.ravel(),
            aligned.rmsd_angstrom,
            bool(np.all(distance >= self.hard)),
        )

    def evaluate(self, shift: np.ndarray):
        angles, geometry = self.geometry(shift)
        if geometry is None:
            return float("inf"), float("inf"), False, angles, None, None

        distance = geometry.distance
        jacobian = geometry.source_jacobian
        active = distance < self.hard + CLEARANCE_MARGIN_ANGSTROM
        correction = distance[active] - self.hard[active] - CLEARANCE_MARGIN_ANGSTROM
        if np.any(active):
            xyz = geometry.coordinates[0].reshape(-1, 3)
            first = _velocities(
                xyz, geometry.axis_points, geometry.axes, self.cuts, self.first[active]
            )
            second = _velocities(
                xyz, geometry.axis_points, geometry.axes, self.cuts, self.second[active]
            )
            separation = geometry.separation[active]
            direction = np.divide(
                separation,
                distance[active, None],
                out=np.zeros_like(separation),
                where=distance[active, None] > 0,
            )
            gradients = np.einsum("ic,ikc->ik", direction, second - first)
            jacobian = np.vstack((jacobian, gradients))
        residual = np.concatenate((geometry.source_residual, correction))
        return (
            float(residual @ residual),
            geometry.rmsd,
            geometry.hard_clear,
            angles,
            jacobian,
            residual,
        )


def _emphasize_clearance(value, sites: int):
    _, rmsd, clear, angles, jacobian, residual = value
    if jacobian is None:
        return value
    jacobian = jacobian.copy()
    residual = residual.copy()
    # Three positional residuals per anchor precede the contact clearance rows.
    jacobian[3 * sites :] *= CLEARANCE_RESIDUAL_MULTIPLIER
    residual[3 * sites :] *= CLEARANCE_RESIDUAL_MULTIPLIER
    return float(residual @ residual), rmsd, clear, angles, jacobian, residual


def fit_coordinate_anchors(
    sequence: str,
    seed: np.ndarray,
    anchors: CoordinateAnchors,
    *,
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
    clearance_continuation: bool = False,
) -> AnchorFitResult:
    """Fit only the supplied observations and retain the best hard-clear backbone.

    Every tested angle set consumes one objective evaluation. Unmapped residues
    retain covalent constraints and steric clearance without target coordinates.
    """
    start = monotonic()
    deadline = start + budget.max_wall_ms / 1000
    context = context or ExecutionContext()
    fitter = _AnchorFit(normalize_sequence(sequence), seed, anchors)
    shift = np.zeros(len(fitter.residues))
    diagonal = np.eye(len(shift))
    context.checkpoint()
    best = fitter.evaluate(shift)
    evaluations = 1
    origin_rmsd = best[1]
    clear = best[3] if best[2] else None
    best_rmsd = best[1] if best[2] else None
    damping = 1.0
    switch_after = budget.max_evaluations - CLEARANCE_CONTINUATION_CALLS
    termination = "evaluation_budget"
    while evaluations < budget.max_evaluations:
        context.checkpoint()
        remaining = context.remaining_seconds()
        if monotonic() >= deadline or (remaining is not None and remaining <= 0):
            termination = "wall_budget"
            break
        emphasize_clearance = clearance_continuation and switch_after > 0
        if emphasize_clearance and evaluations == switch_after:
            # Reweight the retained derivatives without charging another geometry evaluation.
            best = _emphasize_clearance(best, len(fitter.sites))
            damping = 1.0
        jacobian, residual = best[4:]
        if jacobian is None:
            termination = "degenerate_fit"
            break
        gradient = jacobian.T @ residual
        move = np.linalg.solve(jacobian.T @ jacobian + damping * diagonal, -gradient)
        largest = float(np.max(np.abs(move)))
        proposed = np.clip(
            shift + move * min(1.0, MAX_STEP / max(largest, 1e-12)),
            -TORSION_BOUND,
            TORSION_BOUND,
        )
        if np.max(np.abs(proposed - shift)) < 1e-7:
            termination = "converged"
            break
        candidate = fitter.evaluate(proposed)
        evaluations += 1
        if candidate[2] and (best_rmsd is None or candidate[1] < best_rmsd):
            clear, best_rmsd = candidate[3], candidate[1]
        if emphasize_clearance and evaluations > switch_after:
            candidate = _emphasize_clearance(candidate, len(fitter.sites))
        if candidate[0] < best[0]:
            shift, best = proposed, candidate
            damping = max(damping * 0.5, 1e-6)
        else:
            damping = min(damping * 4.0, 1e12)
    return AnchorFitResult(
        clear, origin_rmsd, best_rmsd, evaluations, round((monotonic() - start) * 1000), termination
    )
