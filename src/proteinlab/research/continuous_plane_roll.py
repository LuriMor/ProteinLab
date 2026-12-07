"""Reduce intra-residue bend error by rolling canonical bridges about fixed Cα axes."""

from dataclasses import dataclass
from math import pi
from time import monotonic

import numpy as np

from proteinlab.engine.contracts import ExecutionContext
from proteinlab.engine.geometry import backbone_parameters

ROLL_VERSION = "fixed-ca-continuous-plane-roll-v1"
ROLL_CALLS = 20


class _RollDeadline(Exception):
    pass


class _RollEvaluationLimit(Exception):
    pass


@dataclass(frozen=True, slots=True)
class PlaneRoll:
    coordinates: np.ndarray | None
    evaluations: int
    termination: str
    rms_bend_before_deg: float | None = None
    rms_bend_after_deg: float | None = None


class _RollSystem:
    def __init__(self, sequence: str, coordinates: np.ndarray) -> None:
        ca = coordinates[:, 1]
        differences = np.diff(ca, axis=0)
        self.axis = differences / np.linalg.norm(differences, axis=1)[:, None]
        middle = (ca[:-1] + ca[1:]) / 2
        bridge = np.stack((coordinates[1:, 0], coordinates[:-1, 2], coordinates[:-1, 3]), axis=1)
        relative = bridge - middle[:, None]
        axial = np.sum(relative * self.axis[:, None], axis=-1)[:, :, None] * self.axis[:, None]
        self.center = middle[:, None] + axial
        self.radial = relative - axial
        self.transverse = np.cross(self.axis[:, None], self.radial)
        self.ca = ca
        n = coordinates[1:-1, 0] - ca[1:-1]
        c = coordinates[1:-1, 2] - ca[1:-1]
        self.scales = np.linalg.norm(n, axis=1) * np.linalg.norm(c, axis=1)
        target = [backbone_parameters(code).n_ca_c_deg for code in sequence[1:-1]]
        self.cos_target = np.cos(np.deg2rad(target))
        left = np.arange(len(ca) - 2)
        self.rows = np.repeat(left, 2)
        self.cols = np.column_stack((left, left + 1)).ravel()

    def rotated(self, rolls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cosine = np.cos(rolls)[:, None, None]
        sine = np.sin(rolls)[:, None, None]
        atoms = self.center + self.radial * cosine + self.transverse * sine
        return atoms, self.transverse * cosine - self.radial * sine

    def residual_matrix(self, atoms: np.ndarray, derivative: np.ndarray):
        from scipy.sparse import csr_matrix

        n = atoms[:-1, 0] - self.ca[1:-1]
        c = atoms[1:, 1] - self.ca[1:-1]
        cosines = np.einsum("ij,ij->i", n, c) / self.scales
        # Each internal N–Cα–C bend depends only on the incoming and outgoing rolls.
        partials = (
            np.column_stack(
                (
                    np.einsum("ij,ij->i", derivative[:-1, 0], c),
                    np.einsum("ij,ij->i", n, derivative[1:, 1]),
                )
            )
            / self.scales[:, None]
        )
        jac = csr_matrix((partials.ravel(), (self.rows, self.cols)), shape=(len(n), len(atoms)))
        return cosines - self.cos_target, jac

    def rms_bend_degrees(self, residual: np.ndarray) -> float:
        observed = np.arccos(np.clip(residual + self.cos_target, -1, 1))
        target = np.arccos(self.cos_target)
        return float(np.rad2deg(np.linalg.norm(observed - target) / np.sqrt(len(residual))))


def roll_peptide_planes(
    sequence: str,
    proposal: np.ndarray,
    *,
    context: ExecutionContext,
    deadline: float,
) -> PlaneRoll:
    """Refine a peptide-plane proposal without moving Cα or rebuilding a backbone.

    A new virtual bridge configuration and its analytic Jacobian consume one
    evaluation together. A cancelled or expired retry never replaces the stock fit.
    """
    from scipy.optimize import least_squares

    system = _RollSystem(sequence, proposal)
    last = values = None
    builds = 0
    best_atoms = best_residual = None
    best_cost = np.inf

    def evaluate(rolls):
        nonlocal last, values, builds, best_atoms, best_residual, best_cost
        context.checkpoint()
        remaining = context.remaining_seconds()
        if monotonic() >= deadline or (remaining is not None and remaining <= 0):
            raise _RollDeadline
        if last is None or not np.array_equal(last, rolls):
            if builds >= ROLL_CALLS:
                raise _RollEvaluationLimit
            atoms, derivative = system.rotated(rolls)
            values = system.residual_matrix(atoms, derivative)
            last = rolls.copy()
            builds += 1
            residual = values[0]
            cost = float(residual @ residual)
            if cost < best_cost:
                best_atoms, best_residual, best_cost = atoms, residual, cost
        return values

    start = np.zeros(len(sequence) - 1)
    try:
        initial = evaluate(start)[0]
        if not np.all(np.isfinite(initial)):
            return PlaneRoll(None, builds, "nonfinite_bend")
        result = least_squares(
            lambda rolls: evaluate(rolls)[0],
            start,
            jac=lambda rolls: evaluate(rolls)[1],
            method="trf",
            tr_solver="lsmr",
            bounds=(-pi, pi),
            max_nfev=ROLL_CALLS,
        )
        termination = str(result.message)
    except _RollDeadline:
        return PlaneRoll(None, builds, "wall_budget")
    except _RollEvaluationLimit:
        termination = "evaluation_budget"
    output = proposal.copy()
    output[1:, 0] = best_atoms[:, 0]
    output[:-1, 2] = best_atoms[:, 1]
    output[:-1, 3] = best_atoms[:, 2]
    return PlaneRoll(
        output,
        builds,
        termination,
        system.rms_bend_degrees(initial),
        system.rms_bend_degrees(best_residual),
    )
