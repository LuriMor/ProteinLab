"""Research connector closure with full-backbone steric scoring on every trial."""

from dataclasses import dataclass, replace
from math import cos
from time import monotonic
from typing import Literal

import numpy as np

from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.engine.fragment_splice import _attachment_jacobian
from proteinlab.engine.geometry import BackboneModel, _frame, build_backbone, wrap_angle
from proteinlab.engine.structure import validate_geometry, validate_model_integrity
from proteinlab.research.backbone_clash_repair import MARGIN_ANGSTROM
from proteinlab.research.connector_sterics import ConnectorSterics
from proteinlab.research.strand_pose import (
    ATTACHMENT_TOLERANCE,
    MAXIMUM_ADJUSTMENT,
    StrandPose,
)

ANCHOR_SCALES_ANGSTROM = (ATTACHMENT_TOLERANCE, ATTACHMENT_TOLERANCE / 10)
REPULSION_RESIDUAL_WEIGHT = 0.1
RepulsionSchedule = Literal["off", "rank", "late", "joint"]


@dataclass(frozen=True, slots=True)
class GuidedConnectorResult:
    model: BackboneModel | None
    attempted_builds: int
    stage_builds: tuple[int, ...]
    termination: str
    initial_max_error: float | None
    final_max_error: float | None
    movable_hard_intersections: int | None
    suffix_rmsd: float | None
    contour_length: float
    target_distance: float
    movable_repulsion: float | None = None
    repulsion_trials: int = 0


@dataclass(frozen=True, slots=True)
class _ConnectorTrial:
    model: BackboneModel
    delta: np.ndarray
    attachment: np.ndarray
    attachment_jacobian: np.ndarray
    sterics: np.ndarray
    steric_jacobian: np.ndarray


class _FitLimit(Exception):
    pass


def fit_guided_connector(
    seed: BackboneModel,
    pose: StrandPose,
    *,
    budget: ExecutionBudget,
    use_sterics: bool = True,
    repulsion: RepulsionSchedule = "off",
    context: ExecutionContext | None = None,
) -> GuidedConnectorResult:
    """Fit a rigid suffix target while pushing apart immutable atoms on the moving chain.

    Each distinct objective trial bills one full rebuild, including rejected line
    search points. The tighter second stage uses the remaining budget and never
    replaces a better feasible endpoint. Steric feasibility is ranked only for
    builds that satisfy every N/Cα/C attachment tolerance.
    """
    from scipy.optimize import least_squares
    from scipy.sparse import csr_matrix, vstack

    if repulsion not in ("off", "rank", "late", "joint") or (
        not use_sterics and repulsion != "off"
    ):
        raise ValueError("A stock repulsion schedule requires the fixed-heavy steric guide")
    first, anchor = pose.first_connector, pose.attachment
    if not 0 < first < anchor < len(seed.sequence):
        raise ValueError("Expected an internal connector and a downstream attachment")
    if (
        pose.suffix_target.shape != seed.coordinates[anchor:].shape
        or not np.isfinite(pose.suffix_target).all()
    ):
        raise ValueError("Expected a finite target for the complete rigid suffix")
    suffix = seed.coordinates[anchor:]
    target = pose.suffix_target[0, :3]
    rotation = _frame(*target) @ _frame(*suffix[0, :3]).T
    expected = (suffix - suffix[0, 1]) @ rotation.T + target[1]
    if not np.allclose(expected, pose.suffix_target, rtol=0, atol=1e-8):
        raise ValueError("Suffix target must preserve the input covalent geometry")
    if seed.geometry_library is not None or any(
        angle is not None and cos(angle) > -1 + 1e-10 for angle in seed.torsions.omega
    ):
        raise ValueError(
            "Connector closure requires fixed covalent geometry and planar trans omega"
        )
    validate_model_integrity(seed)
    if not validate_geometry(seed).valid:
        raise ValueError("Seed backbone has invalid covalent geometry")
    context = context or ExecutionContext()
    context.checkpoint()
    deadline = monotonic() + budget.max_wall_ms / 1000
    chain = seed.coordinates[:, :3].reshape(-1, 3)[3 * first + 1 : 3 * anchor + 1]
    contour = float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum())
    distance = float(np.linalg.norm(target[0] - chain[0]))
    if distance > contour + ATTACHMENT_TOLERANCE:
        return GuidedConnectorResult(
            None, 0, (), "contour_unreachable", None, None, None, None, contour, distance
        )

    sites = tuple(
        (kind, index)
        for index in range(first, anchor)
        for kind in ("phi", "psi")
        if kind != "phi" or seed.sequence[index] != "P"
    )
    sterics = ConnectorSterics(seed.sequence, first, anchor) if use_sterics else None
    soft_sterics = None
    if repulsion != "off":
        from proteinlab.research.connector_repulsion import ConnectorRepulsion

        soft_sterics = ConnectorRepulsion(seed.sequence, first, anchor)
    initial = best_error = None
    best = best_rank = last = None
    best_wca = last_repulsion = None
    calls = repulsion_calls = 0

    def soft_terms(evaluation):
        nonlocal last_repulsion, repulsion_calls
        if last_repulsion is None:
            last_repulsion = soft_sterics.residual(evaluation.model, sites)
            repulsion_calls += 1
        return last_repulsion

    def trial(delta):
        nonlocal initial, best_error, best, best_rank, best_wca, last, last_repulsion, calls
        context.checkpoint()
        if monotonic() >= deadline:
            raise _FitLimit("wall_limit")
        if last is not None and np.array_equal(delta, last.delta):
            return last
        if calls >= stage_limit:
            raise _FitLimit("build_cap")

        phi, psi = list(seed.torsions.phi), list(seed.torsions.psi)
        for (kind, i), offset in zip(sites, delta, strict=True):
            angles = phi if kind == "phi" else psi
            angles[i] = wrap_angle(float(angles[i] + offset))
        angles = replace(seed.torsions, phi=tuple(phi), psi=tuple(psi))
        model = build_backbone(seed.sequence, angles)
        calls += 1
        attachment = model.coordinates[anchor, :3] - target
        error = float(np.linalg.norm(attachment, axis=1).max())
        initial = error if initial is None else initial
        best_error = error if best_error is None else min(best_error, error)
        if sterics is None and error <= ATTACHMENT_TOLERANCE:
            best = model
            raise _FitLimit("closed")
        overlap, jacobian = (
            sterics.residual(model, sites)
            if sterics is not None
            else (np.empty(0), np.empty((0, len(sites))))
        )
        last = _ConnectorTrial(
            model,
            delta.copy(),
            attachment.ravel(),
            _attachment_jacobian(model, anchor, sites),
            overlap,
            jacobian,
        )
        last_repulsion = None
        if error <= ATTACHMENT_TOLERANCE:
            hard_overlap = np.maximum(np.abs(overlap) - MARGIN_ANGSTROM, 0.0)
            wca = None
            if soft_sterics is not None:
                repulsion_residual, _ = soft_terms(last)
                wca = float(repulsion_residual @ repulsion_residual)
            rank = (
                int(np.count_nonzero(hard_overlap)),
                wca if wca is not None else 0.0,
                float(hard_overlap @ hard_overlap),
                float(overlap @ overlap),
                error,
            )
            if best_rank is None or rank < best_rank:
                best, best_rank, best_wca = model, rank, wca
        return last

    def evaluate(delta):
        nonlocal carry, stage_best
        evaluation = trial(delta)
        if not use_sterics:
            return evaluation.attachment
        parts = [evaluation.attachment / scale, evaluation.sterics / MARGIN_ANGSTROM]
        if soft_objective:
            parts.append(REPULSION_RESIDUAL_WEIGHT * soft_terms(evaluation)[0])
        residual = np.concatenate(parts)
        objective = float(residual @ residual)
        if objective < stage_best:
            carry, stage_best = evaluation.delta, objective
        return residual

    def jacobian(delta):
        evaluation = trial(delta)
        if not use_sterics:
            return evaluation.attachment_jacobian
        parts = [
            csr_matrix(evaluation.attachment_jacobian / scale),
            csr_matrix(evaluation.steric_jacobian / MARGIN_ANGSTROM),
        ]
        if soft_objective:
            parts.append(REPULSION_RESIDUAL_WEIGHT * soft_terms(evaluation)[1])
        return vstack(parts, format="csr")

    carry = np.zeros(len(sites))
    stages = []
    termination = "optimizer_stopped"
    first_share = max(1, 2 * budget.max_evaluations // 3)
    schedule = tuple(
        zip(ANCHOR_SCALES_ANGSTROM, (first_share, budget.max_evaluations), strict=True)
    )
    if not use_sterics:
        schedule = ((1.0, budget.max_evaluations),)
    for stage, (scale, stage_limit) in enumerate(schedule):
        if calls >= budget.max_evaluations:
            break
        stage_best = np.inf
        soft_objective = repulsion == "joint" or (repulsion == "late" and stage == 1)
        before = calls
        try:
            least_squares(
                evaluate,
                carry,
                jac=jacobian,
                bounds=(-MAXIMUM_ADJUSTMENT, MAXIMUM_ADJUSTMENT),
                max_nfev=stage_limit - calls,
            )
        except _FitLimit as error:
            termination = str(error)
        stages.append(calls - before)
        if termination in ("wall_limit", "closed"):
            break
    if calls == budget.max_evaluations:
        termination = "build_cap"
    if best is None:
        return GuidedConnectorResult(
            None,
            calls,
            tuple(stages),
            termination,
            initial,
            best_error,
            None,
            None,
            contour,
            distance,
            repulsion_trials=repulsion_calls,
        )
    validate_model_integrity(best)
    error = float(np.linalg.norm(best.coordinates[anchor, :3] - target, axis=1).max())
    if error > ATTACHMENT_TOLERANCE or not validate_geometry(best).valid:
        raise ValueError("The fitted connector failed the independent covalent or attachment check")
    difference = best.coordinates[anchor:] - pose.suffix_target
    suffix_rmsd = float(np.sqrt(np.mean(np.sum(difference**2, axis=-1))))
    return GuidedConnectorResult(
        best,
        calls,
        tuple(stages),
        "closed",
        initial,
        error,
        best_rank[0] if best_rank is not None else None,
        suffix_rmsd,
        contour,
        distance,
        movable_repulsion=best_wca,
        repulsion_trials=repulsion_calls,
    )
