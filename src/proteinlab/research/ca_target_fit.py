"""Bounded research fitting of fixed-valence backbones to arbitrary Cα targets.

No reference structure is loaded. Both target handedness hypotheses use proper
Kabsch rotations; a backbone is never reflected. SciPy is an optional runtime
import. Default "physical" candidates pass the full fixed-heavy CCD graph only;
a caller callback can impose stock, Pro-ring or packed-heavy gates as well.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, radians
from time import monotonic

import numpy as np

from proteinlab.engine.contracts import (
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
)
from proteinlab.engine.geometry import BackboneModel
from proteinlab.engine.structure import validate_geometry, validate_model_integrity
from proteinlab.research.backbone_clash_repair import ClashObjective
from proteinlab.research.packable_selection import _template_coordinates


@dataclass(frozen=True, slots=True)
class CATargetFitConfig:
    mirror_hypotheses: bool = True
    angle_bound_degrees: float = 180.0
    steric_weight: float = 0.0
    torsion_restraint: float = 0.0
    keep_physical: int = 4
    max_line_search: int = 12

    def __post_init__(self):
        if (
            not isinstance(self.mirror_hypotheses, bool)
            or isinstance(self.angle_bound_degrees, bool)
            or not isfinite(self.angle_bound_degrees)
            or not 0 < self.angle_bound_degrees <= 180
            or isinstance(self.steric_weight, bool)
            or not isfinite(self.steric_weight)
            or self.steric_weight < 0
            or isinstance(self.torsion_restraint, bool)
            or not isfinite(self.torsion_restraint)
            or self.torsion_restraint < 0
            or isinstance(self.keep_physical, bool)
            or not isinstance(self.keep_physical, int)
            or self.keep_physical < 1
            or isinstance(self.max_line_search, bool)
            or not isinstance(self.max_line_search, int)
            or self.max_line_search < 1
        ):
            raise ValueError(
                "Expected finite nonnegative weights and positive bounded fit settings"
            )


@dataclass(frozen=True, slots=True)
class CATargetFitTrace:
    evaluation: int
    mirrored: bool
    objective: float
    ca_rmsd_angstrom: float
    steric_penalty_angstrom_squared: float
    fixed_graph_clear: bool
    physical: bool
    gradient_norm: float
    torsion_deltas: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class CATargetFitCandidate:
    model: BackboneModel
    mirrored: bool
    evaluation: int
    objective: float
    ca_rmsd_angstrom: float
    fixed_graph_clear: bool
    physical: bool


@dataclass(frozen=True, slots=True)
class CATargetFitArm:
    mirrored: bool
    quota: int
    evaluations: int
    optimizer_calls: int
    termination: str


@dataclass(frozen=True, slots=True)
class CATargetFitResult:
    best: CATargetFitCandidate
    best_fit: CATargetFitCandidate
    physical_candidates: tuple[CATargetFitCandidate, ...]
    evaluations: int
    optimizer_calls: int
    physical_evaluations: int
    termination: str
    physical_policy: str
    sites: tuple[tuple[str, int], ...]
    arms: tuple[CATargetFitArm, ...]
    trace: tuple[CATargetFitTrace, ...]

    @property
    def best_model(self) -> BackboneModel:
        return self.best.model


def proper_ca_alignment(model_ca, target_ca):
    """Return (RMSD, rotation, translation) for row-vector x@rotation+translation.

    Reflection is forbidden even for a rank-deficient input. The optimum can be
    nonunique for degenerate point sets; its value is still the proper fit value.
    """
    model = np.asarray(model_ca, dtype=float)
    target = np.asarray(target_ca, dtype=float)
    if (
        model.ndim != 2
        or model.shape[1:] != (3,)
        or model.shape != target.shape
        or len(model) < 3
        or not np.isfinite(model).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected matching finite Cα arrays with at least three sites")
    cm, ct = model.mean(axis=0), target.mean(axis=0)
    left, _, right = np.linalg.svd((model - cm).T @ (target - ct))
    signs = np.ones(3)
    signs[-1] = 1 if np.linalg.det(left @ right) >= 0 else -1
    rotation = (left * signs) @ right
    translation = ct - cm @ rotation
    error = model @ rotation + translation - target
    return float(np.sqrt(np.mean(np.sum(error * error, axis=1)))), rotation, translation


class _Limit(Exception):
    pass


class _Objective:
    def __init__(self, start, target, config, backend, physical, check):
        self.start, self.target, self.config = start, target, config
        self.backend, self.physical, self.check = backend, physical, check
        self.sites = tuple(("phi", i) for i in backend.phi) + tuple(
            ("psi", i) for i in range(len(start.sequence) - 1)
        )
        self.trace = []
        self.best = self.best_fit = None
        self.candidates = []
        self.physical_calls = 0
        self.calls = 0
        self.optimizer_calls = 0
        self.mirrored = False
        self.arm_remaining = 0

    def evaluate_model(self, model, delta):
        target = self.target.copy()
        if self.mirrored:
            center = target.mean(axis=0)
            target = center + (target - center) * np.array([-1.0, 1.0, 1.0])
        rmsd, rotation, translation = proper_ca_alignment(model.coordinates[:, 1], target)
        residual = model.coordinates[:, 1] @ rotation + translation - target
        coordinates = _template_coordinates(model)
        penalty, steric_force, distances = self.backend.fixed_penalty(coordinates)
        cartesian = self.config.steric_weight * steric_force
        cartesian[self.backend.ca_sites] += 2 * residual @ rotation.T / len(target)
        gradient = self.backend._torsion_gradient(model, coordinates, cartesian)
        restraint = self.config.torsion_restraint
        value = rmsd * rmsd + self.config.steric_weight * penalty
        if len(delta):
            value += restraint * float(np.mean(delta * delta))
            gradient += 2 * restraint * delta / len(delta)
        fixed_clear = bool(np.all(distances >= self.backend.limits))
        physical = fixed_clear
        if physical and self.physical is not None:
            self.physical_calls += 1
            physical = bool(self.physical(model))
        entry = CATargetFitTrace(
            self.calls,
            self.mirrored,
            float(value),
            rmsd,
            penalty,
            fixed_clear,
            physical,
            float(np.linalg.norm(gradient)),
            tuple(map(float, delta)),
        )
        self.trace.append(entry)
        candidate = CATargetFitCandidate(
            model, self.mirrored, self.calls, float(value), rmsd, fixed_clear, physical
        )
        if self.best is None or value < self.best.objective:
            self.best = candidate
        if self.best_fit is None or rmsd < self.best_fit.ca_rmsd_angstrom:
            self.best_fit = candidate
        if physical:
            # Repeated initial calls and opposite mirror labels need not occupy
            # several slots with the identical rebuilt conformation.
            same = next(
                (
                    i
                    for i, (_, old) in enumerate(self.candidates)
                    if np.allclose(old, delta, atol=1e-10, rtol=0)
                ),
                None,
            )
            if same is None:
                self.candidates.append((candidate, delta.copy()))
            elif rmsd < self.candidates[same][0].ca_rmsd_angstrom:
                self.candidates[same] = (candidate, delta.copy())
            self.candidates.sort(key=lambda item: (item[0].ca_rmsd_angstrom, item[0].evaluation))
            del self.candidates[self.config.keep_physical :]
        return float(value), gradient

    def __call__(self, delta):
        self.check()
        if self.arm_remaining <= 0:
            raise _Limit("arm_function_cap")
        self.optimizer_calls += 1
        self.arm_remaining -= 1
        self.calls += 1
        model = self.backend.build(delta)
        return self.evaluate_model(model, delta)


def fit_ca_target(
    start: BackboneModel,
    target_ca,
    *,
    config: CATargetFitConfig = CATargetFitConfig(),
    budget: ExecutionBudget,
    context: ExecutionContext | None = None,
    is_physical: Callable[[BackboneModel], bool] | None = None,
) -> CATargetFitResult:
    """Fit both target mirror hypotheses with a shared exact full-build cap.

    Each hypothesis starts independently from `start`, with ceil/floor halves
    of the total quota (unused calls are not transferred). The first counted
    build is ClashObjective's canonical setup, scored as the original-hypothesis
    initial trial. Every later objective+gradient call rebuilds and is counted,
    including duplicate x=0 calls and line-search failures. No finite differences
    are used. Scalar trace plus `sites` reconstructs every trial from the start.

    `is_physical` is called only after the full fixed-heavy graph passes. Its
    calls are separately reported; it should not rebuild or optimize a model.
    Without it, physical means fixed-heavy-clear only, not stock/Pro/full-χ
    packability. SciPy and a caller callback may perform non-build work between
    cooperative wall/checkpoint checks. Cancellation exceptions propagate.
    """
    from scipy.optimize import minimize

    target = np.asarray(target_ca, dtype=float).copy()
    proper_ca_alignment(start.coordinates[:, 1], target)
    if start.geometry_library is not None or not validate_geometry(start).valid:
        raise ValueError("Cα fitting requires valid fixed-valence geometry")
    validate_model_integrity(start)
    context = context or ExecutionContext()
    deadline = monotonic() + budget.max_wall_ms / 1000

    def check():
        context.checkpoint()
        remaining = context.remaining_seconds()
        if monotonic() >= deadline or (remaining is not None and remaining <= 0):
            raise _Limit("wall_budget")

    try:
        check()
    except _Limit as stop:
        raise ExecutionDeadlineExceeded(str(stop)) from stop
    backend = ClashObjective(start, include_cbeta=True)  # exactly one full setup build
    objective = _Objective(start, target, config, backend, is_physical, check)
    size = len(objective.sites)
    objective.calls = 1
    objective.evaluate_model(backend.canonical, np.zeros(size))
    total = budget.max_evaluations
    quotas = ((total + 1) // 2, total // 2) if config.mirror_hypotheses else (total,)
    arms = []
    final_reason = "completed"
    for arm, quota in enumerate(quotas):
        objective.mirrored = bool(arm)
        already = 1 if arm == 0 else 0
        objective.arm_remaining = quota - already
        before, before_optimizer = objective.calls - already, objective.optimizer_calls
        reason = "function_cap" if objective.arm_remaining == 0 else "no_active_torsions"
        if objective.arm_remaining > 0 and size:
            bound = radians(config.angle_bound_degrees)
            try:
                fitted = minimize(
                    objective,
                    np.zeros(size),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(-bound, bound)] * size,
                    options={
                        "maxiter": quota,
                        "maxfun": quota,
                        "maxls": config.max_line_search,
                        "ftol": 1e-10,
                        "gtol": 1e-7,
                    },
                )
                reason = str(fitted.message)
            except _Limit as stop:
                reason = str(stop)
                if reason == "wall_budget":
                    final_reason = reason
        arms.append(
            CATargetFitArm(
                bool(arm),
                quota,
                objective.calls - before,
                objective.optimizer_calls - before_optimizer,
                reason,
            )
        )
        if final_reason == "wall_budget":
            break
    if final_reason == "completed" and any(
        arm.termination in ("arm_function_cap", "function_cap") for arm in arms
    ):
        final_reason = "evaluation_budget"
    return CATargetFitResult(
        objective.best,
        objective.best_fit,
        tuple(item[0] for item in objective.candidates),
        objective.calls,
        objective.optimizer_calls,
        objective.physical_calls,
        final_reason,
        "fixed-heavy N/CA/C/O/CB/OXT graph" + (" plus caller callback" if is_physical else " only"),
        objective.sites,
        tuple(arms),
        tuple(objective.trace),
    )
