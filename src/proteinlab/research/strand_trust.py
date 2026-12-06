"""Feasible-step torsion descent for an anchored strand-linker objective."""

from math import isfinite, radians
from time import monotonic

import numpy as np

from proteinlab.engine.contracts import ExecutionBudget, ExecutionContext
from proteinlab.research.strand_linker import MAXIMUM_TORSION_STEP, DockingResult, LinkerObjective

MAX_STEP = radians(4)
MIN_STEP = radians(0.01)


def feasible_linker(
    objective: LinkerObjective,
    *,
    budget: ExecutionBudget,
    max_drift: float,
    context: ExecutionContext | None = None,
) -> DockingResult:
    """Accept strain-loss improvements only inside the anchored motion bound."""
    if not isfinite(max_drift) or max_drift <= 0:
        raise ValueError("The Cα motion limit must be positive and finite")
    context = context or ExecutionContext()
    context.checkpoint()
    deadline = monotonic() + budget.max_wall_ms / 1000
    bound = MAXIMUM_TORSION_STEP
    offsets = np.zeros(objective.size)
    incumbent = objective.build(offsets)
    initial, gradient, drift = objective.evaluate(incumbent)
    value = initial
    evaluations, violations = 1, 0
    max_trial_drift = drift
    step = MAX_STEP
    direction = None
    reason = "evaluation_budget"
    while evaluations < budget.max_evaluations:
        context.checkpoint()
        if monotonic() >= deadline:
            reason = "wall_budget"
            break
        if step < MIN_STEP:
            reason = "step_tolerance"
            break
        if direction is None:
            direction = -gradient.copy()
            direction[~objective.active] = 0.0
            direction[(offsets <= -bound) & (direction < 0)] = 0.0
            direction[(offsets >= bound) & (direction > 0)] = 0.0
            if drift**2 >= 0.95 * max_drift**2:
                _, motion_gradient = objective.squared_motion(incumbent)
                motion_gradient[~objective.active] = 0.0
                outward = float(direction @ motion_gradient)
                if outward > 0:
                    direction -= (
                        outward / float(motion_gradient @ motion_gradient) * motion_gradient
                    )
            maximum = np.max(np.abs(direction), initial=0.0)
            if maximum < 1e-12:
                reason = "stationary"
                break
            direction /= maximum
        trial_offsets = np.clip(offsets + step * direction, -bound, bound)
        if np.array_equal(trial_offsets, offsets):
            reason = "stationary"
            break
        trial = objective.build(trial_offsets)
        trial_value, trial_gradient, trial_drift = objective.evaluate(trial)
        evaluations += 1
        max_trial_drift = max(max_trial_drift, trial_drift)
        if trial_drift > max_drift:
            violations += 1
        elif trial_value < value - 1e-10:
            offsets = trial_offsets
            incumbent, value, gradient, drift = trial, trial_value, trial_gradient, trial_drift
            direction = None
            step = min(1.5 * step, MAX_STEP)
            continue
        step *= 0.5

    return DockingResult(
        incumbent,
        initial,
        value,
        evaluations,
        drift,
        reason,
        tuple(offsets[objective.active]),
        violations,
        max_trial_drift,
    )
