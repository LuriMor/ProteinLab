"""Budgeted simulated annealing for independently constructed peptide backbones."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, exp, fsum, isfinite, isnan, log, ulp
from sys import float_info
from time import monotonic
from typing import Protocol

from numpy.random import PCG64, Generator
from pydantic import Field, TypeAdapter

from proteinlab.engine.contracts import (
    Contract,
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    Objective,
    RunProgress,
    Seed,
    normalize_sequence,
)
from proteinlab.engine.fragment_library import FragmentLibrary
from proteinlab.engine.geometry import BackboneModel, Torsions, build_backbone
from proteinlab.engine.moves import TorsionMoves, seed_trans_proline
from proteinlab.engine.structure import validate_geometry, validate_model_integrity

SEARCH_VERSION = "sa-wrapped-torsion-v1"
MAX_INITIALIZATION_EVALUATIONS = 8
MAX_CALIBRATION_EVALUATIONS = 32
TRACE_INTERVALS = 64
SEED_ADAPTER = TypeAdapter(Seed)
BackboneBuilder = Callable[[str, Torsions | None], BackboneModel]


class AnnealingConfig(Contract):
    torsion_step_deg: float = Field(
        default=25.0,
        strict=True,
        ge=0.1,
        le=180,
        title="Torsion step scale",
        description="Standard deviation in degrees for a wrapped Gaussian torsion move.",
    )
    target_uphill_acceptance: float = Field(
        default=0.8,
        strict=True,
        ge=0.05,
        le=0.95,
        title="Initial uphill acceptance target",
        description="Target mean acceptance for the scored uphill calibration proposals.",
    )
    final_temperature_fraction: float = Field(
        default=0.05,
        strict=True,
        ge=0.001,
        le=1,
        title="Final temperature fraction",
        description="Geometric cooling endpoint relative to the calibrated starting temperature.",
    )
    stagnation_steps: int = Field(
        default=0,
        strict=True,
        ge=0,
        le=2**31 - 1,
        title="Stagnation limit",
        description="Stop after this many proposals without a new best score. Zero disables it.",
    )


class ScoreEvaluation(Protocol):
    @property
    def objective(self) -> Objective | None: ...

    @property
    def invalid_reason(self) -> str | None: ...


class InitialStateUnavailable(ValueError):
    """No valid initial conformation was found in the available initialization budget."""


@dataclass(frozen=True, slots=True)
class AnnealingPoint:
    stage: str
    step: int
    evaluations: int
    elapsed_ms: int
    temperature: float | None
    current_objective: float
    best_objective: float
    accepted: int
    invalid: int


@dataclass(frozen=True, slots=True)
class AnnealingResult:
    best_model: BackboneModel
    best_objective: Objective
    initial_objective: Objective
    final_objective: Objective
    seed: int
    evaluations: int
    initialization_evaluations: int
    calibration_evaluations: int
    proposals: int
    accepted: int
    accepted_downhill: int
    accepted_uphill: int
    accepted_neutral: int
    invalid: int
    elapsed_ms: int
    termination: str
    initial_temperature: float | None
    temperature_source: str | None
    trace: tuple[AnnealingPoint, ...]


@dataclass(frozen=True, slots=True)
class _State:
    model: BackboneModel
    objective: Objective


def accept_metropolis(delta: float, temperature: float, uniform: float) -> bool:
    """Test a symmetric move in log space, with temperature in score units."""
    if not isfinite(temperature) or temperature <= 0 or not 0 <= uniform < 1 or isnan(delta):
        raise ValueError("Metropolis requires a finite positive temperature and a unit uniform")
    if delta <= 0:
        return True
    if delta == float("inf"):
        return False
    return uniform == 0 or log(uniform) < -delta / temperature


def geometric_temperature(
    initial: float, final_fraction: float, step: int, total_steps: int
) -> float:
    """Interpolate from the starting to final temperature over planned proposal slots."""
    if (
        not isfinite(initial)
        or initial <= 0
        or not 0 < final_fraction <= 1
        or not 0 <= step < total_steps
    ):
        raise ValueError("Invalid geometric cooling schedule")
    if step == 0:
        return initial
    if step == total_steps - 1:
        return max(ulp(0.0), initial * final_fraction)
    return max(ulp(0.0), initial * exp(log(final_fraction) * step / (total_steps - 1)))


def _calibrate(deltas: list[float], target: float) -> tuple[float, str]:
    uphill = [delta for delta in deltas if delta > 0]
    selected = uphill or [abs(delta) for delta in deltas if delta != 0]
    if not selected:
        return 1.0, "unit_fallback"
    source = "uphill_probe" if uphill else "magnitude_probe"
    scale = max(selected)
    scaled = [delta / scale for delta in selected]
    high = 1.0 / -log(target)
    low = min(scaled) * high
    for _ in range(48):
        middle = (low + high) / 2
        if fsum(exp(-delta / middle) for delta in scaled) / len(scaled) < target:
            low = middle
        else:
            high = middle
    temperature = scale * ((low + high) / 2)
    return min(float_info.max, max(float_info.min, temperature)), source


def anneal_backbone(
    sequence: str,
    *,
    evaluate: Callable[[BackboneModel], ScoreEvaluation],
    config: AnnealingConfig,
    budget: ExecutionBudget,
    seed: int,
    context: ExecutionContext | None = None,
    initial_model: BackboneModel | None = None,
    segment_probability: float = 0.0,
    include_turns: bool = False,
    include_hairpins: bool = False,
    fragment_library: FragmentLibrary | None = None,
    fragment_probability: float = 0.0,
    broad_pivot_probability: float = 0.0,
    build: BackboneBuilder = build_backbone,
) -> AnnealingResult:
    """Search a frozen sequence and return the best valid state within the requested budget."""
    started = monotonic()
    wall_seconds = budget.max_wall_ms / 1000
    deadline = started + wall_seconds
    # This reserve leaves time for winner serialization in the installed adapter.
    finalization_reserve = min(0.25, wall_seconds * 0.1)
    context = context or ExecutionContext()
    evaluations = invalid = 0
    proposals = accepted = accepted_downhill = accepted_uphill = accepted_neutral = 0
    longest_evaluation = 0.0
    score_units: str | None = None
    trace: list[AnnealingPoint] = []

    def checkpoint() -> None:
        context.checkpoint()
        if monotonic() >= deadline:
            raise ExecutionDeadlineExceeded("Annealing exceeded its wall budget")

    def have_time() -> bool:
        remaining = deadline - monotonic()
        registry_remaining = context.remaining_seconds()
        if registry_remaining is not None:
            remaining = min(remaining, registry_remaining)
        return remaining > finalization_reserve + longest_evaluation

    def scored(
        angles: Torsions, model: BackboneModel | None = None
    ) -> tuple[_State | None, str | None]:
        nonlocal longest_evaluation, evaluations, invalid, score_units
        checkpoint()
        before = monotonic()
        model = model if model is not None else build(sequence, angles)
        result = evaluate(model)
        evaluations += 1
        longest_evaluation = max(longest_evaluation, monotonic() - before)
        checkpoint()
        objective = result.objective
        if objective is None or not isfinite(objective.total):
            invalid += 1
            return None, result.invalid_reason or "The evaluator returned no finite score"
        if score_units is None:
            score_units = objective.units
        elif score_units != objective.units:
            raise ValueError("The evaluator changed objective units during annealing")
        return _State(model, objective), None

    def record(stage: str, temperature: float | None) -> None:
        elapsed_ms = int((monotonic() - started) * 1000)
        point = AnnealingPoint(
            stage,
            proposals,
            evaluations,
            elapsed_ms,
            temperature,
            current.objective.total,
            best.objective.total,
            accepted,
            invalid,
        )
        trace.append(point)
        context.publish(
            RunProgress(
                stage=stage,
                stage_version=SEARCH_VERSION,
                step=proposals,
                evaluations=evaluations,
                elapsed_ms=elapsed_ms,
                current_objective=point.current_objective,
                best_objective=point.best_objective,
            )
        )

    checkpoint()
    sequence = normalize_sequence(sequence)
    seed = SEED_ADAPTER.validate_python(seed)
    rng = Generator(PCG64(seed))
    moves = TorsionMoves.for_sequence(
        sequence,
        config.torsion_step_deg,
        segment_probability=segment_probability,
        broad_pivot_probability=broad_pivot_probability,
        include_turns=include_turns,
        include_hairpins=include_hairpins,
        fragment_library=fragment_library,
        fragment_probability=fragment_probability,
    )
    if initial_model is None:
        base = build(sequence, None)
        start_angles = seed_trans_proline(sequence, base.torsions)
        if start_angles != base.torsions:
            base = build(sequence, start_angles)
    else:
        if initial_model.sequence != sequence:
            raise ValueError("Starting backbone sequence does not match the requested sequence")
        validate_model_integrity(initial_model)
        if not validate_geometry(initial_model).valid:
            raise ValueError("Starting backbone does not match the fixed geometry")
        base = initial_model
        start_angles = base.torsions
    initial, reason = scored(start_angles, base)
    while initial is None and evaluations < min(
        budget.max_evaluations, MAX_INITIALIZATION_EVALUATIONS
    ):
        if not have_time() or (proposal := moves.propose(start_angles, rng)) is None:
            break
        initial, reason = scored(proposal)
    if initial is None:
        raise InitialStateUnavailable(
            f"No valid starting backbone after {evaluations} evaluations: {reason}"
        )

    initialization_evaluations = evaluations
    current = best = initial
    record("initialization", None)

    calibration_limit = min(
        MAX_CALIBRATION_EVALUATIONS,
        budget.max_evaluations // 8,
        max(0, budget.max_evaluations - evaluations - 1),
    )
    deltas: list[float] = []
    if moves.count:
        for _ in range(calibration_limit):
            if not have_time():
                break
            proposal = moves.propose(initial.model.torsions, rng)
            assert proposal is not None
            trial, _ = scored(proposal)
            if trial is None:
                continue
            delta = trial.objective.total - initial.objective.total
            if isfinite(delta):
                deltas.append(delta)
            if trial.objective.total < best.objective.total:
                best = trial
    calibration_evaluations = evaluations - initialization_evaluations
    current = best
    if calibration_evaluations:
        record("calibration", None)

    temperature: float | None = None
    initial_temperature: float | None = None
    temperature_source: str | None = None
    steps = budget.max_evaluations - evaluations
    interval = max(1, ceil(steps / TRACE_INTERVALS))
    termination = "evaluation_budget" if moves.count else "no_movable_torsions"
    last_improvement = 0
    for step in range(steps if moves.count else 0):
        if not have_time():
            termination = "wall_time_reserve"
            break
        if initial_temperature is None:
            initial_temperature, temperature_source = _calibrate(
                deltas, config.target_uphill_acceptance
            )
        temperature = geometric_temperature(
            initial_temperature, config.final_temperature_fraction, step, steps
        )
        proposal = moves.propose(current.model.torsions, rng)
        assert proposal is not None
        trial, _ = scored(proposal)
        proposals += 1
        if trial is not None:
            delta = trial.objective.total - current.objective.total
            if accept_metropolis(delta, temperature, float(rng.random())):
                current = trial
                accepted += 1
                accepted_downhill += delta < 0
                accepted_uphill += delta > 0
                accepted_neutral += delta == 0
                if current.objective.total < best.objective.total:
                    best = current
                    last_improvement = proposals
        if proposals == 1 or proposals % interval == 0:
            record("annealing", temperature)
        if (
            proposals < steps
            and config.stagnation_steps
            and proposals - last_improvement >= config.stagnation_steps
        ):
            termination = "stagnation"
            break

    if trace[-1].evaluations != evaluations:
        record("annealing", temperature)
    checkpoint()
    return AnnealingResult(
        best_model=best.model,
        best_objective=best.objective,
        initial_objective=initial.objective,
        final_objective=current.objective,
        seed=seed,
        evaluations=evaluations,
        initialization_evaluations=initialization_evaluations,
        calibration_evaluations=calibration_evaluations,
        proposals=proposals,
        accepted=accepted,
        accepted_downhill=accepted_downhill,
        accepted_uphill=accepted_uphill,
        accepted_neutral=accepted_neutral,
        invalid=invalid,
        elapsed_ms=int((monotonic() - started) * 1000),
        termination=termination,
        initial_temperature=initial_temperature,
        temperature_source=temperature_source,
        trace=tuple(trace),
    )
