"""Temperature replica exchange over peptide torsions.

Fixed-Hamiltonian swap rule from Hukushima and Nemoto (1996), DOI 10.1143/jpsj.65.1604.
Temperatures are effective score units. Short trajectories report observed movement.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, exp, isfinite, isnan, log
from time import monotonic

from numpy.random import PCG64, Generator, SeedSequence
from pydantic import Field, TypeAdapter, model_validator

from proteinlab.engine.annealing import (
    BackboneBuilder,
    InitialStateUnavailable,
    ScoreEvaluation,
    accept_metropolis,
)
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

SEARCH_VERSION = "remc-fixed-geometric-v1"
MAX_INITIALIZATION_EVALUATIONS = 8
TRACE_INTERVALS = 64
SEED_ADAPTER = TypeAdapter(Seed)


class ReplicaExchangeConfig(Contract):
    """Exploratory defaults for the reduced score, with a fixed ladder throughout search."""

    replica_count: int = Field(default=4, strict=True, ge=2, le=16, title="Replica count")
    cold_temperature: float = Field(
        default=0.5,
        strict=True,
        ge=1e-6,
        le=1e6,
        title="Cold temperature",
        description="Lowest effective temperature in objective units.",
    )
    hot_temperature: float = Field(
        default=8.0,
        strict=True,
        ge=1e-6,
        le=1e6,
        title="Hot temperature",
        description="Highest effective temperature in objective units.",
    )
    exchange_interval: int = Field(
        default=4,
        strict=True,
        ge=1,
        le=1024,
        title="Exchange interval",
        description="Complete local sweeps between neighboring exchange rounds.",
    )
    torsion_step_deg: float = Field(
        default=25.0,
        strict=True,
        ge=0.1,
        le=180,
        title="Torsion step scale",
        description="Standard deviation in degrees for the wrapped Gaussian proposals.",
    )

    @model_validator(mode="after")
    def validate_ladder(self):
        self.temperature_ladder()
        return self

    def temperature_ladder(self) -> tuple[float, ...]:
        """Geometric ladder with exact endpoints, in increasing temperature order."""
        cold, hot = self.cold_temperature, self.hot_temperature
        if hot <= cold:
            raise ValueError("The hot temperature must exceed the cold temperature")
        intervals = self.replica_count - 1
        log_ratio = log(hot / cold)
        ladder = (cold, *(cold * exp(log_ratio * i / intervals) for i in range(1, intervals)), hot)
        if any(first >= second for first, second in pairwise(ladder)):
            raise ValueError("Every replica temperature must be distinct")
        return ladder


@dataclass(frozen=True, slots=True)
class ReplicaExchangePoint:
    stage: str
    sweeps: int
    evaluations: int
    elapsed_ms: int
    best_objective: float
    slot_objectives: tuple[float, ...]
    slot_walker_ids: tuple[int, ...]
    local_attempts: tuple[int, ...]
    local_accepted: tuple[int, ...]
    local_invalid: tuple[int, ...]
    exchange_attempts: tuple[int, ...]
    exchange_accepted: tuple[int, ...]
    invalid: int


@dataclass(frozen=True, slots=True)
class ReplicaTraversal:
    """Observed slot visits for a moving configuration lineage."""

    walker_id: int
    visited_slots: tuple[int, ...]
    cold_to_hot: int
    cold_hot_cold: int


@dataclass(frozen=True, slots=True)
class ReplicaExchangeResult:
    best_model: BackboneModel
    best_objective: Objective
    initial_objective: Objective
    final_cold_objective: Objective
    seed: int
    temperatures: tuple[float, ...]
    evaluations: int
    initialization_evaluations: int
    invalid: int
    sweeps: int
    elapsed_ms: int
    termination: str
    traversals: tuple[ReplicaTraversal, ...]
    trace: tuple[ReplicaExchangePoint, ...]


@dataclass(frozen=True, slots=True)
class _Replica:
    walker_id: int
    model: BackboneModel
    objective: Objective


@dataclass(slots=True)
class _Travel:
    visited: set[int]
    cold_to_hot: int = 0
    cold_hot_cold: int = 0
    seen_cold: bool = False
    returning_to_cold: bool = False

    def visit(self, slot: int, hottest: int) -> None:
        self.visited.add(slot)
        if slot == 0:
            self.cold_hot_cold += self.returning_to_cold
            self.seen_cold = True
            self.returning_to_cold = False
        elif slot == hottest and self.seen_cold and not self.returning_to_cold:
            self.cold_to_hot += 1
            self.returning_to_cold = True


def exchange_log_ratio(beta_i: float, beta_j: float, energy_i: float, energy_j: float) -> float:
    """Log probability ratio for swapping two configurations at fixed inverse temperatures."""
    if not all(map(isfinite, (beta_i, beta_j, energy_i, energy_j))) or beta_i <= 0 or beta_j <= 0:
        raise ValueError(
            "Exchange requires finite energies and positive finite inverse temperatures"
        )
    beta_difference = beta_i - beta_j
    if beta_difference == 0:
        return 0.0
    energy_difference = energy_i - energy_j
    if isfinite(energy_difference):
        return beta_difference * energy_difference
    # Oppositely signed finite energies can overflow at subtraction even when the ratio is finite.
    return beta_difference * energy_i - beta_difference * energy_j


def accept_exchange(log_ratio: float, uniform: float) -> bool:
    """Apply the log-domain acceptance comparison to a caller-supplied unit uniform."""
    if isnan(log_ratio) or not 0 <= uniform < 1:
        raise ValueError("Exchange requires a defined log ratio and a unit uniform")
    return log_ratio >= 0 or (
        log_ratio != float("-inf") and (uniform == 0 or log(uniform) < log_ratio)
    )


def replica_exchange_backbone(
    sequence: str,
    *,
    evaluate: Callable[[BackboneModel], ScoreEvaluation],
    config: ReplicaExchangeConfig,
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
    fixed_temperatures: tuple[float, ...] | None = None,
) -> ReplicaExchangeResult:
    """Optimize a fixed sequence using independent MC updates and neighboring replica swaps.

    A supplied research ladder defines replica count and temperature slots;
    the config still controls the local sweep interval and proposal policy.
    """
    started = monotonic()
    wall_seconds = budget.max_wall_ms / 1000
    deadline = started + wall_seconds
    finalization_reserve = min(0.25, wall_seconds * 0.1)
    context = context or ExecutionContext()
    evaluations = invalid = sweeps = 0
    longest_evaluation = 0.0
    score_units: str | None = None
    best: _Replica | None = None
    trace: list[ReplicaExchangePoint] = []
    replicas: list[_Replica] = []
    temperatures = (
        config.temperature_ladder() if fixed_temperatures is None else tuple(fixed_temperatures)
    )
    if (
        len(temperatures) < 2
        or any(not isfinite(t) or t <= 0 for t in temperatures)
        or any(a >= b for a, b in pairwise(temperatures))
    ):
        raise ValueError("Replica temperatures must be finite, positive and strictly increasing")
    count = len(temperatures)
    local_attempts, local_accepted, local_invalid = ([0] * count for _ in range(3))
    exchange_attempts, exchange_accepted = ([0] * (count - 1) for _ in range(2))

    def checkpoint() -> None:
        context.checkpoint()
        if monotonic() >= deadline:
            raise ExecutionDeadlineExceeded("Replica exchange exceeded its wall budget")

    def have_time() -> bool:
        remaining = deadline - monotonic()
        caller_remaining = context.remaining_seconds()
        if caller_remaining is not None:
            remaining = min(remaining, caller_remaining)
        return remaining > finalization_reserve + longest_evaluation

    def score(
        angles: Torsions, walker_id: int, model: BackboneModel | None = None
    ) -> _Replica | None:
        nonlocal evaluations, invalid, longest_evaluation, score_units, best
        checkpoint()
        before = monotonic()
        model = build(sequence, angles) if model is None else model
        objective = evaluate(model).objective
        evaluations += 1
        longest_evaluation = max(longest_evaluation, monotonic() - before)
        checkpoint()
        if objective is None or not isfinite(objective.total):
            invalid += 1
            return None
        if score_units is None:
            score_units = objective.units
        elif objective.units != score_units:
            raise ValueError("The evaluator changed objective units during replica exchange")
        state = _Replica(walker_id, model, objective)
        if best is None or objective.total < best.objective.total:
            best = state
        return state

    def record(stage: str) -> None:
        assert best is not None
        point = ReplicaExchangePoint(
            stage=stage,
            sweeps=sweeps,
            evaluations=evaluations,
            elapsed_ms=int((monotonic() - started) * 1000),
            best_objective=best.objective.total,
            slot_objectives=tuple(state.objective.total for state in replicas),
            slot_walker_ids=tuple(state.walker_id for state in replicas),
            local_attempts=tuple(local_attempts),
            local_accepted=tuple(local_accepted),
            local_invalid=tuple(local_invalid),
            exchange_attempts=tuple(exchange_attempts),
            exchange_accepted=tuple(exchange_accepted),
            invalid=invalid,
        )
        trace.append(point)
        context.publish(
            RunProgress(
                stage=stage,
                stage_version=SEARCH_VERSION,
                step=sweeps,
                evaluations=point.evaluations,
                elapsed_ms=point.elapsed_ms,
                current_objective=point.slot_objectives[0],
                best_objective=point.best_objective,
            )
        )

    checkpoint()
    sequence = normalize_sequence(sequence)
    seed = SEED_ADAPTER.validate_python(seed)
    beta = tuple(1 / temperature for temperature in temperatures)
    streams = [Generator(PCG64(child)) for child in SeedSequence(seed).spawn(count + 1)]
    exchange_rng = streams.pop()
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
        seed_angles = seed_trans_proline(sequence, base.torsions)
    else:
        if initial_model.sequence != sequence:
            raise ValueError("Starting backbone sequence does not match the requested sequence")
        validate_model_integrity(initial_model)
        if not validate_geometry(initial_model).valid:
            raise ValueError("Starting backbone does not match the fixed geometry")
        base = initial_model
        seed_angles = base.torsions
    initial = score(seed_angles, 0, base if seed_angles == base.torsions else None)
    while initial is None and evaluations < min(
        budget.max_evaluations, MAX_INITIALIZATION_EVALUATIONS
    ):
        if not have_time() or (proposal := moves.propose(seed_angles, streams[0])) is None:
            break
        initial = score(proposal, 0)
    if initial is None:
        raise InitialStateUnavailable(f"No valid starting backbone after {evaluations} evaluations")

    # An invalid or unfunded warm start reuses the already scored, read-only starting model.
    replicas.append(initial)
    for slot in range(1, count):
        checkpoint()
        state = None
        if moves.count and evaluations < budget.max_evaluations and have_time():
            proposal = moves.propose(initial.model.torsions, streams[slot])
            assert proposal is not None
            state = score(proposal, slot)
        replicas.append(state or _Replica(slot, initial.model, initial.objective))
    travelers = [_Travel({slot}, seen_cold=slot == 0) for slot in range(count)]

    initialization_evaluations = evaluations
    record("initialization")
    termination = "evaluation_budget" if moves.count else "no_movable_torsions"
    stride = max(1, ceil((budget.max_evaluations - evaluations) / count / TRACE_INTERVALS))
    while moves.count and evaluations < budget.max_evaluations:
        slots = min(count, budget.max_evaluations - evaluations)
        for slot in range(slots):
            if not have_time():
                termination = "wall_time_reserve"
                break
            current = replicas[slot]
            rng = streams[slot]
            proposal = moves.propose(current.model.torsions, rng)
            assert proposal is not None
            trial = score(proposal, current.walker_id)
            local_attempts[slot] += 1
            if trial is None:
                local_invalid[slot] += 1
            elif accept_metropolis(
                trial.objective.total - current.objective.total,
                temperatures[slot],
                float(rng.random()),
            ):
                replicas[slot] = trial
                local_accepted[slot] += 1

        if termination == "wall_time_reserve":
            break
        if slots < count:
            break
        sweeps += 1
        if sweeps % config.exchange_interval == 0:
            exchange_round = sweeps // config.exchange_interval - 1
            first_edge = exchange_round % 2 if count > 2 else 0
            for i in range(first_edge, count - 1, 2):
                checkpoint()
                j = i + 1
                cold, warm = replicas[i], replicas[j]
                ratio = exchange_log_ratio(
                    beta[i], beta[j], cold.objective.total, warm.objective.total
                )
                exchange_attempts[i] += 1
                if accept_exchange(ratio, float(exchange_rng.random())):
                    replicas[i], replicas[j] = warm, cold
                    exchange_accepted[i] += 1
                    travelers[warm.walker_id].visit(i, count - 1)
                    travelers[cold.walker_id].visit(j, count - 1)
        if sweeps == 1 or sweeps % stride == 0:
            record("replica_exchange")

    if trace[-1].evaluations != evaluations:
        record("replica_exchange")
    checkpoint()
    assert best is not None
    return ReplicaExchangeResult(
        best_model=best.model,
        best_objective=best.objective,
        initial_objective=initial.objective,
        final_cold_objective=replicas[0].objective,
        seed=seed,
        temperatures=temperatures,
        evaluations=evaluations,
        initialization_evaluations=initialization_evaluations,
        invalid=invalid,
        sweeps=sweeps,
        elapsed_ms=int((monotonic() - started) * 1000),
        termination=termination,
        traversals=tuple(
            ReplicaTraversal(
                walker_id, tuple(sorted(travel.visited)), travel.cold_to_hot, travel.cold_hot_cold
            )
            for walker_id, travel in enumerate(travelers)
        ),
        trace=tuple(trace),
    )
