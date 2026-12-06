"""Budgeted GA → replica exchange → simulated annealing → heavy-atom packing."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from time import monotonic
from typing import Literal

from numpy import uint64
from numpy.random import SeedSequence
from pydantic import TypeAdapter

from proteinlab.engine.annealing import (
    AnnealingConfig,
    BackboneBuilder,
    ScoreEvaluation,
    anneal_backbone,
)
from proteinlab.engine.atomic import RotamerLibrary, validate_atomic_model
from proteinlab.engine.atomic_packing import (
    PACKING_VERSION,
    AtomicPackingResult,
    InitialAtomicPackingUnavailable,
    pack_atomic,
)
from proteinlab.engine.contracts import (
    MAX_SEED,
    Contract,
    ExecutionBudget,
    ExecutionContext,
    ExecutionDeadlineExceeded,
    Objective,
    RunProgress,
    Seed,
    normalize_sequence,
)
from proteinlab.engine.energy import SCORE_UNITS
from proteinlab.engine.energy_data import SCORE_VERSION
from proteinlab.engine.fragment_library import FragmentLibrary
from proteinlab.engine.genetic import GeneticConfig, genetic_backbone
from proteinlab.engine.geometry import BackboneModel
from proteinlab.engine.replica_exchange import ReplicaExchangeConfig, replica_exchange_backbone

SEARCH_VERSION = "hybrid-ga-remc-sa-pack-v1"
Stage = Literal["ga", "remc", "sa", "atomic_packing"]
STAGES: tuple[Stage, ...] = ("ga", "remc", "sa", "atomic_packing")
STAGE_WEIGHTS = (3, 3, 2, 2)
MIN_EVALUATIONS = len(STAGES)
SEED_ADAPTER = TypeAdapter(Seed)


class HybridConfig(Contract):
    """Fixed stage order with the existing versioned search controls."""

    genetic: GeneticConfig = GeneticConfig()
    replica_exchange: ReplicaExchangeConfig = ReplicaExchangeConfig()
    annealing: AnnealingConfig = AnnealingConfig()


@dataclass(frozen=True, slots=True)
class HybridStage:
    stage: Stage
    allocated_evaluations: int
    evaluations: int
    elapsed_ms: int
    seed: int | None
    score_version: str
    initial_objective: Objective | None
    best_objective: Objective | None
    input_model_sha256: str | None
    output_model_sha256: str | None
    termination: str


@dataclass(frozen=True, slots=True)
class HybridPoint:
    stage: Stage
    stage_step: int
    stage_evaluations: int
    evaluations: int
    elapsed_ms: int
    current_objective: float | None
    best_objective: float | None
    score_version: str
    objective_units: str


@dataclass(frozen=True, slots=True)
class HybridResult:
    initial_model: BackboneModel
    initial_objective: Objective
    best_model: BackboneModel
    best_objective: Objective
    atomic: AtomicPackingResult | None
    atomic_unavailable_reason: str | None
    seed: int
    evaluations: int
    elapsed_ms: int
    termination: str
    stages: tuple[HybridStage, ...]
    coarse_models: tuple[tuple[Stage, BackboneModel], ...]
    pending_stages: tuple[Stage, ...]
    trace: tuple[HybridPoint, ...]


def evaluation_allocation(total: int) -> tuple[int, ...]:
    """Reserve one call per stage and apportion the remainder by largest remainder."""
    if total < MIN_EVALUATIONS:
        raise ValueError(f"Hybrid search requires at least {MIN_EVALUATIONS} evaluations")
    residual = total - MIN_EVALUATIONS
    weight_sum = sum(STAGE_WEIGHTS)
    shares = [divmod(residual * weight, weight_sum) for weight in STAGE_WEIGHTS]
    limits = [1 + quotient for quotient, _ in shares]
    order = sorted(range(len(STAGES)), key=lambda index: -shares[index][1])
    for index in order[: total - sum(limits)]:
        limits[index] += 1
    return tuple(limits)


def _backbone_identity(model: BackboneModel) -> str:
    payload = sha256(model.coordinates.astype("<f8", copy=False).tobytes())
    for value in (model.sequence, model.chemistry_version, model.geometry_version):
        payload.update(value.encode("ascii"))
    return payload.hexdigest()


def hybrid_backbone(
    sequence: str,
    *,
    evaluate: Callable[[BackboneModel], ScoreEvaluation],
    library: RotamerLibrary,
    config: HybridConfig,
    budget: ExecutionBudget,
    seed: int,
    context: ExecutionContext | None = None,
    segment_probability: float = 0.0,
    include_turns: bool = False,
    include_hairpins: bool = False,
    fragment_library: FragmentLibrary | None = None,
    fragment_probability: float = 0.0,
    broad_pivot_probability: float = 0.0,
    packing_residue_order: Literal["sequence", "clash_priority"] = "sequence",
    build: BackboneBuilder | None = None,
) -> HybridResult:
    """Run the full four-stage hybrid with its registered allocation policy."""
    return run_pipeline(
        sequence,
        evaluate=evaluate,
        library=library,
        config=config,
        budget=budget,
        seed=seed,
        allocation=evaluation_allocation(budget.max_evaluations),
        context=context,
        segment_probability=segment_probability,
        include_turns=include_turns,
        include_hairpins=include_hairpins,
        fragment_library=fragment_library,
        fragment_probability=fragment_probability,
        broad_pivot_probability=broad_pivot_probability,
        packing_residue_order=packing_residue_order,
        build=build,
    )


def run_pipeline(
    sequence: str,
    *,
    evaluate: Callable[[BackboneModel], ScoreEvaluation],
    library: RotamerLibrary,
    config: HybridConfig,
    budget: ExecutionBudget,
    seed: int,
    allocation: tuple[int, ...],
    context: ExecutionContext | None = None,
    segment_probability: float = 0.0,
    include_turns: bool = False,
    include_hairpins: bool = False,
    fragment_library: FragmentLibrary | None = None,
    fragment_probability: float = 0.0,
    broad_pivot_probability: float = 0.0,
    packing_residue_order: Literal["sequence", "clash_priority"] = "sequence",
    build: BackboneBuilder | None = None,
) -> HybridResult:
    """Share the same handoff ledger with benchmark policies that omit coarse stages."""
    if (
        len(allocation) != len(STAGES)
        or min(allocation) < 0
        or sum(allocation) != budget.max_evaluations
        or not any(allocation[:-1])
        or allocation[-1] == 0
    ):
        raise ValueError(
            "Pipeline allocation must fund coarse search and packing within its budget"
        )
    scheduled = tuple(stage for stage, limit in zip(STAGES, allocation, strict=True) if limit)
    started = monotonic()
    wall_seconds = budget.max_wall_ms / 1000
    deadline = started + wall_seconds
    reserve = min(0.25, wall_seconds * 0.1)
    context = context or ExecutionContext()
    stages: list[HybridStage] = []
    coarse_models: list[tuple[Stage, BackboneModel]] = []
    trace: list[HybridPoint] = []
    spent = 0
    model: BackboneModel | None = None
    objective: Objective | None = None
    first_model: BackboneModel | None = None
    first_objective: Objective | None = None
    atomic: AtomicPackingResult | None = None
    atomic_reason = None
    termination = "stages_completed"

    def checkpoint() -> None:
        context.checkpoint()
        if monotonic() >= deadline:
            raise ExecutionDeadlineExceeded("Hybrid search exceeded its wall budget")

    def remaining() -> float:
        actual = deadline - monotonic()
        caller_remaining = context.remaining_seconds()
        return min(actual, caller_remaining) if caller_remaining is not None else actual

    def elapsed_ms() -> int:
        return int((monotonic() - started) * 1000)

    def child_context(
        stage: Stage, offset: int, limit: int, soft_deadline: float, score_version: str
    ) -> ExecutionContext:
        last_evaluations = 0

        def publish(event: RunProgress) -> None:
            nonlocal last_evaluations
            if not last_evaluations <= event.evaluations <= limit:
                raise ValueError("Hybrid stage progress is outside its evaluation allocation")
            last_evaluations = event.evaluations
            point = HybridPoint(
                stage,
                event.step,
                event.evaluations,
                offset + event.evaluations,
                elapsed_ms(),
                event.current_objective,
                event.best_objective,
                score_version,
                event.objective_units
                or (
                    "reduced_atomic_packing_score"
                    if stage == "atomic_packing"
                    else first_objective.units
                    if first_objective is not None
                    else SCORE_UNITS
                ),
            )
            trace.append(point)
            context.publish(
                RunProgress(
                    stage=stage,
                    stage_version=SEARCH_VERSION,
                    step=point.stage_step,
                    evaluations=point.evaluations,
                    elapsed_ms=point.elapsed_ms,
                    current_objective=point.current_objective,
                    best_objective=point.best_objective,
                    objective_units=point.objective_units,
                )
            )

        return ExecutionContext(
            checkpoint=checkpoint,
            progress=publish,
            remaining_seconds=lambda: min(remaining(), soft_deadline - monotonic()),
        )

    checkpoint()
    sequence = normalize_sequence(sequence)
    seed = SEED_ADAPTER.validate_python(seed)
    seeds = [
        int(child.generate_state(1, dtype=uint64)[0]) & MAX_SEED
        for child in SeedSequence(seed).spawn(3)
    ]
    coarse_options = (
        {
            "segment_probability": segment_probability,
            "include_turns": include_turns,
            "include_hairpins": include_hairpins,
            "fragment_library": fragment_library,
            "fragment_probability": fragment_probability,
        }
        if segment_probability or fragment_probability
        else {}
    )
    if build is not None:
        coarse_options["build"] = build
    if broad_pivot_probability:
        coarse_options["broad_pivot_probability"] = broad_pivot_probability
    for index, (stage, limit) in enumerate(zip(STAGES, allocation, strict=True)):
        if limit == 0:
            continue
        checkpoint()
        wall_remaining = remaining()
        if wall_remaining <= reserve:
            termination = "wall_time_reserve"
            if stage == "atomic_packing":
                atomic_reason = "insufficient_wall_time"
            break
        stage_started = monotonic()
        soft_deadline = stage_started + (wall_remaining - reserve) * limit / sum(allocation[index:])
        stage_budget = ExecutionBudget(
            max_evaluations=limit, max_wall_ms=max(1, ceil(wall_remaining * 1000))
        )
        version = PACKING_VERSION if stage == "atomic_packing" else SCORE_VERSION
        stage_context = child_context(stage, spent, limit, soft_deadline, version)
        input_sha = _backbone_identity(model) if model is not None else None
        stage_seed = seeds[index] if index < len(seeds) else None
        output_sha = None
        if stage == "atomic_packing":
            assert model is not None
            packing_options = (
                {"residue_order": packing_residue_order}
                if packing_residue_order != "sequence"
                else {}
            )
            try:
                atomic = pack_atomic(
                    model, library, budget=stage_budget, context=stage_context, **packing_options
                )
            except InitialAtomicPackingUnavailable as error:
                stage_evaluations = error.evaluations
                initial_objective = best_objective = None
                stage_termination = "initial_model_unavailable"
                termination = "packing_unavailable"
                atomic_reason = error.reason
            else:
                if atomic.best_model.backbone is not model:
                    raise ValueError("Atomic packing changed the handed-off backbone")
                stage_evaluations = atomic.evaluations
                initial_objective = atomic.initial_score.objective
                best_objective = atomic.best_score.objective
                stage_termination = atomic.termination
                if stage_termination == "wall_time_reserve":
                    termination = "wall_time_reserve"
                try:
                    validate_atomic_model(atomic.best_model, library)
                except ValueError:
                    atomic = None
                    atomic_reason = "atomic_geometry_invalid"
                    termination = "packing_unavailable"
                    stage_termination = "atomic_geometry_invalid"
                else:
                    output_sha = sha256(
                        atomic.best_model.coordinates.astype("<f8", copy=False).tobytes()
                    ).hexdigest()
        else:
            calls = 0

            def score(
                candidate: BackboneModel,
                *,
                max_calls: int = limit,
                previous_model: BackboneModel | None = model,
                previous_objective: Objective | None = objective,
            ) -> ScoreEvaluation:
                nonlocal calls, first_model, first_objective
                if calls >= max_calls:
                    raise ValueError("Hybrid stage exhausted its scoring allocation")
                if calls == 0 and previous_model is not None and candidate is not previous_model:
                    raise ValueError("Hybrid stage did not start from the preceding backbone")
                calls += 1
                scored = evaluate(candidate)
                if scored.objective is not None and first_model is None:
                    first_model, first_objective = candidate, scored.objective
                if (
                    calls == 1
                    and previous_objective is not None
                    and scored.objective != previous_objective
                ):
                    raise ValueError("Hybrid handoff changed the shared backbone score")
                return scored

            assert stage_seed is not None
            if stage == "ga":
                result = genetic_backbone(
                    sequence,
                    evaluate=score,
                    config=config.genetic,
                    budget=stage_budget,
                    seed=stage_seed,
                    context=stage_context,
                    **coarse_options,
                )
            elif stage == "remc":
                result = replica_exchange_backbone(
                    sequence,
                    evaluate=score,
                    config=config.replica_exchange,
                    budget=stage_budget,
                    seed=stage_seed,
                    context=stage_context,
                    **coarse_options,
                    initial_model=model,
                )
            else:
                result = anneal_backbone(
                    sequence,
                    evaluate=score,
                    config=config.annealing,
                    budget=stage_budget,
                    seed=stage_seed,
                    context=stage_context,
                    **coarse_options,
                    initial_model=model,
                )
            stage_evaluations = result.evaluations
            if not 1 <= stage_evaluations == calls <= limit:
                raise ValueError("Hybrid stage reported an inconsistent scoring count")
            initial_objective = result.initial_objective
            best_objective = result.best_objective
            stage_termination = result.termination
            if objective is not None and best_objective.total > objective.total:
                raise ValueError(
                    "Hybrid stage did not retain its starting backbone or a better one"
                )
            model, objective = result.best_model, best_objective
            coarse_models.append((stage, model))
            output_sha = _backbone_identity(model)

        checkpoint()
        if not 0 <= stage_evaluations <= limit:
            raise ValueError("Hybrid stage exceeded its evaluation allocation")
        spent += stage_evaluations
        stages.append(
            HybridStage(
                stage=stage,
                allocated_evaluations=limit,
                evaluations=stage_evaluations,
                elapsed_ms=int((monotonic() - stage_started) * 1000),
                seed=stage_seed,
                score_version=version,
                initial_objective=initial_objective,
                best_objective=best_objective,
                input_model_sha256=input_sha,
                output_model_sha256=output_sha,
                termination=stage_termination,
            )
        )

    checkpoint()
    if model is None or objective is None or first_model is None or first_objective is None:
        raise ExecutionDeadlineExceeded("The hybrid wall budget could not fund a valid backbone")
    return HybridResult(
        initial_model=first_model,
        initial_objective=first_objective,
        best_model=model,
        best_objective=objective,
        atomic=atomic,
        atomic_unavailable_reason=atomic_reason,
        seed=seed,
        evaluations=spent,
        elapsed_ms=elapsed_ms(),
        termination=termination,
        stages=tuple(stages),
        coarse_models=tuple(coarse_models),
        pending_stages=scheduled[len(stages) :],
        trace=tuple(trace),
    )
