"""Independent, budgeted genetic search over a fixed peptide's torsions."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import ceil, isfinite, pi
from statistics import mean, pvariance
from time import monotonic

import numpy as np
from numpy.random import PCG64, Generator
from pydantic import Field, TypeAdapter, model_validator

from proteinlab.engine.annealing import BackboneBuilder, InitialStateUnavailable, ScoreEvaluation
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
from proteinlab.engine.ramachandran import category_for, sample_favored

SEARCH_VERSION = "ga-torsion-segment-v1"
MAX_INIT_ATTEMPTS_PER_MEMBER = 4
TRACE_INTERVALS = 64
SEED_ADAPTER = TypeAdapter(Seed)


class GeneticConfig(Contract):
    population_size: int = Field(default=16, strict=True, ge=2, le=48, title="Population size")
    tournament_size: int = Field(default=3, strict=True, ge=2, le=12, title="Tournament size")
    elite_count: int = Field(default=1, strict=True, ge=1, le=47, title="Elite count")
    crossover_probability: float = Field(
        default=0.80, strict=True, ge=0, le=1, title="Crossover probability"
    )
    mutation_probability: float = Field(
        default=0.85, strict=True, ge=0, le=1, title="Mutation probability"
    )
    torsion_step_deg: float = Field(
        default=25.0,
        strict=True,
        ge=0.1,
        le=180,
        title="Torsion step scale",
        description="Wrapped Gaussian standard deviation in degrees.",
    )

    @model_validator(mode="after")
    def require_offspring_slots(self):
        if self.elite_count >= self.population_size:
            raise ValueError("Leave at least one population slot for offspring")
        return self


@dataclass(frozen=True, slots=True)
class GeneticPoint:
    stage: str
    generation: int
    evaluations: int
    elapsed_ms: int
    population_size: int
    best_objective: float
    mean_objective: float
    worst_objective: float
    objective_variance: float | None
    diversity_deg: float
    offspring: int
    invalid: int
    duplicate_genotypes: int


@dataclass(frozen=True, slots=True)
class GeneticResult:
    best_model: BackboneModel
    best_objective: Objective
    initial_objective: Objective
    seed: int
    evaluations: int
    initialization_evaluations: int
    unique_evaluations: int
    duplicate_genotypes: int
    invalid: int
    generation: int
    population_size: int
    offspring: int
    invalid_offspring: int
    crossover_attempts: int
    mutation_attempts: int
    surviving_offspring: int
    elapsed_ms: int
    termination: str
    trace: tuple[GeneticPoint, ...]


@dataclass(frozen=True, slots=True)
class _Individual:
    model: BackboneModel
    objective: Objective


def segment_crossover(first: Torsions, second: Torsions, start: int, stop: int) -> Torsions:
    """Copy a half-open interval of residue-indexed φ/ψ values from a compatible parent."""
    size = len(first.phi)
    if (
        any(
            len(values) != size
            for parent in (first, second)
            for values in (parent.phi, parent.psi, parent.omega)
        )
        or not 0 <= start < stop <= size
    ):
        raise ValueError("Crossover requires compatible torsion vectors and a nonempty interval")
    return Torsions(
        (*first.phi[:start], *second.phi[start:stop], *first.phi[stop:]),
        (*first.psi[:start], *second.psi[start:stop], *first.psi[stop:]),
        first.omega,
    )


def tournament_winner(objectives: Sequence[float], size: int, rng: Generator) -> int:
    """Sample with replacement and return the drawn index with the lowest score."""
    if not objectives or size < 1:
        raise ValueError("A tournament requires a nonempty population and at least one draw")
    draws = rng.integers(len(objectives), size=size)
    return int(min(draws, key=objectives.__getitem__))


def angular_diversity_deg(population: Sequence[Torsions], phi_sites: Sequence[int]) -> float:
    """Mean pairwise RMS wrapped difference over movable angles, in degrees."""
    if len(population) < 2:
        return 0.0
    angles = np.asarray(
        [
            [*(individual.phi[i] for i in phi_sites), *individual.psi[:-1]]
            for individual in population
        ]
    )
    if not angles.shape[1]:
        return 0.0
    first, second = np.triu_indices(len(population), 1)
    differences = (angles[first] - angles[second] + pi) % (2 * pi) - pi
    return float(np.degrees(np.sqrt(np.mean(differences**2, axis=1)).mean()))


def _initial_variant(
    sequence: str, template: Torsions, moves: TorsionMoves, rng: Generator
) -> Torsions:
    if len(sequence) > 2:
        index = int(rng.integers(1, len(sequence) - 1))
        category = category_for(sequence, index, template.omega[index])
        assert category is not None
        phi, psi = sample_favored(category, rng)
        template = replace(
            template,
            phi=(
                (*template.phi[:index], phi, *template.phi[index + 1 :])
                if sequence[index] != "P"
                else template.phi
            ),
            psi=(*template.psi[:index], psi, *template.psi[index + 1 :]),
        )
    proposal = moves.propose(template, rng)
    return proposal if proposal is not None else template


def genetic_backbone(
    sequence: str,
    *,
    evaluate: Callable[[BackboneModel], ScoreEvaluation],
    config: GeneticConfig,
    budget: ExecutionBudget,
    seed: int,
    context: ExecutionContext | None = None,
    segment_probability: float = 0.0,
    include_turns: bool = False,
    include_hairpins: bool = False,
    fragment_library: FragmentLibrary | None = None,
    fragment_probability: float = 0.0,
    broad_pivot_probability: float = 0.0,
    build: BackboneBuilder = build_backbone,
) -> GeneticResult:
    """Minimize a common molecular score with an independent, seeded genetic algorithm."""
    started = monotonic()
    wall_seconds = budget.max_wall_ms / 1000
    deadline = started + wall_seconds
    reserve = min(0.25, wall_seconds * 0.1)
    context = context or ExecutionContext()
    evaluations = invalid = duplicate_genotypes = generation = 0
    offspring = invalid_offspring = crossovers = mutations = surviving_offspring = 0
    evaluation_time = 0.0
    score_units: str | None = None
    seen: set[Torsions] = set()
    trace: list[GeneticPoint] = []

    def checkpoint() -> None:
        context.checkpoint()
        if monotonic() >= deadline:
            raise ExecutionDeadlineExceeded("Genetic search exceeded its wall budget")

    def have_time() -> bool:
        remaining = deadline - monotonic()
        caller_remaining = context.remaining_seconds()
        if caller_remaining is not None:
            remaining = min(remaining, caller_remaining)
        return remaining > reserve + evaluation_time

    def score(angles: Torsions, model: BackboneModel | None = None) -> _Individual | None:
        nonlocal evaluations, invalid, duplicate_genotypes, evaluation_time, score_units
        checkpoint()
        before = monotonic()
        model = build(sequence, angles) if model is None else model
        if model.torsions in seen:
            duplicate_genotypes += 1
        else:
            seen.add(model.torsions)
        evaluated = evaluate(model)
        evaluations += 1
        evaluation_time = max(evaluation_time, monotonic() - before)
        checkpoint()
        objective = evaluated.objective
        if objective is None or not isfinite(objective.total):
            invalid += 1
            return None
        if score_units is None:
            score_units = objective.units
        elif objective.units != score_units:
            raise ValueError("The evaluator changed objective units during genetic search")
        return _Individual(model, objective)

    def elapsed_ms() -> int:
        return int((monotonic() - started) * 1000)

    def record(stage: str, population: list[_Individual]) -> None:
        objectives = [individual.objective.total for individual in population]
        try:
            variance = pvariance(objectives)
        except OverflowError:
            variance = None
        point = GeneticPoint(
            stage=stage,
            generation=generation,
            evaluations=evaluations,
            elapsed_ms=elapsed_ms(),
            population_size=len(population),
            best_objective=min(objectives),
            mean_objective=mean(objectives),
            worst_objective=max(objectives),
            objective_variance=variance,
            diversity_deg=angular_diversity_deg(
                [individual.model.torsions for individual in population], moves.phi_sites
            ),
            offspring=offspring,
            invalid=invalid,
            duplicate_genotypes=duplicate_genotypes,
        )
        trace.append(point)
        context.publish(
            RunProgress(
                stage=stage,
                stage_version=SEARCH_VERSION,
                step=generation,
                elapsed_ms=point.elapsed_ms,
                evaluations=evaluations,
                current_objective=point.mean_objective,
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
    seed_angles = seed_trans_proline(sequence, build(sequence, None).torsions)
    init_limit = min(budget.max_evaluations, config.population_size * MAX_INIT_ATTEMPTS_PER_MEMBER)
    population: list[_Individual] = []
    population_genotypes: set[Torsions] = set()
    for attempt in range(init_limit):
        if attempt and (not moves.count or not have_time()):
            break
        angles = _initial_variant(sequence, seed_angles, moves, rng) if attempt else seed_angles
        candidate = score(angles)
        if candidate is not None and candidate.model.torsions not in population_genotypes:
            population.append(candidate)
            population_genotypes.add(candidate.model.torsions)
            if len(population) == config.population_size:
                break
    if not population:
        raise InitialStateUnavailable(f"No valid starting backbone after {evaluations} evaluations")

    initialization_evaluations = evaluations
    initial_objective = population[0].objective
    population.sort(key=lambda candidate: candidate.objective.total)
    record("initialization", population)
    termination = "evaluation_budget" if moves.count else "no_movable_torsions"
    generation_size = config.population_size - config.elite_count
    trace_stride = max(
        1, ceil((budget.max_evaluations - evaluations) / generation_size / TRACE_INTERVALS)
    )
    while moves.count and evaluations < budget.max_evaluations:
        if not have_time():
            termination = "wall_time_reserve"
            break
        starting_evaluations = evaluations
        elites = population[: config.elite_count]
        survivors = list(elites)
        genotypes = {elite.model.torsions for elite in elites}
        objectives = [individual.objective.total for individual in population]
        slots = config.population_size - len(elites)
        for _ in range(min(slots, budget.max_evaluations - evaluations)):
            if not have_time():
                termination = "wall_time_reserve"
                break
            parent_index = tournament_winner(objectives, config.tournament_size, rng)
            parent = population[parent_index].model
            angles = parent.torsions
            if len(population) > 1 and rng.random() < config.crossover_probability:
                mate_index = tournament_winner(objectives, config.tournament_size, rng)
                mate = population[mate_index].model.torsions
                length = int(rng.integers(1, len(sequence)))
                start = int(rng.integers(len(sequence) - length + 1))
                angles = segment_crossover(angles, mate, start, start + length)
                crossovers += 1
            if rng.random() < config.mutation_probability:
                proposal = moves.propose(angles, rng)
                assert proposal is not None
                angles = proposal
                mutations += 1
            offspring += 1
            candidate = score(angles, parent if angles == parent.torsions else None)
            if candidate is None:
                invalid_offspring += 1
            elif candidate.model.torsions not in genotypes:
                genotypes.add(candidate.model.torsions)
                survivors.append(candidate)
                surviving_offspring += 1

        if evaluations == starting_evaluations:
            break
        generation += 1

        for previous in population:
            if len(survivors) == config.population_size:
                break
            if previous.model.torsions not in genotypes:
                survivors.append(previous)
                genotypes.add(previous.model.torsions)
        population = sorted(survivors, key=lambda candidate: candidate.objective.total)
        if generation == 1 or generation % trace_stride == 0:
            record("generation", population)
        if termination == "wall_time_reserve":
            break

    if trace[-1].evaluations != evaluations:
        record("generation", population)
    checkpoint()
    winner = population[0]
    return GeneticResult(
        best_model=winner.model,
        best_objective=winner.objective,
        initial_objective=initial_objective,
        seed=seed,
        evaluations=evaluations,
        initialization_evaluations=initialization_evaluations,
        unique_evaluations=len(seen),
        duplicate_genotypes=duplicate_genotypes,
        invalid=invalid,
        generation=generation,
        population_size=len(population),
        offspring=offspring,
        invalid_offspring=invalid_offspring,
        crossover_attempts=crossovers,
        mutation_attempts=mutations,
        surviving_offspring=surviving_offspring,
        elapsed_ms=elapsed_ms(),
        termination=termination,
        trace=tuple(trace),
    )
