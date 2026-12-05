"""The installed genetic algorithm and its real population-result contract."""

from dataclasses import asdict
from typing import TYPE_CHECKING

from proteinlab.engine.backbone_result import backbone_artifacts, backbone_science
from proteinlab.engine.contracts import (
    ArtifactKind,
    ExecutionBudget,
    ExecutionContext,
    Metric,
    Representation,
    RunSnapshot,
    SolverResult,
)
from proteinlab.engine.energy import MAX_SCORE_RESIDUES, EnergyConfig, MolecularEvaluator
from proteinlab.engine.genetic import SEARCH_VERSION, GeneticConfig, genetic_backbone

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

GA_VERSION = "ga-backbone-v1"
GA_SUMMARY_SCHEMA = "ga-summary-trace-v1"


class GeneticParameters(GeneticConfig, EnergyConfig):
    """One typed catalogue schema for the search controls and energy weights."""


def execute_ga(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    parameters = GeneticParameters.model_validate(snapshot.parameters)
    evaluator = MolecularEvaluator(snapshot.sequence, parameters)
    outcome = genetic_backbone(
        snapshot.sequence,
        evaluate=evaluator.evaluate,
        config=parameters,
        budget=snapshot.budget,
        seed=snapshot.seed,
        context=context,
    )
    context.checkpoint()
    counts = {
        name: getattr(outcome, name)
        for name in (
            "evaluations",
            "initialization_evaluations",
            "unique_evaluations",
            "duplicate_genotypes",
            "invalid",
            "generation",
            "population_size",
            "offspring",
            "invalid_offspring",
            "crossover_attempts",
            "mutation_attempts",
            "surviving_offspring",
        )
    }
    summary = {
        "search_version": SEARCH_VERSION,
        "score_version": snapshot.science.score,
        "snapshot_fingerprint": snapshot.identity(),
        "termination": outcome.termination,
        "elapsed_ms": outcome.elapsed_ms,
        "counts": counts,
        "initial_objective": outcome.initial_objective.model_dump(mode="json"),
        "best_objective": outcome.best_objective.model_dump(mode="json"),
        "trace": [asdict(point) for point in outcome.trace],
    }
    metrics = {
        name: Metric(
            method="genetic_algorithm", method_version=SEARCH_VERSION, units="count", value=value
        )
        for name, value in counts.items()
    }
    final = outcome.trace[-1]
    score_units = outcome.best_objective.units
    for name, value, units in (
        ("population_mean_objective", final.mean_objective, score_units),
        ("population_worst_objective", final.worst_objective, score_units),
        ("population_objective_variance", final.objective_variance, f"{score_units} squared"),
        ("angular_diversity", final.diversity_deg, "degree"),
    ):
        metrics[name] = Metric(
            method="genetic_algorithm",
            method_version=SEARCH_VERSION,
            units=units,
            value=value,
            unavailable_reason="Variance exceeds finite numeric range" if value is None else None,
        )
    return SolverResult(
        objective=outcome.best_objective,
        representation=snapshot.representation,
        evaluations=outcome.evaluations,
        termination=outcome.termination,
        metrics=metrics,
        artifacts=backbone_artifacts(outcome.best_model, summary, GA_SUMMARY_SCHEMA),
    )


def installed_ga() -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    return InstalledSolver(
        algorithm_id="ga",
        implementation_version=GA_VERSION,
        parameter_schema_version="ga-energy-search-v1",
        default_policy_version="local-exploratory-ga-v1",
        science=backbone_science(),
        parameter_model=GeneticParameters,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(max_evaluations=512, max_wall_ms=20_000),
        max_sequence_length=MAX_SCORE_RESIDUES,
        max_budget=ExecutionBudget(max_evaluations=100_000, max_wall_ms=120_000),
        execute=execute_ga,
        required_artifacts=(ArtifactKind.STRUCTURE, ArtifactKind.METRICS),
    )
