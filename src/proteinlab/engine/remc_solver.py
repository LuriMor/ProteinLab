"""Installed replica exchange using the common molecular backbone evaluator."""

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
from proteinlab.engine.replica_exchange import (
    SEARCH_VERSION,
    ReplicaExchangeConfig,
    replica_exchange_backbone,
)

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

REMC_VERSION = "remc-backbone-v1"
REMC_SUMMARY_SCHEMA = "remc-summary-trace-v1"


class ReplicaExchangeParameters(ReplicaExchangeConfig, EnergyConfig):
    """One typed catalogue schema for the search controls and energy weights."""


def execute_remc(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    parameters = ReplicaExchangeParameters.model_validate(snapshot.parameters)
    evaluator = MolecularEvaluator(snapshot.sequence, parameters)
    outcome = replica_exchange_backbone(
        snapshot.sequence,
        evaluate=evaluator.evaluate,
        config=parameters,
        budget=snapshot.budget,
        seed=snapshot.seed,
        context=context,
    )
    context.checkpoint()
    final = outcome.trace[-1]
    counts = {
        "evaluations": outcome.evaluations,
        "initialization_evaluations": outcome.initialization_evaluations,
        "initialization_invalid": outcome.invalid - sum(final.local_invalid),
        "invalid": outcome.invalid,
        "sweeps": outcome.sweeps,
        "local_attempts": sum(final.local_attempts),
        "local_accepted": sum(final.local_accepted),
        "local_invalid": sum(final.local_invalid),
        "exchange_attempts": sum(final.exchange_attempts),
        "exchange_accepted": sum(final.exchange_accepted),
        "cold_to_hot": sum(walker.cold_to_hot for walker in outcome.traversals),
        "cold_hot_cold": sum(walker.cold_hot_cold for walker in outcome.traversals),
    }
    summary = {
        "search_version": SEARCH_VERSION,
        "score_version": snapshot.science.score,
        "snapshot_fingerprint": snapshot.identity(),
        "termination": outcome.termination,
        "elapsed_ms": outcome.elapsed_ms,
        "counts": counts,
        "temperatures": outcome.temperatures,
        "traversals": [asdict(walker) for walker in outcome.traversals],
        "initial_objective": outcome.initial_objective.model_dump(mode="json"),
        "best_objective": outcome.best_objective.model_dump(mode="json"),
        "final_cold_objective": outcome.final_cold_objective.model_dump(mode="json"),
        "trace": [asdict(point) for point in outcome.trace],
    }
    metrics = {
        name: Metric(
            method="replica_exchange", method_version=SEARCH_VERSION, units="count", value=value
        )
        for name, value in counts.items()
    }
    metrics["cold_slot_objective"] = Metric(
        method="replica_exchange",
        method_version=SEARCH_VERSION,
        units=outcome.best_objective.units,
        value=outcome.final_cold_objective.total,
    )
    return SolverResult(
        objective=outcome.best_objective,
        representation=snapshot.representation,
        evaluations=outcome.evaluations,
        termination=outcome.termination,
        metrics=metrics,
        artifacts=backbone_artifacts(outcome.best_model, summary, REMC_SUMMARY_SCHEMA),
    )


def installed_remc() -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    return InstalledSolver(
        algorithm_id="remc",
        implementation_version=REMC_VERSION,
        parameter_schema_version="remc-energy-search-v1",
        default_policy_version="local-exploratory-remc-v1",
        science=backbone_science(),
        parameter_model=ReplicaExchangeParameters,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(max_evaluations=512, max_wall_ms=20_000),
        max_sequence_length=MAX_SCORE_RESIDUES,
        max_budget=ExecutionBudget(max_evaluations=100_000, max_wall_ms=120_000),
        execute=execute_remc,
        required_artifacts=(ArtifactKind.STRUCTURE, ArtifactKind.METRICS),
    )
