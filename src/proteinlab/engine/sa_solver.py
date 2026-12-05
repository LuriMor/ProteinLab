"""Versioned simulated annealing adapter for Python and the local worker."""

from dataclasses import asdict
from json import dumps
from typing import TYPE_CHECKING

from proteinlab.engine.annealing import SEARCH_VERSION, AnnealingConfig, anneal_backbone
from proteinlab.engine.chemistry import dataset_version
from proteinlab.engine.contracts import (
    ArtifactKind,
    ArtifactOutput,
    ExecutionBudget,
    ExecutionContext,
    Metric,
    Representation,
    RunSnapshot,
    ScientificVersions,
    SolverResult,
)
from proteinlab.engine.energy import MAX_SCORE_RESIDUES, EnergyConfig, MolecularEvaluator
from proteinlab.engine.energy_data import SCORE_VERSION, score_data
from proteinlab.engine.structure import export_mmcif, export_pdb, validate_geometry

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

SA_VERSION = "sa-backbone-v1"


class AnnealingParameters(AnnealingConfig, EnergyConfig):
    """One typed catalogue schema for the search controls and energy weights."""


def execute_sa(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    parameters = AnnealingParameters.model_validate(snapshot.parameters)
    evaluator = MolecularEvaluator(snapshot.sequence, parameters)
    outcome = anneal_backbone(
        snapshot.sequence,
        evaluate=evaluator.evaluate,
        config=parameters,
        budget=snapshot.budget,
        seed=snapshot.seed,
        context=context,
    )
    context.checkpoint()
    geometry = validate_geometry(outcome.best_model)
    counters = {
        name: getattr(outcome, name)
        for name in (
            "evaluations",
            "initialization_evaluations",
            "calibration_evaluations",
            "proposals",
            "accepted",
            "accepted_downhill",
            "accepted_uphill",
            "accepted_neutral",
            "invalid",
        )
    }
    summary = {
        "search_version": SEARCH_VERSION,
        "score_version": snapshot.science.score,
        "snapshot_fingerprint": snapshot.identity(),
        "termination": outcome.termination,
        "elapsed_ms": outcome.elapsed_ms,
        "initial_temperature": outcome.initial_temperature,
        "temperature_source": outcome.temperature_source,
        "counts": counters,
        "initial_objective": outcome.initial_objective.model_dump(mode="json"),
        "best_objective": outcome.best_objective.model_dump(mode="json"),
        "final_objective": outcome.final_objective.model_dump(mode="json"),
        "fixed_backbone_geometry": {**asdict(geometry), "valid": geometry.valid},
        "trace": [asdict(point) for point in outcome.trace],
    }
    metrics = {
        name: Metric(
            method="simulated_annealing", method_version=SEARCH_VERSION, units="count", value=value
        )
        for name, value in counters.items()
    }
    metrics["acceptance_fraction"] = Metric(
        method="simulated_annealing",
        method_version=SEARCH_VERSION,
        units="fraction",
        value=outcome.accepted / outcome.proposals if outcome.proposals else None,
        unavailable_reason=None if outcome.proposals else "The run made no search proposals",
    )
    return SolverResult(
        objective=outcome.best_objective,
        representation=snapshot.representation,
        evaluations=outcome.evaluations,
        termination=outcome.termination,
        metrics=metrics,
        artifacts=(
            ArtifactOutput(
                kind=ArtifactKind.STRUCTURE,
                format="pdb",
                schema_version="fixed-backbone-pdb-v1",
                content=export_pdb(outcome.best_model, optimized=True).encode(),
            ),
            ArtifactOutput(
                kind=ArtifactKind.STRUCTURE,
                format="mmcif",
                schema_version="fixed-backbone-mmcif-v1",
                content=export_mmcif(outcome.best_model, optimized=True).encode(),
            ),
            ArtifactOutput(
                kind=ArtifactKind.METRICS,
                format="json",
                schema_version="sa-summary-trace-v1",
                content=dumps(summary, allow_nan=False, sort_keys=True).encode(),
            ),
        ),
    )


def installed_sa() -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    score = score_data()
    return InstalledSolver(
        algorithm_id="sa",
        implementation_version=SA_VERSION,
        parameter_schema_version="sa-energy-search-v1",
        default_policy_version="local-exploratory-sa-v1",
        science=ScientificVersions(
            chemistry=dataset_version("chemistry"),
            geometry=dataset_version("geometry"),
            score=SCORE_VERSION,
            datasets={
                "top8000_contours": dataset_version("ramachandran"),
                **score.dataset_versions,
            },
        ),
        parameter_model=AnnealingParameters,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(max_evaluations=512, max_wall_ms=20_000),
        max_sequence_length=MAX_SCORE_RESIDUES,
        max_budget=ExecutionBudget(max_evaluations=100_000, max_wall_ms=120_000),
        execute=execute_sa,
        required_artifacts=(ArtifactKind.STRUCTURE, ArtifactKind.METRICS),
    )
