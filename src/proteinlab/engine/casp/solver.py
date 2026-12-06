"""Publish ProteinLab-CASP through the existing installed-solver contract."""

from dataclasses import asdict
from time import monotonic
from typing import TYPE_CHECKING

from proteinlab.engine.atomic import (
    ATOMIC_VERSION,
    ROTAMER_SHA256,
    audit_atomic_geometry,
    export_atomic_mmcif,
    export_atomic_pdb,
)
from proteinlab.engine.atomic_packing import PACKING_VERSION
from proteinlab.engine.backbone_result import backbone_artifacts, backbone_science
from proteinlab.engine.casp.guidance import GUIDE_POLICY, target_distances
from proteinlab.engine.casp.search import (
    MAX_SEQUENCE_LENGTH,
    MIN_EVALUATIONS,
    MIN_SEQUENCE_LENGTH,
    SCORE_VERSION,
    SEARCH_VERSION,
    CaspConfig,
    fold,
)
from proteinlab.engine.contracts import (
    ArtifactKind,
    ArtifactOutput,
    ExecutionBudget,
    ExecutionContext,
    Metric,
    Representation,
    RunProgress,
    RunSnapshot,
    SolverResult,
)
from proteinlab.engine.reference_structure import MAX_REFERENCE_RESIDUES

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

CLASSICAL_ID = "casp-classical"
HYBRID_ID = "casp-hybrid"
CASP_IDS = (CLASSICAL_ID, HYBRID_ID)
CASP_VERSION = "casp-backbone-v1"
CASP_PARALLEL_VERSION = "casp-backbone-v2"
CASP_SUMMARY_SCHEMA = "casp-summary-v1"
CASP_REFINED_SCHEMAS = ("casp-refined-heavy-pdb-v1", "casp-refined-heavy-mmcif-v1")


def execute_casp(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    started = monotonic()
    config = CaspConfig.model_validate(snapshot.parameters)
    restraints = ()
    guide = None
    if snapshot.algorithm_id == HYBRID_ID:
        guide = {"mode": "classical_fallback", "reason": "No eligible exact AI reference"}
        if len(snapshot.sequence) <= MAX_REFERENCE_RESIDUES:
            context.publish(
                RunProgress(
                    stage="casp_guidance",
                    stage_version=SEARCH_VERSION,
                    step=0,
                    evaluations=0,
                    elapsed_ms=0,
                )
            )
            time_left = context.remaining_seconds()
            wait = 15.0 if time_left is None else min(15.0, time_left * 0.25)
            prediction = context.predicted_reference(snapshot.sequence, wait, context.checkpoint)
            if prediction is not None:
                reference, provenance = prediction
                restraints = target_distances(snapshot.sequence, reference)
                if restraints:
                    guide = {
                        **provenance,
                        "mode": "ai_target_guided_reconstruction",
                        "policy": GUIDE_POLICY,
                    }
                else:
                    guide["reason"] = "The AI reference supplied no eligible nonlocal contacts"
        else:
            guide["reason"] = "The installed exact AI reference supports up to 50 residues"

    outcome = fold(
        snapshot.sequence,
        config=config,
        budget=snapshot.budget,
        seed=snapshot.seed,
        restraints=restraints,
        guide_provenance=guide,
        context=context,
        coordinate_method=(
            "prefix-cpu"
            if snapshot.implementation_version == CASP_PARALLEL_VERSION
            else "sequential"
        ),
    )
    stats = asdict(outcome.statistics)
    summary = {
        "snapshot_fingerprint": snapshot.identity(),
        "search_version": SEARCH_VERSION,
        "score_version": SCORE_VERSION,
        "initial_objective": outcome.initial_objective.model_dump(mode="json"),
        "selected_objective": outcome.selected_objective.model_dump(mode="json"),
        "minimum_sampled_objective": outcome.minimum_objective,
        "trace": [asdict(point) for point in outcome.trace],
        "counts": stats,
        "provenance": outcome.provenance,
        "termination": outcome.termination,
        "refinement": {"status": outcome.refinement_status},
        "elapsed_ms": round((monotonic() - started) * 1000),
    }
    metrics = {}
    for name in (
        "trajectories",
        "independent_starts",
        "sweeps",
        "proposals",
        "accepted",
        "invalid",
        "exchanges_attempted",
        "exchanges_accepted",
        "retained_candidates",
        "coarse_evaluations",
        "atomic_evaluations",
        "preparation_ms",
        "sampling_ms",
        "selection_ms",
        "refinement_ms",
    ):
        metrics[name] = Metric(
            method="casp_search",
            method_version=SEARCH_VERSION,
            units="ms" if name.endswith("_ms") else "count",
            value=stats[name],
        )
    metrics["minimum_sampled_objective"] = Metric(
        method="casp_search",
        method_version=SEARCH_VERSION,
        units=outcome.selected_objective.units,
        value=outcome.minimum_objective,
    )
    metrics["initial_objective"] = Metric(
        method="casp_search",
        method_version=SEARCH_VERSION,
        units=outcome.initial_objective.units,
        value=outcome.initial_objective.model_dump(mode="json"),
    )
    for name, value in (
        ("compute_device", stats["device"]),
        ("guidance", guide or {"mode": "classical"}),
        ("refinement_status", outcome.refinement_status),
    ):
        metrics[name] = Metric(
            method="casp_search",
            method_version=SEARCH_VERSION,
            units="status",
            value=value,
        )
    metrics["distance_restraints"] = Metric(
        method="casp_search",
        method_version=SEARCH_VERSION,
        units="count",
        value=len(restraints),
    )
    extras = ()
    if outcome.refined is not None:
        from proteinlab.engine.casp.search import _rotamers

        model = outcome.refined
        summary["refinement"]["audit"] = asdict(audit_atomic_geometry(model, _rotamers()))
        summary["refinement"]["bonds"] = [asdict(bond) for bond in model.bonds]
        extras = tuple(
            ArtifactOutput(
                kind=ArtifactKind.STRUCTURE,
                format=format_,
                schema_version=schema,
                content=content.encode(),
            )
            for format_, schema, content in zip(
                ("pdb", "mmcif"),
                CASP_REFINED_SCHEMAS,
                (export_atomic_pdb(model, refined=True), export_atomic_mmcif(model, refined=True)),
                strict=True,
            )
        )
    return SolverResult(
        objective=outcome.selected_objective,
        representation=snapshot.representation,
        evaluations=outcome.evaluations,
        termination=outcome.termination,
        metrics=metrics,
        artifacts=backbone_artifacts(outcome.selected, summary, CASP_SUMMARY_SCHEMA) + extras,
    )


def installed_casp(algorithm_id: str, *, version: str = CASP_VERSION) -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    if version not in (CASP_VERSION, CASP_PARALLEL_VERSION):
        raise ValueError("Unknown ProteinLab-CASP implementation version")
    base = backbone_science()
    science = base.model_copy(
        update={
            "score": SCORE_VERSION,
            "datasets": {
                **base.datasets,
                "assembly_policy": SEARCH_VERSION,
                "atomic_geometry": ATOMIC_VERSION,
                "atomic_packing": PACKING_VERSION,
                "atomic_rotamers": ROTAMER_SHA256,
                **({"guidance_policy": GUIDE_POLICY} if algorithm_id == HYBRID_ID else {}),
                **(
                    {"coordinate_build": "affine-prefix-fp64-v1"}
                    if version == CASP_PARALLEL_VERSION
                    else {}
                ),
            },
        },
    )
    return InstalledSolver(
        algorithm_id=algorithm_id,
        implementation_version=version,
        parameter_schema_version="casp-assembly-controls-v1",
        default_policy_version="casp-population-local-v1",
        science=science,
        parameter_model=CaspConfig,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(max_evaluations=2048, max_wall_ms=120_000),
        min_evaluations=MIN_EVALUATIONS,
        min_sequence_length=MIN_SEQUENCE_LENGTH,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        max_budget=ExecutionBudget(max_evaluations=100_000, max_wall_ms=600_000),
        execute=execute_casp,
        required_artifacts=(ArtifactKind.STRUCTURE, ArtifactKind.METRICS),
    )
