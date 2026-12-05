"""Installed hybrid search and artifacts for each real structural stage."""

from dataclasses import asdict
from functools import cache
from typing import TYPE_CHECKING, Literal

from proteinlab.engine.atomic import (
    ATOMIC_VERSION,
    ROTAMER_SHA256,
    AtomicModel,
    RotamerLibrary,
    audit_atomic_geometry,
    export_atomic_mmcif,
    export_atomic_pdb,
    load_rotamer_library,
)
from proteinlab.engine.atomic_packing import PACKING_VERSION, AtomicPackingScore
from proteinlab.engine.backbone_result import (
    MMCIF_SCHEMA,
    PDB_SCHEMA,
    backbone_artifacts,
    backbone_science,
)
from proteinlab.engine.contracts import (
    ArtifactKind,
    ArtifactOutput,
    ExecutionBudget,
    ExecutionContext,
    Metric,
    Representation,
    RunSnapshot,
    SolverResult,
)
from proteinlab.engine.energy import MAX_SCORE_RESIDUES, EnergyConfig, MolecularEvaluator
from proteinlab.engine.energy_data import ScoreDataUnavailable
from proteinlab.engine.hybrid import (
    MIN_EVALUATIONS,
    SEARCH_VERSION,
    HybridConfig,
    hybrid_backbone,
)
from proteinlab.engine.structure import export_mmcif, export_pdb, validate_geometry

if TYPE_CHECKING:
    from proteinlab.engine.registry import InstalledSolver

HYBRID_VERSION = "hybrid-backbone-heavy-v1"
HYBRID_SUMMARY_SCHEMA = "hybrid-summary-trace-v1"
StructureStage = Literal["initial", "ga", "remc", "backbone", "reconstructed", "refined"]
STRUCTURE_SCHEMAS: dict[StructureStage, tuple[str, str]] = {
    "initial": ("initial-backbone-pdb-v1", "initial-backbone-mmcif-v1"),
    "ga": ("ga-backbone-pdb-v1", "ga-backbone-mmcif-v1"),
    "remc": ("remc-backbone-pdb-v1", "remc-backbone-mmcif-v1"),
    "backbone": (PDB_SCHEMA, MMCIF_SCHEMA),
    "reconstructed": ("reconstructed-heavy-pdb-v1", "reconstructed-heavy-mmcif-v1"),
    "refined": ("packed-heavy-pdb-v1", "packed-heavy-mmcif-v1"),
}


class HybridParameters(HybridConfig, EnergyConfig):
    """Versioned controls and energy weights for the full hybrid pipeline."""


@cache
def hybrid_library() -> RotamerLibrary:
    try:
        return load_rotamer_library()
    except (OSError, ValueError) as error:
        raise ScoreDataUnavailable(
            "The pinned heavy-atom rotamer library is unavailable"
        ) from error


def _stage_artifacts(stage: StructureStage, pdb: str, mmcif: str) -> tuple[ArtifactOutput, ...]:
    return tuple(
        ArtifactOutput(
            kind=ArtifactKind.STRUCTURE,
            format=format_,
            schema_version=schema,
            content=content.encode(),
        )
        for format_, schema, content in zip(
            ("pdb", "mmcif"), STRUCTURE_SCHEMAS[stage], (pdb, mmcif), strict=True
        )
    )


def _atomic_details(model: AtomicModel, score: AtomicPackingScore, library: RotamerLibrary) -> dict:
    return {
        "objective": score.objective.model_dump(mode="json"),
        "atom_count": len(model.atoms),
        "overlap_pairs": score.overlap_pairs,
        "max_overlap_angstrom": score.max_overlap_angstrom,
        "audit": asdict(audit_atomic_geometry(model, library)),
    }


def execute_hybrid(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    parameters = HybridParameters.model_validate(snapshot.parameters)
    library = hybrid_library()
    outcome = hybrid_backbone(
        snapshot.sequence,
        evaluate=MolecularEvaluator(snapshot.sequence, parameters).evaluate,
        library=library,
        config=parameters,
        budget=snapshot.budget,
        seed=snapshot.seed,
        context=context,
    )
    context.checkpoint()
    counts = {
        "evaluations": outcome.evaluations,
        "coarse_evaluations": sum(
            stage.evaluations for stage in outcome.stages if stage.stage != "atomic_packing"
        ),
        "atomic_evaluations": sum(
            stage.evaluations for stage in outcome.stages if stage.stage == "atomic_packing"
        ),
    }
    initial_geometry = validate_geometry(outcome.initial_model)
    summary = {
        "search_version": SEARCH_VERSION,
        "score_version": snapshot.science.score,
        "snapshot_fingerprint": snapshot.identity(),
        "termination": outcome.termination,
        "elapsed_ms": outcome.elapsed_ms,
        "counts": counts,
        "initial_objective": outcome.initial_objective.model_dump(mode="json"),
        "best_objective": outcome.best_objective.model_dump(mode="json"),
        "initial_backbone_geometry": {**asdict(initial_geometry), "valid": initial_geometry.valid},
        "intermediate_backbone_geometry": {},
        "stages": [asdict(stage) for stage in outcome.stages],
        "pending_stages": outcome.pending_stages,
        "trace": [asdict(point) for point in outcome.trace],
        "atomic_unavailable_reason": outcome.atomic_unavailable_reason,
    }
    # Stage scores are typed objectives. Convert nested objectives before JSON publication.
    for stage, stored in zip(outcome.stages, summary["stages"], strict=True):
        stored["initial_objective"] = (
            stage.initial_objective.model_dump(mode="json") if stage.initial_objective else None
        )
        stored["best_objective"] = (
            stage.best_objective.model_dump(mode="json") if stage.best_objective else None
        )
    metrics = {
        name: Metric(
            method="hybrid_search", method_version=SEARCH_VERSION, units="count", value=value
        )
        for name, value in counts.items()
    }
    extras = _stage_artifacts(
        "initial", export_pdb(outcome.initial_model), export_mmcif(outcome.initial_model)
    )
    for stage, model in outcome.coarse_models:
        if stage not in ("ga", "remc"):
            continue
        geometry = validate_geometry(model)
        summary["intermediate_backbone_geometry"][stage] = {
            **asdict(geometry),
            "valid": geometry.valid,
        }
        extras += _stage_artifacts(
            stage, export_pdb(model, optimized=True), export_mmcif(model, optimized=True)
        )
    if outcome.atomic is None:
        summary["atomic"] = None
    else:
        initial, refined = outcome.atomic.initial_model, outcome.atomic.best_model
        summary["atomic"] = {
            "geometry_version": ATOMIC_VERSION,
            "packing_version": PACKING_VERSION,
            "rotamer_version": library.version,
            "invalid": outcome.atomic.invalid,
            "closure_rejections": outcome.atomic.closure_rejections,
            "bonds": [asdict(bond) for bond in refined.bonds],
            "reconstructed": _atomic_details(initial, outcome.atomic.initial_score, library),
            "refined": _atomic_details(refined, outcome.atomic.best_score, library),
        }
        extras += _stage_artifacts(
            "reconstructed", export_atomic_pdb(initial), export_atomic_mmcif(initial)
        )
        if not summary["atomic"]["refined"]["audit"]["hard_sterics"]["hard_steric_valid"]:
            summary["termination"] = "atomic_steric_invalid"
        extras += _stage_artifacts(
            "refined",
            export_atomic_pdb(refined, refined=True),
            export_atomic_mmcif(refined, refined=True),
        )
    return SolverResult(
        objective=outcome.best_objective,
        representation=snapshot.representation,
        evaluations=outcome.evaluations,
        termination=summary["termination"],
        metrics=metrics,
        artifacts=backbone_artifacts(outcome.best_model, summary, HYBRID_SUMMARY_SCHEMA) + extras,
    )


def installed_hybrid() -> "InstalledSolver":
    from proteinlab.engine.registry import InstalledSolver

    hybrid_library()
    base = backbone_science()
    science = base.model_copy(
        update={
            "datasets": {
                **base.datasets,
                "atomic_geometry": ATOMIC_VERSION,
                "atomic_packing": PACKING_VERSION,
                "atomic_rotamers": ROTAMER_SHA256,
            }
        }
    )
    return InstalledSolver(
        algorithm_id="hybrid",
        implementation_version=HYBRID_VERSION,
        parameter_schema_version="hybrid-energy-search-v1",
        default_policy_version="local-hybrid-3-3-2-2-v1",
        science=science,
        parameter_model=HybridParameters,
        representations=(Representation.BACKBONE,),
        default_representation=Representation.BACKBONE,
        default_budget=ExecutionBudget(max_evaluations=512, max_wall_ms=20_000),
        min_evaluations=MIN_EVALUATIONS,
        max_sequence_length=MAX_SCORE_RESIDUES,
        max_budget=ExecutionBudget(max_evaluations=100_000, max_wall_ms=120_000),
        execute=execute_hybrid,
        required_artifacts=(ArtifactKind.STRUCTURE, ArtifactKind.METRICS),
    )
