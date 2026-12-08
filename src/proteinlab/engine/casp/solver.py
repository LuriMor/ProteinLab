"""Publish ProteinLab-CASP through the existing installed-solver contract."""

import logging
from dataclasses import asdict
from time import monotonic
from typing import TYPE_CHECKING

from pydantic import ConfigDict, Field, field_validator

from proteinlab.engine.atomic import (
    ATOMIC_VERSION,
    ROTAMER_SHA256,
    audit_atomic_geometry,
    export_atomic_mmcif,
    export_atomic_pdb,
)
from proteinlab.engine.atomic_packing import PACKING_VERSION
from proteinlab.engine.backbone_result import backbone_artifacts, backbone_science
from proteinlab.engine.casp.anchor_fit import ANCHOR_FIT_VERSION
from proteinlab.engine.casp.broad_rank import BROAD_DISTANCE_RANK_POLICY
from proteinlab.engine.casp.compact import COMPACT_PIVOT_POLICY
from proteinlab.engine.casp.generated_cache import generated_cache_entry
from proteinlab.engine.casp.guidance import (
    ANCHOR_GUIDE_POLICY,
    GUIDE_POLICY,
    target_anchors,
    target_distances,
)
from proteinlab.engine.casp.guidance_inputs import (
    automatic_cache_root,
    guidance_resources_revision,
    prepare_automatic_guidance,
    prepare_guidance,
)
from proteinlab.engine.casp.inputs import prepare
from proteinlab.engine.casp.pair_geometry import PAIR_GEOMETRY_POLICY
from proteinlab.engine.casp.pair_geometry_cache import cached_pair_geometry
from proteinlab.engine.casp.pair_seed import PAIR_BRIDGE_POLICY, PAIR_SEED_POLICY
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

log = logging.getLogger(__name__)

CLASSICAL_ID = "casp-classical"
HYBRID_ID = "casp-hybrid"
CASP_IDS = (CLASSICAL_ID, HYBRID_ID)
CASP_VERSION = "casp-backbone-v1"
CASP_PARALLEL_VERSION = "casp-backbone-v2"
CASP_ANCHORED_VERSION = "casp-backbone-v3"
CASP_COMPACT_VERSION = "casp-backbone-v4"
CASP_GEOMETRY_VERSION = "casp-backbone-v5"
CASP_EMBEDDING_VERSION = "casp-backbone-v6"
CASP_BRIDGE_VERSION = "casp-backbone-v7"
CASP_DISTANCE_RANK_VERSION = "casp-backbone-v8"
CASP_PREPARED_GUIDANCE_VERSION = "casp-backbone-v9"
CASP_REQUIRED_GUIDANCE_VERSION = "casp-backbone-v10"
CASP_AUTOMATIC_VERSION = "casp-backbone-v11"
CASP_CONSENSUS_VERSION = "casp-backbone-v12"
_AUTOMATIC_GUIDANCE_POLICY = "casp-automatic-hybrid-guidance-v1"
_PREPARED_GUIDANCE_POLICY = "casp-direct-hybrid-guided-inputs-v1"
_DISTANCE_RANK_VERSIONS = (
    CASP_DISTANCE_RANK_VERSION,
    CASP_PREPARED_GUIDANCE_VERSION,
    CASP_REQUIRED_GUIDANCE_VERSION,
    CASP_AUTOMATIC_VERSION,
    CASP_CONSENSUS_VERSION,
)
_BRIDGE_VERSIONS = (CASP_BRIDGE_VERSION, *_DISTANCE_RANK_VERSIONS)
_EMBEDDING_VERSIONS = (CASP_EMBEDDING_VERSION, *_BRIDGE_VERSIONS)
CASP_SUMMARY_SCHEMA = "casp-summary-v1"
CASP_REFINED_SCHEMAS = ("casp-refined-heavy-pdb-v1", "casp-refined-heavy-mmcif-v1")


class CaspGuidanceUnavailable(Exception):
    """Requested learned Hybrid guidance cannot be executed faithfully."""


class CaspFusionUnavailable(Exception):
    """An explicitly requested fragment-fusion run could not be executed."""


class CaspAnchoredConfig(CaspConfig):
    fit_target_coordinates: bool = Field(
        default=False,
        title="Fit exact AI backbone anchors",
        description="Enable target-guided reconstruction from confident positions of the exact AI prediction.",
    )


class CaspGeometryConfig(CaspAnchoredConfig):
    use_pair_geometry: bool = Field(
        default=False,
        title="Learned pair geometry",
        description="Use cached AI distance and angle distributions when available.",
    )


class CaspBridgeConfig(CaspGeometryConfig):
    use_bridge_repair: bool = Field(
        default=False,
        title="Experimental peptide repair",
        description="With learned pair geometry, try trans-peptide and steric repair when the initial projection clashes.",
    )


class CaspDistanceRankConfig(CaspBridgeConfig):
    use_distance_rank: bool = Field(
        default=False,
        title="Select by learned distances",
        description="With learned pair geometry, select the retained model that best matches the broad Cβ distance map.",
    )


class CaspPreparedGuidanceConfig(CaspDistanceRankConfig):
    trajectories: int = Field(default=8, strict=True, ge=4, le=32, title="Trajectories")
    use_pair_geometry: bool = Field(
        default=True,
        title="Learned pair geometry",
        description="Use exact-query distance and angle distributions from the cache or local inference.",
    )
    use_distance_rank: bool = Field(
        default=True,
        title="Select by learned distances",
        description="With learned pair geometry, select the retained model that best matches the broad Cβ distance map.",
    )

    use_fragment_fusion: bool = Field(
        default=False,
        title="Use prepared fragment fusion",
        description="Replay an indexed screened fragment-distance packet instead of direct learned guidance.",
    )


class CaspAutomaticConfig(CaspPreparedGuidanceConfig):
    model_config = ConfigDict(title="CaspPreparedGuidanceConfig")

    @field_validator("fit_target_coordinates")
    @classmethod
    def sequence_evidence_only(cls, enabled: bool) -> bool:
        if enabled:
            raise ValueError("Automatic Hybrid accepts sequence-derived guidance only")
        return enabled


class CaspConsensusConfig(CaspAutomaticConfig):
    full_classical_consensus: bool = Field(
        default=True, title="Full classical consensus",
        description="Use all retained classical candidates in consensus ranking.",
    )


def execute_casp(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    if (
        snapshot.implementation_version in (CASP_AUTOMATIC_VERSION, CASP_CONSENSUS_VERSION)
        and snapshot.parameters.get("use_pair_geometry", True)
        and not snapshot.parameters.get("use_fragment_fusion", False)
    ):
        with generated_cache_entry(automatic_cache_root(), snapshot.sequence, context):
            return _execute_casp(snapshot, context)
    return _execute_casp(snapshot, context)


def _execute_casp(snapshot: RunSnapshot, context: ExecutionContext) -> SolverResult:
    started = monotonic()
    controls = {
        CASP_ANCHORED_VERSION: CaspAnchoredConfig,
        CASP_GEOMETRY_VERSION: CaspGeometryConfig,
        CASP_EMBEDDING_VERSION: CaspGeometryConfig,
        CASP_BRIDGE_VERSION: CaspBridgeConfig,
        CASP_DISTANCE_RANK_VERSION: CaspDistanceRankConfig,
        CASP_PREPARED_GUIDANCE_VERSION: CaspPreparedGuidanceConfig,
        CASP_REQUIRED_GUIDANCE_VERSION: CaspPreparedGuidanceConfig,
        CASP_AUTOMATIC_VERSION: CaspAutomaticConfig,
        CASP_CONSENSUS_VERSION: CaspConsensusConfig,
    }.get(snapshot.implementation_version, CaspConfig)
    config = controls.model_validate(snapshot.parameters)
    restraints = ()
    guide = None
    anchor_seed = None
    learned_geometry = None
    learned_status = None
    search_inputs = {}
    prepared = None
    automatic = isinstance(config, CaspPreparedGuidanceConfig)
    automatic_preparation = snapshot.implementation_version in (CASP_AUTOMATIC_VERSION, CASP_CONSENSUS_VERSION)
    use_fusion = automatic and config.use_fragment_fusion
    explicit_anchors = isinstance(config, CaspAnchoredConfig) and config.fit_target_coordinates

    def publish_guidance(stage: str = "casp_guidance", evaluations: int = 0) -> None:
        context.publish(
            RunProgress(
                stage=stage,
                stage_version=SEARCH_VERSION,
                step=0,
                evaluations=evaluations,
                elapsed_ms=round((monotonic() - started) * 1000),
            )
        )

    if automatic_preparation:
        publish_guidance("casp_preparation")

    if use_fusion and explicit_anchors:
        raise CaspFusionUnavailable(
            "Fragment fusion and exact-coordinate anchors are mutually exclusive"
        )
    if (
        use_fusion or isinstance(config, CaspGeometryConfig) and config.use_pair_geometry
    ) and not explicit_anchors:
        if automatic_preparation and not use_fusion:
            learned_geometry, learned_status, search_inputs = prepare_automatic_guidance(
                snapshot.sequence, context, publish_guidance
            )
        elif automatic:
            publish_guidance()
            learned_geometry, learned_status, search_inputs = prepare_guidance(
                snapshot.sequence, context, use_fragment_fusion=use_fusion
            )
        else:
            learned_geometry, learned_status = cached_pair_geometry(snapshot.sequence, context)
        if learned_geometry is not None:
            guide = learned_status
    elif automatic:
        learned_status = {
            "status": "skipped",
            "reason": "Exact-coordinate anchors requested" if explicit_anchors else "Disabled",
        }
    required_guidance = (
        snapshot.implementation_version == CASP_REQUIRED_GUIDANCE_VERSION
        and config.use_pair_geometry
        and not explicit_anchors
        and not use_fusion
    )
    if required_guidance and learned_geometry is None:
        raise CaspGuidanceUnavailable(learned_status.get("reason", "Learned guidance unavailable"))
    if required_guidance and learned_status.get("search_input_failure"):
        raise CaspGuidanceUnavailable(learned_status["search_input_failure"])
    reference_limit = MAX_REFERENCE_RESIDUES
    if snapshot.algorithm_id == HYBRID_ID and learned_geometry is None:
        guide = {"mode": "classical_fallback", "reason": "No eligible exact AI reference"}
        if automatic and not explicit_anchors:
            guide["reason"] = learned_status["reason"]
        elif len(snapshot.sequence) <= reference_limit:
            publish_guidance()
            time_left = context.remaining_seconds()
            wait = 15.0 if time_left is None else min(15.0, time_left * 0.25)
            prediction = context.predicted_reference(snapshot.sequence, wait, context.checkpoint)
            if prediction is not None:
                reference, provenance = prediction
                restraints = target_distances(snapshot.sequence, reference)
                if isinstance(config, CaspAnchoredConfig) and config.fit_target_coordinates:
                    anchor_seed = target_anchors(snapshot.sequence, reference)
                if restraints or anchor_seed is not None:
                    guide = {
                        **provenance,
                        "mode": "ai_target_guided_reconstruction",
                        "policy": GUIDE_POLICY,
                    }
                else:
                    guide["reason"] = "The AI reference supplied no eligible nonlocal contacts"
        else:
            guide["reason"] = (
                f"The installed exact AI reference supports up to {reference_limit} residues"
            )

    fusion = search_inputs.pop("fragment_metric", None)
    if use_fusion:
        if fusion is None:
            raise CaspFusionUnavailable("No verified exact-sequence fragment fusion packet")
        guide = {
            "mode": "fragment_metric_fusion",
            "packet_sha256": fusion.packet_sha256,
            "geometry_sha256": learned_status["geometry_sha256"],
        }
        learned_geometry = None

    if search_inputs:
        try:
            prepared = prepare(
                snapshot.sequence,
                context=context,
                recover_optional=automatic_preparation,
                **search_inputs,
            )
        except (OSError, ValueError) as error:
            if required_guidance:
                raise CaspGuidanceUnavailable(
                    "Indexed search inputs could not be prepared"
                ) from error
            if use_fusion:
                raise CaspFusionUnavailable("Fragment fusion search inputs could not be prepared")
            log.exception("Indexed CASP search inputs could not be prepared")
            learned_status["search_input_failure"] = "Indexed search inputs could not be prepared"
            learned_status.pop("search_inputs", None)

    if automatic_preparation and prepared is None:
        prepared = prepare(snapshot.sequence, context=context, recover_optional=True)
    preparation_ms = round((monotonic() - started) * 1000) if automatic else 0
    outcome = fold(
        snapshot.sequence,
        config=config,
        prepared=prepared,
        budget=snapshot.budget,
        seed=snapshot.seed,
        restraints=restraints,
        guide_provenance=guide,
        context=context,
        coordinate_method=(
            "prefix-cpu" if snapshot.implementation_version != CASP_VERSION else "sequential"
        ),
        anchor_seed=anchor_seed,
        compact_pivots=snapshot.implementation_version == CASP_COMPACT_VERSION
        or learned_geometry is not None
        or automatic,
        full_classical_consensus=snapshot.parameters.get("full_classical_consensus", False),
        pair_geometry=learned_geometry,
        prepared_fragment_metric=fusion,
        embed_pair_geometry=snapshot.implementation_version in _EMBEDDING_VERSIONS,
        bridge_pair_geometry=isinstance(config, CaspBridgeConfig) and config.use_bridge_repair,
        rank_broad_distances=isinstance(config, CaspDistanceRankConfig)
        and config.use_distance_rank,
    )
    anchor_fit = outcome.provenance.get("anchor_fit")
    if guide is not None and anchor_fit is not None and not use_fusion:
        if anchor_fit.get("selected_source_rmsd_angstrom") is not None:
            guide = {**guide, "anchor_policy": ANCHOR_GUIDE_POLICY}
        elif not restraints:
            guide = {
                "mode": "classical_fallback",
                "reason": "No chemically valid anchor fit was available within the run budget",
            }
    stats = asdict(outcome.statistics)
    stats["preparation_ms"] += preparation_ms
    embedded = snapshot.implementation_version in _EMBEDDING_VERSIONS
    if not embedded:
        stats.pop("pair_seed_evaluations")
        stats.pop("pair_seed_ms")
    summary = {
        "snapshot_fingerprint": snapshot.identity(),
        "search_version": SEARCH_VERSION,
        "score_version": SCORE_VERSION,
        "initial_objective": outcome.initial_objective.model_dump(mode="json"),
        "selected_objective": outcome.selected_objective.model_dump(mode="json"),
        "minimum_sampled_objective": outcome.minimum_objective,
        "trace": [asdict(point) for point in outcome.trace],
        "counts": stats,
        "provenance": {**outcome.provenance, "guidance": guide},
        "termination": outcome.termination,
        "refinement": {"status": outcome.refinement_status},
        "elapsed_ms": round((monotonic() - started) * 1000),
    }
    if learned_status is not None:
        summary["provenance"]["learned_geometry"] = learned_status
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
        "anchor_fit_evaluations",
        "anchor_fit_ms",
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
    if learned_geometry is not None:
        metrics["geometry_pairs"] = Metric(
            method="casp_search",
            method_version=PAIR_GEOMETRY_POLICY,
            units="count",
            value=len(learned_geometry.pairs),
        )
    if embedded:
        seed_provenance = outcome.provenance.get("pair_seed", {})
        for name, units in (("pair_seed_evaluations", "count"), ("pair_seed_ms", "ms")):
            metrics[name] = Metric(
                method="casp_search",
                method_version=seed_provenance.get("policy", PAIR_SEED_POLICY),
                units=units,
                value=stats[name],
            )
        if snapshot.implementation_version in _BRIDGE_VERSIONS:
            rescue = seed_provenance.get("bridge_rescue", {})
            inferred_rmsd = rescue.get("selected_source_rmsd_angstrom")
            if inferred_rmsd is not None:
                metrics["selected_inferred_shape_rmsd"] = Metric(
                    method="casp_search",
                    method_version=PAIR_BRIDGE_POLICY,
                    units="angstrom",
                    value=inferred_rmsd,
                )
    if automatic:
        bootstrap = outcome.provenance.get("fragment_bootstrap")
        pair_seed = outcome.provenance.get("pair_seed")
        metrics["guidance_inputs"] = Metric(
            method="casp_search",
            method_version=(
                _AUTOMATIC_GUIDANCE_POLICY if automatic_preparation else _PREPARED_GUIDANCE_POLICY
            ),
            units="status",
            value={
                "geometry": learned_status,
                **(
                    {"resource_revision": guidance_resources_revision()}
                    if automatic_preparation
                    else {}
                ),
                "preparation": {
                    name: {
                        key: value
                        for key, value in outcome.provenance["preparation"][name].items()
                        if key in {"status", "method", "sha256", "rows", "placements"}
                    }
                    for name in ("alignment", "secondary", "fragments")
                },
                "fragment_fusion": (
                    {key: bootstrap[key] for key in ("packet_sha256", "evaluations", "elapsed_ms")}
                    if bootstrap is not None
                    else None
                ),
                "pair_seed": {"status": pair_seed["status"]} if pair_seed is not None else None,
                "archive_selection": (
                    outcome.provenance.get("archive_selection") or {"status": "skipped"}
                ),
            },
        )
    if selection := outcome.provenance.get("archive_selection"):
        metrics["archive_selection"] = Metric(
            method="casp_search",
            method_version=BROAD_DISTANCE_RANK_POLICY,
            units="status",
            value=selection,
        )
    metrics["anchor_positions"] = Metric(
        method="casp_search",
        method_version=SEARCH_VERSION,
        units="count",
        value=(
            len(anchor_fit["positions"])
            if anchor_fit is not None
            and anchor_fit.get("selected_source_rmsd_angstrom") is not None
            else 0
        ),
    )
    if automatic_preparation:
        publish_guidance("casp_validate_structure", outcome.evaluations)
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

    policies = {
        CASP_VERSION: "casp-population-local-v1",
        CASP_PARALLEL_VERSION: "casp-population-local-v1",
        CASP_ANCHORED_VERSION: "casp-hybrid-optional-anchors-v1",
        CASP_COMPACT_VERSION: COMPACT_PIVOT_POLICY,
        CASP_GEOMETRY_VERSION: PAIR_GEOMETRY_POLICY,
        CASP_EMBEDDING_VERSION: PAIR_SEED_POLICY,
        CASP_BRIDGE_VERSION: PAIR_BRIDGE_POLICY,
        CASP_DISTANCE_RANK_VERSION: BROAD_DISTANCE_RANK_POLICY,
        CASP_PREPARED_GUIDANCE_VERSION: _PREPARED_GUIDANCE_POLICY,
        CASP_REQUIRED_GUIDANCE_VERSION: "casp-required-hybrid-guidance-v1",
        CASP_AUTOMATIC_VERSION: _AUTOMATIC_GUIDANCE_POLICY,
        CASP_CONSENSUS_VERSION: _AUTOMATIC_GUIDANCE_POLICY,
    }
    version_algorithms = {
        CASP_ANCHORED_VERSION: HYBRID_ID,
        CASP_COMPACT_VERSION: CLASSICAL_ID,
        CASP_GEOMETRY_VERSION: HYBRID_ID,
        CASP_EMBEDDING_VERSION: HYBRID_ID,
        CASP_BRIDGE_VERSION: HYBRID_ID,
        CASP_DISTANCE_RANK_VERSION: HYBRID_ID,
        CASP_PREPARED_GUIDANCE_VERSION: HYBRID_ID,
        CASP_REQUIRED_GUIDANCE_VERSION: HYBRID_ID,
        CASP_AUTOMATIC_VERSION: HYBRID_ID,
        CASP_CONSENSUS_VERSION: HYBRID_ID,
    }
    if version not in policies or version_algorithms.get(version, algorithm_id) != algorithm_id:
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
                **(
                    {"guidance_policy": _AUTOMATIC_GUIDANCE_POLICY}
                    if version in (CASP_AUTOMATIC_VERSION, CASP_CONSENSUS_VERSION)
                    else {"guidance_policy": GUIDE_POLICY}
                    if algorithm_id == HYBRID_ID
                    else {}
                ),
                **(
                    {"coordinate_build": "affine-prefix-fp64-v1"} if version != CASP_VERSION else {}
                ),
                **(
                    {"anchor_fit": ANCHOR_FIT_VERSION, "anchor_guidance": ANCHOR_GUIDE_POLICY}
                    if version
                    in (CASP_ANCHORED_VERSION, CASP_GEOMETRY_VERSION, *_EMBEDDING_VERSIONS)
                    and version not in (CASP_AUTOMATIC_VERSION, CASP_CONSENSUS_VERSION)
                    else {}
                ),
                **({"local_move": COMPACT_PIVOT_POLICY} if version == CASP_COMPACT_VERSION else {}),
                **(
                    {"pair_geometry": PAIR_GEOMETRY_POLICY}
                    if version in (CASP_GEOMETRY_VERSION, *_EMBEDDING_VERSIONS)
                    else {}
                ),
                **({"pair_embedding": PAIR_SEED_POLICY} if version in _EMBEDDING_VERSIONS else {}),
                **({"peptide_repair": PAIR_BRIDGE_POLICY} if version in _BRIDGE_VERSIONS else {}),
                **(
                    {"archive_selection": BROAD_DISTANCE_RANK_POLICY}
                    if version in _DISTANCE_RANK_VERSIONS
                    else {}
                ),
            },
        },
    )
    return InstalledSolver(
        algorithm_id=algorithm_id,
        implementation_version=version,
        parameter_schema_version={
            CASP_ANCHORED_VERSION: "casp-hybrid-anchor-controls-v1",
            CASP_GEOMETRY_VERSION: "casp-hybrid-geometry-controls-v1",
            CASP_EMBEDDING_VERSION: "casp-hybrid-geometry-controls-v1",
            CASP_BRIDGE_VERSION: "casp-hybrid-bridge-controls-v1",
            CASP_DISTANCE_RANK_VERSION: "casp-hybrid-distance-rank-controls-v1",
            CASP_PREPARED_GUIDANCE_VERSION: "casp-hybrid-prepared-guidance-controls-v1",
            CASP_REQUIRED_GUIDANCE_VERSION: "casp-hybrid-prepared-guidance-controls-v1",
            CASP_AUTOMATIC_VERSION: "casp-hybrid-prepared-guidance-controls-v1",
            CASP_CONSENSUS_VERSION: "casp-hybrid-prepared-guidance-controls-v1",
        }.get(version, "casp-assembly-controls-v1"),
        default_policy_version=policies[version],
        science=science,
        parameter_model={
            CASP_ANCHORED_VERSION: CaspAnchoredConfig,
            CASP_GEOMETRY_VERSION: CaspGeometryConfig,
            CASP_EMBEDDING_VERSION: CaspGeometryConfig,
            CASP_BRIDGE_VERSION: CaspBridgeConfig,
            CASP_DISTANCE_RANK_VERSION: CaspDistanceRankConfig,
            CASP_PREPARED_GUIDANCE_VERSION: CaspPreparedGuidanceConfig,
            CASP_REQUIRED_GUIDANCE_VERSION: CaspPreparedGuidanceConfig,
            CASP_AUTOMATIC_VERSION: CaspAutomaticConfig,
            CASP_CONSENSUS_VERSION: CaspConsensusConfig,
        }.get(version, CaspConfig),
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
