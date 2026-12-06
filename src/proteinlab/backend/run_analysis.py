"""Read-only analysis of a completed run's verified backbone and optimizer artifacts."""

import json
from dataclasses import asdict
from uuid import UUID

import numpy as np
from pydantic import ConfigDict, TypeAdapter

from proteinlab.backend.artifacts import ArtifactUnavailable
from proteinlab.backend.models import Artifact, Run, RunStatus
from proteinlab.backend.runs import Runs, missing
from proteinlab.backend.schemas import (
    AnalysisSourceView,
    AnnealingTracePointView,
    ApiProblem,
    ArtifactView,
    AtomicBondView,
    AtomicStericAuditView,
    BackboneContactView,
    BackboneHydrogenBondView,
    GeneticTracePointView,
    GeometryReportView,
    HybridAnalysisView,
    HybridModelView,
    RamachandranView,
    ReplicaExchangeTracePointView,
    ReplicaTraversalView,
    RunAnalysisView,
    RunAtomView,
    RunResidueView,
    StructureStage,
)
from proteinlab.engine import chemistry, diagnostics, ramachandran
from proteinlab.engine.atomic import atomic_sites, audit_atomic_sterics
from proteinlab.engine.backbone_io import (
    BACKBONE_LAYOUT,
    read_mmcif_backbone,
    read_mmcif_sites,
    read_pdb_sites,
)
from proteinlab.engine.casp.solver import CASP_IDS, CASP_REFINED_SCHEMAS, CASP_SUMMARY_SCHEMA
from proteinlab.engine.contracts import ArtifactKind, Representation, RunSnapshot
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.ga_solver import GA_SUMMARY_SCHEMA
from proteinlab.engine.geometry import (
    CHAIN_ID,
    extract_torsions,
    optional_degrees,
)
from proteinlab.engine.hybrid_solver import HYBRID_SUMMARY_SCHEMA, STRUCTURE_SCHEMAS
from proteinlab.engine.remc_solver import REMC_SUMMARY_SCHEMA
from proteinlab.engine.sa_solver import SA_SUMMARY_SCHEMA

MAX_ANALYSIS_ARTIFACT_BYTES = 512 * 1024
ANNEALING_TRACE_ADAPTER = TypeAdapter(list[AnnealingTracePointView])
GENETIC_TRACE_ADAPTER = TypeAdapter(list[GeneticTracePointView])
REPLICA_EXCHANGE_SUMMARY_ADAPTER = TypeAdapter(
    tuple[list[ReplicaExchangeTracePointView], list[float], list[ReplicaTraversalView]],
    config=ConfigDict(allow_inf_nan=False),
)


def read_artifact(runs: Runs, artifact: Artifact) -> str:
    if artifact.size_bytes > MAX_ANALYSIS_ARTIFACT_BYTES:
        raise ArtifactUnavailable("Artifact exceeds the local backbone analysis size limit")
    with runs.artifacts.open_verified(artifact) as content:
        return content.read().decode("utf-8")


def run_analysis(runs: Runs, run_id: UUID, stage: StructureStage = "backbone") -> RunAnalysisView:
    with runs.sessions() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise missing("run")
        if (
            run.status != RunStatus.COMPLETED
            or run.result is None
            or run.result.representation != Representation.BACKBONE
        ):
            raise ApiProblem(
                409, "analysis_unavailable", "No completed backbone analysis is available"
            )
        snapshot = RunSnapshot.model_validate(run.snapshot)
        fingerprint = run.fingerprint
        artifacts = {
            (artifact.kind, artifact.format, artifact.schema_version): artifact
            for artifact in run.result.artifacts
        }
    models = {}
    casp = snapshot.algorithm_id in CASP_IDS
    stage_schemas = (
        {"backbone": STRUCTURE_SCHEMAS["backbone"], "refined": CASP_REFINED_SCHEMAS}
        if casp
        else STRUCTURE_SCHEMAS
    )
    for name, (pdb_schema, mmcif_schema) in stage_schemas.items():
        pdb = artifacts.get((ArtifactKind.STRUCTURE, "pdb", pdb_schema))
        mmcif = artifacts.get((ArtifactKind.STRUCTURE, "mmcif", mmcif_schema))
        if pdb is not None:
            models[name] = (pdb, mmcif)
    if stage == "backbone" and stage not in models:
        raise ApiProblem(
            409, "analysis_unavailable", "No supported saved backbone PDB is available"
        )
    if stage not in models or (
        stage != "backbone" and not (casp or snapshot.algorithm_id == "hybrid")
    ):
        raise ApiProblem(
            409, "structure_stage_unavailable", "The selected saved structure stage is unavailable"
        )
    pdb_artifact, selected_mmcif = models[stage]
    heavy = stage in ("reconstructed", "refined")
    mmcif_artifact = (
        models.get("backbone", (None, None))[1] if heavy and not casp else selected_mmcif
    )
    summary_schema = {
        "sa": SA_SUMMARY_SCHEMA,
        "ga": GA_SUMMARY_SCHEMA,
        "remc": REMC_SUMMARY_SCHEMA,
        "hybrid": HYBRID_SUMMARY_SCHEMA,
        **dict.fromkeys(CASP_IDS, CASP_SUMMARY_SCHEMA),
    }.get(snapshot.algorithm_id)
    summary_artifact = artifacts.get((ArtifactKind.METRICS, "json", summary_schema))
    summary = read_summary(runs, summary_artifact, fingerprint)
    hybrid = None
    if snapshot.algorithm_id == "hybrid":
        try:
            hybrid = HybridAnalysisView.model_validate(
                {
                    **summary,
                    "models": [
                        HybridModelView(
                            stage=name,
                            representation=(
                                "heavy_atom" if name in ("reconstructed", "refined") else "backbone"
                            ),
                            pdb=ArtifactView.model_validate(pdb),
                            mmcif=ArtifactView.model_validate(mmcif) if mmcif is not None else None,
                        )
                        for name, (pdb, mmcif) in models.items()
                    ],
                }
            )
        except ValueError:
            pass
        if hybrid is not None and hybrid.atomic is not None:
            read_legacy_hard_sterics(runs, snapshot.sequence, hybrid, models)
    try:
        return describe_run(runs, snapshot, stage, pdb_artifact, mmcif_artifact, summary, hybrid)
    except (ArtifactUnavailable, ValueError, FloatingPointError):
        raise ApiProblem(
            410, "artifact_unavailable", "The saved structure is unavailable or inconsistent"
        ) from None


def read_summary(runs: Runs, artifact: Artifact | None, fingerprint: str) -> dict:
    if artifact is None:
        return {}
    try:
        summary = json.loads(read_artifact(runs, artifact))
    except (ArtifactUnavailable, ValueError):
        return {}
    return (
        summary
        if isinstance(summary, dict) and summary.get("snapshot_fingerprint") == fingerprint
        else {}
    )


def heavy_layout(sequence: str) -> tuple[tuple[tuple[str, str], ...], ...]:
    grouped_atoms = [[] for _ in sequence]
    for atom in atomic_sites(sequence):
        grouped_atoms[atom.residue_index].append((atom.name, atom.element))
    return tuple(tuple(atoms) for atoms in grouped_atoms)


def read_legacy_hard_sterics(
    runs: Runs,
    sequence: str,
    hybrid: HybridAnalysisView,
    models: dict[StructureStage, tuple[Artifact, Artifact | None]],
) -> None:
    """Audit older heavy outputs from verified bytes without rewriting saved history."""
    assert hybrid.atomic is not None
    for stage, model in (
        ("reconstructed", hybrid.atomic.reconstructed),
        ("refined", hybrid.atomic.refined),
    ):
        if model.audit.hard_sterics is not None or stage not in models:
            continue
        _, artifact = models[stage]
        if artifact is None:
            continue
        try:
            coordinates = read_mmcif_sites(
                read_artifact(runs, artifact), sequence, heavy_layout(sequence)
            )
        except (ArtifactUnavailable, ValueError):
            continue
        measured = asdict(audit_atomic_sterics(sequence, coordinates))
        model.audit.hard_sterics = AtomicStericAuditView.model_validate(measured)


def describe_run(
    runs: Runs,
    snapshot: RunSnapshot,
    stage: StructureStage,
    pdb_artifact: Artifact,
    mmcif_artifact: Artifact | None,
    summary: dict,
    hybrid: HybridAnalysisView | None,
) -> RunAnalysisView:
    sequence = snapshot.sequence
    pdb = read_artifact(runs, pdb_artifact)
    heavy = stage in ("reconstructed", "refined")
    casp = snapshot.algorithm_id in CASP_IDS
    if heavy:
        layout = heavy_layout(sequence)
    else:
        layout = (BACKBONE_LAYOUT,) * len(sequence)
    displayed = read_pdb_sites(pdb, sequence, layout)
    if any(atoms[:4] != BACKBONE_LAYOUT for atoms in layout):
        raise ValueError("Saved structure layout does not preserve backbone atoms")
    displayed_backbone = np.asarray([positions[:4] for positions in displayed])
    atomic_bonds = None
    if heavy:
        if casp:
            atomic_bonds = TypeAdapter(list[AtomicBondView]).validate_python(
                summary.get("refinement", {}).get("bonds")
            )
        elif hybrid is not None and hybrid.atomic is not None:
            atomic_bonds = hybrid.atomic.bonds
        else:
            raise ValueError("The saved heavy-atom covalent graph is unavailable")
        atom_count = sum(len(atoms) for atoms in layout)
        pairs = {(bond.first, bond.second) for bond in atomic_bonds}
        if len(pairs) != len(atomic_bonds) or any(
            not 0 <= first < second < atom_count for first, second in pairs
        ):
            raise ValueError("Saved covalent pairs do not match the atom map")
    coordinates = displayed_backbone
    if mmcif_artifact is not None:
        cif = read_artifact(runs, mmcif_artifact)
        if casp and heavy:
            all_atoms = read_mmcif_sites(cif, sequence, layout)
            starts = np.cumsum([0, *(len(site) for site in layout[:-1])])
            coordinates = np.asarray(all_atoms)[starts[:, None] + np.arange(4)]
        else:
            coordinates = read_mmcif_backbone(cif, sequence)
        # The two formats are rounded independently to three and six decimal places.
        if np.max(np.abs(coordinates - displayed_backbone)) > 0.000501:
            raise ValueError("Saved backbone coordinates differ beyond export precision")
    torsions = extract_torsions(coordinates)
    unavailable = {
        "per_residue_energy": "This score has no saved per-residue attribution.",
        "secondary_structure": "No secondary-structure assignment was calculated.",
        "all_atom_validation": (
            "The saved heavy-atom model uses implicit hydrogens."
            if heavy
            else "The saved output contains backbone atoms only."
        ),
    }
    contour_version = snapshot.science.datasets.get("top8000_contours")
    if contour_version == ramachandran.reference_version():
        contours = ramachandran.observe_torsions(sequence, torsions)
    else:
        contours = (None,) * len(sequence)
        contour_version = None
        unavailable["ramachandran"] = "The source-matched contour reference is unavailable."
    chemistry_matches = snapshot.science.chemistry == chemistry.dataset_version("chemistry")
    if not chemistry_matches:
        unavailable["hydropathy"] = "The source-matched hydropathy reference is unavailable."

    _, parameters_sha = score_parameters()
    if snapshot.science.datasets.get("score_parameters") == parameters_sha:
        with np.errstate(divide="raise", invalid="raise"):
            exposure = diagnostics.backbone_exposure(coordinates).tolist()
            hydrogen_bonds = [
                BackboneHydrogenBondView.model_validate(bond)
                for bond in diagnostics.backbone_hydrogen_bonds(sequence, coordinates)
            ]
    else:
        exposure = [None] * len(sequence)
        hydrogen_bonds = None
        parameters_sha = None
        unavailable["exposure"] = "The source-matched solvent surface parameters are unavailable."
        unavailable["hydrogen_bonds"] = (
            "The source-matched hydrogen-bond parameters are unavailable."
        )

    trace = genetic_trace = None
    replica_exchange_trace = replica_temperatures = replica_traversals = None
    try:
        if snapshot.algorithm_id == "sa" or casp:
            trace = ANNEALING_TRACE_ADAPTER.validate_python(summary["trace"])
        elif snapshot.algorithm_id == "ga":
            genetic_trace = GENETIC_TRACE_ADAPTER.validate_python(summary["trace"])
        elif snapshot.algorithm_id == "remc":
            replica_exchange_trace, replica_temperatures, replica_traversals = (
                REPLICA_EXCHANGE_SUMMARY_ADAPTER.validate_python(
                    (summary["trace"], summary["temperatures"], summary["traversals"])
                )
            )
    except (KeyError, ValueError):
        pass
    if (
        trace is None
        and genetic_trace is None
        and replica_exchange_trace is None
        and hybrid is None
    ):
        unavailable["trace"] = "No verified optimizer trace is available."
    try:
        if stage in ("ga", "remc"):
            report = summary["intermediate_backbone_geometry"][stage]
        else:
            field = "initial_backbone_geometry" if stage == "initial" else "fixed_backbone_geometry"
            report = summary[field]
        validation = GeometryReportView.model_validate(report)
    except (KeyError, ValueError):
        validation = None
        unavailable["validation"] = "No verified full-precision geometry report is available."

    sites = []
    for index, code in enumerate(sequence):
        template = chemistry.residue(code)
        contour = contours[index]
        sites.append(
            RunResidueView(
                index=index,
                number=index + 1,
                chain_id=CHAIN_ID,
                code=code,
                component_id=template.component_id,
                phi_deg=optional_degrees(torsions.phi[index]),
                psi_deg=optional_degrees(torsions.psi[index]),
                omega_deg=optional_degrees(torsions.omega[index]),
                ramachandran=RamachandranView.model_validate(contour)
                if contour is not None
                else None,
                atoms=[
                    RunAtomView(name=name, element=element, xyz_angstrom=position.tolist())
                    for (name, element), position in zip(
                        layout[index], displayed[index], strict=True
                    )
                ],
                exposure_angstrom2=exposure[index],
                hydropathy=template.hydropathy if chemistry_matches else None,
            )
        )
    alpha_carbons = coordinates[:, 1]
    return RunAnalysisView(
        run_id=pdb_artifact.run_id,
        sequence=sequence,
        representation="heavy_atom" if heavy else "backbone",
        model_stage=stage,
        format="pdb",
        pdb=pdb,
        residues=sites,
        validation=validation,
        trace=trace,
        genetic_trace=genetic_trace,
        replica_exchange_trace=replica_exchange_trace,
        replica_temperatures=replica_temperatures,
        replica_traversals=replica_traversals,
        hybrid=hybrid,
        atomic_bonds=atomic_bonds,
        radius_of_gyration_angstrom=diagnostics.alpha_carbon_radius_of_gyration(alpha_carbons),
        contacts=[
            BackboneContactView.model_validate(contact)
            for contact in diagnostics.alpha_carbon_contacts(alpha_carbons)
        ],
        hydrogen_bonds=hydrogen_bonds,
        source=AnalysisSourceView(
            method_version=diagnostics.METHOD_VERSION,
            structure_artifact_id=pdb_artifact.id,
            structure_sha256=pdb_artifact.sha256,
            analysis_sha256=(mmcif_artifact or pdb_artifact).sha256,
            analysis_coordinate_format="mmcif" if mmcif_artifact is not None else "pdb",
            chemistry_version=snapshot.science.chemistry,
            geometry_version=snapshot.science.geometry,
            ramachandran_version=contour_version,
            hydropathy_scale=chemistry.HYDROPATHY_SCALE if chemistry_matches else None,
            contact_cutoff_angstrom=diagnostics.CONTACT_CUTOFF_ANGSTROM,
            min_sequence_separation=diagnostics.MIN_SEQUENCE_SEPARATION,
            score_parameters_sha256=parameters_sha,
            unavailable=unavailable,
        ),
    )
