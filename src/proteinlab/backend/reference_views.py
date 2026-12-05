"""Read and compare saved exact-sequence references without requesting a provider."""

from collections import defaultdict
from pathlib import Path
from uuid import UUID

from proteinlab.backend.artifacts import ArtifactUnavailable
from proteinlab.backend.models import Run, RunStatus
from proteinlab.backend.reference_store import (
    ReferencePrediction,
    enqueue_reference,
    reference_artifacts,
    reference_for_sequence,
    verified_reference_bytes,
)
from proteinlab.backend.run_analysis import heavy_layout, read_artifact
from proteinlab.backend.runs import Runs, missing
from proteinlab.backend.schemas import (
    ApiProblem,
    AtomicBondView,
    ReferenceArtifactView,
    ReferenceAtomView,
    ReferenceComparisonView,
    ReferenceModelView,
    ReferenceResidueView,
    ReferenceSuperpositionView,
    RunReferenceView,
    StructureStage,
)
from proteinlab.engine.backbone_io import BACKBONE_LAYOUT, read_mmcif_sites, read_pdb_sites
from proteinlab.engine.chemistry import residue
from proteinlab.engine.contracts import ArtifactKind, Representation
from proteinlab.engine.hybrid_solver import STRUCTURE_SCHEMAS
from proteinlab.engine.reference_structure import MAX_REFERENCE_RESIDUES
from proteinlab.engine.structural_metrics import compare_ca

RETRYABLE = {"provider_unavailable", "provider_invalid_result"}


def eligible_run(run: Run) -> bool:
    return (
        run.status == RunStatus.COMPLETED
        and run.result is not None
        and run.result.representation == Representation.BACKBONE
        and run.snapshot["algorithm_id"] in ("sa", "ga", "remc", "hybrid")
    )


def request_reference(runs: Runs, run_id: UUID, retry: bool) -> None:
    with runs.sessions.begin() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise missing("run")
        if eligible_run(run):
            enqueue_reference(session, run.snapshot["sequence"], retry=retry)


def reference_bonds(residues: list[ReferenceResidueView]) -> list[AtomicBondView]:
    """Connect present CCD atoms and sequential peptide bonds in flattened atom order."""
    result = []
    offset = 0
    previous_carbon = None
    for site in residues:
        indices = {atom.name: offset + index for index, atom in enumerate(site.atoms)}
        if previous_carbon is not None:
            result.append(
                AtomicBondView(
                    first=previous_carbon, second=indices["N"], order="SING", aromatic=False
                )
            )
        for bond in residue(site.code).bonds:
            if bond.atom_1 in indices and bond.atom_2 in indices:
                first, second = sorted((indices[bond.atom_1], indices[bond.atom_2]))
                result.append(
                    AtomicBondView(
                        first=first, second=second, order=bond.order, aromatic=bond.aromatic
                    )
                )
        previous_carbon = indices["C"]
        offset += len(site.atoms)
    return result


def provider_model(runs: Runs, prediction: ReferencePrediction) -> ReferenceModelView:
    stored = prediction.structure
    metadata = prediction.provenance
    structure = next((item for item in prediction.artifacts if item.kind == "structure"), None)
    if structure is None or stored is None or metadata is None:
        raise ArtifactUnavailable("The ready reference is missing its structure")
    storage = reference_artifacts(runs.artifacts)
    content = verified_reference_bytes(storage, structure)
    if any(not storage.verify(item) for item in prediction.artifacts if item.id != structure.id):
        raise ArtifactUnavailable("The ready reference is missing a source artifact")
    by_residue = defaultdict(list)
    for atom in stored["atoms"]:
        by_residue[atom["residue_index"]].append(
            ReferenceAtomView(
                name=atom["atom_name"], element=atom["element"], xyz_angstrom=atom["xyz_angstrom"]
            )
        )
    residues = [
        ReferenceResidueView(
            index=site["residue_index"] - 1,
            number=site["auth_seq_id"],
            insertion_code=site["insertion_code"],
            code=prediction.sequence[site["residue_index"] - 1],
            component_id=site["residue_name"],
            atoms=by_residue[site["residue_index"]],
        )
        for site in stored["residues"]
    ]
    return ReferenceModelView(
        id=prediction.id,
        identity=prediction.identity,
        policy_version=prediction.policy_version,
        sequence=prediction.sequence,
        **metadata,
        retrieved_at=prediction.retrieved_at,
        format="pdb" if structure.filename.lower().endswith(".pdb") else "mmcif",
        structure_text=content.decode("utf-8"),
        structure_sha256=structure.sha256,
        chain_id=stored["chain_id"],
        residues=residues,
        atomic_bonds=reference_bonds(residues),
        ca_plddt=stored["ca_plddt"],
        pae_angstrom=stored["pae_angstrom"],
        confidence_source=stored["confidence_source"],
        artifacts=[ReferenceArtifactView.model_validate(item) for item in prediction.artifacts],
    )


def compare_reference(
    runs: Runs,
    run: Run,
    stage: StructureStage,
    model: ReferenceModelView,
    usalign_executable: Path | None,
) -> ReferenceComparisonView | None:
    if stage != "backbone" and run.snapshot["algorithm_id"] != "hybrid":
        return None
    sequence = run.snapshot["sequence"]
    pdb_schema, cif_schema = STRUCTURE_SCHEMAS[stage]
    sources = {
        item.format: item
        for item in run.result.artifacts
        if item.kind == ArtifactKind.STRUCTURE
        and (item.format, item.schema_version) in (("pdb", pdb_schema), ("mmcif", cif_schema))
    }
    artifact = sources.get("mmcif", sources.get("pdb"))
    if artifact is None:
        return None
    layout = (
        heavy_layout(sequence)
        if stage in ("reconstructed", "refined")
        else (BACKBONE_LAYOUT,) * len(sequence)
    )
    try:
        content = read_artifact(runs, artifact)
        indices = [
            next(index for index, atom in enumerate(site) if atom[0] == "CA") for site in layout
        ]
        if artifact.format == "mmcif":
            coordinates = read_mmcif_sites(content, sequence, layout)
            start = 0
            model_ca = []
            for site, index in zip(layout, indices, strict=True):
                model_ca.append(coordinates[start + index])
                start += len(site)
        else:
            positions = read_pdb_sites(content, sequence, layout)
            model_ca = [site[index] for site, index in zip(positions, indices, strict=True)]
        reference_ca = [
            next(atom.xyz_angstrom for atom in site.atoms if atom.name == "CA")
            for site in model.residues
        ]
        result = compare_ca(
            sequence, model.sequence, model_ca, reference_ca, usalign_executable=usalign_executable
        )
    except (ArtifactUnavailable, ValueError, StopIteration):
        return None
    superposition = result.superposition
    return ReferenceComparisonView(
        stage=stage,
        model_structure_sha256=artifact.sha256,
        model_coordinate_format=artifact.format,
        method_version=result.method_version,
        correspondence=result.correspondence,
        superposition=ReferenceSuperpositionView(
            rmsd_angstrom=superposition.rmsd_angstrom,
            rotation=superposition.rotation.tolist(),
            translation_angstrom=superposition.translation_angstrom.tolist(),
        )
        if superposition is not None
        else None,
        lddt_ca=result.lddt_ca,
        contacts_ca=result.contacts_ca,
        tm_score=result.tm_score,
        tm_score_unavailable=result.tm_score_unavailable,
    )


def get_reference(
    runs: Runs, run_id: UUID, stage: StructureStage, usalign_executable: Path | None
) -> RunReferenceView:
    with runs.sessions() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise missing("run")
        sequence = run.snapshot["sequence"]
        if len(sequence) > MAX_REFERENCE_RESIDUES:
            return RunReferenceView(run_id=run_id, status="unavailable", reason="sequence_limit")
        if run.status in (RunStatus.QUEUED, RunStatus.RUNNING):
            return RunReferenceView(run_id=run_id, status="pending", reason="classical_run_pending")
        if not eligible_run(run):
            return RunReferenceView(
                run_id=run_id, status="unavailable", reason="classical_run_unavailable"
            )
        prediction = reference_for_sequence(session, sequence)
        if prediction is None:
            return RunReferenceView(run_id=run_id, status="not_requested")
        if prediction.status != "ready":
            return RunReferenceView(
                run_id=run_id,
                status=prediction.status,
                reason=prediction.failure_code,
                retryable=prediction.failure_code in RETRYABLE,
            )
    try:
        model = provider_model(runs, prediction)
    except (ArtifactUnavailable, ValueError, KeyError):
        return RunReferenceView(run_id=run_id, status="unavailable", reason="artifact_unavailable")
    comparison = compare_reference(runs, run, stage, model, usalign_executable)
    return RunReferenceView(
        run_id=run_id,
        status="ready",
        reason=None if comparison is not None else "comparison_unavailable",
        reference=model,
        comparison=comparison,
    )


def download_reference(runs: Runs, run_id: UUID, artifact_id: UUID) -> tuple[bytes, str, str]:
    with runs.sessions() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise missing("run")
        prediction = (
            reference_for_sequence(session, run.snapshot["sequence"]) if eligible_run(run) else None
        )
        artifact = (
            next(
                (item for item in prediction.artifacts if item.id == artifact_id),
                None,
            )
            if prediction is not None and prediction.status == "ready"
            else None
        )
        if artifact is None:
            raise missing("artifact")
        try:
            content = verified_reference_bytes(reference_artifacts(runs.artifacts), artifact)
        except ArtifactUnavailable:
            raise ApiProblem(
                410, "artifact_unavailable", "The source artifact is unavailable"
            ) from None
        return content, artifact.filename, artifact.media_type
