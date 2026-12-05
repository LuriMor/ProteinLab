"""The shared scientific identity and publication formats for backbone solvers."""

from dataclasses import asdict
from json import dumps

from proteinlab.engine.chemistry import dataset_version
from proteinlab.engine.contracts import ArtifactKind, ArtifactOutput, ScientificVersions
from proteinlab.engine.energy_data import SCORE_VERSION, score_data
from proteinlab.engine.geometry import BackboneModel
from proteinlab.engine.structure import export_mmcif, export_pdb, validate_geometry

PDB_SCHEMA = "fixed-backbone-pdb-v1"
MMCIF_SCHEMA = "fixed-backbone-mmcif-v1"


def backbone_science() -> ScientificVersions:
    score = score_data()
    return ScientificVersions(
        chemistry=dataset_version("chemistry"),
        geometry=dataset_version("geometry"),
        score=SCORE_VERSION,
        datasets={"top8000_contours": dataset_version("ramachandran"), **score.dataset_versions},
    )


def backbone_artifacts(
    model: BackboneModel, summary: dict, summary_schema: str
) -> tuple[ArtifactOutput, ...]:
    geometry = validate_geometry(model)
    summary = {**summary, "fixed_backbone_geometry": {**asdict(geometry), "valid": geometry.valid}}
    return (
        ArtifactOutput(
            kind=ArtifactKind.STRUCTURE,
            format="pdb",
            schema_version=PDB_SCHEMA,
            content=export_pdb(model, optimized=True).encode(),
        ),
        ArtifactOutput(
            kind=ArtifactKind.STRUCTURE,
            format="mmcif",
            schema_version=MMCIF_SCHEMA,
            content=export_mmcif(model, optimized=True).encode(),
        ),
        ArtifactOutput(
            kind=ArtifactKind.METRICS,
            format="json",
            schema_version=summary_schema,
            content=dumps(summary, allow_nan=False, sort_keys=True).encode(),
        ),
    )
