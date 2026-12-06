"""Expose complete native engine outputs through the canonical backbone result contract."""

from dataclasses import dataclass, field
from io import StringIO
from time import monotonic

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionException
from numpy.typing import NDArray

from proteinlab.engine.backbone_io import BACKBONE_LAYOUT, MAX_ANALYSIS_RESIDUES
from proteinlab.engine.backbone_result import MMCIF_SCHEMA, PDB_SCHEMA
from proteinlab.engine.chemistry import residue
from proteinlab.engine.contracts import (
    ArtifactKind,
    ArtifactOutput,
    Metric,
    Objective,
    Representation,
    RunSnapshot,
    SolverResult,
)
from proteinlab.engine.geometry import CHAIN_ID, ResidueIdentity, extract_torsions
from proteinlab.engine.structure import export_backbone_mmcif, export_backbone_pdb

NATIVE_PDB_SCHEMA = "native-engine-pdb-v1"
NATIVE_ENGINE_IDS = frozenset(("rosetta", "quark", "rosetta-cm"))
NATIVE_EVALUATIONS = "native_score_evaluations"


@dataclass(frozen=True)
class NativePrediction:
    pdb: bytes
    objective: Objective | None = None
    metrics: dict[str, Metric] = field(default_factory=dict)
    evaluations: int = 0


def read_native_backbone(content: bytes, sequence: str) -> NDArray[np.float64]:
    """Read one complete chain in sequence order, retaining the native PDB precision."""
    if not 1 <= len(sequence) <= MAX_ANALYSIS_RESIDUES:
        raise ValueError("Native structure is outside the backbone analysis size limit")
    try:
        parser = PDBParser(PERMISSIVE=False, QUIET=True)
        structure = parser.get_structure("native", StringIO(content.decode("ascii")))
    except (PDBConstructionException, IndexError) as error:
        raise ValueError("Invalid native PDB structure") from error
    models = list(structure.get_models())
    if len(models) != 1 or len(models[0]) != 1:
        raise ValueError("A native prediction must contain one model and one chain")
    chain = next(models[0].get_chains())
    if len(chain) != len(sequence):
        raise ValueError("Native structure length differs from the requested sequence")

    positions = []
    start_number = next(chain.get_residues()).id[1]
    for index, (site, code) in enumerate(zip(chain, sequence, strict=True)):
        if (
            site.id != (" ", start_number + index, " ")
            or site.resname != residue(code).component_id
        ):
            raise ValueError("Native residue mapping differs from the requested sequence")
        atoms = []
        for name, element in BACKBONE_LAYOUT:
            atom = site.child_dict.get(name)
            if atom is None or atom.element != element or atom.is_disordered():
                raise ValueError(f"Invalid native atom {name} at residue {index + 1}")
            atoms.append(atom.coord)
        positions.append(atoms)

    coordinates = np.round(np.asarray(positions, dtype=np.float64), decimals=3)
    if not np.isfinite(coordinates).all():
        raise ValueError("Native backbone coordinates must be finite")
    extract_torsions(coordinates)
    return coordinates


def native_result(snapshot: RunSnapshot, prediction: NativePrediction) -> SolverResult:
    started = monotonic()
    sequence = snapshot.sequence
    coordinates = read_native_backbone(prediction.pdb, sequence)
    sites = tuple(
        ResidueIdentity(index, index + 1, CHAIN_ID, code, residue(code).component_id)
        for index, code in enumerate(sequence)
    )
    pdb = export_backbone_pdb(sites, coordinates, "NATIVE PREDICTION BACKBONE")
    mmcif = export_backbone_mmcif(sites, coordinates, "Native prediction backbone")
    structures = (
        ("pdb", PDB_SCHEMA, pdb.encode("ascii")),
        ("mmcif", MMCIF_SCHEMA, mmcif.encode("ascii")),
        ("pdb", NATIVE_PDB_SCHEMA, prediction.pdb),
    )
    evaluations = prediction.evaluations or None
    return SolverResult(
        representation=Representation.BACKBONE,
        evaluations=prediction.evaluations,
        termination="completed",
        objective=prediction.objective,
        metrics={
            **prediction.metrics,
            "result_preparation_elapsed": Metric(
                method="native_structure_export",
                method_version=snapshot.implementation_version,
                units="ms",
                value=round((monotonic() - started) * 1000),
            ),
            NATIVE_EVALUATIONS: Metric(
                method=NATIVE_EVALUATIONS,
                method_version=snapshot.implementation_version,
                units="count",
                value=evaluations,
                unavailable_reason="The native engine did not report a score evaluation count."
                if evaluations is None
                else None,
            ),
        },
        artifacts=tuple(
            ArtifactOutput(
                kind=ArtifactKind.STRUCTURE, format=format, schema_version=schema, content=content
            )
            for format, schema, content in structures
        ),
    )
