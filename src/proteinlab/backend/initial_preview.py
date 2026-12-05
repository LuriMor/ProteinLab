"""Create initial preview geometry independently from run storage and optimization."""

from collections.abc import Iterable
from functools import cache
from typing import Literal

from proteinlab.backend.schemas import (
    AtomicBondView,
    GeometryReportView,
    PreviewResidueView,
    PreviewView,
    RamachandranView,
    RunAtomView,
)
from proteinlab.engine import ramachandran
from proteinlab.engine.atomic import (
    ATOMIC_VERSION,
    ProlineClosureError,
    export_atomic_pdb,
    load_rotamer_library,
    reconstruct_atomic,
)
from proteinlab.engine.geometry import (
    BACKBONE_ATOMS,
    BACKBONE_ELEMENTS,
    build_backbone,
    optional_degrees,
)
from proteinlab.engine.moves import seed_trans_proline
from proteinlab.engine.structure import export_pdb, validate_geometry

preview_rotamers = cache(load_rotamer_library)


def _atom(name: str, element: str, position: Iterable[float]) -> RunAtomView:
    return RunAtomView(
        name=name,
        element=element,
        xyz_angstrom=[float(f"{coordinate:.3f}") for coordinate in position],
    )


def create_initial_preview(
    sequence: str, requested: Literal["backbone", "heavy_atom"]
) -> PreviewView:
    model = build_backbone(sequence)
    atomic = None
    unavailable = None
    if requested == "heavy_atom":
        if "P" in sequence:
            model = build_backbone(sequence, seed_trans_proline(sequence, model.torsions))
        try:
            atomic = reconstruct_atomic(model, preview_rotamers())
        except ProlineClosureError:
            unavailable = "proline_ring_closure"

    if atomic is None:
        pdb = export_pdb(model)
        atoms = [
            [
                _atom(name, element, position)
                for name, element, position in zip(
                    BACKBONE_ATOMS,
                    BACKBONE_ELEMENTS,
                    residue_coordinates,
                    strict=True,
                )
            ]
            for residue_coordinates in model.coordinates
        ]
        bonds = None
    else:
        pdb = export_atomic_pdb(atomic)
        atoms = [[] for _ in sequence]
        for site, position in zip(atomic.atoms, atomic.coordinates, strict=True):
            atoms[site.residue_index].append(_atom(site.name, site.element, position))
        bonds = [
            AtomicBondView(
                first=bond.first, second=bond.second, order=bond.order, aromatic=bond.aromatic
            )
            for bond in atomic.bonds
        ]

    contours = ramachandran.observe(model)
    residues = [
        PreviewResidueView(
            index=site.index,
            number=site.number,
            chain_id=site.chain_id,
            code=site.code,
            component_id=site.component_id,
            phi_deg=optional_degrees(phi),
            psi_deg=optional_degrees(psi),
            omega_deg=optional_degrees(omega),
            ramachandran=RamachandranView.model_validate(contour) if contour is not None else None,
            atoms=residue_atoms,
        )
        for site, phi, psi, omega, contour, residue_atoms in zip(
            model.residues,
            model.torsions.phi,
            model.torsions.psi,
            model.torsions.omega,
            contours,
            atoms,
            strict=True,
        )
    ]
    return PreviewView(
        sequence=sequence,
        kind="initial",
        representation="heavy_atom" if atomic is not None else "backbone",
        format="pdb",
        pdb=pdb,
        residues=residues,
        chemistry_version=model.chemistry_version,
        geometry_version=model.geometry_version,
        ramachandran_version=ramachandran.reference_version(),
        validation=GeometryReportView.model_validate(validate_geometry(model)),
        atomic_bonds=bonds,
        atomic_version=ATOMIC_VERSION if atomic is not None else None,
        heavy_unavailable=unavailable,
    )
