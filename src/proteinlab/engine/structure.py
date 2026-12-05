"""Backbone consistency measurements and standard coordinate exports."""

from dataclasses import dataclass
from math import acos, degrees

import numpy as np

from proteinlab.engine.chemistry import residue
from proteinlab.engine.geometry import (
    BACKBONE_ATOMS,
    BACKBONE_ELEMENTS,
    CHAIN_ID,
    BackboneModel,
    Vector,
    backbone_parameters,
)


@dataclass(frozen=True, slots=True)
class GeometryReport:
    bond_count: int
    angle_count: int
    peptide_plane_count: int
    carbonyl_orientation_errors: int
    chiral_centers_checked: int
    opposite_chirality: int
    max_bond_length_error_angstrom: float
    max_bond_angle_error_deg: float
    max_peptide_plane_error_angstrom: float

    @property
    def valid(self) -> bool:
        """Numerical consistency with this builder's fixed internal geometry."""
        return (
            self.opposite_chirality == 0
            and self.carbonyl_orientation_errors == 0
            and self.max_bond_length_error_angstrom <= 1e-8
            and self.max_bond_angle_error_deg <= 1e-6
            and self.max_peptide_plane_error_angstrom <= 1e-8
        )


def _distance(a: Vector, b: Vector) -> float:
    return float(np.linalg.norm(a - b))


def _angle(a: Vector, b: Vector, c: Vector) -> float:
    left, right = a - b, c - b
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    if scale <= 1e-12:
        raise ValueError("Cannot measure an angle with coincident atoms")
    return degrees(acos(float(np.clip(np.dot(left, right) / scale, -1, 1))))


def _orientation(n: Vector, ca: Vector, c: Vector, cb: Vector) -> float:
    return float(np.dot(np.cross(n - ca, c - ca), cb - ca))


def validate_geometry(model: BackboneModel) -> GeometryReport:
    """Check connectivity, bond metrics, peptide planes and template Cβ handedness."""
    if (
        model.coordinates.shape != (len(model.sequence), 4, 3)
        or not np.isfinite(model.coordinates).all()
    ):
        raise ValueError("Expected finite coordinates for four atoms per residue")
    lengths: list[float] = []
    angles: list[float] = []
    planes: list[float] = []
    checked = 0
    opposite = 0
    carbonyl_errors = 0
    for index, code in enumerate(model.sequence):
        n, ca, c, o = model.coordinates[index]
        geometry = backbone_parameters(code)
        lengths.extend(
            (
                abs(_distance(n, ca) - geometry.n_ca),
                abs(_distance(ca, c) - geometry.ca_c),
                abs(_distance(c, o) - geometry.c_o),
            )
        )
        angles.extend(
            (
                abs(_angle(n, ca, c) - geometry.n_ca_c_deg),
                abs(_angle(ca, c, o) - geometry.ca_c_o_deg),
            )
        )
        cb = model.cb_references[index]
        if code != "G":
            if cb is None or not np.isfinite(cb).all():
                raise ValueError("A non-Gly residue requires a finite template Cβ reference")
            source = {atom.name: np.asarray(atom.xyz_angstrom) for atom in residue(code).atoms}
            expected = _orientation(source["N"], source["CA"], source["C"], source["CB"])
            opposite += int(expected * _orientation(n, ca, c, cb) <= 0)
            checked += 1
        if index + 1 < len(model.sequence):
            nn, nca, _, _ = model.coordinates[index + 1]
            incoming = backbone_parameters(model.sequence[index + 1])
            lengths.append(abs(_distance(c, nn) - incoming.peptide_c_n))
            angles.extend(
                (
                    abs(_angle(ca, c, nn) - incoming.ca_c_n_deg),
                    abs(_angle(c, nn, nca) - incoming.c_n_ca_deg),
                )
            )
            normal = np.cross(ca - c, nn - c)
            normal_length = np.linalg.norm(normal)
            if normal_length <= 1e-12:
                raise ValueError("Cannot measure a peptide plane with collinear atoms")
            normal /= normal_length
            planes.append(
                max(abs(float(np.dot(o - c, normal))), abs(float(np.dot(nca - c, normal))))
            )
            axis = (ca - c) / np.linalg.norm(ca - c)
            oxygen_offset = o - c
            nitrogen_offset = nn - c
            oxygen_in_plane = oxygen_offset - np.dot(oxygen_offset, axis) * axis
            nitrogen_in_plane = nitrogen_offset - np.dot(nitrogen_offset, axis) * axis
            carbonyl_errors += int(np.dot(oxygen_in_plane, nitrogen_in_plane) >= 0)
    return GeometryReport(
        bond_count=len(lengths),
        angle_count=len(angles),
        peptide_plane_count=len(planes),
        carbonyl_orientation_errors=carbonyl_errors,
        chiral_centers_checked=checked,
        opposite_chirality=opposite,
        max_bond_length_error_angstrom=max(lengths, default=0.0),
        max_bond_angle_error_deg=max(angles, default=0.0),
        max_peptide_plane_error_angstrom=max(planes, default=0.0),
    )


def export_pdb(model: BackboneModel) -> str:
    """Export modeled backbone atoms only using one-based PDB author numbering."""
    if len(model.residues) > 9999:
        raise ValueError("This model exceeds the PDB residue-number field")
    lines = ["REMARK 900 INITIAL BACKBONE GEOMETRY", "MODEL        1"]
    serial = 0
    for site, positions in zip(model.residues, model.coordinates, strict=True):
        for atom, element, position in zip(
            BACKBONE_ATOMS, BACKBONE_ELEMENTS, positions, strict=True
        ):
            serial += 1
            coords = [f"{value:8.3f}" for value in position]
            if not np.isfinite(position).all() or any(len(value) > 8 for value in coords):
                raise ValueError("A coordinate exceeds the finite PDB coordinate field")
            lines.append(
                f"ATOM  {serial:5d}  {atom:<3} {site.component_id:>3} {site.chain_id}"
                f"{site.number:4d}    {''.join(coords)}{1.0:6.2f}{0.0:6.2f}          {element:>2}  "
            )
    last = model.residues[-1]
    lines.extend(
        (
            f"TER   {serial + 1:5d}      {last.component_id:>3} {last.chain_id}{last.number:4d}",
            "ENDMDL",
            "END   ",
        )
    )
    return "\n".join(lines) + "\n"


def export_mmcif(model: BackboneModel) -> str:
    """Export the same model with explicit mmCIF label and author identity fields."""
    lines = [
        "data_proteinlab",
        "_struct.title 'Initial backbone geometry'",
        "_entity.id 1",
        "_entity.type polymer",
        "_entity_poly.entity_id 1",
        "_entity_poly.type 'polypeptide(L)'",
        "_struct_asym.id " + CHAIN_ID,
        "_struct_asym.entity_id 1",
        "loop_",
        "_entity_poly_seq.entity_id",
        "_entity_poly_seq.num",
        "_entity_poly_seq.mon_id",
        "_entity_poly_seq.hetero",
    ]
    lines.extend(f"1 {site.number} {site.component_id} n" for site in model.residues)
    fields = (
        "group_PDB",
        "id",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "auth_seq_id",
        "auth_comp_id",
        "auth_asym_id",
        "auth_atom_id",
        "pdbx_PDB_model_num",
    )
    lines.extend(("#", "loop_", *(f"_atom_site.{name}" for name in fields)))
    serial = 0
    for site, positions in zip(model.residues, model.coordinates, strict=True):
        for atom, element, position in zip(
            BACKBONE_ATOMS, BACKBONE_ELEMENTS, positions, strict=True
        ):
            serial += 1
            if not np.isfinite(position).all():
                raise ValueError("Cannot export a nonfinite mmCIF coordinate")
            coords = " ".join(f"{value:.6f}" for value in position)
            lines.append(
                f"ATOM {serial} {element} {atom} . {site.component_id} {site.chain_id} 1 "
                f"{site.number} ? {coords} 1.00 0.00 {site.number} {site.component_id} "
                f"{site.chain_id} {atom} 1"
            )
    return "\n".join((*lines, "#", ""))
