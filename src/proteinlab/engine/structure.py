"""Backbone consistency measurements and standard coordinate exports."""

from dataclasses import dataclass
from functools import cache
from math import acos, degrees, isfinite, radians, sin

import numpy as np

from proteinlab.engine.chemistry import dataset_version, residue
from proteinlab.engine.geometry import (
    BACKBONE_ATOMS,
    BACKBONE_ELEMENTS,
    CHAIN_ID,
    BackboneModel,
    ResidueIdentity,
    Vector,
    _cross,
    _frame,
    _template_proxies,
    _validate_omega_policy,
    extract_torsions,
    model_geometry_parameters,
    wrap_angle,
)

BUILDER_COORDINATE_TOLERANCE_ANGSTROM = 1e-8
BUILDER_TORSION_TOLERANCE_RADIAN = 1e-8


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
    return float(np.dot(_cross(n - ca, c - ca), cb - ca))


@cache
def _template_orientation(code: str) -> float:
    source = {atom.name: np.asarray(atom.xyz_angstrom) for atom in residue(code).atoms}
    return _orientation(source["N"], source["CA"], source["C"], source["CB"])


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
    parameters = model_geometry_parameters(model)
    if model.trans_omega_limit_degrees is not None:
        measured_omega = extract_torsions(model.coordinates).omega
        _validate_omega_policy(measured_omega, model.trans_omega_limit_degrees)
        if any(
            abs(wrap_angle(stored - measured)) > BUILDER_TORSION_TOLERANCE_RADIAN
            for stored, measured in zip(model.torsions.omega[1:], measured_omega[1:], strict=True)
        ):
            raise ValueError("Backbone omega torsions disagree with the coordinates")
    for index, code in enumerate(model.sequence):
        n, ca, c, o = model.coordinates[index]
        geometry = parameters[index]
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
            opposite += int(_template_orientation(code) * _orientation(n, ca, c, cb) <= 0)
            checked += 1
        if index + 1 < len(model.sequence):
            nn, nca, _, _ = model.coordinates[index + 1]
            incoming = parameters[index + 1]
            lengths.append(abs(_distance(c, nn) - incoming.peptide_c_n))
            angles.extend(
                (
                    abs(_angle(ca, c, nn) - incoming.ca_c_n_deg),
                    abs(_angle(c, nn, nca) - incoming.c_n_ca_deg),
                )
            )
            normal = _cross(ca - c, nn - c)
            normal_length = np.linalg.norm(normal)
            if normal_length <= 1e-12:
                raise ValueError("Cannot measure a peptide plane with collinear atoms")
            normal /= normal_length
            ca_plane_error = abs(float(np.dot(nca - c, normal)))
            if model.trans_omega_limit_degrees is not None:
                # CA leaves the carbonyl/next-N plane under peptide twist. Its
                # expected perpendicular displacement follows the N-CA cone.
                omega = model.torsions.omega[index + 1]
                expected = incoming.n_ca * sin(radians(incoming.c_n_ca_deg)) * abs(sin(omega))
                ca_plane_error = abs(ca_plane_error - expected)
            planes.append(max(abs(float(np.dot(o - c, normal))), ca_plane_error))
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


def _geometry_is_valid(model: BackboneModel) -> bool:
    """Certify common fixed-planar geometry; defer all other decisions to the report.

    The public report retains its exact scalar measurements and exceptions.
    This positive certificate is only used after the evaluator's integrity
    check. It never rejects a model itself: unsupported, malformed, invalid or
    near-boundary cases execute the original validator. The inner guards below
    protect its fixed tolerances from vector/scalar floating-point differences.
    """
    xyz = model.coordinates
    count = len(model.sequence)
    if (
        model.geometry_library is not None
        or model.trans_omega_limit_degrees is not None
        or xyz.shape != (count, 4, 3)
        or xyz.dtype != np.float64
        or not count
        or not np.isfinite(xyz).all()
        or len(model.cb_references) != count
    ):
        return validate_geometry(model).valid
    parameters = model_geometry_parameters(model)
    nongly = np.array([code != "G" for code in model.sequence])
    references = []
    for index in np.flatnonzero(nongly):
        cb = model.cb_references[index]
        if cb is None or np.shape(cb) != (3,) or not np.isfinite(cb).all():
            return validate_geometry(model).valid
        references.append(cb)

    n, ca, c, o = np.moveaxis(xyz, 1, 0)

    def expected(name):
        return np.array([getattr(parameter, name) for parameter in parameters])

    # Invalid/extreme intermediates go back through the scalar path below,
    # under the caller's original NumPy error policy.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lengths = np.concatenate(
            (
                np.abs(np.linalg.norm(n - ca, axis=1) - expected("n_ca")),
                np.abs(np.linalg.norm(ca - c, axis=1) - expected("ca_c")),
                np.abs(np.linalg.norm(c - o, axis=1) - expected("c_o")),
                np.abs(np.linalg.norm(c[:-1] - n[1:], axis=1) - expected("peptide_c_n")[1:]),
            )
        )
        left = np.concatenate((n - ca, ca - c, ca[:-1] - c[:-1], c[:-1] - n[1:]))
        right = np.concatenate((c - ca, o - c, n[1:] - c[:-1], ca[1:] - n[1:]))
        scale = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        cosine = np.sum(left * right, axis=1) / scale
        angles = np.abs(
            np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            - np.concatenate(
                (
                    expected("n_ca_c_deg"),
                    expected("ca_c_o_deg"),
                    expected("ca_c_n_deg")[1:],
                    expected("c_n_ca_deg")[1:],
                )
            )
        )
        normal = np.cross(ca[:-1] - c[:-1], n[1:] - c[:-1])
        normal_length = np.linalg.norm(normal, axis=1)
        normal /= normal_length[:, None]
        planes = np.maximum(
            np.abs(np.sum((ca[1:] - c[:-1]) * normal, axis=1)),
            np.abs(np.sum((o[:-1] - c[:-1]) * normal, axis=1)),
        )
        axis = (ca[:-1] - c[:-1]) / np.linalg.norm(ca[:-1] - c[:-1], axis=1)[:, None]
        oxygen, nitrogen = o[:-1] - c[:-1], n[1:] - c[:-1]
        oxygen -= np.sum(oxygen * axis, axis=1)[:, None] * axis
        nitrogen -= np.sum(nitrogen * axis, axis=1)[:, None] * axis
        carbonyl = np.sum(oxygen * nitrogen, axis=1)
        chiral = np.sum(
            np.cross(n[nongly] - ca[nongly], c[nongly] - ca[nongly])
            * (np.array(references).reshape(-1, 3) - ca[nongly]),
            axis=1,
        ) * np.array([_template_orientation(code) for code in model.sequence if code != "G"])

    # These are strictly INSIDE GeometryReport.valid, not relaxed tolerances.
    # Far-from-collinear angles and normals keep the rounding bounds conditioned.
    if (
        np.all(lengths < 1e-8 - 1e-10)
        and np.all(angles < 1e-6 - 1e-8)
        and np.all(planes < 1e-8 - 1e-10)
        and np.all(scale > 1e-12)
        and np.all(np.abs(cosine) < 1 - 1e-10)
        and np.all(normal_length > 1e-12)
        and np.all(carbonyl < -1e-10)
        and np.all(chiral > 1e-10)
    ):
        return True
    return validate_geometry(model).valid


def validate_model_integrity(model: BackboneModel) -> None:
    """Require a builder-consistent model, allowing a proper rigid transformation."""
    if model.chemistry_version != dataset_version("chemistry"):
        raise ValueError("Backbone source versions do not match the installed data")
    model_geometry_parameters(model)

    sequence = model.sequence
    expected_residues = tuple(
        ResidueIdentity(index, index + 1, CHAIN_ID, code, residue(code).component_id)
        for index, code in enumerate(sequence)
    )
    if model.residues != expected_residues:
        raise ValueError("Backbone residue identity mapping does not match the sequence")
    if not np.isfinite(model.coordinates).all():
        raise ValueError("Backbone coordinates must be finite")
    measured = extract_torsions(model.coordinates)
    for name in ("phi", "psi", "omega"):
        stored = getattr(model.torsions, name)
        expected = getattr(measured, name)
        if len(stored) != len(sequence) or len(expected) != len(sequence):
            raise ValueError(f"Backbone {name} torsions do not match the sequence length")
        for value, angle in zip(stored, expected, strict=True):
            if value is None or angle is None:
                if value is not angle:
                    raise ValueError(f"Backbone {name} torsions have an incorrect terminal mask")
            elif (
                not isfinite(value)
                or abs(wrap_angle(value - angle)) > BUILDER_TORSION_TOLERANCE_RADIAN
            ):
                raise ValueError(f"Backbone {name} torsions disagree with the coordinates")

    if len(model.sidechain_centers) != len(sequence) or len(model.cb_references) != len(sequence):
        raise ValueError("Backbone proxies do not match the sequence length")
    for code, coordinates, center, cb in zip(
        sequence, model.coordinates, model.sidechain_centers, model.cb_references, strict=True
    ):
        local_center, local_cb = _template_proxies(code)
        if local_center is None:
            if center is not None or cb is not None:
                raise ValueError("A residue without a side chain cannot have template proxies")
            continue
        n, ca, c, _ = coordinates
        basis = _frame(n, ca, c)
        for local, actual in ((local_center, center), (local_cb, cb)):
            if (
                local is None
                or actual is None
                or np.shape(actual) != (3,)
                or not np.isfinite(actual).all()
                or np.linalg.norm(actual - (ca + basis @ local))
                > BUILDER_COORDINATE_TOLERANCE_ANGSTROM
            ):
                raise ValueError("Backbone proxies disagree with the CCD template and local frame")


def validate_experimental_omega_export(model: BackboneModel) -> None:
    """Gate explicit or nonplanar omega without changing legacy planar export policy."""
    if model.trans_omega_limit_degrees is not None or any(
        value is not None and abs(sin(value)) > 1e-10 for value in model.torsions.omega
    ):
        validate_model_integrity(model)
        if not validate_geometry(model).valid:
            raise ValueError("Cannot export invalid experimental backbone geometry")


def export_pdb(model: BackboneModel, *, optimized: bool = False) -> str:
    """Export modeled backbone atoms only using one-based PDB author numbering."""
    validate_experimental_omega_export(model)
    title = "BEST-SCORED BACKBONE GEOMETRY" if optimized else "INITIAL BACKBONE GEOMETRY"
    return export_backbone_pdb(model.residues, model.coordinates, title)


def export_backbone_pdb(
    residues: tuple[ResidueIdentity, ...], coordinates: np.ndarray, title: str
) -> str:
    if len(residues) > 9999:
        raise ValueError("This model exceeds the PDB residue-number field")
    lines = [f"REMARK 900 {title}", "MODEL        1"]
    serial = 0
    for site, positions in zip(residues, coordinates, strict=True):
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
    last = residues[-1]
    lines.extend(
        (
            f"TER   {serial + 1:5d}      {last.component_id:>3} {last.chain_id}{last.number:4d}",
            "ENDMDL",
            "END   ",
        )
    )
    return "\n".join(lines) + "\n"


def export_mmcif(model: BackboneModel, *, optimized: bool = False) -> str:
    """Export the same model with explicit mmCIF label and author identity fields."""
    validate_experimental_omega_export(model)
    title = "Best-scored backbone geometry" if optimized else "Initial backbone geometry"
    return export_backbone_mmcif(model.residues, model.coordinates, title)


def export_backbone_mmcif(
    residues: tuple[ResidueIdentity, ...], coordinates: np.ndarray, title: str
) -> str:
    lines = [
        "data_proteinlab",
        f"_struct.title '{title}'",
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
    lines.extend(f"1 {site.number} {site.component_id} n" for site in residues)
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
    for site, positions in zip(residues, coordinates, strict=True):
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
