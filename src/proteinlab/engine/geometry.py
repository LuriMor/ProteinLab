"""Independent internal-coordinate construction for a single continuous peptide chain."""

import json
from dataclasses import dataclass
from functools import cache
from math import atan2, cos, degrees, isfinite, pi, radians, sin
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.chemistry import asset, dataset_version, residue
from proteinlab.engine.contracts import normalize_sequence

if TYPE_CHECKING:
    from proteinlab.engine.backbone_cdl import BackboneCDL

BACKBONE_ATOMS = ("N", "CA", "C", "O")
BACKBONE_ELEMENTS = ("N", "C", "C", "O")
CHAIN_ID = "A"
Vector = NDArray[np.float64]
Angles = tuple[float | None, ...]


@dataclass(frozen=True, slots=True)
class Torsions:
    """Radians by input residue. Omega is attached to the incoming peptide bond."""

    phi: Angles
    psi: Angles
    omega: Angles


@dataclass(frozen=True, slots=True)
class ResidueIdentity:
    index: int
    number: int
    chain_id: str
    code: str
    component_id: str


@dataclass(frozen=True, slots=True)
class BackboneModel:
    """Four modeled atom positions per residue in ångströms and separate template proxies."""

    sequence: str
    torsions: Torsions
    coordinates: NDArray[np.float64]
    residues: tuple[ResidueIdentity, ...]
    sidechain_centers: tuple[Vector | None, ...]
    cb_references: tuple[Vector | None, ...]
    chemistry_version: str
    geometry_version: str
    geometry_library: "BackboneCDL | None" = None
    trans_omega_limit_degrees: float | None = None


@dataclass(frozen=True, slots=True)
class BackboneParameters:
    """Lengths in ångströms and source angles in degrees."""

    n_ca: float
    ca_c: float
    n_ca_c_deg: float
    c_o: float
    ca_c_o_deg: float
    terminal_oxygen_deg: float
    peptide_c_n: float
    ca_c_n_deg: float
    c_n_ca_deg: float
    initial_phi_deg: float
    initial_psi_deg: float
    initial_omega_deg: float


@cache
def backbone_parameters(code: str) -> BackboneParameters:
    return _parameters()[residue(code).code]


@cache
def _parameters() -> dict[str, BackboneParameters]:
    return {
        code: BackboneParameters(**values)
        for code, values in json.loads(asset("backbone-parameters.json")).items()
    }


def wrap_angle(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


def _unit(vector: Vector) -> Vector:
    length = float(np.linalg.norm(vector))
    if not isfinite(length) or length <= 1e-12:
        raise ValueError("Geometry anchors must be finite and nondegenerate")
    return vector / length


def _cross(a: Vector, b: Vector) -> Vector:
    """Cross product of two 3-vectors without NumPy's batch-axis dispatch."""
    ax, ay, az = a
    bx, by, bz = b
    return np.array((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx))


def place_atom(
    a: Vector, b: Vector, c: Vector, length: float, angle: float, dihedral: float
) -> Vector:
    """NeRF placement with angle B–C–D and signed dihedral A–B–C–D."""
    if not isfinite(length) or length <= 0 or not 0 < angle < pi or not isfinite(dihedral):
        raise ValueError("Invalid bond length, angle or dihedral")
    axis = _unit(c - b)
    normal = _unit(_cross(b - a, axis))
    in_plane = _cross(normal, axis)
    offset = -cos(angle) * axis + sin(angle) * (cos(dihedral) * in_plane + sin(dihedral) * normal)
    return c + length * offset


def dihedral(a: Vector, b: Vector, c: Vector, d: Vector) -> float:
    """Signed torsion in radians, using projection normal to the middle bond."""
    axis = _unit(c - b)
    previous, following = a - b, d - c
    left = _unit(previous - np.dot(previous, axis) * axis)
    right = _unit(following - np.dot(following, axis) * axis)
    return atan2(float(np.dot(_cross(axis, left), right)), float(np.dot(left, right)))


def extract_torsions(coordinates: NDArray[np.float64]) -> Torsions:
    """Measure ψ, incoming ω and φ across consecutive N/Cα/C backbone positions."""
    if coordinates.ndim != 3 or coordinates.shape[1:] != (4, 3) or not len(coordinates):
        raise ValueError("Expected backbone coordinates shaped (residues, 4, 3)")
    chain = coordinates[:, :3].reshape(-1, 3)
    a, b, c, d = chain[:-3], chain[1:-2], chain[2:-1], chain[3:]

    def unit_rows(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
        lengths = np.linalg.norm(vectors, axis=1)
        if np.any(~np.isfinite(lengths) | (lengths <= 1e-12)):
            raise ValueError("Geometry anchors must be finite and nondegenerate")
        return vectors / lengths[:, None]

    axis = unit_rows(c - b)
    previous, following = a - b, d - c
    left = unit_rows(previous - np.sum(previous * axis, axis=1)[:, None] * axis)
    right = unit_rows(following - np.sum(following * axis, axis=1)[:, None] * axis)
    sine = np.sum(np.cross(axis, left) * right, axis=1)
    cosine = np.sum(left * right, axis=1)
    psi, omega, phi = np.arctan2(sine, cosine).reshape(-1, 3).T.tolist()
    return Torsions((None, *phi), (*psi, None), (None, *omega))


def _prepared_torsions(
    parameters: tuple[BackboneParameters, ...],
    angles: Torsions | None,
    trans_omega_limit_degrees: float | None = None,
) -> Torsions:
    _validate_omega_limit(trans_omega_limit_degrees)
    if angles is None:
        return Torsions(
            (None, *(radians(item.initial_phi_deg) for item in parameters[1:])),
            (*(radians(item.initial_psi_deg) for item in parameters[1:]), None),
            (None, *(radians(item.initial_omega_deg) for item in parameters[1:])),
        )
    count = len(parameters)
    normalized = []
    for vector, terminal in ((angles.phi, 0), (angles.psi, count - 1), (angles.omega, 0)):
        if len(vector) != count or vector[terminal] is not None:
            raise ValueError(
                "Torsions must match sequence length and use None at their terminal mask"
            )
        values = []
        for index, angle in enumerate(vector):
            if index == terminal:
                values.append(None)
            elif angle is None or not isfinite(angle):
                raise ValueError("Internal torsions must be finite radians")
            else:
                values.append(wrap_angle(angle))
        normalized.append(tuple(values))
    phi, psi, omega = normalized
    _validate_omega_policy(omega, trans_omega_limit_degrees)
    return Torsions(phi, psi, omega)


def _validate_omega_limit(limit: float | None) -> None:
    if limit is not None and (
        isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or not isfinite(limit)
        or not 0 < limit <= 30
    ):
        raise ValueError("Experimental trans omega limit must be finite and in (0, 30] degrees")


def _validate_omega_policy(omega: Angles, limit: float | None) -> None:
    """Validate declared basin/cap, independently of Cartesian integrity checks."""
    _validate_omega_limit(limit)
    if not omega:
        raise ValueError("Backbone omega torsions do not match the sequence length")
    if (
        omega[0] is not None
        or any(value is None or not isfinite(value) for value in omega[1:])
    ):
        raise ValueError("Omega must be finite internally and undefined only at the first residue")
    if limit is None:
        if any(abs(sin(value)) > 1e-10 for value in omega[1:]):
            raise ValueError("Peptide omega must be planar cis or trans in this geometry model")
    elif any(abs(wrap_angle(value - pi)) > radians(limit) + 1e-10 for value in omega[1:]):
        raise ValueError("Peptide omega is outside the declared experimental trans limit")


def _frame(n: Vector, ca: Vector, c: Vector) -> NDArray[np.float64]:
    along = _unit(c - ca)
    normal = _unit(_cross(along, n - ca))
    return np.column_stack((along, _cross(normal, along), normal))


@cache
def _template_proxies(code: str) -> tuple[Vector | None, Vector | None]:
    component = residue(code)
    if not component.sidechain_heavy_atoms:
        return None, None
    atom_positions = {atom.name: np.asarray(atom.xyz_angstrom) for atom in component.atoms}
    ca = atom_positions["CA"]
    basis = _frame(atom_positions["N"], ca, atom_positions["C"])
    centroid = np.mean([atom.xyz_angstrom for atom in component.sidechain_heavy_atoms], axis=0)
    return basis.T @ (centroid - ca), basis.T @ (atom_positions["CB"] - ca)


def _place_proxy(local: Vector | None, basis: NDArray[np.float64], origin: Vector) -> Vector | None:
    if local is None:
        return None
    result = origin + basis @ local
    result.setflags(write=False)
    return result


def model_geometry_parameters(model: BackboneModel) -> tuple[BackboneParameters, ...]:
    """Resolve the declared source policy without weakening default validity checks."""
    _validate_omega_policy(model.torsions.omega, model.trans_omega_limit_degrees)
    library = model.geometry_library
    if library is None:
        if model.geometry_version != dataset_version("geometry"):
            raise ValueError("Backbone source versions do not match the installed data")
        return tuple(backbone_parameters(code) for code in model.sequence)
    from proteinlab.engine.backbone_cdl import CDL_SOURCE_SHA256, BackboneCDL

    if (
        not isinstance(library, BackboneCDL)
        or library.source_sha256 != CDL_SOURCE_SHA256
        or model.geometry_version != library.geometry_version
    ):
        raise ValueError("Backbone experimental geometry metadata is inconsistent")
    return library.parameters(model.sequence, model.torsions)


def build_backbone(
    sequence: str,
    torsions: Torsions | None = None,
    *,
    geometry: "BackboneCDL | None" = None,
    trans_omega_limit_degrees: float | None = None,
) -> BackboneModel:
    """Build an initial, unoptimized backbone and separate identity-aware side-chain centers."""
    sequence = normalize_sequence(sequence)
    parameters = tuple(backbone_parameters(code) for code in sequence)
    angles = _prepared_torsions(parameters, torsions, trans_omega_limit_degrees)
    if geometry is not None:
        parameters = geometry.parameters(sequence, angles)
    coordinates = np.empty((len(sequence), 4, 3), dtype=np.float64)
    first = parameters[0]
    first_angle = radians(first.n_ca_c_deg)
    coordinates[0, 0] = (0, 0, 0)
    coordinates[0, 1] = (first.n_ca, 0, 0)
    coordinates[0, 2] = (
        first.n_ca - first.ca_c * cos(first_angle),
        first.ca_c * sin(first_angle),
        0,
    )
    for index, params in enumerate(parameters[1:], start=1):
        n, ca, c = coordinates[index - 1, :3]
        phi, psi, omega = angles.phi[index], angles.psi[index - 1], angles.omega[index]
        assert phi is not None and psi is not None and omega is not None
        next_n = place_atom(n, ca, c, params.peptide_c_n, radians(params.ca_c_n_deg), psi)
        next_ca = place_atom(ca, c, next_n, params.n_ca, radians(params.c_n_ca_deg), omega)
        next_c = place_atom(c, next_n, next_ca, params.ca_c, radians(params.n_ca_c_deg), phi)
        coordinates[index, :3] = (next_n, next_ca, next_c)

    identities = []
    centers = []
    references = []
    for index, (code, params) in enumerate(zip(sequence, parameters, strict=True)):
        n, ca, c = coordinates[index, :3]
        psi = angles.psi[index]
        # The internal carbonyl is coplanar with and points away from the next N.
        oxygen_angle = radians(params.terminal_oxygen_deg) if psi is None else psi + pi
        coordinates[index, 3] = place_atom(
            n, ca, c, params.c_o, radians(params.ca_c_o_deg), oxygen_angle
        )
        basis = _frame(n, ca, c)
        center, cb = _template_proxies(code)
        centers.append(_place_proxy(center, basis, ca))
        references.append(_place_proxy(cb, basis, ca))
        identities.append(
            ResidueIdentity(index, index + 1, CHAIN_ID, code, residue(code).component_id)
        )
    coordinates.setflags(write=False)
    return BackboneModel(
        sequence,
        angles,
        coordinates,
        tuple(identities),
        tuple(centers),
        tuple(references),
        dataset_version("chemistry"),
        dataset_version("geometry") if geometry is None else geometry.geometry_version,
        geometry,
        trans_omega_limit_degrees,
    )


def optional_degrees(value: float | None) -> float | None:
    return None if value is None else degrees(value)
