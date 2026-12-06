"""Constrained, hydrogen-implicit side-chain reconstruction on a fixed backbone."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from importlib.resources import files
from itertools import combinations
from math import acos, atan2, cos, degrees, fsum, pi, radians, sin, sqrt
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.chemistry import residue
from proteinlab.engine.contracts import RESIDUES, normalize_sequence
from proteinlab.engine.energy_data import score_parameters
from proteinlab.engine.geometry import (
    BACKBONE_ATOMS,
    BACKBONE_ELEMENTS,
    BackboneModel,
    _frame,
    dihedral,
    place_atom,
)
from proteinlab.engine.structure import (
    validate_experimental_omega_export,
    validate_geometry,
    validate_model_integrity,
)

ATOMIC_VERSION = "ccd-heavy-chi-fixed-backbone-v1"
ATOMIC_AUDIT_VERSION = "heavy-ccd-geometry-v2"
HARD_STERICS_VERSION = "heavy-cordero-nonbonded-v1"
NONBONDED_BOND_EXCLUSION = 3
# Cordero et al. (2008), Table 2, DOI 10.1039/B801115J. C/N/O use the shared score data.
COVALENT_SULFUR_ANGSTROM = 1.05
ROTAMER_FILENAME = "atomic-rotamers-v1.json"
ROTAMER_SHA256 = "dbbe6d3b35ac363746823725bc1254aae8b0d5b1992f364c983e177d34ed9497"
SYMMETRIC_CHI = {"D": 1, "E": 2, "F": 1, "Y": 1}
FloatArray = NDArray[np.float64]
ChiAtoms = tuple[str, str, str, str]


@dataclass(frozen=True, slots=True)
class Rotamer:
    name: str
    probability: float
    means: tuple[float, ...]
    deviations: tuple[float, ...]
    proline_bond_angles: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class RotamerLibrary:
    version: str
    chi_atoms: Mapping[str, tuple[ChiAtoms, ...]]
    groups: Mapping[str, Mapping[str, tuple[Rotamer, ...]]]

    def candidates(self, code: str, omega: float | None) -> tuple[Rotamer, ...]:
        if code == "P":
            group = "cis" if omega is not None and abs(omega) < pi / 2 else "trans"
        else:
            group = "standard"
        return self.groups[code][group]


def load_rotamer_library(path: Path | None = None) -> RotamerLibrary:
    """Read and verify the bundled rotamer data or a byte-identical explicit copy."""
    asset = files("proteinlab.engine").joinpath("data", ROTAMER_FILENAME) if path is None else path
    data = asset.read_bytes()
    if sha256(data).hexdigest() != ROTAMER_SHA256:
        raise ValueError("The heavy-atom rotamer library failed its pinned checksum")
    payload = json.loads(data)
    chi_atoms = {}
    groups = {}
    for code, entry in payload["residues"].items():
        chi_atoms[code] = tuple(tuple(quartet) for quartet in entry["chi_atoms"])
        contexts = {}
        for context, rows in entry["groups"].items():
            total = sum(record["count"] for record in rows)
            entries = []
            for record in rows:
                angles = record.get("proline_bond_angles_degrees")
                entries.append(
                    Rotamer(
                        name=record["name"],
                        probability=record["count"] / total,
                        means=tuple(map(radians, record["mean_degrees"])),
                        deviations=tuple(map(radians, record["sd_degrees"])),
                        proline_bond_angles=(radians(angles[0]), radians(angles[1]))
                        if angles is not None
                        else None,
                    )
                )
            contexts[context] = tuple(sorted(entries, key=lambda item: -item.probability))
        groups[code] = MappingProxyType(contexts)
    if set(groups) != RESIDUES:
        raise ValueError("The heavy-atom rotamer library must cover all 20 standard residues")
    return RotamerLibrary(payload["version"], MappingProxyType(chi_atoms), MappingProxyType(groups))


@dataclass(frozen=True, slots=True)
class AtomicSite:
    residue_index: int
    name: str
    element: str


@dataclass(frozen=True, slots=True, order=True)
class AtomicBond:
    first: int
    second: int
    order: str
    aromatic: bool = False


@dataclass(frozen=True, slots=True)
class RotamerPose:
    name: str
    chis: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class AtomicModel:
    backbone: BackboneModel
    atoms: tuple[AtomicSite, ...]
    coordinates: FloatArray
    bonds: tuple[AtomicBond, ...]
    rotamers: tuple[RotamerPose | None, ...]
    library_version: str


@dataclass(frozen=True, slots=True)
class AtomicRotamerObservation:
    residue_index: int
    name: str
    probability: float
    chi_degrees: tuple[float, ...]
    center_degrees: tuple[float, ...]
    deviation_degrees: tuple[float, ...]
    periodic_residual_degrees: tuple[float, ...]
    proline_ring_angles_degrees: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class AtomicIntersection:
    first: AtomicSite
    second: AtomicSite
    distance_angstrom: float
    covalent_sum_angstrom: float
    penetration_angstrom: float


@dataclass(frozen=True, slots=True)
class AtomicStericAudit:
    version: str
    pairs_checked: int
    hard_intersection_count: int
    hard_steric_valid: bool
    worst: AtomicIntersection | None


@dataclass(frozen=True, slots=True)
class AtomicGeometryAudit:
    version: str
    atom_count: int
    bond_count: int
    held_backbone_atoms: int
    template_bonds_checked: int
    max_template_bond_error_angstrom: float
    template_angles_checked: int
    max_template_angle_error_degrees: float
    alpha_centers_checked: int
    opposite_alpha_chirality: int
    beta_centers_checked: int
    opposite_beta_chirality: int
    aromatic_rings_checked: int
    max_aromatic_planarity_angstrom: float
    max_aromatic_planarity_change_angstrom: float
    proline_rings_checked: int
    max_proline_closure_error_angstrom: float
    rotamer_observations: tuple[AtomicRotamerObservation, ...]
    hard_sterics: AtomicStericAudit


@dataclass(frozen=True, slots=True)
class _Template:
    names: tuple[str, ...]
    elements: tuple[str, ...]
    local: FloatArray
    points: Mapping[str, FloatArray]
    bonds: tuple[AtomicBond, ...]


@dataclass(frozen=True, slots=True)
class _Layout:
    atoms: tuple[AtomicSite, ...]
    bonds: tuple[AtomicBond, ...]
    spans: tuple[slice, ...]


class ProlineClosureError(ValueError):
    """The given backbone and selected pucker do not admit constrained closure."""


def _length(vector: FloatArray) -> float:
    return float(np.linalg.norm(vector))


def _unit(vector: FloatArray) -> FloatArray:
    length = _length(vector)
    if length <= 1e-12:
        raise ValueError("Side-chain geometry has a degenerate axis")
    return vector / length


def _angle(a: FloatArray, b: FloatArray, c: FloatArray) -> float:
    return acos(float(np.clip(np.dot(_unit(a - b), _unit(c - b)), -1, 1)))


@cache
def _template(code: str, terminal: bool) -> _Template:
    chemistry = residue(code)
    points = {atom.name: np.array(atom.xyz_angstrom) for atom in chemistry.atoms}
    names = (*BACKBONE_ATOMS, *(atom.name for atom in chemistry.sidechain_heavy_atoms))
    elements = (*BACKBONE_ELEMENTS, *(atom.element for atom in chemistry.sidechain_heavy_atoms))
    if terminal:
        names, elements = (*names, "OXT"), (*elements, "O")
    basis = _frame(*(points[name] for name in BACKBONE_ATOMS[:3]))
    local = np.array([points[name] - points["CA"] for name in names]) @ basis
    indices = {name: index for index, name in enumerate(names)}
    bonds = []
    for bond in chemistry.bonds:
        if bond.atom_1 in indices and bond.atom_2 in indices:
            first, second = sorted((indices[bond.atom_1], indices[bond.atom_2]))
            bonds.append(AtomicBond(first, second, bond.order, bond.aromatic))
    return _Template(names, elements, local, points, tuple(sorted(bonds)))


@cache
def _layout(sequence: str) -> _Layout:
    sites = []
    bonds = []
    spans = []
    for index, code in enumerate(sequence):
        template = _template(code, index == len(sequence) - 1)
        start = len(sites)
        if index:
            bonds.append(AtomicBond(spans[-1].start + 2, start, "SING"))
        sites.extend(
            AtomicSite(index, name, element)
            for name, element in zip(template.names, template.elements, strict=True)
        )
        spans.append(slice(start, len(sites)))
        bonds.extend(
            AtomicBond(start + bond.first, start + bond.second, bond.order, bond.aromatic)
            for bond in template.bonds
        )
    return _Layout(tuple(sites), tuple(sorted(bonds)), tuple(spans))


def atomic_sites(sequence: str) -> tuple[AtomicSite, ...]:
    """Return the canonical ordered heavy-atom labels for an unmodified peptide."""
    return _layout(normalize_sequence(sequence)).atoms


def atomic_nonbonded_pairs(sequence: str) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return canonical unordered pairs separated by more than three graph bonds."""
    layout = _layout(sequence)
    count = len(layout.atoms)
    graph = [set() for _ in range(count)]
    for bond in layout.bonds:
        graph[bond.first].add(bond.second)
        graph[bond.second].add(bond.first)
    excluded = np.zeros((count, count), dtype=np.bool_)
    for start in range(count):
        visited = {start}
        frontier = {start}
        for _ in range(NONBONDED_BOND_EXCLUSION):
            frontier = set().union(*(graph[index] for index in frontier)) - visited
            visited.update(frontier)
        excluded[start, list(visited)] = True
    first, second = np.triu_indices(count, 1)
    included = ~excluded[first, second]
    return first[included], second[included]


def audit_atomic_sterics(
    sequence: str,
    coordinates: FloatArray,
    *,
    observed: NDArray[np.bool_] | None = None,
) -> AtomicStericAudit:
    """Audit Cordero-radius intersections using the complete bond graph.

    An observed mask limits the assay to pairs with both coordinates present.
    The caller must report which sites were omitted from that assay.
    """
    sequence = normalize_sequence(sequence)
    sites = _layout(sequence).atoms
    if observed is not None and (observed.shape != (len(sites),) or observed.dtype != np.bool_):
        raise ValueError("Observed atom mask must match the canonical heavy-atom order")
    if coordinates.shape != (len(sites), 3) or not np.isfinite(
        coordinates if observed is None else coordinates[observed]
    ).all():
        raise ValueError("Hard sterics require finite coordinates in canonical heavy-atom order")
    params, _ = score_parameters()
    radii = {**params["covalent_radii_angstrom"], "S": COVALENT_SULFUR_ANGSTROM}
    per_atom = np.array([radii[site.element] for site in sites])
    first, second = atomic_nonbonded_pairs(sequence)
    if observed is not None:
        pairs_observed = observed[first] & observed[second]
        first, second = first[pairs_observed], second[pairs_observed]
    limits = per_atom[first] + per_atom[second]
    distances = np.linalg.norm(coordinates[first] - coordinates[second], axis=1)
    intersections = np.flatnonzero(distances < limits)
    worst = None
    if len(intersections):
        index = intersections[np.argmax(limits[intersections] - distances[intersections])]
        worst = AtomicIntersection(
            first=sites[first[index]],
            second=sites[second[index]],
            distance_angstrom=float(distances[index]),
            covalent_sum_angstrom=float(limits[index]),
            penetration_angstrom=float(limits[index] - distances[index]),
        )
    return AtomicStericAudit(
        version=HARD_STERICS_VERSION,
        pairs_checked=len(first),
        hard_intersection_count=len(intersections),
        hard_steric_valid=not len(intersections),
        worst=worst,
    )


@cache
def _chi_axes(code: str, terminal: bool, quartets: tuple[ChiAtoms, ...]):
    template = _template(code, terminal)
    indices = {name: index for index, name in enumerate(template.names)}
    axes = []
    for names in quartets:
        quartet = tuple(indices[name] for name in names)
        a, b, c, _ = quartet
        graph = [set() for _ in template.names]
        for bond in template.bonds:
            if {bond.first, bond.second} != {b, c}:
                graph[bond.first].add(bond.second)
                graph[bond.second].add(bond.first)
        distal, pending = set(), [c]
        while pending:
            node = pending.pop()
            if node not in distal:
                distal.add(node)
                pending.extend(graph[node] - distal)
        if a in distal:
            raise ValueError("A cyclic side chain requires coupled closure")
        axes.append((quartet, np.array(sorted(distal - {c}), dtype=np.intp)))
    return tuple(axes)


def chi_delta(angle: float, center: float, code: str, index: int) -> float:
    """Shortest angle difference under the residue's named chemical symmetry."""
    factor = 2 if SYMMETRIC_CHI.get(code) == index else 1
    difference = factor * (angle - center)
    return atan2(sin(difference), cos(difference)) / factor


def _rotamer_strain(code: str, chis: tuple[float, ...], rotamer: Rotamer) -> float:
    return fsum(
        0.5 * (chi_delta(value, mean, code, index) / deviation) ** 2
        for index, (value, mean, deviation) in enumerate(
            zip(chis, rotamer.means, rotamer.deviations, strict=True)
        )
    )


def _cone_intersections(
    origin: FloatArray,
    axis: FloatArray,
    length: float,
    angle: float,
    other: FloatArray,
    closure_length: float,
) -> tuple[FloatArray, FloatArray]:
    """Intersect a fixed-angle cone circle with the closing bond's sphere."""
    center = origin + length * cos(angle) * axis
    radius = length * sin(angle)
    offset = other - center
    projected = offset - np.dot(offset, axis) * axis
    projection_length = _length(projected)
    if projection_length <= 1e-12:
        raise ProlineClosureError("Proline closure has a degenerate cone intersection")
    cosine = (np.dot(offset, offset) + radius**2 - closure_length**2) / (
        2 * radius * projection_length
    )
    if abs(cosine) > 1 + 1e-12:
        raise ProlineClosureError("Proline ring has no closed solution for this backbone")
    cosine = float(np.clip(cosine, -1, 1))
    along = projected / projection_length
    mid = center + radius * cosine * along
    cross = radius * sqrt(max(0.0, 1 - cosine**2)) * np.cross(axis, along)
    return mid + cross, mid - cross


def _proline_chis(n, ca, cb, cg, cd) -> tuple[float, float, float]:
    return dihedral(n, ca, cb, cg), dihedral(ca, cb, cg, cd), dihedral(cb, cg, cd, n)


def _place_proline(
    backbone: BackboneModel, index: int, coords: FloatArray, template: _Template, rotamer: Rotamer
) -> tuple[float, ...]:
    # The two roots preserve exact CCD ring bond lengths, including the N–CD closure.
    # Geometry follows Ho et al. 2005 with Top8000 pucker-specific anchor angles.
    assert rotamer.proline_bond_angles is not None
    alpha, beta = rotamer.proline_bond_angles
    cb_index, cg_index, cd_index = (template.names.index(name) for name in ("CB", "CG", "CD"))
    n, ca = coords[:2]
    cb = coords[cb_index]
    points = template.points
    n_cd = _length(points["N"] - points["CD"])
    cb_cg = _length(points["CB"] - points["CG"])
    cg_cd = _length(points["CG"] - points["CD"])
    axis = _unit(ca - n)
    if index:
        previous_c = backbone.coordinates[index - 1, 2]
        away = n - previous_c
        across = _unit(away - np.dot(away, axis) * axis)
        cd = n + n_cd * (cos(beta) * axis + sin(beta) * across)
        roots = (
            (cg, cd) for cg in _cone_intersections(cb, _unit(ca - cb), cb_cg, alpha, cd, cg_cd)
        )
    else:
        cg = place_atom(n, ca, cb, cb_cg, alpha, rotamer.means[0])
        roots = ((cg, cd) for cd in _cone_intersections(n, axis, n_cd, beta, cg, cg_cd))
    poses = [(cg, cd, _proline_chis(n, ca, cb, cg, cd)) for cg, cd in roots]
    matching = [pose for pose in poses if (pose[2][0] < 0) == (rotamer.name == "Cg_exo")]
    if not matching:
        raise ProlineClosureError("The requested proline pucker is unavailable on this backbone")
    cg, cd, chis = min(matching, key=lambda pose: _rotamer_strain("P", pose[2], rotamer))
    coords[cg_index], coords[cd_index] = cg, cd
    return chis


def _place_site(
    backbone: BackboneModel,
    index: int,
    library: RotamerLibrary,
    rotamer: Rotamer | None,
    angles: tuple[float, ...] | None = None,
) -> tuple[FloatArray, RotamerPose | None]:
    code = backbone.sequence[index]
    terminal = index == len(backbone.sequence) - 1
    template = _template(code, terminal)
    n, ca, c, o = backbone.coordinates[index]
    coords = ca + template.local @ _frame(n, ca, c).T
    coords[:4] = backbone.coordinates[index]
    if terminal:
        # Keep the existing O exactly. Place the second terminal oxygen in its plane using
        # the CCD C–OXT length and the O–C–OXT angle.
        ref = template.points
        length = _length(ref["OXT"] - ref["C"])
        angle = 2 * pi - _angle(ca, c, o) - _angle(ref["O"], ref["C"], ref["OXT"])
        coords[-1] = place_atom(n, ca, c, length, angle, dihedral(n, ca, c, o) + pi)
    if rotamer is None:
        return coords, None
    if code == "P":
        chis = _place_proline(backbone, index, coords, template, rotamer)
        return coords, RotamerPose(rotamer.name, chis)
    rotations = _chi_axes(code, terminal, library.chi_atoms[code])
    for i, ((quartet, distal), goal) in enumerate(
        zip(rotations, rotamer.means if angles is None else angles, strict=True)
    ):
        a, b, c, d = coords[list(quartet)]
        delta = chi_delta(goal, dihedral(a, b, c, d), code, i)
        axis = _unit(c - b)
        rel = coords[distal] - c
        coords[distal] = (
            c
            + cos(delta) * rel
            + sin(delta) * np.cross(axis, rel)
            + (1 - cos(delta)) * (rel @ axis)[:, None] * axis
        )
    chis = tuple(dihedral(*coords[list(quartet)]) for quartet, _ in rotations)
    return coords, RotamerPose(rotamer.name, chis)


def reconstruct_atomic(
    backbone: BackboneModel, library: RotamerLibrary, *, rotamers: Mapping[int, str] | None = None
) -> AtomicModel:
    """Place all modeled heavy atoms, preserving backbone coordinates exactly."""
    validate_model_integrity(backbone)
    if not validate_geometry(backbone).valid:
        raise ValueError("Atomic reconstruction requires valid backbone geometry")
    choices = {} if rotamers is None else rotamers
    if any(index < 0 or index >= len(backbone.sequence) for index in choices):
        raise ValueError("Rotamer overrides require a valid residue index")
    layout = _layout(backbone.sequence)
    coordinates = np.empty((len(layout.atoms), 3), dtype=np.float64)
    poses = []
    for index, code in enumerate(backbone.sequence):
        candidates = library.candidates(code, backbone.torsions.omega[index])
        if index in choices:
            candidates = tuple(rotamer for rotamer in candidates if rotamer.name == choices[index])
            if not candidates:
                raise ValueError(f"Unknown rotamer at residue {index + 1}")
        failure = None
        for rotamer in candidates or (None,):
            try:
                positions, pose = _place_site(backbone, index, library, rotamer)
            except ProlineClosureError as error:
                failure = error
                continue
            coordinates[layout.spans[index]] = positions
            poses.append(pose)
            break
        else:
            raise ProlineClosureError(f"Cannot close proline at residue {index + 1}") from failure
    coordinates.setflags(write=False)
    return AtomicModel(
        backbone, layout.atoms, coordinates, layout.bonds, tuple(poses), library.version
    )


def _validate_atomic_identity(model: AtomicModel, library: RotamerLibrary) -> _Layout:
    validate_model_integrity(model.backbone)
    if not validate_geometry(model.backbone).valid:
        raise ValueError("Atomic validation requires valid backbone geometry")
    sequence = model.backbone.sequence
    layout = _layout(sequence)
    if (
        model.library_version != library.version
        or model.atoms != layout.atoms
        or model.bonds != layout.bonds
        or len(model.rotamers) != len(sequence)
        or model.coordinates.shape != (len(layout.atoms), 3)
        or not np.isfinite(model.coordinates).all()
    ):
        raise ValueError("Invalid atomic topology, coordinates or rotamer library")
    for index, span in enumerate(layout.spans):
        if not np.array_equal(model.coordinates[span][:4], model.backbone.coordinates[index]):
            raise ValueError("Atomic reconstruction changed the held backbone")
    return layout


def _assigned_rotamer(model: AtomicModel, library: RotamerLibrary, index: int) -> Rotamer | None:
    code = model.backbone.sequence[index]
    candidates = library.candidates(code, model.backbone.torsions.omega[index])
    pose = model.rotamers[index]
    rotamer = next((item for item in candidates if pose and item.name == pose.name), None)
    if (pose is not None and rotamer is None) or (candidates and pose is None):
        raise ValueError("Invalid atomic rotamer identity")
    return rotamer


def validate_atomic_model(model: AtomicModel, library: RotamerLibrary) -> None:
    """Verify identities, held backbone, covalent template geometry and rotamer metadata."""
    layout = _validate_atomic_identity(model, library)
    for index, (code, span, pose) in enumerate(
        zip(model.backbone.sequence, layout.spans, model.rotamers, strict=True)
    ):
        coordinates = model.coordinates[span]
        rotamer = _assigned_rotamer(model, library, index)
        wanted, checked = _place_site(
            model.backbone, index, library, rotamer, None if pose is None else pose.chis
        )
        if not np.allclose(coordinates, wanted, rtol=0, atol=1e-8):
            raise ValueError("Atomic side chain is inconsistent with the covalent template")
        if (
            pose
            and checked
            and any(
                abs(chi_delta(a, b, code, i)) > 1e-8
                for i, (a, b) in enumerate(zip(pose.chis, checked.chis, strict=True))
            )
        ):
            raise ValueError("Atomic side-chain dihedral metadata is inconsistent")


def _signed_center(
    points: Mapping[str, FloatArray], center: str, neighbors: tuple[str, ...]
) -> float:
    return float(np.linalg.det([points[name] - points[center] for name in neighbors]))


def _planarity(points: FloatArray) -> float:
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    return float(np.max(np.abs(centered @ axes[-1])))


def audit_atomic_geometry(model: AtomicModel, library: RotamerLibrary) -> AtomicGeometryAudit:
    """Measure held anchors, CCD bond/angle errors, chirality and rotamers from coordinates."""
    layout = _validate_atomic_identity(model, library)
    sequence = model.backbone.sequence
    bond_errors, angle_errors, proline_errors = [], [], []
    planar, planar_change = [], []
    alpha_count = alpha_opposite = beta_count = beta_opposite = 0
    observations = []
    for index, (letter, span) in enumerate(zip(sequence, layout.spans, strict=True)):
        terminal = index == len(sequence) - 1
        template = _template(letter, terminal)
        reference = template.points
        points = dict(zip(template.names, model.coordinates[span], strict=True))
        neighbors = {name: [] for name in template.names}
        for bond in template.bonds:
            a, b = template.names[bond.first], template.names[bond.second]
            neighbors[a].append(b)
            neighbors[b].append(a)
            if a in BACKBONE_ATOMS and b in BACKBONE_ATOMS:
                continue
            length_error = abs(
                _length(points[a] - points[b]) - _length(reference[a] - reference[b])
            )
            bond_errors.append(length_error)
            if letter == "P" and {a, b} == {"N", "CD"}:
                proline_errors.append(length_error)

        def measure_angle(a: str, b: str, c: str, atoms=points) -> float:
            return _angle(atoms[a], atoms[b], atoms[c])

        if letter != "P":
            for center, bonded in neighbors.items():
                if center in BACKBONE_ATOMS:
                    continue
                for a, c in combinations(bonded, 2):
                    angle_errors.append(
                        abs(
                            measure_angle(a, center, c)
                            - _angle(reference[a], reference[center], reference[c])
                        )
                    )
        if terminal:
            angle_errors.append(
                abs(
                    measure_angle("O", "C", "OXT")
                    - _angle(reference["O"], reference["C"], reference["OXT"])
                )
            )
        if "CB" in points:
            alpha_count += 1
            alpha_neighbors = ("N", "C", "CB")
            alpha_opposite += (
                _signed_center(points, "CA", alpha_neighbors)
                * _signed_center(reference, "CA", alpha_neighbors)
                <= 0
            )
        if letter in "IT":
            beta_count += 1
            beta_neighbors = ("CA", "CG1" if letter == "I" else "OG1", "CG2")
            beta_opposite += (
                _signed_center(points, "CB", beta_neighbors)
                * _signed_center(reference, "CB", beta_neighbors)
                <= 0
            )
        aromatic = [atom.name for atom in residue(letter).sidechain_heavy_atoms if atom.aromatic]
        if aromatic:
            planarity = _planarity(np.array([points[name] for name in aromatic]))
            planar.append(planarity)
            planar_change.append(
                abs(planarity - _planarity(np.array([reference[name] for name in aromatic])))
            )

        assigned = _assigned_rotamer(model, library, index)
        if assigned is None:
            continue
        chis = tuple(
            dihedral(*(points[name] for name in quartet)) for quartet in library.chi_atoms[letter]
        )
        ring_angles = None
        if assigned.proline_bond_angles is not None:
            alpha, beta = assigned.proline_bond_angles
            angle_errors.extend(
                (
                    abs(measure_angle("CA", "CB", "CG") - alpha),
                    abs(measure_angle("CA", "N", "CD") - beta),
                )
            )
            ring_angles = (
                degrees(measure_angle("CB", "CG", "CD")),
                degrees(measure_angle("CG", "CD", "N")),
            )
        observations.append(
            AtomicRotamerObservation(
                index,
                assigned.name,
                assigned.probability,
                tuple(map(degrees, chis)),
                tuple(map(degrees, assigned.means)),
                tuple(map(degrees, assigned.deviations)),
                tuple(
                    degrees(chi_delta(angle, center, letter, i))
                    for i, (angle, center) in enumerate(zip(chis, assigned.means, strict=True))
                ),
                ring_angles,
            )
        )
    return AtomicGeometryAudit(
        ATOMIC_AUDIT_VERSION,
        len(model.atoms),
        len(model.bonds),
        len(sequence) * 4,
        len(bond_errors),
        max(bond_errors, default=0.0),
        len(angle_errors),
        degrees(max(angle_errors, default=0.0)),
        alpha_count,
        alpha_opposite,
        beta_count,
        beta_opposite,
        len(planar),
        max(planar, default=0.0),
        max(planar_change, default=0.0),
        len(proline_errors),
        max(proline_errors, default=0.0),
        tuple(observations),
        audit_atomic_sterics(sequence, model.coordinates),
    )


def export_atomic_pdb(model: AtomicModel, *, refined: bool = False) -> str:
    """Serialize modeled heavy atoms using standard PDB atom and residue names."""
    validate_experimental_omega_export(model.backbone)
    if len(model.atoms) >= 99999 or len(model.backbone.sequence) > 9999:
        raise ValueError("Atomic model exceeds PDB field limits")
    stage = "PACKED" if refined else "TEMPLATE-RECONSTRUCTED"
    rows = [f"REMARK 900 {stage} HEAVY ATOMS; HYDROGENS IMPLICIT", "MODEL        1"]
    for serial, (atom, position) in enumerate(zip(model.atoms, model.coordinates, strict=True), 1):
        site = model.backbone.residues[atom.residue_index]
        fields = [f"{coordinate:8.3f}" for coordinate in position]
        if any(len(field) > 8 for field in fields) or not np.isfinite(position).all():
            raise ValueError("An atomic coordinate exceeds the finite PDB coordinate field")
        rows.append(
            f"ATOM  {serial:5d}  {atom.name:<3} {site.component_id:>3} {site.chain_id}"
            f"{site.number:4d}    {''.join(fields)}{1.0:6.2f}{0.0:6.2f}          {atom.element:>2}  "
        )
    last = model.backbone.residues[-1]
    rows.extend(
        (
            f"TER   {len(model.atoms) + 1:5d}      {last.component_id:>3} {last.chain_id}{last.number:4d}",
            "ENDMDL",
            "END   ",
        )
    )
    return "\n".join(rows) + "\n"


def export_atomic_mmcif(model: AtomicModel, *, refined: bool = False) -> str:
    """Serialize heavy atoms with explicit author and label identity in mmCIF."""
    validate_experimental_omega_export(model.backbone)
    stage = "Packed" if refined else "Template-reconstructed"
    rows = [
        "data_proteinlab_heavy",
        f"_struct.title '{stage} heavy atoms with implicit hydrogens'",
        "loop_",
    ]
    rows.extend(
        f"_atom_site.{field}"
        for field in (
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
    )
    for serial, (atom, position) in enumerate(zip(model.atoms, model.coordinates, strict=True), 1):
        if not np.isfinite(position).all():
            raise ValueError("Cannot export a nonfinite atomic coordinate")
        site = model.backbone.residues[atom.residue_index]
        x, y, z = position
        rows.append(
            f"ATOM {serial} {atom.element} {atom.name} . {site.component_id} {site.chain_id} "
            f"1 {site.number} ? {x:.6f} {y:.6f} {z:.6f} 1.00 0.00 {site.number} "
            f"{site.component_id} {site.chain_id} {atom.name} 1"
        )
    return "\n".join((*rows, "#", ""))
