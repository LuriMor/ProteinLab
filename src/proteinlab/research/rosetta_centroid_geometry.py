"""Opt-in source-parameter centroid geometry for a pinned benign fixture.

Independent geometry implementation; no Rosetta source/database is bundled.
Caller manifests pin residue ICOOR/connection data and the two simple centroid
terminal patches. This is not the general Rosetta residue/patch/AtomTree system.
Torsions use ProteinLab's incoming omega indexing, with no trans/cis restriction.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import cos, isfinite, pi, radians, sin
from operator import index
from pathlib import Path

import numpy as np

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.geometry import Torsions, extract_torsions


@dataclass(frozen=True, slots=True)
class ICOOR:
    phi_degrees: float
    theta_degrees: float
    distance_angstrom: float
    stubs: tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class CentroidAtom:
    name: str
    atom_type: str
    mm_type: str
    charge: float


@dataclass(frozen=True, slots=True)
class CentroidResidueGeometry:
    code: str
    name: str
    atoms: tuple[CentroidAtom, ...]
    icoors: tuple[tuple[str, ICOOR], ...]
    bonds: tuple[tuple[str, str], ...]
    lower_connect: str
    upper_connect: str
    neighbor_atom: str
    neighbor_radius_angstrom: float
    first_sidechain_atom: str
    properties: tuple[str, ...]
    source_sha256: str

    def icoor(self, name: str) -> ICOOR:
        return dict(self.icoors)[name]


@dataclass(frozen=True, slots=True)
class CentroidGeometry:
    source_sha256: str
    source_commit: str
    allowed_sequences: tuple[str, ...]
    residues: tuple[CentroidResidueGeometry, ...]
    nterm_h: ICOOR
    cterm_o: ICOOR

    def residue(self, code: str) -> CentroidResidueGeometry:
        for residue in self.residues:
            if residue.code == code:
                return residue
        raise ValueError(f"No pinned centroid residue for {code}")


@dataclass(frozen=True, slots=True)
class CentroidPose:
    sequence: str
    torsions: Torsions
    coordinates: np.ndarray  # flat atom array, in original per-residue ATOM order
    atom_names: tuple[str, ...]
    atom_types: tuple[str, ...]
    residue_indices: tuple[int, ...]
    backbone_coordinates: np.ndarray  # residues x (N, CA, C, O) x xyz
    centroid_coordinates: np.ndarray
    geometry_source_sha256: str
    terminal_patches: bool

    def atom_position(self, residue_index: int, name: str) -> np.ndarray:
        for i, (residue, atom) in enumerate(
            zip(self.residue_indices, self.atom_names, strict=True)
        ):
            if residue == residue_index and atom == name:
                return self.coordinates[i]
        raise KeyError((residue_index, name))


def _icoor(values) -> ICOOR:
    if len(values) != 6:
        raise ValueError("Expected phi, theta, distance and three ICOOR stub names")
    phi, theta, distance = map(float, values[:3])
    if not all(map(isfinite, (phi, theta, distance))) or distance < 0 or not 0 <= theta <= 180:
        raise ValueError("Invalid finite ICOOR values")
    return ICOOR(phi, theta, distance, tuple(values[3:]))


def _parameter(text, digest):
    name = code = lower = upper = neighbor = first_sidechain = None
    neighbor_radius = None
    properties = ()
    atoms, icoors, bonds = [], {}, []
    for line in text.splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        key, values = fields[0], fields[1:]
        if key == "NAME":
            name = values[0]
        elif key == "IO_STRING":
            code = values[1]
        elif key == "ATOM":
            atom = CentroidAtom(*values[:3], float(values[3]))
            if not isfinite(atom.charge) or atom.name in [a.name for a in atoms]:
                raise ValueError("Invalid or duplicate centroid atom")
            atoms.append(atom)
        elif key == "BOND":
            bonds.append(tuple(values[:2]))
        elif key == "ICOOR_INTERNAL":
            if values[0] in icoors:
                raise ValueError("Duplicate ICOOR atom")
            icoors[values[0]] = _icoor(values[1:])
        elif key == "LOWER_CONNECT":
            lower = values[0]
        elif key == "UPPER_CONNECT":
            upper = values[0]
        elif key == "NBR_ATOM":
            neighbor = values[0]
        elif key == "NBR_RADIUS":
            neighbor_radius = float(values[0])
        elif key == "FIRST_SIDECHAIN_ATOM":
            first_sidechain = values[0]
        elif key == "PROPERTIES":
            properties = tuple(values)
    if (
        not name
        or not isinstance(code, str)
        or len(code) != 1
        or code not in "ACDEFGHIKLMNPQRSTVWY"
        or (lower, upper) != ("N", "C")
    ):
        raise ValueError("Only ordinary pinned protein N/C polymer connections are supported")
    names = {a.name for a in atoms}
    expected = {"N", "CA", "C", "O", "CEN"}
    if code != "G":
        expected.add("CB")
    if code != "P":
        expected.add("H")
    if names != expected or set(icoors) != names | {"LOWER", "UPPER"}:
        raise ValueError("Unsupported centroid atom/ICOOR inventory")
    if (
        neighbor != "CEN"
        or neighbor_radius is None
        or not isfinite(neighbor_radius)
        or neighbor_radius <= 0
        or first_sidechain not in names
    ):
        raise ValueError("Unsupported centroid neighbor/sidechain metadata")
    for atom, stubs in {
        "N": ("N", "CA", "C"),
        "CA": ("N", "CA", "C"),
        "C": ("CA", "N", "C"),
        "UPPER": ("C", "CA", "N"),
        "LOWER": ("N", "CA", "C"),
        "O": ("C", "CA", "UPPER"),
        "CB": ("CA", "N", "C"),
        "H": ("N", "CA", "LOWER"),
        "CEN": ("CA", "N", "C"),
    }.items():
        if atom in icoors and icoors[atom].stubs != stubs:
            raise ValueError("Unsupported root or polymer connection ICOOR convention")
    return CentroidResidueGeometry(
        code,
        name,
        tuple(atoms),
        tuple(icoors.items()),
        tuple(bonds),
        lower,
        upper,
        neighbor,
        neighbor_radius,
        first_sidechain,
        properties,
        digest,
    )


def _patch(text, atom, direction):
    matches = []
    removes_connection = False
    for line in text.splitlines():
        fields = line.split("#", 1)[0].split()
        if fields[:3] == ["SET_POLYMER_CONNECT", direction, "NONE"]:
            removes_connection = True
        if fields[:2] == ["SET_ICOOR", atom]:
            matches.append(_icoor(fields[2:]))
    if not removes_connection or len(matches) != 1:
        raise ValueError("Unsupported centroid terminal patch")
    expected_stubs = ("N", "CA", "C") if atom == "H" else ("C", "CA", "N")
    if matches[0].stubs != expected_stubs:
        raise ValueError("Unsupported terminal ICOOR convention")
    return matches[0]


def load_centroid_geometry(
    path: Path | str, *, expected_sha256: str | None = None
) -> CentroidGeometry:
    """Read a caller-owned manifest; every external parameter file must be hashed.

    Schema: `rosetta-centroid-icoor-v1`, source_commit, allowed_sequences,
    residues list of {path,sha256}, and patches {nterm:{path,sha256},cterm:...}.
    Paths resolve relative to the manifest. Only this small canonical-centroid
    atom inventory/terminal recipe is supported; general Rosetta patches are not.
    """
    path = Path(path)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Centroid geometry manifest checksum mismatch")
    document = json.loads(raw)
    if document.get("schema_version") != "rosetta-centroid-icoor-v1":
        raise ValueError("Unsupported centroid geometry manifest schema")

    def read(record):
        content = (path.parent / record["path"]).read_bytes()
        if sha256(content).hexdigest() != record["sha256"]:
            raise ValueError("Centroid parameter checksum mismatch")
        return content.decode("utf-8"), record["sha256"]

    residues = tuple(_parameter(*read(record)) for record in document["residues"])
    if len({r.code for r in residues}) != len(residues):
        raise ValueError("Duplicate centroid residue code")
    allowed = tuple(normalize_sequence(seq) for seq in document["allowed_sequences"])
    if not allowed or any(not set(seq) <= {r.code for r in residues} for seq in allowed):
        raise ValueError("Manifest requires an explicitly supported sequence allowlist")
    return CentroidGeometry(
        digest,
        document["source_commit"],
        allowed,
        residues,
        _patch(read(document["patches"]["nterm"])[0], "H", "LOWER"),
        _patch(read(document["patches"]["cterm"])[0], "O", "UPPER"),
    )


def _unit(vector):
    length = np.linalg.norm(vector)
    if length <= 1e-12:
        raise ValueError("Degenerate centroid geometry stub")
    return vector / length


def icoor_position(first, second, third, icoor: ICOOR) -> np.ndarray:
    """Independent proper-frame spherical ICOOR placement; theta is supplementary.

    x points second→first; z is x×(third−second); y=z×x.
    This matches Rosetta Stub's local spherical definition without importing it.
    """
    x = _unit(first - second)
    z = _unit(np.cross(x, third - second))
    y = np.cross(z, x)
    phi, theta = radians(icoor.phi_degrees), radians(icoor.theta_degrees)
    return first + icoor.distance_angstrom * (
        x * cos(theta) + sin(theta) * (y * cos(phi) + z * sin(phi))
    )


def _angles(sequence, torsions):
    n = len(sequence)
    if torsions is None:
        return Torsions(
            (None, *((radians(-150),) * (n - 1))),
            (*((radians(150),) * (n - 1)), None),
            (None, *((pi,) * (n - 1))),
        )
    for vector, undefined in ((torsions.phi, 0), (torsions.psi, n - 1), (torsions.omega, 0)):
        if (
            len(vector) != n
            or vector[undefined] is not None
            or any(
                value is None or not isfinite(value)
                for i, value in enumerate(vector)
                if i != undefined
            )
        ):
            raise ValueError("Expected finite torsions and exact undefined terminal masks")
    return torsions


def build_centroid_pose(
    sequence: str,
    torsions: Torsions | None = None,
    *,
    geometry: CentroidGeometry,
    terminal_patches: bool = True,
) -> CentroidPose:
    """Build the supported source-parameter chain, preserving any finite omega.

    Incoming omega[i] is CA(i−1)-C(i−1)-N(i)-CA(i). A legacy Rosetta row's
    outgoing omega therefore maps to incoming[i+1]. No Pro phi is clamped and
    no all-heavy Pro ring is claimed: the centroid type contains only CB/CEN.
    Terminal H/O patches retain the centroid atom inventory; there is no OXT.
    """
    sequence = normalize_sequence(sequence)
    if not isinstance(terminal_patches, bool):
        raise TypeError("terminal_patches must be boolean")
    if sequence not in geometry.allowed_sequences:
        raise ValueError("Sequence is not in the caller-pinned centroid allowlist")
    angles = _angles(sequence, torsions)
    parameters = [geometry.residue(code) for code in sequence]
    first = parameters[0]
    ca = np.array([first.icoor("CA").distance_angstrom, 0.0, 0.0])
    theta = radians(first.icoor("C").theta_degrees)
    frames = [
        {
            "N": np.zeros(3),
            "CA": ca,
            "C": ca + first.icoor("C").distance_angstrom * np.array([cos(theta), sin(theta), 0]),
        }
    ]
    # Import is a numerical primitive only; no stock parameter or omega policy
    # is used. Its equivalence to the independent Stub formula is tested.
    from proteinlab.engine.geometry import place_atom

    for i, residue in enumerate(parameters[1:], 1):
        prev = frames[-1]
        upper = parameters[i - 1].icoor("UPPER")
        lower = residue.icoor("LOWER")
        n = place_atom(
            prev["N"],
            prev["CA"],
            prev["C"],
            upper.distance_angstrom,
            radians(180 - upper.theta_degrees),
            angles.psi[i - 1],
        )
        ca = place_atom(
            prev["CA"],
            prev["C"],
            n,
            residue.icoor("CA").distance_angstrom,
            radians(180 - lower.theta_degrees),
            angles.omega[i],
        )
        c = place_atom(
            prev["C"],
            n,
            ca,
            residue.icoor("C").distance_angstrom,
            radians(180 - residue.icoor("C").theta_degrees),
            angles.phi[i],
        )
        frames.append({"N": n, "CA": ca, "C": c})
    return _complete_centroid_pose(sequence, parameters, frames, angles, geometry, terminal_patches)


def import_centroid_pose(
    sequence: str,
    backbone: np.ndarray,
    *,
    geometry: CentroidGeometry,
    observed: Mapping[tuple[int, str], np.ndarray],
) -> CentroidPose:
    """Map a pinned, complete Cartesian backbone to the ordinary centroid type set.

    The input is one unbroken chain with ordered N/CA/C/O coordinates in Å.
    Preserve provided CB/H/CEN entries, keyed by zero-based residue and atom
    name. Place only missing sites from the centroid ICOOR data and standard
    terminal patches. The caller resolves PDB atom identities and occupancy.
    """
    sequence = normalize_sequence(sequence)
    if sequence not in geometry.allowed_sequences:
        raise ValueError("Sequence is not in the caller-pinned centroid allowlist")
    xyz = np.asarray(backbone, dtype=np.float64)
    if xyz.shape != (len(sequence), 4, 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected one finite N/CA/C/O frame per residue")
    parameters = [geometry.residue(code) for code in sequence]
    frames = [dict(zip(("N", "CA", "C", "O"), row, strict=True)) for row in xyz]
    for (residue, atom), point in observed.items():
        i = index(residue)
        if not 0 <= i < len(sequence) or atom not in {"CB", "H", "CEN"}:
            raise ValueError("Expected valid centroid CB/H/CEN atom coordinates")
        if atom not in {entry.name for entry in parameters[i].atoms}:
            raise ValueError("Observed atom is absent from the pinned centroid residue type")
        coordinate = np.asarray(point, dtype=np.float64)
        if coordinate.shape != (3,) or not np.isfinite(coordinate).all():
            raise ValueError("Expected a finite three-dimensional atom coordinate")
        frames[i][atom] = coordinate
    return _complete_centroid_pose(
        sequence, parameters, frames, extract_torsions(xyz), geometry, terminal_patches=True
    )


def _complete_centroid_pose(sequence, parameters, frames, angles, geometry, terminal_patches):
    def place(icoor, points):
        return icoor_position(*(points[stub] for stub in icoor.stubs), icoor)

    for i, (residue, points) in enumerate(zip(parameters, frames, strict=True)):
        points["LOWER"] = frames[i - 1]["C"] if i else place(residue.icoor("LOWER"), points)
        points["UPPER"] = (
            frames[i + 1]["N"] if i + 1 < len(sequence) else place(residue.icoor("UPPER"), points)
        )
        for name in ("O", "CB", "H", "CEN"):
            if name in points or name not in {atom.name for atom in residue.atoms}:
                continue
            icoor = residue.icoor(name)
            if terminal_patches and i == 0 and name == "H":
                icoor = geometry.nterm_h
            if terminal_patches and i == len(sequence) - 1 and name == "O":
                icoor = geometry.cterm_o
            points[name] = place(icoor, points)
    coordinates, names, types, indices = [], [], [], []
    for i, (residue, points) in enumerate(zip(parameters, frames, strict=True)):
        for atom in residue.atoms:
            coordinates.append(points[atom.name])
            names.append(atom.name)
            types.append(atom.atom_type)
            indices.append(i)
    xyz = np.asarray(coordinates)
    backbone = np.array([[p[name] for name in ("N", "CA", "C", "O")] for p in frames])
    centroid = np.array([p["CEN"] for p in frames])
    for array in (xyz, backbone, centroid):
        array.setflags(write=False)
    return CentroidPose(
        sequence,
        angles,
        xyz,
        tuple(names),
        tuple(types),
        tuple(indices),
        backbone,
        centroid,
        geometry.source_sha256,
        terminal_patches,
    )
