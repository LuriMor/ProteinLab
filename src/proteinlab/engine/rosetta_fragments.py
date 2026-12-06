"""Strict opt-in import of legacy position-indexed Rosetta++ 3/9-mer files.

Independent parser based on the documented file format, not upstream source.
No picking, re-ranking, donor filtering, angle wrapping or geometry substitution.
https://docs.rosettacommons.org/docs/latest/rosetta_basics/file_types/fragment-file
"""

import gzip
import re
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, radians
from pathlib import Path

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.engine.geometry import Torsions

_HEADER = re.compile(r"\s*position:\s*(\d+)\s+neighbors:\s*(\d+)\s*")


@dataclass(frozen=True, slots=True)
class RosettaFragmentResidue:
    pdb_id: str
    chain_id: str
    residue_number: int
    amino_acid: str
    secondary_structure: str
    phi_degrees: float
    psi_degrees: float
    omega_degrees: float
    extra_fields: tuple[str, ...]
    raw_line: str
    source_line: int


@dataclass(frozen=True, slots=True)
class RosettaFragment:
    query_position: int  # one-based starting query position, exactly as in file
    rank: int  # one-based block order, never recalculated from scores
    residues: tuple[RosettaFragmentResidue, ...]

    @property
    def start(self) -> int:
        return self.query_position - 1

    @property
    def sequence(self) -> str:
        return "".join(row.amino_acid for row in self.residues)

    @property
    def phi_degrees(self) -> tuple[float, ...]:
        return tuple(row.phi_degrees for row in self.residues)

    @property
    def psi_degrees(self) -> tuple[float, ...]:
        return tuple(row.psi_degrees for row in self.residues)

    @property
    def omega_degrees(self) -> tuple[float, ...]:
        return tuple(row.omega_degrees for row in self.residues)

    @property
    def phi_radians(self) -> tuple[float, ...]:
        return tuple(map(radians, self.phi_degrees))

    @property
    def psi_radians(self) -> tuple[float, ...]:
        return tuple(map(radians, self.psi_degrees))

    @property
    def omega_radians(self) -> tuple[float, ...]:
        return tuple(map(radians, self.omega_degrees))


@dataclass(frozen=True, slots=True)
class RosettaFragmentPosition:
    query_position: int
    declared_neighbors: int
    fragments: tuple[RosettaFragment, ...]


@dataclass(frozen=True, slots=True)
class RosettaFragmentLibrary:
    query_sequence: str
    fragment_length: int
    source_sha256: str
    positions: tuple[RosettaFragmentPosition, ...]  # original header order

    @property
    def fragment_count(self) -> int:
        return sum(len(position.fragments) for position in self.positions)

    def fragments_at(self, query_position: int) -> tuple[RosettaFragment, ...]:
        """Return original ranks for a one-based query position; no substitution."""
        for position in self.positions:
            if position.query_position == query_position:
                return position.fragments
        raise KeyError(query_position)


def apply_rosetta_fragment(torsions: Torsions, fragment: RosettaFragment) -> Torsions:
    """Transfer a ranked fragment without quantizing its peptide torsions.

    The Rosetta omega at residue i is the peptide bond leaving i. ProteinLab
    indexes that bond at residue i + 1. Absent terminal torsions stay absent.
    """
    length = len(torsions.phi)
    end = fragment.start + len(fragment.residues)
    if not fragment.residues or not 0 <= fragment.start < end <= length:
        raise ValueError("Rosetta fragment is outside the query torsion vector")
    if len(torsions.psi) != length or len(torsions.omega) != length:
        raise ValueError("Query torsion vectors must have the same length")

    phi, psi, omega = list(torsions.phi), list(torsions.psi), list(torsions.omega)
    for i, donor in enumerate(fragment.residues, fragment.start):
        if i > 0:
            phi[i] = radians(donor.phi_degrees)
        if i + 1 < length:
            psi[i] = radians(donor.psi_degrees)
            omega[i + 1] = radians(donor.omega_degrees)
    return Torsions(tuple(phi), tuple(psi), tuple(omega))


def _residue(line: str, number: int) -> RosettaFragmentResidue:
    # Official fixed columns preserve a genuinely blank PDB chain. Common
    # whitespace-exported variants are accepted with an explicit chain token.
    fixed = (
        len(line) >= 45 and line[0].isspace() and all(line[i].isspace() for i in (5, 7, 13, 15, 17))
    )
    try:
        if fixed:
            pdb, chain = line[1:5], line[6]
            index, amino, secondary = int(line[8:13]), line[14], line[16]
            angles = tuple(float(line[a:b]) for a, b in ((18, 27), (27, 36), (36, 45)))
            extra = line[45:]
        else:
            tokens = line.split(maxsplit=8)
            if len(tokens) < 8:
                raise ValueError("expected donor, chain, residue, amino acid, SS and three angles")
            pdb, chain = tokens[:2]
            index, amino, secondary = int(tokens[2]), tokens[3], tokens[4]
            angles = tuple(map(float, tokens[5:8]))
            extra = tokens[8] if len(tokens) == 9 else ""
        if (
            re.fullmatch(r"[A-Za-z0-9]{4}", pdb) is None
            or len(chain) != 1
            or len(amino) != 1
            or not amino.isascii()
            or not amino.isalpha()
            or len(secondary) != 1
            or not secondary.isascii()
            or not secondary.isalpha()
            or not all(isfinite(x) for x in angles)
        ):
            raise ValueError("invalid donor metadata or nonfinite torsion")
    except (ValueError, OverflowError) as error:
        raise ValueError(f"Invalid Rosetta fragment residue at line {number}: {error}") from error
    return RosettaFragmentResidue(
        pdb, chain, index, amino, secondary, *angles, tuple(extra.split()), line, number
    )


def load_rosetta_fragments(
    path: Path | str,
    query_sequence: str,
    fragment_length: int,
    *,
    expected_sha256: str | None = None,
    expected_fragments_per_position: int | None = None,
    require_complete: bool = True,
) -> RosettaFragmentLibrary:
    """Read exact file ranks and donor/torsion metadata, optionally from gzip.

    Query coordinates are one-based. Complete coverage means every valid start
    1..len(query)-fragment_length+1 occurs once. Declared neighbors must equal
    the actual blank-line-delimited block count even though upstream Rosetta
    ignores that declaration on reading. Per-position depths may vary unless an
    explicit expected depth is supplied. Donor sequence need not match query.

    Rosetta row omega is outgoing CA(i)-C(i)-N(i+1)-CA(i+1), unlike
    ProteinLab Torsions.omega attached to the incoming bond. This parser does
    not shift it: an insertion caller maps row omega to target residue i+1.
    Angles remain in source degrees, including cis omega and terminal values;
    no query terminal/Pro mask is applied here. Insertion chemistry is a separate
    caller responsibility. Everything after omega is retained, never interpreted
    as a score or used to reorder fragments. No upstream fixture is bundled.
    """
    query = normalize_sequence(query_sequence)
    if isinstance(fragment_length, bool) or not isinstance(fragment_length, int):
        raise TypeError("fragment_length must be an integer")
    if fragment_length not in (3, 9):
        raise ValueError("Legacy import requires an explicit 3- or 9-residue fragment length")
    if len(query) < fragment_length:
        raise ValueError("Query is shorter than the requested fragment length")
    if expected_fragments_per_position is not None and (
        isinstance(expected_fragments_per_position, bool)
        or not isinstance(expected_fragments_per_position, int)
        or expected_fragments_per_position < 1
    ):
        raise ValueError("Expected fragment depth must be a positive integer")
    if not isinstance(require_complete, bool):
        raise TypeError("require_complete must be boolean")
    payload = Path(path).read_bytes()
    digest = sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Rosetta fragment file checksum mismatch")
    try:
        decoded = gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload
        text = decoded.decode("utf-8")
    except (OSError, EOFError, UnicodeDecodeError) as error:
        raise ValueError(
            "Expected a UTF-8 Rosetta fragment file, optionally gzip compressed"
        ) from error
    positions, fragments, residues = [], [], []
    current = declared = None
    seen = set()

    def finish_fragment():
        if not residues:
            return
        if len(residues) != fragment_length:
            raise ValueError(
                f"Position {current} rank {len(fragments) + 1} has {len(residues)} residues; "
                f"expected {fragment_length}"
            )
        fragments.append(RosettaFragment(current, len(fragments) + 1, tuple(residues)))
        residues.clear()

    def finish_position():
        if current is None:
            return
        finish_fragment()
        if len(fragments) != declared:
            raise ValueError(
                f"Position {current} declares {declared} neighbors but contains {len(fragments)}"
            )
        if (
            expected_fragments_per_position is not None
            and len(fragments) != expected_fragments_per_position
        ):
            raise ValueError(f"Position {current} does not match the requested fragment depth")
        positions.append(RosettaFragmentPosition(current, declared, tuple(fragments)))
        fragments.clear()

    for number, line in enumerate(text.splitlines(), start=1):
        header = _HEADER.fullmatch(line)
        if header:
            finish_position()
            current, declared = map(int, header.groups())
            if not 1 <= current <= len(query) - fragment_length + 1 or current in seen:
                raise ValueError(f"Duplicate or out-of-range query position {current}")
            if declared < 1:
                raise ValueError(f"Position {current} must declare a positive neighbor count")
            seen.add(current)
        elif not line.strip():
            finish_fragment()
        elif line.lstrip().startswith("#"):
            continue
        else:
            if current is None:
                raise ValueError(f"Fragment data before a position header at line {number}")
            residues.append(_residue(line, number))
    finish_position()
    if not positions:
        raise ValueError("Rosetta fragment file contains no positions")
    expected = set(range(1, len(query) - fragment_length + 2))
    if require_complete and seen != expected:
        raise ValueError(f"Incomplete query position coverage; missing {sorted(expected - seen)}")
    return RosettaFragmentLibrary(query, fragment_length, digest, tuple(positions))
