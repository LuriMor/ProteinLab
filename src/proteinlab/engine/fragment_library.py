"""Versioned empirical torsion fragments and fixed sequence-only placement ranking."""

import json
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from math import cos, isfinite, radians
from pathlib import Path

import numpy as np
from Bio.Align import substitution_matrices

from proteinlab.engine.contracts import normalize_sequence

FRAGMENT_SCHEMA_VERSION = "empirical-fragments-v1"
MAX_FRAGMENT_RESIDUES = 64
PLACEMENTS_PER_WINDOW = 3


@dataclass(frozen=True, slots=True)
class TorsionFragment:
    identifier: str
    sequence: str
    phi_radians: tuple[float, ...]
    psi_radians: tuple[float, ...]
    omega_radians: tuple[float, ...]
    provenance_json: str


@dataclass(frozen=True, slots=True)
class FragmentLibrary:
    schema_version: str
    source_sha256: str
    fragments: tuple[TorsionFragment, ...]


@dataclass(frozen=True, slots=True)
class FragmentPlacement:
    fragment_index: int
    start: int
    blosum62_score: float
    reflection_sums: tuple[tuple[float, float], ...]


def load_fragment_library(
    path: Path | str, *, expected_sha256: str | None = None
) -> FragmentLibrary:
    """Load measured trans-only donor torsions; never retrieve sources implicitly."""
    payload = Path(path).read_bytes()
    digest = sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Fragment library checksum mismatch")
    document = json.loads(payload)
    if not isinstance(document, dict) or document.get("schema_version") != FRAGMENT_SCHEMA_VERSION:
        raise ValueError("Unsupported empirical fragment schema version")
    records = document.get("fragments")
    if not isinstance(records, list) or not records:
        raise ValueError("Fragment library requires a nonempty fragments list")
    fragments = []
    identifiers = set()
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise TypeError("Fragment records must be objects")
        sequence = normalize_sequence(row["sequence"])
        if not 2 <= len(sequence) <= MAX_FRAGMENT_RESIDUES:
            raise ValueError("Empirical fragments must contain 2 to 64 standard residues")
        angles = []
        for key in ("phi_degrees", "psi_degrees", "omega_degrees"):
            values = row.get(key)
            if (
                not isinstance(values, list)
                or len(values) != len(sequence)
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
                    for v in values
                )
            ):
                raise ValueError("Fragment torsions must be finite degree arrays matching sequence")
            angles.append(tuple(radians(v) for v in values))
        if any(cos(omega) >= 0 for omega in angles[2]):
            raise ValueError("Empirical fragments require measured trans peptide torsions")
        identifier = row.get("id", f"fragment-{index}")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Fragment identifiers must be unique nonempty strings")
        identifiers.add(identifier)
        fragments.append(
            TorsionFragment(
                identifier,
                sequence,
                *angles,
                json.dumps(row.get("provenance", {}), sort_keys=True, allow_nan=False),
            )
        )
    return FragmentLibrary(FRAGMENT_SCHEMA_VERSION, digest, tuple(fragments))


@cache
def _blosum62():
    return substitution_matrices.load("BLOSUM62")


def fragment_placements(
    sequence: str, library: FragmentLibrary, *, donors_per_window: int = PLACEMENTS_PER_WINDOW
) -> tuple[FragmentPlacement, ...]:
    """Keep the top BLOSUM62 donors per length and window, with stable index ties.

    This ranks only sequence compatibility, not physical energy or native accuracy.
    Every retained placement has equal proposal probability. No current-state or
    experimental-target geometry participates in this fixed mixture.
    """
    sequence = normalize_sequence(sequence)
    if type(donors_per_window) is not int or donors_per_window < 1:
        raise ValueError("Donors per fragment window must be a positive integer")
    if library.schema_version != FRAGMENT_SCHEMA_VERSION:
        raise ValueError("Unsupported empirical fragment library")
    matrix = _blosum62()
    alphabet = {code: index for index, code in enumerate(matrix.alphabet)}
    # BLOSUM62's standard-residue scores are integral. Batch lookup preserves
    # the exact scalar sums while avoiding one Python matrix access per pair.
    numeric = np.asarray(matrix, dtype=np.int16)
    target = np.array([alphabet[code] for code in sequence], dtype=np.intp)
    placements = []
    lengths = sorted(
        {len(f.sequence) for f in library.fragments if len(f.sequence) <= len(sequence)}
    )
    for length in lengths:
        donors = [(i, f) for i, f in enumerate(library.fragments) if len(f.sequence) == length]
        donor_codes = np.array(
            [[alphabet[code] for code in fragment.sequence] for _, fragment in donors],
            dtype=np.intp,
        )
        reflections = tuple(
            tuple(
                (radians(-120) + phi, radians(140) + psi)
                for phi, psi in zip(fragment.phi_radians, fragment.psi_radians, strict=True)
            )
            for _, fragment in donors
        )
        for start in range(len(sequence) - length + 1):
            scores = numeric[target[None, start : start + length], donor_codes].sum(axis=1)
            # Donors retain library order, so stable sorting preserves the old
            # explicit library-index tie-break and uniform retained mixture.
            selected = np.argsort(-scores, kind="stable")[:donors_per_window]
            for position in selected:
                index, _ = donors[position]
                placements.append(
                    FragmentPlacement(index, start, float(scores[position]), reflections[position])
                )
    return tuple(placements)
