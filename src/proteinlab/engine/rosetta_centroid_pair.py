"""Canonical Rosetta 3.7/3.15 centroid pair term for supplied graph edges."""

from bisect import bisect_left
from collections.abc import Iterable
from hashlib import sha256
from math import isfinite
from operator import index
from pathlib import Path

import numpy as np

# database/scoring/score_functions/EnvPairPotential/pair_log.txt in both releases
ROSETTA_PAIR_LOG_SHA256 = "20cde8cd7f123ec674782e778ded6be6b0ae7869ad7c1ee720d20445a0dd23e8"

_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AMINO_ACID_ROWS = {residue: row for row, residue in enumerate(_AMINO_ACIDS)}
_BLEND_WINDOWS = ((25.0, 0.5), (56.25, 0.65), (100.0, 1.0), (144.0, 1.2))
_UPPER_BREAKS = tuple(center + pad for center, pad in _BLEND_WINDOWS[:-1])
_CUTOFF_SQUARED = 12.05 * 12.05
# CenPairEnergy uses a C++ float literal before promoting to Real for multiplication.
_PAIR_SCALE = float(np.float32(2.019))

RosettaCentroidPairTable = tuple[tuple[tuple[float, ...], ...], ...]


def load_rosetta_centroid_pair_table(path: str | Path) -> RosettaCentroidPairTable:
    """Load the five 20×20 canonical-Rosetta matrices from a local database."""
    contents = Path(path).read_bytes()
    if sha256(contents).hexdigest() != ROSETTA_PAIR_LOG_SHA256:
        raise ValueError("Centroid pair table differs from Rosetta 3.7/3.15 pair_log.txt")
    rows = tuple(tuple(map(float, line.split()[3:])) for line in contents.splitlines())
    residue_types = len(_AMINO_ACIDS)
    return tuple(
        rows[start : start + residue_types] for start in range(0, len(rows), residue_types)
    )


def rosetta_centroid_pair(
    eligible_edges: Iterable[tuple[str, str, int, float]], table: RosettaCentroidPairTable
) -> float:
    """Return the unweighted ``pair`` score with default unit secondary-structure weights.

    Each edge supplies two canonical residue identities in pose order, the
    polymeric sequence separation and the squared Rosetta neighbor-atom distance
    in Å². Supply each energy-graph edge once in score traversal order. Omit
    nonprotein, REPLONLY, unknown and disulfide-excluded edges before calling.
    """
    total = 0.0
    for first, second, separation, distance_squared in eligible_edges:
        if first not in _AMINO_ACID_ROWS or second not in _AMINO_ACID_ROWS:
            raise ValueError("A centroid pair must contain two canonical amino acids")
        separation = index(separation)
        if separation < 0:
            raise ValueError("Polymeric sequence separation must be nonnegative")
        if not isfinite(distance_squared) or distance_squared < 0.0:
            raise ValueError("Squared neighbor distance must be finite and nonnegative")
        if separation <= 8 or distance_squared > _CUTOFF_SQUARED:
            continue

        layer = bisect_left(_UPPER_BREAKS, distance_squared)
        center, pad = _BLEND_WINDOWS[layer]
        fraction = (distance_squared + (pad - center)) * (0.5 / pad)
        fraction = min(1.0, max(0.0, fraction))
        i, j = _AMINO_ACID_ROWS[first], _AMINO_ACID_ROWS[second]
        score = (1.0 - fraction) * table[layer][i][j] + fraction * table[layer + 1][i][j]
        total += score * _PAIR_SCALE
    return total
