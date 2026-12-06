"""Rosetta 3.7/3.15 centroid packing term for caller-supplied residue pairs."""

from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

# database/scoring/score_functions/EnvPairPotential/cenpack_log.txt in both releases
ROSETTA_CENPACK_TABLE_SHA256 = "34d37ef5e5e47028a35e1ba1aa0f2e8139a313205738ce0f8e28c2c5af076fdf"
ROSETTA_SCORE2_CENPACK_WEIGHT = 0.5
ROSETTA_SCORE5_CENPACK_WEIGHT = 0.5
ROSETTA_SCORE3_CENPACK_WEIGHT = 1.0

_BIN_COUNT = 120
_CUTOFF_SQUARED = 12.05 * 12.05


def load_rosetta_cenpack_table(path: str | Path) -> tuple[float, ...]:
    """Read the checksum-pinned packing table from a local Rosetta database."""
    contents = Path(path).read_bytes()
    if sha256(contents).hexdigest() != ROSETTA_CENPACK_TABLE_SHA256:
        raise ValueError("Centroid packing table differs from Rosetta 3.7/3.15 cenpack_log.txt")
    # The first 120 rows are indexed bins. The remaining lines are source notes.
    return tuple(float(line.split()[2]) for line in contents.splitlines()[:_BIN_COUNT])


def rosetta_centroid_cenpack(
    pair_distances_squared: ArrayLike,
    polymeric_separations: ArrayLike,
    table: ArrayLike,
) -> float:
    """Return the unweighted ``cenpack`` term from the supplied residue pairs.

    Supply the squared distances (Å²) between Rosetta neighbor atoms and the
    polymeric sequence distances in scoring order. Each eligible energy-graph
    edge appears once. Omit nonprotein, REPLONLY, unknown and disulfide-excluded
    pairs before calling. This function applies the remaining sequence and
    distance gates and returns the term before scorefunction weighting.
    """
    distances = np.asarray(pair_distances_squared, dtype=np.float64)
    separations = np.asarray(polymeric_separations)
    bins = np.asarray(table, dtype=np.float64)
    if distances.ndim != 1 or distances.shape != separations.shape:
        raise ValueError(
            "Squared distances and polymeric separations must be equally sized vectors"
        )
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Squared distances must be finite and nonnegative")
    if separations.size and (separations.dtype.kind not in "iu" or np.any(separations < 0)):
        raise ValueError("Polymeric separations must be nonnegative integers")
    if bins.shape != (_BIN_COUNT,) or not np.isfinite(bins).all():
        raise ValueError("Centroid packing table must contain 120 finite values")

    score = 0.0
    values = bins.tolist()
    for distance_squared, separation in zip(distances.tolist(), separations.tolist()):
        if separation > 8 and distance_squared <= _CUTOFF_SQUARED:
            bin_index = min(_BIN_COUNT, int(sqrt(distance_squared) * 10.0 + 1.0))
            score += 2.0 * values[bin_index - 1]
    return score
