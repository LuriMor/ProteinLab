"""Default Rosetta 3.7/3.15 centroid neighbor counts, env and cbeta scores."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from operator import index
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

# database/scoring/score_functions/EnvPairPotential, identical in both releases
ROSETTA_ENV_LOG_SHA256 = "259971e181df0d156d8542343d56d10ce384a33a19018ad74ad2e3c037299ab2"
ROSETTA_CBETA_DEN_SHA256 = "7bf70655fd74e92f1ef8ce2046ebb46bf30daabfdd0f84bef514e54d83c83975"

_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AMINO_ACID_ROWS = {residue: row for row, residue in enumerate(_AMINO_ACIDS)}
_SIX_UPPER = 36.0 + 0.6
_TEN_UPPER = 100.0 + 1.0
_TWELVE_UPPER = 144.0 + 1.2


@dataclass(frozen=True, slots=True)
class RosettaCentroidEnvironmentTables:
    """The 20×40 canonical env rows and the two 45-bin cbeta density tables."""

    env_log: tuple[tuple[float, ...], ...]
    cbeta_den6: tuple[float, ...]
    cbeta_den12: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RosettaCentroidNeighborCounts:
    """Fractional counts within 6 Å, within 10 Å, and in the 6–12 Å shell."""

    fcen6: tuple[float, ...]
    fcen10: tuple[float, ...]
    fcen12: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RosettaCentroidEnvironmentScores:
    """The env and cbeta terms before applying scorefunction weights."""

    env: float
    cbeta: float


def load_rosetta_centroid_environment_tables(
    env_log_path: str | Path, cbeta_den_path: str | Path
) -> RosettaCentroidEnvironmentTables:
    """Load the pinned canonical tables from a caller's Rosetta database."""
    env_data = Path(env_log_path).read_bytes()
    if sha256(env_data).hexdigest() != ROSETTA_ENV_LOG_SHA256:
        raise ValueError("Environment table differs from Rosetta 3.7/3.15 env_log.txt")
    cbeta_data = Path(cbeta_den_path).read_bytes()
    if sha256(cbeta_data).hexdigest() != ROSETTA_CBETA_DEN_SHA256:
        raise ValueError("Density table differs from Rosetta 3.7/3.15 cbeta_den.txt")
    env_log = tuple(tuple(map(float, row.split()[2:])) for row in env_data.splitlines())
    cbeta_den6, cbeta_den12 = (
        tuple(map(float, row.split()[1:])) for row in cbeta_data.splitlines()
    )
    return RosettaCentroidEnvironmentTables(env_log, cbeta_den6, cbeta_den12)


def rosetta_centroid_neighbor_counts(
    residue_count: int, protein_edges: Iterable[tuple[int, int, float]]
) -> RosettaCentroidNeighborCounts:
    """Compute the shared census on the protein-protein edges of the energy graph.

    Supply each upper edge once, in scoring-graph traversal order, as two
    zero-based residue indices and its squared Rosetta neighbor-atom distance
    in Å². Protein residues marked REPLONLY can still contribute to the census.
    """
    if residue_count < 0:
        raise ValueError("Residue count must be nonnegative")
    fcen6 = [1.0] * residue_count
    fcen10 = [1.0] * residue_count
    fcen12 = [0.0] * residue_count
    seen = set()
    for left, right, distance_squared in protein_edges:
        left, right = index(left), index(right)
        if not 0 <= left < right < residue_count:
            raise ValueError("An upper edge requires 0 <= left < right < residue count")
        if (left, right) in seen:
            raise ValueError("An upper edge can occur only once")
        seen.add((left, right))
        if not isfinite(distance_squared) or distance_squared < 0.0:
            raise ValueError("Squared edge distance must be finite and nonnegative")
        if distance_squared > _TWELVE_UPPER:
            continue

        if distance_squared <= _TEN_UPPER:
            within_ten = min((_TEN_UPPER - distance_squared) * (0.5 / 1.0), 1.0)
            fcen10[left] += within_ten
            fcen10[right] += within_ten
        if distance_squared <= _SIX_UPPER:
            within_six = min((_SIX_UPPER - distance_squared) * (0.5 / 0.6), 1.0)
            fcen6[left] += within_six
            fcen6[right] += within_six
            shell = 1.0 - within_six
        else:
            shell = min((_TWELVE_UPPER - distance_squared) * (0.5 / 1.2), 1.0)
        fcen12[left] += shell
        fcen12[right] += shell

    return RosettaCentroidNeighborCounts(
        tuple(44.9999 if value >= 45.0 else value for value in fcen6),
        tuple(30.9999 if value >= 31.0 else value for value in fcen10),
        tuple(44.9999 if value >= 45.0 else max(1.0, value) for value in fcen12),
    )


def _interpolate_density(table: tuple[float, ...], count: float) -> float:
    lower_bin = int(count)
    fraction = count - lower_bin
    return (1.0 - fraction) * table[lower_bin - 1] + fraction * table[lower_bin]


def rosetta_centroid_environment_scores(
    sequence: str,
    counts: RosettaCentroidNeighborCounts,
    tables: RosettaCentroidEnvironmentTables,
    *,
    include: ArrayLike | None = None,
) -> RosettaCentroidEnvironmentScores:
    """Score canonical amino acids with the default unit secondary-structure weights.

    ``include`` marks residues eligible for scoring. Omit nonprotein, REPLONLY
    and unknown residues with this mask, independently of census eligibility.
    """
    size = len(sequence)
    if (len(counts.fcen6), len(counts.fcen10), len(counts.fcen12)) != (size,) * 3:
        raise ValueError("Neighbor counts must cover every residue")
    if include is None:
        selected = [True] * size
    else:
        mask = np.asarray(include)
        if mask.shape != (size,) or mask.dtype.kind != "b":
            raise ValueError("Include must be a boolean mask with one entry per residue")
        selected = mask.tolist()

    env = cbeta = 0.0
    for residue, count6, count10, count12, keep in zip(
        sequence, counts.fcen6, counts.fcen10, counts.fcen12, selected
    ):
        if not keep:
            continue
        if residue not in _AMINO_ACID_ROWS:
            raise ValueError(f"Expected a canonical amino acid, got {residue!r}")
        if not (1.0 <= count6 < 45.0 and 1.0 <= count10 < 31.0 and 1.0 <= count12 < 45.0):
            raise ValueError("Neighbor counts must lie within the Rosetta census bounds")
        env_bin = int(count10) - 1
        env += 2.019 * tables.env_log[_AMINO_ACID_ROWS[residue]][env_bin]
        cbeta6 = _interpolate_density(tables.cbeta_den6, count6)
        cbeta12 = _interpolate_density(tables.cbeta_den12, count12)
        cbeta += 2.667 * (cbeta6 + cbeta12) * 0.3
    return RosettaCentroidEnvironmentScores(env, cbeta)
