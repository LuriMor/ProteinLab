"""Isolated numerical terms from Rosetta 3.7 centroid scoring."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Default ClassicAbinitio scorefunction weights for stages I and IV, respectively.
ROSETTA_SCORE0_VDW_WEIGHT = 0.1
ROSETTA_SCORE3_RG_WEIGHT = 3.0


@dataclass(frozen=True, slots=True)
class RosettaCentroidBumpTable:
    atom_types: tuple[str, ...]
    squared_thresholds: NDArray[np.float64]
    source_sha256: str


def load_rosetta_centroid_bump_table(
    path: Path, atom_types: Sequence[str], *, expected_sha256: str | None = None
) -> RosettaCentroidBumpTable:
    """Load Rosetta atom_vdw.txt in the supplied centroid atom-type order.

    The source gives one named row per tabulated type and columns in the same
    source order. Known atom types omitted from the source have zero thresholds.
    """
    source = path.read_bytes()
    digest = sha256(source).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Rosetta bump table checksum does not match")
    tokens = [line.split() for line in source.decode("ascii").splitlines()]
    if not tokens or any(len(row) != len(tokens) + 1 for row in tokens):
        raise ValueError("Rosetta bump table must contain a square matrix with named rows")

    atom_types = tuple(atom_types)
    indices = {name: i for i, name in enumerate(atom_types)}
    names = [row[0] for row in tokens]
    if len(indices) != len(atom_types) or len(set(names)) != len(names):
        raise ValueError("Rosetta atom types must have unique names")
    if any(name not in indices for name in names):
        raise ValueError("Rosetta bump table contains an unknown atom type")

    values = np.asarray([row[1:] for row in tokens], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Squared bump thresholds must be finite and nonnegative")
    position = [indices[name] for name in names]
    table = np.zeros((len(atom_types), len(atom_types)), dtype=np.float64)
    table[np.ix_(position, position)] = values
    table.setflags(write=False)
    return RosettaCentroidBumpTable(atom_types, table, digest)


def rosetta_centroid_vdw(
    pair_distances_squared: ArrayLike, bump_distances_squared: ArrayLike
) -> float:
    """Return the unweighted Rosetta ``vdw`` contribution of one residue pair.

    Pass one squared distance and prelooked-up squared bump threshold (Å²) per
    eligible atom pair, in atom visitation order. Eligibility and pair counting
    belong to the caller. A zero threshold has no clash contribution. The return
    value includes the method's 0.8 prefactor and can be summed across residue
    pairs before multiplying by the active scorefunction weight.
    """
    distances = np.asarray(pair_distances_squared, dtype=np.float64)
    thresholds = np.asarray(bump_distances_squared, dtype=np.float64)
    if distances.ndim != 1 or distances.shape != thresholds.shape:
        raise ValueError("Squared distances and thresholds must be equally sized vectors")
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Squared distances must be finite and nonnegative")
    if not np.isfinite(thresholds).all() or np.any(thresholds < 0):
        raise ValueError("Squared bump thresholds must be finite and nonnegative")

    score = 0.0
    for distance_squared, bump_squared in zip(distances.tolist(), thresholds.tolist()):
        clash = bump_squared - distance_squared
        if clash > 0.0:
            score += clash * clash / bump_squared
    return 0.8 * score


def rosetta_centroid_rg(
    neighbor_coordinates: ArrayLike, *, include: ArrayLike | None = None
) -> float:
    """Return the unweighted Rosetta 3.7 ``rg`` term in ångströms.

    Supply one Rosetta ``nbr_atom_xyz`` coordinate per residue in pose order.
    Mark virtual and REPLONLY residues False in ``include`` or omit their rows.
    The selected coordinates receive equal weight and use a denominator of N−1.
    """
    coordinates = np.asarray(neighbor_coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("Neighbor coordinates must have shape (N, 3)")
    if include is not None:
        mask = np.asarray(include)
        if mask.shape != (len(coordinates),) or mask.dtype.kind != "b":
            raise ValueError("Include must be a boolean mask with one entry per residue")
        coordinates = coordinates[mask]
    count = len(coordinates)
    if count < 2:
        raise ValueError("Rosetta radius requires at least two included residues")
    if not np.isfinite(coordinates).all():
        raise ValueError("Included neighbor coordinates must be finite")

    # Accumulate in residue order as in RG_Energy_Fast::calculate_rg_score.
    points = coordinates.tolist()
    center_x = center_y = center_z = 0.0
    for x, y, z in points:
        center_x += x
        center_y += y
        center_z += z
    inverse_count = 1.0 / count
    center_x *= inverse_count
    center_y *= inverse_count
    center_z *= inverse_count

    squared_displacements = 0.0
    for x, y, z in points:
        dx, dy, dz = x - center_x, y - center_y, z - center_z
        squared_displacements += dx * dx + dy * dy + dz * dz
    return sqrt(squared_displacements / (count - 1))
