"""Nominate Ramachandran-supported torsion proposals by exact Cα compactness."""

from math import pi

import numpy as np

COMPACT_PIVOT_POLICY = "conditional-centroid-pivot-v1"
TRIALS_PER_PIVOT = 16


def radius_squared_delta(
    xyz: np.ndarray, sites: np.ndarray, axes: np.ndarray, rotation: np.ndarray
) -> np.ndarray:
    """Return each single-pivot change in squared Cα radius in Å²."""
    ca = xyz[:, 1]
    pivots = ca[sites]
    axis = np.where(axes[:, None] == 0, pivots - xyz[sites, 0], xyz[sites, 2] - pivots)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    prefix = np.cumsum(ca, axis=0)
    left_count = sites[:, None] + 1
    right_count = len(ca) - left_count
    left = prefix[sites] / left_count - pivots
    right = (prefix[-1] - prefix[sites]) / right_count - pivots
    radial = right - (axis * right).sum(axis=-1, keepdims=True) * axis
    change = (np.cos(rotation)[:, None] - 1) * radial
    change += np.sin(rotation)[:, None] * np.cross(axis, radial)
    # Rigid within-partition radii cancel. The squared distance between
    # centroids changes only through the left centroid's dot product.
    return -2 * (left_count[:, 0] * right_count[:, 0] / len(ca)**2) * (left * change).sum(axis=-1)


class CompactPivots:
    def __init__(self, sequence: str, priors: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.priors = priors
        self.axes = np.asarray([
            (i, axis)
            for i in range(1, len(sequence) - 1)
            for axis in (0, 1)
            if axis == 1 or sequence[i] != "P"
        ], dtype=np.intp)

    def propose(
        self, angles: np.ndarray, xyz: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        sites, axes = self.axes[rng.integers(len(self.axes), size=TRIALS_PER_PIVOT)].T
        old = angles[sites, axes]
        replacements = old.copy()
        for trial, (site, axis) in enumerate(zip(sites, axes, strict=True)):
            values, grid = self.priors[site]
            other = (angles[site, 1 - axis] + pi) % (2 * pi)
            index = int(other * len(grid) / (2 * pi)) % len(grid)
            conditional = values[:, index] if axis == 0 else values[index, :]
            total = conditional.sum()
            if total:
                replacements[trial] = rng.choice(grid, p=conditional / total)
        choice = np.argmin(radius_squared_delta(xyz, sites, axes, replacements - old))
        result = angles.copy()
        result[sites[choice], axes[choice]] = replacements[choice]
        return result
