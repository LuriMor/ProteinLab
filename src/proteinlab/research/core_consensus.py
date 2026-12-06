"""Fixed-correspondence structural support from other seed trajectories."""

import numpy as np


def reference_free_core_similarity(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Compare Cα trace batches by proper, robust fixed-index superposition.

    The alignment maximizes a bounded similarity summed over all sequence sites.
    Local outliers receive less leverage during fitting, but remain in the score
    denominator. This internal comparison never changes residue correspondence.
    """
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if (
        first.ndim != 3
        or second.ndim != 3
        or first.shape[1:] != second.shape[1:]
        or first.shape[-1] != 3
        or first.shape[1] < 3
        or not len(first)
        or not len(second)
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("Expected two finite matching batches of Cα traces")

    length = first.shape[1]
    # Use the TM-score length scale as a robust alignment kernel. Here the
    # correspondence is fixed and finite weighted iterations approximate the fit.
    scale2 = max(0.5, 1.24 * np.cbrt(length - 15) - 1.8) ** 2
    x, y = first[:, None], second[None, :]
    whole = np.ones(length)
    prefix = np.arange(length) < length // 2
    starts = (whole, prefix, ~prefix) if length >= 6 else (whole,)
    shape = (len(first), len(second), length)
    best = np.zeros(shape[:2])
    # A global least-squares start can place the fit in between two displaced
    # halves, missing both. The two half starts still score every residue.
    for start in starts:
        weights = np.broadcast_to(start, shape)
        for _ in range(5):
            norm = weights.sum(axis=-1, keepdims=True)
            centered_x = x - (weights[..., None] * x).sum(axis=-2, keepdims=True) / norm[..., None]
            centered_y = y - (weights[..., None] * y).sum(axis=-2, keepdims=True) / norm[..., None]
            covariance = np.einsum("...ni,...n,...nj->...ij", centered_x, weights, centered_y)
            left, _, right = np.linalg.svd(covariance)
            left[..., :, -1] *= np.where(np.linalg.det(left @ right) < 0, -1, 1)[..., None]
            difference = centered_x @ (left @ right) - centered_y
            squared = np.einsum("...ni,...ni->...n", difference, difference)
            membership = 1.0 / (1.0 + squared / scale2)
            best = np.maximum(best, membership.mean(axis=-1))
            weights = membership**2
    return best


def seed_held_out_core_support(
    candidates: np.ndarray, seeds: np.ndarray, voters: dict[int, np.ndarray]
) -> np.ndarray:
    """Average nearest support across equally weighted independent seed banks.

    A seed votes through its best matching retained trace, regardless of exact
    repetitions or how many near-duplicates it contributed. The source seed is
    held out even when multiple solver arms share that seed.
    """
    seeds = np.asarray(seeds)
    if seeds.shape != (len(candidates),) or len(voters) < 3 or not set(seeds) <= voters.keys():
        raise ValueError("Expected registered source seeds and at least three distinct voter seeds")
    support = np.empty(len(candidates))
    for seed in sorted(set(seeds)):
        indexes = np.flatnonzero(seeds == seed)
        scores = [
            reference_free_core_similarity(candidates[indexes], references).max(axis=1)
            for owner, references in sorted(voters.items())
            if owner != seed
        ]
        support[indexes] = np.mean(scores, axis=0)
    return support
