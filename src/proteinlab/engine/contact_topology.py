"""Soft nonlocal Cα contacts for comparing sampled conformations."""

import numpy as np

MIN_SEQUENCE_SEPARATION = 6
CONTACT_FULL_ANGSTROM = 7.0
CONTACT_ZERO_ANGSTROM = 9.0


def soft_contacts(coordinates: np.ndarray, pairs: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Return one contact vector per input Cα trace, preserving sequence indices."""
    i, j = pairs
    distances = np.linalg.norm(coordinates[..., i, :] - coordinates[..., j, :], axis=-1)
    return np.clip(
        (CONTACT_ZERO_ANGSTROM - distances) / (CONTACT_ZERO_ANGSTROM - CONTACT_FULL_ANGSTROM),
        0,
        1,
    )


def contact_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Normalized squared difference, with two empty contact maps equivalent."""
    denominator = float(first @ first + second @ second)
    difference = first - second
    return float(difference @ difference) / denominator if denominator else 0.0
