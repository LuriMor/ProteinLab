"""Contact support across equal-weight seeds of an existing backbone ensemble."""

import numpy as np

from proteinlab.engine.contact_topology import MIN_SEQUENCE_SEPARATION, soft_contacts


def contact_support(coordinates: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Mean soft contact overlap with the other seeds, without reference inputs."""
    if (
        coordinates.ndim != 3
        or coordinates.shape[2] != 3
        or seeds.shape != (len(coordinates),)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Expected finite candidate Cα arrays with one seed per model")
    unique_seeds = np.unique(seeds)
    if len(unique_seeds) < 2:
        raise ValueError("Contact support requires at least two seeds")

    contacts = soft_contacts(
        coordinates, np.triu_indices(coordinates.shape[1], MIN_SEQUENCE_SEPARATION)
    )
    norms = np.einsum("ij,ij->i", contacts, contacts)
    denominator = norms[:, None] + norms[None, :]
    similarity = np.divide(
        2 * (contacts @ contacts.T),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    # Equal weight across seeds, independent of how many representatives each contains.
    per_seed = np.column_stack([similarity[:, seeds == seed].mean(axis=1) for seed in unique_seeds])
    return np.where(seeds[:, None] == unique_seeds, 0, per_seed).sum(axis=1) / (
        len(unique_seeds) - 1
    )


def _midranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def joint_rank_order(energies: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Prefer candidates whose worse of energy and contact support ranks is smallest."""
    if energies.ndim != 1 or energies.shape != support.shape:
        raise ValueError("Energy and support must be aligned vectors")
    energy_rank = _midranks(energies)
    support_rank = _midranks(-support)
    return np.lexsort(
        (
            np.arange(len(energies)),
            energies,
            energy_rank + support_rank,
            np.maximum(energy_rank, support_rank),
        )
    )
