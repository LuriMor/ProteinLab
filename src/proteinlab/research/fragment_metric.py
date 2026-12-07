"""Classical Cα trace estimation from same-donor experimental fragments.

One donor PDB contributes at most one distance per pair. Use the median and
scaled median absolute deviation across independent donor observations. The
trace is an approximate starting shape. Fixed-valence reconstruction and
physical validation are separate stages.
"""

from collections.abc import Mapping

import numpy as np

ROUNDS = 48
MIN_SUPPORT = 4


def _signed_volume(points):
    delta = np.diff(points, axis=-2)
    delta /= np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-12)
    return np.einsum(
        "...i,...i->...", delta[..., 0, :], np.cross(delta[..., 1, :], delta[..., 2, :])
    )


def _add_chain_observations(chain, matches, coordinates, distance_map, volume_map):
    if len(matches) < 2:
        return
    sites = np.asarray(sorted(matches), dtype=int)
    donor = np.asarray([matches[k][2] for k in sites], dtype=int)
    ij = np.triu_indices(len(sites), 1)
    query_step = sites[ij[1]] - sites[ij[0]]
    donor_step = donor[ij[1]] - donor[ij[0]]
    valid = ((query_step < 6) & (query_step == donor_step)) | (
        (query_step >= 6) & (donor_step >= 3)
    )
    ca = np.stack([coordinates[chain][k] for k in donor])
    first, second = (sub[valid] for sub in ij)
    separation = np.linalg.norm(ca[first] - ca[second], axis=1)
    for a, b, value in zip(first, second, separation, strict=True):
        i, j = sites[a], sites[b]
        key = (matches[i][0] + matches[j][0], chain)
        if (i, j) not in distance_map or key < distance_map[i, j][0]:
            distance_map[i, j] = (key, float(value))
    for start in sites:
        group = range(start, start + 4)
        if not all(index in matches for index in group):
            continue
        positions = [matches[index][2] for index in group]
        if positions != list(range(positions[0], positions[0] + 4)):
            continue
        key = (sum(matches[index][0] for index in group), chain)
        if start not in volume_map or key < volume_map[start][0]:
            volume_map[start] = (
                key,
                float(_signed_volume(np.stack([coordinates[chain][k] for k in positions]))),
            )


def estimate_fragment_distances(
    length: int,
    placements: Mapping[str, Mapping[int, tuple[int, int, int]]],
    coordinates: Mapping[str, Mapping[int, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool validated source placements into distances and signed Cα volumes.

    Each placement maps a query residue to its rank, centrality tie-break
    and donor residue index. Only rank and donor index enter this stage.
    """
    if length < 4:
        raise ValueError("At least four residues are required for a Cα trace")
    chains_by_pdb = {}
    for chain in placements:
        chains_by_pdb.setdefault(chain[:4].upper(), []).append(chain)
    all_distances = [[[] for _ in range(length)] for _ in range(length)]
    all_volumes = [[] for _ in range(length - 3)]
    for chains in chains_by_pdb.values():
        distance_map, volume_map = {}, {}
        for chain in chains:
            _add_chain_observations(chain, placements[chain], coordinates, distance_map, volume_map)
        for (first, second), (_, value) in distance_map.items():
            all_distances[first][second].append(value)
        for site, (_, value) in volume_map.items():
            all_volumes[site].append(value)
    expected = np.zeros((length, length), dtype=float)
    weight = np.zeros_like(expected)
    support = np.zeros_like(expected, dtype=int)
    for i, j in zip(*np.triu_indices(length, 1), strict=True):
        values = all_distances[i][j]
        if len(values) < MIN_SUPPORT:
            continue
        median = np.median(values)
        spread = np.median(np.abs(values - median)) * 1.4826
        expected[i, j] = expected[j, i] = median
        support[i, j] = support[j, i] = len(values)
        weight[i, j] = weight[j, i] = (len(values) / (len(values) + 4)) / (spread**2 + 0.25)
    for i in range(length - 1):
        # Enforce the canonical Cα spacing if no same-donor pair is available.
        if weight[i, i + 1] == 0.0:
            weight[i, i + 1] = weight[i + 1, i] = 4.0
            expected[i, i + 1] = expected[i + 1, i] = 3.8
    signs = np.asarray(
        [np.median(column) if len(column) >= MIN_SUPPORT else 0.0 for column in all_volumes]
    )
    return expected, weight, support, signs


def embed_fragment_distances(
    expected: np.ndarray, weight: np.ndarray, signs: np.ndarray
) -> tuple[np.ndarray, list[float], float]:
    """Recover a Cα trace by distance embedding and donor-handedness scoring."""
    complete = np.where(weight > 0, expected, np.inf)
    np.fill_diagonal(complete, 0)
    for index in range(len(complete)):
        complete = np.minimum(complete, complete[:, index, None] + complete[None, index, :])
    squared = complete**2
    mean = squared.mean(axis=0)
    gram = -0.5 * (squared - mean[:, None] - mean[None, :] + mean.mean())
    values, vectors = np.linalg.eigh(gram)
    coordinates = vectors[:, -3:] * np.sqrt(np.maximum(values[-3:], 0))
    solve = np.linalg.pinv(np.diag(weight.sum(axis=1)) - weight, hermitian=True)
    trace = []
    for step in range(ROUNDS + 1):
        distance = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
        trace.append(float(0.5 * np.sum(weight * (distance - expected) ** 2)))
        if step == ROUNDS:
            break
        coupling = weight * expected / np.maximum(distance, 1e-12)
        coordinates = solve @ (coupling.sum(axis=1)[:, None] * coordinates - coupling @ coordinates)
    if not np.isfinite(coordinates).all() or np.max(np.diff(trace)) >= 1e-7:
        raise ValueError("Fragment distance embedding failed to converge monotonically")
    four = coordinates[np.arange(len(coordinates) - 3)[:, None] + np.arange(4)]
    chirality = float(signs @ _signed_volume(four))
    return coordinates * np.asarray([-1, 1, 1]) if chirality < 0 else coordinates, trace, chirality
