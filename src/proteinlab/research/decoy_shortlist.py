"""Select diverse sequence-indexed decoys without reference or packing labels."""

import numpy as np

from proteinlab.engine.contact_topology import MIN_SEQUENCE_SEPARATION
from proteinlab.research.contact_consensus import _midranks


def diversifying_decoy_order(
    coordinates: np.ndarray,
    stock: np.ndarray,
    existing: np.ndarray,
    limit: int,
) -> np.ndarray:
    """Balance stock score, relative radius, and nearest shape novelty.

    ``existing[0]`` is the archived winner's trace. All existing candidates
    count against the novelty of a proposed addition. Logarithmic nonlocal
    pair distances compare shape with fixed residue correspondence, without
    letting very long distances dominate absolute differences.
    """
    coordinates, stock, existing = map(np.asarray, (coordinates, stock, existing))
    if (
        coordinates.ndim != 3
        or existing.ndim != 3
        or coordinates.shape[1:] != existing.shape[1:]
        or coordinates.shape[-1] != 3
        or coordinates.shape[1] <= MIN_SEQUENCE_SEPARATION
        or stock.shape != (len(coordinates),)
        or not len(existing)
        or not 0 <= limit <= len(coordinates)
        or not all(np.isfinite(x).all() for x in (coordinates, stock, existing))
    ):
        raise ValueError("Expected finite corresponding traces with a fixed admissible slot budget")
    if limit == 0:
        return np.empty(0, dtype=int)
    centered = coordinates - coordinates.mean(axis=1, keepdims=True)
    radius_squared = np.mean(np.einsum("...i,...i->...", centered, centered), axis=1)
    parent = existing[0] - existing[0].mean(axis=0)
    parent_radius_squared = np.mean(np.einsum("ni,ni->n", parent, parent))
    if parent_radius_squared <= 0 or (radius_squared <= 0).any():
        raise ValueError("Decoy radius must be positive")
    low, high = np.triu_indices(coordinates.shape[1], MIN_SEQUENCE_SEPARATION)

    def signatures(traces):
        distance = np.linalg.norm(traces[:, low] - traces[:, high], axis=-1)
        return np.log(np.maximum(distance, 1.0))

    signature = signatures(coordinates)
    novelty = np.full(len(stock), np.inf)

    def update(reference):
        delta = signature - reference
        np.minimum(novelty, np.einsum("ni,ni->n", delta, delta), out=novelty)

    for anchor in signatures(existing):
        update(anchor)
    compactness = np.abs(np.log(radius_squared / parent_radius_squared))
    candidates = np.arange(len(stock))
    orders = []
    for _ in range(limit):
        ranks = np.stack(
            [_midranks(feature[candidates]) for feature in (stock, compactness, -novelty)]
        )
        order = np.lexsort((candidates, stock[candidates], ranks.sum(axis=0), ranks.max(axis=0)))
        selected = int(candidates[order[0]])
        orders.append(selected)
        candidates = candidates[candidates != selected]
        update(signature[selected])
    return np.array(orders)
