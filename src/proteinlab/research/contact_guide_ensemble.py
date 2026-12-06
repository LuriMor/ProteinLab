"""Rank long-range contact bundles using observed or factorized peer support."""

import numpy as np


def soft_contacts(distances: np.ndarray) -> np.ndarray:
    """A discovery-window membership, full below 8 Å and zero at 12 Å."""
    return np.clip((12.0 - distances) / 4.0, 0.0, 1.0)


def bundle_support(groups):
    """Average same-frame and factorized support within each equal-weight seed.

    Each group contains one (frames × edges) array per solver. The product
    expectation is computed inside each trajectory, before averaging over solvers.
    """
    measured, factorized = [], []
    for group in groups:
        joint, independent = [], []
        for frames in group:
            mean = frames.mean(axis=0)
            joint.append(frames.T @ frames / len(frames))
            independent.append(np.outer(mean, mean))
        measured.append(np.mean(joint, axis=0))
        factorized.append(np.mean(independent, axis=0))
    return np.asarray(measured), np.asarray(factorized)


def nominate(edges, distances, observed, independent, *, criterion="occurrence"):
    """Select two tile-distinct edges with matched starting reach and graph degree."""
    first, second = np.triu_indices(len(edges), k=1)
    distinct = np.any(edges[first] // 6 != edges[second] // 6, axis=1)
    first, second = first[distinct], second[distinct]
    if not len(first):
        return None

    def order(support):
        values = support[:, first, second]
        return np.lexsort(
            (
                second,
                first,
                distances[first] + distances[second],
                -values.mean(axis=0),
                -values.min(axis=0),
            )
        )

    baseline = order(independent)[0]
    sorted_bins = np.sort(
        np.floor((distances[np.stack((first, second), axis=1)] - 8.0) / 5.0), axis=1
    )
    overlaps = np.any(edges[first, :, None] == edges[second, None, :], axis=(1, 2))
    matched = np.all(sorted_bins == sorted_bins[baseline], axis=1) & (
        overlaps == overlaps[baseline]
    )
    support = observed
    if criterion == "lift":
        expected = independent[:, first, second]
        minimum = expected[:, baseline : baseline + 1] * 0.5
        matched &= np.all(expected >= minimum, axis=0)
        matched &= np.all(expected > 0, axis=0)
        matched[baseline] = True
        support = np.divide(
            observed, independent, out=np.zeros_like(observed), where=independent > 0
        )
    elif criterion != "occurrence":
        raise ValueError("Expected an occurrence or lift guide criterion")
    winner = next(i for i in order(support) if matched[i])

    def pairing(index):
        return int(first[index]), int(second[index])

    return pairing(baseline), pairing(winner), int(matched.sum())


def diverse_bundle(edges, distances, observed, primary):
    """Find a peer-supported alternative with two different tiles at the same initial reach."""
    tile = edges // 6
    first, second = np.triu_indices(len(edges), k=1)
    choices = np.stack((first, second), axis=1)
    reach = np.sort(np.floor((distances[choices] - 8.0) / 5.0), axis=1)
    primary_reach = np.sort(np.floor((distances[list(primary)] - 8.0) / 5.0))
    shares_endpoint = np.any(edges[first, :, None] == edges[second, None, :], axis=(1, 2))
    primary_shares = np.any(edges[primary[0], :, None] == edges[primary[1], None, :])
    novel = ~np.any(np.all(tile[:, None] == tile[list(primary)], axis=2), axis=1)
    values = observed[:, first, second]
    eligible = (
        novel[first]
        & novel[second]
        & np.any(tile[first] != tile[second], axis=1)
        & (shares_endpoint == primary_shares)
        & np.all(reach == primary_reach, axis=1)
        & np.all(values > 0.0, axis=0)
    )
    for index in np.lexsort((second, first, -values.mean(axis=0), -values.min(axis=0))):
        if eligible[index]:
            return int(first[index]), int(second[index])
    return None
