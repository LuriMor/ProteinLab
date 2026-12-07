"""Rank an existing fold archive by broad inferred Cβ distances."""

from dataclasses import dataclass

import numpy as np

from proteinlab.engine.casp.orientation import beta_coordinates, local_beta_offsets
from proteinlab.engine.casp.pair_embedding import MIN_MASS
from proteinlab.engine.casp.pair_geometry import DISTANCE_CENTERS, PairGeometryGuide

BROAD_DISTANCE_RANK_POLICY = "broad-inferred-cbeta-stress-v1"


@dataclass(frozen=True, slots=True)
class BroadDistanceRank:
    first: np.ndarray
    second: np.ndarray
    expected: np.ndarray
    weights: np.ndarray
    local_beta: np.ndarray

    def score(self, coordinates: np.ndarray) -> np.ndarray:
        beta, _ = beta_coordinates(np, coordinates, self.local_beta)
        return np.fromiter(
            (
                np.sqrt(
                    np.average(
                        (
                            np.linalg.norm(row[self.first] - row[self.second], axis=-1)
                            - self.expected
                        )
                        ** 2,
                        weights=self.weights,
                    )
                )
                for row in beta
            ),
            dtype=float,
            count=len(beta),
        )


def prepare_rank(guide: PairGeometryGuide) -> BroadDistanceRank | None:
    first, second = np.triu_indices(len(guide.sequence), 6)
    source = guide.distance_distributions
    p = source[first, second, 1:].astype(float) + source[second, first, 1:].astype(float)
    p *= 0.5
    mass = p.sum(axis=1)
    keep = mass >= MIN_MASS
    if not np.any(keep):
        return None
    probabilities = p[keep] / mass[keep, None]
    expected = probabilities @ DISTANCE_CENTERS
    variance = np.maximum(0, probabilities @ DISTANCE_CENTERS**2 - expected**2)
    return BroadDistanceRank(
        first[keep],
        second[keep],
        expected,
        mass[keep] / (variance + 0.25),
        local_beta_offsets(guide.sequence),
    )
