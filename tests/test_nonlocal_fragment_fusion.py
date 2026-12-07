"""Numerical and provenance checks for Hybrid fragment-metric preparation."""

import numpy as np
import pytest

from proteinlab.engine.casp.pair_geometry import OUTPUT_BINS, PairGeometryGuide
from proteinlab.research.fragment_metric_packet import pack_fragment_metric, read_fragment_metric
from proteinlab.research.nonlocal_fragment_fusion import fuse_nonlocal_fragment_metric

SEQUENCE = "A" * 22


def packets(sequence=SEQUENCE):
    size = len(sequence)
    expected = np.zeros((size, size))
    weight = np.zeros_like(expected)
    support = np.zeros((size, size), dtype=int)
    sites = np.arange(size - 1)
    expected[sites, sites + 1] = expected[sites + 1, sites] = 3.8
    weight[sites, sites + 1] = weight[sites + 1, sites] = 4
    for i, j in ((0, 20), (1, 15)):
        expected[i, j] = expected[j, i] = 16
        weight[i, j] = weight[j, i] = 0.25
        support[i, j] = support[j, i] = 4
    donor = read_fragment_metric(
        sequence,
        pack_fragment_metric(sequence, expected, weight, support, np.zeros(size - 3)),
    )
    probabilities = {name: np.zeros((size, size, bins)) for name, bins in OUTPUT_BINS.items()}
    for table in probabilities.values():
        table[..., 0] = 1
    for i, j in ((0, 20), (1, 15), (0, 8), (0, 6)):
        d = probabilities["dist"]
        d[i, j] = d[j, i] = 0
        d[i, j, 17] = d[j, i, 17] = 1  # 10.25 Å Cβ bin center.
    return donor, PairGeometryGuide(sequence, probabilities)


def test_fusion_changes_only_the_supported_nonlocal_pair():
    donor, guide = packets()
    # Two identical backbone frames translated 10 Å. Their Cα and Cβ distances
    # are identical, so the measured calibration offset is exactly zero.
    frame = np.asarray(((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    observation = np.stack((frame, frame + (10.0, 0.0, 0.0)))

    def load(first, second):
        assert (first, second) == (0, 20)
        return np.repeat(observation[None], 4, axis=0)

    fused, provenance = fuse_nonlocal_fragment_metric(donor, guide, load)
    assert fused.expected[0, 20] == pytest.approx((16 * 0.25 + 10.25 * 4) / 4.25)
    assert fused.expected[0, 20] == fused.expected[20, 0]
    assert fused.weight[0, 20] == fused.weight[20, 0] == 4
    assert fused.expected[1, 15] == donor.expected[1, 15] == 16
    assert donor.expected[0, 20] == 16
    np.testing.assert_array_equal(fused.support, donor.support)
    np.testing.assert_array_equal(fused.signs, donor.signs)
    assert provenance["mode"] == "Hybrid"
    assert provenance["calibrated_pairs"] == 1
    assert provenance["fused_metric_sha256"] == fused.packet_sha256


def test_fusion_requires_matching_queries_and_independent_observation_counts():
    donor, guide = packets()
    other, _ = packets("C" * len(SEQUENCE))
    with pytest.raises(ValueError, match="exact query"):
        fuse_nonlocal_fragment_metric(other, guide, lambda i, j: None)
    with pytest.raises(ValueError, match="Invalid donor backbone observations"):
        fuse_nonlocal_fragment_metric(donor, guide, lambda i, j: np.zeros((5, 2, 3, 3)))
    with pytest.raises(ValueError, match="No nonlocal learned pair"):
        fuse_nonlocal_fragment_metric(donor, guide, lambda i, j: None)
