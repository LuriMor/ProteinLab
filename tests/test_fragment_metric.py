import numpy as np

from proteinlab.engine.casp.parallel_coordinates import ParallelBackbone
from proteinlab.engine.structural_metrics import kabsch_ca
from proteinlab.research.fragment_bootstrap import _regularization_objective
from proteinlab.research.fragment_metric import (
    embed_fragment_distances,
    estimate_fragment_distances,
)


def test_ca_regularization_gradient_matches_a_directional_difference():
    rng = np.random.default_rng(172)
    original = 3.5 * rng.normal(size=(9, 3))
    coordinates = original.ravel() + rng.normal(size=27)
    direction = rng.normal(size=27)
    direction /= np.linalg.norm(direction)
    pairs = np.triu_indices(len(original), 2)
    _, gradient = _regularization_objective(coordinates, original, pairs)
    step = 1e-5
    above, _ = _regularization_objective(coordinates + step * direction, original, pairs)
    below, _ = _regularization_objective(coordinates - step * direction, original, pairs)
    np.testing.assert_allclose(gradient @ direction, (above - below) / (2 * step), atol=1e-6)


def test_fragment_metric_counts_each_donor_once_and_recovers_the_donor_hand():
    sequence = "AGTGAALVA"
    builder = ParallelBackbone(sequence)
    angles = np.tile([[-1.1, -0.75]], (len(sequence), 1))
    coordinates = builder.coordinates(angles[None])[0][0, :, 1]
    chains = ("1aaaA", "1aaaB", "2aaaA", "3aaaA", "4aaaA")
    placements = {chain: {i: (0, 0, i) for i in range(len(sequence))} for chain in chains}
    donors = {
        chain: {i: row + offset for i, row in enumerate(coordinates)}
        for offset, chain in enumerate(chains)
    }
    expected, weights, support, handedness = estimate_fragment_distances(
        len(sequence), placements, donors
    )
    first, second = np.triu_indices(len(sequence), 1)
    np.testing.assert_array_equal(support[first, second], 4)
    np.testing.assert_allclose(
        expected[first, second], np.linalg.norm(coordinates[first] - coordinates[second], axis=1)
    )
    inferred, stress, _ = embed_fragment_distances(expected, weights, handedness)
    assert stress[-1] < 1e-10
    assert kabsch_ca(inferred, coordinates).rmsd_angstrom < 1e-10
    assert kabsch_ca(inferred * [-1, 1, 1], coordinates).rmsd_angstrom > 0.5


def test_fragment_metric_uses_adjacent_links_when_support_is_missing():
    expected, weights, support, handedness = estimate_fragment_distances(5, {}, {})
    np.testing.assert_array_equal(np.diag(expected, k=1), [3.8] * 4)
    assert not support.any() and not handedness.any()
    coordinates, stress, _ = embed_fragment_distances(expected, weights, handedness)
    np.testing.assert_allclose(np.linalg.norm(np.diff(coordinates, axis=0), axis=1), [3.8] * 4)
    assert stress[-1] < 1e-10
