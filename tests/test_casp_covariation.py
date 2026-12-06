import numpy as np
import pytest

from proteinlab.research.covariation import GAP, identity_weights


@pytest.mark.parametrize("width", [1, 7, 8, 63, 64, 65, 128, 129])
@pytest.mark.parametrize(("identity", "overlap"), [(0.8, 0.7), (1.0, 1.0), (0.5, 0.5)])
def test_packed_identity_matches_column_counting(width, identity, overlap):
    rng = np.random.default_rng(63)
    codes = rng.integers(GAP + 1, size=(37, width), dtype=np.uint8)
    codes[1] = codes[0]
    codes[2] = codes[0]
    codes[2, width // 2:] = GAP
    codes[3] = GAP
    shared_columns = (codes[:, None] != GAP) & (codes[None, :] != GAP)
    shared = shared_columns.sum(axis=2)
    matches = (shared_columns & (codes[:, None] == codes[None, :])).sum(axis=2)
    neighbors = (shared >= overlap * width) & (matches >= identity * shared)
    np.fill_diagonal(neighbors, True)
    expected = 1 / neighbors.sum(axis=1)
    assert np.array_equal(identity_weights(codes, identity=identity, minimum_overlap=overlap), expected)
