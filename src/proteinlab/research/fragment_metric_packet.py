"""Compact exact-query packet for screened experimental fragment distance evidence."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.contracts import normalize_sequence
from proteinlab.research.fragment_metric import MIN_SUPPORT

# Versioned binary header followed by the query SHA-256, upper triangular
# distances, weights and counts, then the N−3 signed Cα volumes.
# Every array is little-endian, with no pickle, coordinates or executable data.
_MAGIC = b"PLFM\x01"
_MAX_RESIDUES = 128
_MAX_ANGSTROM = 4.0 * _MAX_RESIDUES
_MAX_COUNT = np.iinfo(np.uint32).max
MAX_FRAGMENT_METRIC_WEIGHT = 4.0


@dataclass(frozen=True, slots=True)
class PreparedFragmentMetric:
    sequence: str
    packet_sha256: str
    expected: NDArray[np.float64]
    weight: NDArray[np.float64]
    support: NDArray[np.int64]
    signs: NDArray[np.float64]


def _query(sequence: str) -> tuple[str, int, bytes]:
    seq = normalize_sequence(sequence)
    length = len(seq)
    if not 4 <= length <= _MAX_RESIDUES:
        raise ValueError("Fragment metric packets support 4 to 128 residues")
    return seq, length, _MAGIC + sha256(seq.encode("ascii")).digest()


def _validate(
    length: int, expected: np.ndarray, weight: np.ndarray, support: np.ndarray, signs: np.ndarray
) -> None:
    for matrix in (expected, weight, support):
        if (
            matrix.shape != (length, length)
            or np.any(np.diag(matrix))
            or not np.array_equal(matrix, matrix.T)
        ):
            raise ValueError("Fragment metric matrices must be symmetric with zero diagonals")
    if support.dtype.kind not in "iu" or np.any(support < 0) or np.any(support > _MAX_COUNT):
        raise ValueError("Fragment metric support must contain nonnegative integer counts")
    if (
        not np.isfinite(expected).all()
        or np.any(expected < 0)
        or np.any(expected > _MAX_ANGSTROM)
        or not np.isfinite(weight).all()
        or np.any(weight < 0)
        or np.any(weight > MAX_FRAGMENT_METRIC_WEIGHT)
    ):
        raise ValueError("Fragment metric distance or weight is outside its supported range")
    if (
        signs.shape != (length - 3,)
        or not np.isfinite(signs).all()
        or np.any(np.abs(signs) > 1.0 + 1e-12)
    ):
        raise ValueError("Fragment metric requires finite signed volumes in [-1, 1]")
    supported = support >= MIN_SUPPORT
    if np.any((support != 0) & ~supported) or np.any(
        (expected[supported] <= 0) | (weight[supported] <= 0)
    ):
        raise ValueError("Fragment metric has inconsistent donor support")
    # An unsupported adjacent Cα pair has the estimator's canonical tether;
    # no other unsupported pair may contribute to the optimization.
    adjacent = np.abs(np.arange(length)[:, None] - np.arange(length)[None, :]) == 1
    tether = adjacent & ~supported
    unknown = ~(supported | tether)
    if (
        np.any((expected[tether] != 3.8) | (weight[tether] != 4.0))
        or np.any(expected[unknown])
        or np.any(weight[unknown])
    ):
        raise ValueError("Unsupported pairs require the canonical adjacent tether or zero weight")


def pack_fragment_metric(
    sequence: str, expected: np.ndarray, weight: np.ndarray, support: np.ndarray, signs: np.ndarray
) -> bytes:
    """Serialize the four sufficient statistics and exact sequence identity."""
    _, length, header = _query(sequence)
    distance, precision, chirality = (
        np.asarray(x, dtype=np.float64) for x in (expected, weight, signs)
    )
    counts = np.asarray(support)
    _validate(length, distance, precision, counts, chirality)
    index = np.triu_indices(length, 1)
    return b"".join(
        (
            header,
            np.asarray(distance[index], dtype="<f8").tobytes(),
            np.asarray(precision[index], dtype="<f8").tobytes(),
            np.asarray(counts[index], dtype="<u4").tobytes(),
            np.asarray(chirality, dtype="<f8").tobytes(),
        )
    )


def read_fragment_metric(sequence: str, payload: bytes) -> PreparedFragmentMetric:
    """Load a bounded canonical packet for this exact sequence."""
    seq, length, header = _query(sequence)
    count = length * (length - 1) // 2
    if len(payload) != len(header) + 20 * count + 8 * (length - 3) or not payload.startswith(
        header
    ):
        raise ValueError("Fragment metric packet size, version or query digest differs")

    index = np.triu_indices(length, 1)
    start = len(header)

    def triangles(dtype, offset):
        values = np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
        matrix = np.zeros((length, length), dtype=np.int64 if dtype == "<u4" else np.float64)
        matrix[index] = values
        matrix[(index[1], index[0])] = values
        return np.frombuffer(matrix.tobytes(), dtype=matrix.dtype).reshape(matrix.shape)

    expected = triangles("<f8", start)
    weight = triangles("<f8", start + 8 * count)
    support = triangles("<u4", start + 16 * count)
    signs = np.frombuffer(payload, dtype="<f8", offset=start + 20 * count)
    _validate(length, expected, weight, support, signs)
    return PreparedFragmentMetric(
        seq, sha256(payload).hexdigest(), expected, weight, support, signs
    )
