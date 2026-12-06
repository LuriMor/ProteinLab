"""Alignment-only estimates of direct and marginal residue covariation."""

from dataclasses import dataclass

import numpy as np

ALPHABET = "ACDEFGHIKLMNPQRSTVWY-"
GAP = len(ALPHABET) - 1


@dataclass(frozen=True, slots=True)
class CouplingScores:
    """Pair scores over the eligible, variable reference positions."""

    sites: np.ndarray
    direct: np.ndarray
    mutual_information: np.ndarray


def encode_projected_alignment(
    query: str, rows: list[str], *, minimum_coverage: float = 0.7
) -> np.ndarray:
    """Validate an ungapped query projection, deduplicate and drop low coverage."""
    if not rows or rows[0] != query or not query or any(c not in ALPHABET[:-1] for c in query):
        raise ValueError("First alignment row must be the exact ungapped target")
    if not 0 < minimum_coverage <= 1:
        raise ValueError("Alignment coverage must lie in (0, 1]")
    codes = {letter: index for index, letter in enumerate(ALPHABET)}
    retained = []
    seen = set()
    for row in rows:
        if len(row) != len(query):
            raise ValueError("Every alignment row must be projected onto the target columns")
        try:
            values = tuple(codes[c] for c in row)
        except KeyError as error:
            raise ValueError("Alignment rows require standard amino acids or gaps") from error
        if values not in seen and len(row) - row.count("-") >= minimum_coverage * len(query):
            seen.add(values)
            retained.append(values)
    return np.asarray(retained, dtype=np.uint8)


def identity_weights(
    codes: np.ndarray, *, identity: float = 0.8, minimum_overlap: float = 0.7
) -> np.ndarray:
    """Weight by inverse projected-alignment neighborhood size.

    Identity uses jointly observed amino acids. Nearby sequences must share
    at least the stated fraction of target sites. Self always counts once.
    """
    if (
        codes.ndim != 2
        or not len(codes)
        or not codes.shape[1]
        or not np.issubdtype(codes.dtype, np.integer)
        or codes.min() < 0
        or codes.max() > GAP
        or not 0 < identity <= 1
        or not 0 < minimum_overlap <= 1
    ):
        raise ValueError("Expected a nonempty coded matrix and fractional thresholds")
    # A column contributes to overlap if both residues are present. It
    # contributes to identity if none of their five code bits differ.
    planes = np.stack([codes != GAP, *((codes >> bit) & 1 for bit in range(GAP.bit_length()))])
    packed = np.packbits(planes, axis=-1)
    word_padding = -packed.shape[-1] % np.dtype(np.uint64).itemsize
    if word_padding:
        packed = np.pad(packed, ((0, 0), (0, 0), (0, word_padding)))
    present, *code_bits = packed.view(np.uint64)
    counts = np.empty(len(codes), dtype=float)
    for start in range(0, len(codes), 32):
        stop = min(start + 32, len(codes))
        overlap = present[start:stop, None] & present[None, :]
        shared = np.bitwise_count(overlap).sum(axis=2)
        different = np.zeros_like(overlap)
        for plane in code_bits:
            different |= plane[start:stop, None] ^ plane[None, :]
        same = np.bitwise_count(overlap & ~different).sum(axis=2)
        neighbors = (shared >= minimum_overlap * codes.shape[1]) & (same >= identity * shared)
        neighbors[np.arange(stop - start), np.arange(start, stop)] = True
        counts[start:stop] = np.count_nonzero(neighbors, axis=1)
    return 1 / counts


def _apc(scores: np.ndarray) -> np.ndarray:
    scores = scores.copy()
    np.fill_diagonal(scores, 0)
    marginal = scores.sum(axis=1)
    total = marginal.sum()
    if total > 0:
        scores -= np.outer(marginal, marginal) / total
    np.fill_diagonal(scores, 0)
    return scores


def coupling_scores(
    codes: np.ndarray,
    weights: np.ndarray,
    *,
    minimum_coverage: float = 0.7,
    pseudocount: float = 0.5,
) -> CouplingScores:
    """Return APC-corrected mean-field coupling norms and mutual information.

    The independent uniform pseudocount includes the gap state. The inverse
    covariance uses gap as the reference category. Couplings are converted to
    zero-sum gauge over all states, then gaps are excluded from the norm.
    """
    if (
        codes.ndim != 2
        or not codes.size
        or not np.issubdtype(codes.dtype, np.integer)
        or codes.min() < 0
        or codes.max() > GAP
        or weights.shape != (len(codes),)
        or not np.isfinite(weights).all()
        or not (weights > 0).all()
        or not 0 < minimum_coverage <= 1
        or not 0 < pseudocount < 1
    ):
        raise ValueError("Expected a valid alignment, positive weights and fractional parameters")
    weights = weights / weights.sum()
    q = len(ALPHABET)
    frequencies = np.einsum("m,mlq->lq", weights, codes[..., None] == np.arange(q))
    variable = (frequencies[:, :GAP] > 0).sum(axis=1) >= 2
    sites = np.flatnonzero(variable & (1 - frequencies[:, GAP] >= minimum_coverage))
    if len(sites) < 2:
        empty = np.zeros((len(sites), len(sites)))
        return CouplingScores(sites, empty, empty.copy())
    encoded = (codes[:, sites, None] == np.arange(q)).reshape(len(codes), -1)
    weighted = encoded * np.sqrt(weights[:, None])
    observed = (weighted.T @ weighted).reshape(len(sites), q, len(sites), q)
    singles = (1 - pseudocount) * frequencies[sites] + pseudocount / q
    independent = singles[:, :, None, None] * singles[None, None, :, :]
    joint = (1 - pseudocount) * observed + pseudocount / q**2
    jj = np.arange(len(sites))
    joint[jj, :, jj, :] = singles[:, :, None] * np.eye(q)
    covariance = (joint - independent)[:, :GAP, :, :GAP].reshape(len(sites) * GAP, -1)
    precision = -np.linalg.inv(covariance).reshape(len(sites), GAP, len(sites), GAP)
    block = np.pad(precision.transpose(0, 2, 1, 3), ((0, 0), (0, 0), (0, 1), (0, 1)))
    centered = (
        block
        - block.mean(axis=-1, keepdims=True)
        - block.mean(axis=-2, keepdims=True)
        + block.mean(axis=(-2, -1), keepdims=True)
    )
    direct = np.linalg.norm(centered[:, :, :GAP, :GAP], axis=(-2, -1))

    # Even with a uniform pseudocount, diagonal blocks have structural zeros.
    log_ratio = np.zeros_like(joint)
    np.log(joint / independent, out=log_ratio, where=joint > 0)
    marginal = (joint * log_ratio).sum(axis=(1, 3))
    return CouplingScores(sites, _apc(direct), _apc(marginal))
