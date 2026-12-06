"""Geometry-only evidence of registered β-strand contacts in a Cα trace."""

import numpy as np
from numpy.typing import NDArray

# Figure 1 of Martin et al. (2005), DOI 10.1186/1472-6807-5-17, gives
# the two-step strand span and same-register Cα distance distributions.
STRAND_SPAN_ANGSTROM = 6.70
STRAND_SPAN_SD_ANGSTROM = 0.32
ACROSS_SHEET_ANGSTROM = 4.83
ACROSS_SHEET_SD_ANGSTROM = 0.43


def sheet_ladder_support(ca: NDArray[np.float64]) -> float:
    """Sum smooth support for neighboring pairs in one strand register.

    Reflects continuous Cα geometry only. A large value does not establish
    hydrogen bonds, packing validity, or the sequence's native structure.
    """
    if ca.ndim != 2 or ca.shape[1] != 3 or not np.isfinite(ca).all():
        raise ValueError("Sheet support requires finite Cα coordinates shaped (residues, 3)")
    if len(ca) < 6:
        return 0.0

    spans = ca[2:] - ca[:-2]
    span_length = np.linalg.norm(spans, axis=1)
    tangent = spans / np.where(span_length > 0, span_length, 1.0)[:, None]
    linearity = np.exp(-0.5 * ((span_length - STRAND_SPAN_ANGSTROM) / STRAND_SPAN_SD_ANGSTROM) ** 2)

    # Score interior sites with a two-step tangent. Only count an unordered
    # residue pair once. The within-strand helix i,i+4 relation is insufficient
    # on its own because the local extension and ladder geometry must also agree.
    first, second = np.triu_indices(len(tangent), 3)
    displacement = ca[second + 1] - ca[first + 1]
    distance = np.linalg.norm(displacement, axis=1)
    offset = displacement / np.where(distance > 0, distance, 1.0)[:, None]
    lateral_first = np.clip(1.0 - np.sum(offset * tangent[first], axis=1) ** 2, 0.0, 1.0)
    lateral_second = np.clip(1.0 - np.sum(offset * tangent[second], axis=1) ** 2, 0.0, 1.0)
    alignment = np.clip(np.sum(tangent[first] * tangent[second], axis=1), -1, 1)
    separation = np.exp(-0.5 * ((distance - ACROSS_SHEET_ANGSTROM) / ACROSS_SHEET_SD_ANGSTROM) ** 2)
    support = (
        linearity[first]
        * linearity[second]
        * separation
        * lateral_first
        * lateral_second
        * alignment**2
    )
    parallel = np.zeros((len(tangent), len(tangent)), dtype=np.float64)
    antiparallel = np.zeros_like(parallel)
    parallel[first, second] = np.where(alignment > 0, support, 0.0)
    antiparallel[first, second] = np.where(alignment < 0, support, 0.0)
    return float(
        np.sqrt(parallel[:-1, :-1] * parallel[1:, 1:]).sum()
        + np.sqrt(antiparallel[:-1, 1:] * antiparallel[1:, :-1]).sum()
    )


def hydrogen_bond_ladder_links(donor_to_acceptor: NDArray[np.bool_]) -> int:
    """Count adjacent registered bridges from a directed backbone H-bond matrix.

    Bridge patterns follow Kabsch and Sander (1983), DOI 10.1002/bip.360221211.
    An interior residue pair has two nonoverlapping three-residue windows.
    Isolated bridges contribute zero cooperative links.
    """
    bonds = np.asarray(donor_to_acceptor, dtype=np.bool_)
    if bonds.ndim != 2 or bonds.shape[0] != bonds.shape[1]:
        raise ValueError("A backbone H-bond matrix must be square")
    if len(bonds) < 6:
        return 0
    # The paper defines Hbond(i,j) in the carbonyl-to-donor direction.
    acceptor_to_donor = bonds.T
    parallel_half = acceptor_to_donor[:-2, 1:-1] & acceptor_to_donor[1:-1, 2:].T
    parallel = np.triu(parallel_half | parallel_half.T, 3)
    middle = acceptor_to_donor[1:-1, 1:-1]
    diagonal = acceptor_to_donor[:-2, 2:]
    antiparallel = np.triu((middle & middle.T) | (diagonal & diagonal.T), 3)
    return int(
        np.count_nonzero(parallel[:-1, :-1] & parallel[1:, 1:])
        + np.count_nonzero(antiparallel[:-1, 1:] & antiparallel[1:, :-1])
    )
