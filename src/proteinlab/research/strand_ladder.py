"""Candidate-local adjacent DSSP bridges for an optional rigid-pose experiment.

These are geometric proposal hypotheses, not DSSP assignments. Eligibility reuses
the existing three-Cα span, axis and gap screen; no reference or torsion prior enters.
"""

from dataclasses import dataclass

import numpy as np

from proteinlab.engine.geometry import BackboneModel
from proteinlab.research.strand_linker import (
    MAXIMUM_GAP,
    MINIMUM_COSINE,
    MINIMUM_SPAN,
    StrandPair,
    _bridge_patterns,
)


@dataclass(frozen=True, slots=True)
class LadderExtension:
    offsets: tuple[int, ...]
    bonds: tuple[tuple[int, int], ...]
    parent_phase: int
    neighbor_phase: int
    centers: tuple[tuple[int, int], ...]
    spans: tuple[tuple[float, float], ...]
    axis_cosines: tuple[float, ...]
    across_distances: tuple[tuple[float, ...], ...]


def _protected(sequence, bonds, first, anchor):
    for acceptor, donor in bonds:
        if not 0 <= acceptor < len(sequence) or not 0 < donor < len(sequence):
            return False
        if sequence[donor] == "P":
            return False
        if donor >= anchor:
            if donor - 1 < anchor or acceptor >= first:
                return False
        elif donor >= first or acceptor < anchor:
            return False
    # A coherent alternating ladder never demands two partners for the same role.
    # Sharing an edge between adjacent bridges is removed before this check.
    return len({a for a, _ in bonds}) == len(bonds) == len({d for _, d in bonds})


def neighboring_ladders(
    start: BackboneModel, pair: StrandPair, *, first: int, anchor: int
) -> tuple[LadderExtension, ...]:
    """Return -1, +1, then both-neighbor options when compatible with held blocks.

    Neighbor centers advance (left+s, right+polarity*s), s=±1, and use
    the OTHER DSSP bridge phase. Each shares exactly one directed parent edge.
    Parent edges retain their original order; new edges append once, in bridge
    order. Every acceptor C/O, donor N and donor preceding C/O must belong to
    its protected prefix [0,first) or suffix [anchor,n), across the two blocks.
    The supplied boundaries are never expanded. A donor at anchor is therefore
    invalid because its virtual H depends on connector C/O at anchor-1.

    Empty output means no admissible adjacent hypothesis, not no possible sheet.
    """
    n = len(start.sequence)
    if (
        not 0 < first < anchor < n
        or pair.polarity not in (-1, 1)
        or not 1 <= pair.left <= pair.right - 6
        or pair.right >= n - 1
    ):
        raise ValueError("Expected internal strand windows and ordered protected boundaries")
    parent = tuple(pair.bonds)
    phases = _bridge_patterns(pair.left, pair.right, pair.polarity)
    matches = [i for i, bonds in enumerate(phases) if set(bonds) == set(parent)]
    if len(parent) != 2 or len(set(parent)) != 2 or len(matches) != 1:
        raise ValueError("Parent edges must be exactly one existing DSSP bridge phase")
    phase = matches[0]
    if not _protected(start.sequence, parent, first, anchor):
        return ()
    ca = start.coordinates[:, 1]
    neighbors = {}
    for offset in (-1, 1):
        left, right = pair.left + offset, pair.right + pair.polarity * offset
        if not 1 <= left < right < n - 1:
            continue
        a = np.array([left - 1, left, left + 1])
        b = np.array([right - pair.polarity, right, right + pair.polarity])
        axis_a, axis_b = ca[left + 1] - ca[left - 1], ca[right + 1] - ca[right - 1]
        span_a, span_b = float(np.linalg.norm(axis_a)), float(np.linalg.norm(axis_b))
        if min(span_a, span_b) < MINIMUM_SPAN:
            continue
        cosine = float(axis_a @ axis_b / (span_a * span_b))
        gaps = np.linalg.norm(ca[a] - ca[b], axis=1)
        if pair.polarity * cosine < MINIMUM_COSINE or np.max(gaps) > MAXIMUM_GAP:
            continue
        edges = _bridge_patterns(left, right, pair.polarity)[1 - phase]
        if len(set(edges) & set(parent)) != 1:
            raise AssertionError("Adjacent alternating DSSP phases must share exactly one edge")
        neighbors[offset] = (left, right, edges, (span_a, span_b), cosine, tuple(map(float, gaps)))
    result = []
    for offsets in ((-1,), (1,), (-1, 1)):
        if not all(offset in neighbors for offset in offsets):
            continue
        bonds = list(parent)
        for offset in offsets:
            for edge in neighbors[offset][2]:
                if edge not in bonds:
                    bonds.append(edge)
        if not _protected(start.sequence, bonds, first, anchor):
            continue
        result.append(
            LadderExtension(
                offsets,
                tuple(bonds),
                phase,
                1 - phase,
                tuple(neighbors[s][:2] for s in offsets),
                tuple(neighbors[s][3] for s in offsets),
                tuple(neighbors[s][4] for s in offsets),
                tuple(neighbors[s][5] for s in offsets),
            )
        )
    return tuple(result)
