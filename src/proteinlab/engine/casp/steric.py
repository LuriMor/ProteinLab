"""Conservative sweep-and-prune for the fixed-trans backbone steric term."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from proteinlab.engine.geometry import BACKBONE_ELEMENTS


@dataclass(frozen=True, slots=True)
class StericTopology:
    """Linear backbone path with one O branch per carbonyl carbon."""

    path: NDArray[np.intp]
    branch: NDArray[np.intp]
    vdw: NDArray[np.float64]
    hard: NDArray[np.float64]
    excluded_bonds: int
    excluded_columns: NDArray[np.intp]
    pair_starts: NDArray[np.intp]
    sweep_radius: float

    @classmethod
    def from_parameters(cls, parameters: dict, residues: int):
        atom_count = 4 * residues
        vdw = np.tile(
            [parameters["bondi_radii_angstrom"][atom] for atom in BACKBONE_ELEMENTS], residues
        )
        hard = np.tile(
            [parameters["covalent_radii_angstrom"][atom] for atom in BACKBONE_ELEMENTS], residues
        )
        path = (3 * np.arange(residues)[:, None] + [0, 1, 2, 2]).ravel()
        branch = np.tile([0, 0, 0, 1], residues)
        excluded = parameters["excluded_through_backbone_bonds"]
        row = np.arange(atom_count)
        # Beyond +4*(excluded+1) atoms the backbone path alone exceeds
        # the exclusion depth. Keep only the bounded local exception list.
        columns = np.minimum(row[:, None] + np.arange(1, 4 * (excluded + 1) + 1), atom_count)
        safe = np.minimum(columns, atom_count - 1)
        depth = path[safe] - path[:, None] + branch[:, None] + branch[safe]
        eligible = (columns < atom_count) & (depth <= excluded)
        excluded_columns = np.where(eligible, columns, atom_count)
        pair_counts = atom_count - row - 1 - eligible.sum(axis=1)
        pair_starts = np.concatenate(([0], np.cumsum(pair_counts, dtype=np.intp)))
        # Pad the search radius for rounding in squared norm and addition.
        radius = 2 * max(float(vdw.max()), float(hard.max()))
        radius += 8 * np.spacing(radius)
        return cls(path, branch, vdw, hard, excluded, excluded_columns, pair_starts, radius)

    def eligible(self, i, j):
        return self.path[j] - self.path[i] + self.branch[i] + self.branch[j] > self.excluded_bonds

    def dense_arrays(self):
        i, j = np.triu_indices(len(self.path), 1)
        keep = self.eligible(i, j)
        i, j = i[keep], j[keep]
        return i, j, self.vdw[i] + self.vdw[j], self.hard[i] + self.hard[j]

    def ranks(self, i, j):
        """Map eligible pairs to the dense oracle's upper-triangle reduction order."""
        omitted = (self.excluded_columns[i] < j[:, None]).sum(axis=1)
        return self.pair_starts[i] + j - i - 1 - omitted


def _nearby_pairs(xyz: NDArray[np.float64], topology: StericTopology):
    axis = int(np.argmax(np.ptp(xyz, axis=0)))
    order = np.argsort(xyz[:, axis])
    projected = xyz[order, axis]
    row = np.arange(len(order))
    right = np.searchsorted(
        projected, np.nextafter(projected + topology.sweep_radius, np.inf), side="right"
    )
    width = right - row - 1
    ends = np.cumsum(width, dtype=np.intp)
    k = np.repeat(row, width)
    l = np.arange(ends[-1]) - (ends - width)[k] + k + 1
    i, j = np.minimum(order[k], order[l]), np.maximum(order[k], order[l])
    keep = topology.eligible(i, j)
    return i[keep], j[keep]


def sparse_steric(
    xyz: NDArray[np.float64], topology: StericTopology, pair_chunk: int
) -> NDArray[np.float64]:
    """Evaluate only conservatively selected pairs, preserving dense FP64 summation."""
    result = np.zeros(len(xyz), dtype=np.float64)
    pair_count = int(topology.pair_starts[-1])
    workspace = np.zeros(min(pair_count, pair_chunk), dtype=np.float64) if len(xyz) == 1 else None
    for row, coords in enumerate(xyz):
        if not np.isfinite(coords).all():
            result[row] = np.inf
            continue
        i, j = _nearby_pairs(coords, topology)
        delta = coords[i] - coords[j]
        r = np.sqrt((delta * delta).sum(axis=1))
        hard = topology.hard[i] + topology.hard[j]
        if np.any(r < hard):
            result[row] = np.inf
            continue
        vdw = topology.vdw[i] + topology.vdw[j]
        active = r < vdw
        i, j = i[active], j[active]
        bump = np.maximum((vdw[active] / r[active]) ** 6 - 1, 0)
        ranks = topology.ranks(i, j)
        order = np.argsort(ranks)
        ranks = ranks[order]
        values = (bump * bump)[order]
        # A dense multi-candidate block reduces strided pairs sequentially.
        # A single-candidate block uses NumPy's pairwise contiguous reduction.
        # Preserve each of these summation orders as well as the chunk order.
        if len(ranks):
            occupied = ranks // pair_chunk
            edges = np.flatnonzero(np.diff(occupied)) + 1
            begin = 0
            for end in (*edges, len(ranks)):
                if workspace is not None:
                    chunk = int(occupied[begin]) * pair_chunk
                    buffer = workspace[: min(pair_chunk, pair_count - chunk)]
                    buffer.fill(0)
                    buffer[ranks[begin:end] - chunk] = values[begin:end]
                    result[row] += buffer.sum()
                else:
                    result[row] += np.add.accumulate(values[begin:end])[-1]
                begin = end
    return result
