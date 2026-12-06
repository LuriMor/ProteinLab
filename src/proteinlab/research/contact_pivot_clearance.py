"""Immutable-heavy steric screen for a rigid contact pivot."""

from functools import cache

import numpy as np

from proteinlab.engine.atomic import atomic_sites
from proteinlab.engine.geometry import BackboneModel
from proteinlab.research.contact_pivot import ContactPivot
from proteinlab.research.packable_selection import _fixed_pairs, _template_coordinates


class PivotClearance:
    """Count unrepairable overlaps strictly below the threshold after a pivot.

    This only supplies a rejection certificate. Pairs near the cutoff proceed
    to the normal rebuilt-geometry check. Fixed-valence geometry keeps every
    atom in one of two rigid groups.
    """

    def __init__(self, model: BackboneModel):
        if model.geometry_library is not None:
            raise ValueError("Pivot clearance requires fixed valence geometry")
        self._atoms = _template_coordinates(model)
        self._coordinates = model.coordinates
        self._residue = np.array([atom.residue_index for atom in atomic_sites(model.sequence)])
        self._name = np.array([atom.name for atom in atomic_sites(model.sequence)])
        self._pairs = _fixed_pairs(model.sequence)
        self._axis_data = cache(self._build_axis_data)

    def _build_axis_data(self, kind, index):
        left, right, limits = self._pairs
        at_joint = ("C", "O", "CB") if kind == "phi" else ("O",)
        rotates = (self._residue > index) | (
            (self._residue == index) & np.isin(self._name, at_joint)
        )
        cross = rotates[left] != rotates[right]
        tolerance = 1e-8
        distance = np.linalg.norm(self._atoms[left[~cross]] - self._atoms[right[~cross]], axis=1)
        immobile_hits = int(np.count_nonzero(distance < limits[~cross] - tolerance))
        first = np.where(rotates[left[cross]], right[cross], left[cross])
        second = np.where(rotates[left[cross]], left[cross], right[cross])
        n, ca, c = self._coordinates[index, :3]
        axis = ca - n if kind == "phi" else c - ca
        axis /= np.linalg.norm(axis)
        fixed = self._atoms[first] - ca
        moving = self._atoms[second] - ca
        fz, mz = fixed @ axis, moving @ axis
        fixed -= fz[:, None] * axis
        moving -= mz[:, None] * axis
        cutoff = (limits[cross] - tolerance) ** 2
        fr, mr = np.linalg.norm(fixed, axis=1), np.linalg.norm(moving, axis=1)
        axial_sq = (fz - mz) ** 2
        possible = axial_sq + (fr - mr) ** 2 < cutoff
        f, m = fixed[possible], moving[possible]
        base = (axial_sq + fr**2 + mr**2)[possible]
        cosine = np.sum(f * m, axis=1)
        sine = np.sum(f * np.cross(axis, m), axis=1)
        return immobile_hits, base, cosine, sine, cutoff[possible]

    def certified_intersections(self, pivot: ContactPivot) -> int:
        count, base, cosine, sine, cutoff = self._axis_data(pivot.kind, pivot.index)
        rotation = pivot.radians
        distance = base - 2 * (cosine * np.cos(rotation) + sine * np.sin(rotation))
        return count + int(np.count_nonzero(distance < cutoff))
